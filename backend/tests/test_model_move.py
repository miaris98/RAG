"""N48: the app moves to another embedding model while it answers questions, and back. No search may mix two models.

The two stand-in models use different halves of a vector. So a question of one model and a passage of the other have a
similarity of exactly 0, which no test can overlook. evals/reports/model-move.md describes the check with real models
and a real Milvus.
"""

import hashlib
import threading
import time
from datetime import datetime

import numpy as np
import pytest
from pymilvus import MilvusClient
from test_stored_copy import FakeMilvus

from app import supply_chain
from app.config import settings
from app.data.erasure import erase_document
from app.ingestion.pipeline import ingestion_pipeline
from app.models import DocumentInput
from app.observability.quality import QualityMonitor
from app.retrieval import hybrid, milvus_copy, model_move as moving
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.hybrid import model_move, retrieval_engine
from app.retrieval.milvus_copy import MilvusCopy
from app.retrieval.model_move import MoveRefused
from app.retrieval.semantic_cache import SemanticQueryCache

OLD, NEW = settings.embedding_model, "org/new-model"
HALF = 256
KEY = "Where is the spare key?"


class HalfModel:
    def __init__(self, first_half):
        self.start, self.stuck, self.broken = 0 if first_half else HALF, threading.Event(), False
        self.stuck.set()

    def _vector(self, text):
        vector = [0.0] * (2 * HALF)
        for word in text.lower().replace("?", "").replace(".", "").split():
            vector[self.start + int(hashlib.md5(word.encode()).hexdigest(), 16) % HALF] += 1.0
        return milvus_copy.of_length_one(vector)

    def embed_documents(self, texts):
        self.stuck.wait(20)
        if self.broken:
            raise RuntimeError("out of memory")
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)


class ManyMilvus:
    """One FakeMilvus for each collection, and second names as in Milvus 2.3."""

    create_schema = staticmethod(MilvusClient.create_schema)

    def __init__(self):
        self.up, self.parts, self.second_names = True, {}, {}

    def create_collection(self, collection_name, schema, index_params, timeout):
        part = self.parts[collection_name] = FakeMilvus()
        part.create()
        part.description = schema.to_dict()["description"]

    def has_collection(self, name, timeout):
        return name in self.parts or name in self.second_names

    def list_collections(self, timeout):
        return list(self.parts)

    def describe_collection(self, name, timeout):
        name = self.second_names.get(name, name)
        part = self.parts[name]
        return {**part.describe_collection(name, timeout), "collection_name": name, "description": part.description}

    def drop_collection(self, name, timeout):
        assert name not in self.second_names.values(), "newer versions of Milvus refuse this"
        del self.parts[name]

    def create_alias(self, collection_name, alias, timeout):
        assert alias not in self.second_names and collection_name in self.parts
        self.second_names[alias] = collection_name

    def alter_alias(self, collection_name, alias, timeout):
        assert alias in self.second_names and collection_name in self.parts
        self.second_names[alias] = collection_name

    def drop_alias(self, alias, timeout):
        self.second_names.pop(alias, None)

    def __getattr__(self, method):
        def call(collection_name, *arguments, **options):
            return getattr(self.parts[collection_name], method)(collection_name, *arguments, **options)

        return call


def restart(monkeypatch, notes):
    """The memory is empty, and the settings still name the old model."""
    retrieval_engine.clear()
    monkeypatch.setattr(retrieval_engine, "_stored", MilvusCopy(str(notes)))
    ModelRegistry.use_embeddings(OLD, ModelRegistry.fakes[OLD])


@pytest.fixture
def models(monkeypatch):
    for name in ("_embeddings", "_embeddings_backend", "_embedding_model"):
        monkeypatch.setattr(ModelRegistry, name, getattr(ModelRegistry, name))
    fakes = {OLD: HalfModel(True), NEW: HalfModel(False)}
    monkeypatch.setattr(ModelRegistry, "fakes", fakes, raising=False)
    monkeypatch.setattr(ModelRegistry, "load_embeddings", staticmethod(fakes.__getitem__))
    listed = {OLD: {"revision": "1"}, f"sentence-transformers/{OLD}": {"revision": "1"}, NEW: {"revision": "2"}}
    monkeypatch.setattr(supply_chain, "model", listed.get)
    monkeypatch.setattr(moving, "PAUSE_S", 0.01)
    retrieval_engine.clear()
    ModelRegistry.use_embeddings(OLD, fakes[OLD])
    yield fakes
    for fake in fakes.values():
        fake.stuck.set()
    if retrieval_engine.other:
        model_move.finish()
    retrieval_engine.clear()


@pytest.fixture
def milvus(models, monkeypatch, tmp_path):
    many = ManyMilvus()
    monkeypatch.setattr(MilvusCopy, "_reachable", staticmethod(lambda: many.up))
    monkeypatch.setattr(MilvusCopy, "_client", lambda self: many)
    monkeypatch.setattr(milvus_copy, "RETRY_S", 0.0)
    many.notes = tmp_path / "erasures.sqlite"
    restart(monkeypatch, many.notes)
    return many


def add(content, title="Memo", **options):
    return ingestion_pipeline.ingest(DocumentInput(content=content, title=title, **options))["doc_id"]


def library():
    add("The spare key is under the blue flower pot.", "Key")
    add("Plants need water twice a week.", "Plants")


def search(question=KEY):
    found = retrieval_engine.retrieve([question], mode="dense", top_k=3)
    return found[0].title if found else None, retrieval_engine.get_last_funnel().get("dense_search_in")


def similarity(question=KEY):
    """The best one. It is 0 if the question and the passages come from different models."""
    index, embedder = retrieval_engine._index, retrieval_engine._embedder
    return float(np.max(index.vectors @ np.asarray(embedder.embed_query(question), dtype=np.float32)))


def until(condition, seconds=10):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, model_move.status()
        time.sleep(0.01)


def filled():
    space = retrieval_engine.other
    return model_move.status()["missing"] == 0 and (space.stored._settled or not space.stored.connected)


def begin():
    model_move.begin(NEW)
    until(filled)


# --- the steps ---


def test_there_and_back(models):
    library()
    begin()
    assert search()[0] == "Key" and ModelRegistry.get_embeddings() is models[OLD], "the questions still use the old one"
    assert model_move.switch()["in_use"] == NEW
    assert search()[0] == "Key" and similarity() > 0.3 and ModelRegistry.get_embeddings() is models[NEW]
    assert model_move.switch()["in_use"] == OLD
    assert search()[0] == "Key" and similarity() > 0.3 and ModelRegistry.get_embeddings() is models[OLD]
    assert model_move.finish()["other"] is None and retrieval_engine.other is None


def test_the_stand_ins_show_a_mix_of_two_models(models):
    library()
    retrieval_engine._embedder = models[NEW]
    assert similarity() == 0.0


def test_a_switch_waits_for_the_last_vector(models, monkeypatch):
    monkeypatch.setattr(moving, "BATCH", 1)
    library()
    models[NEW].stuck.clear()
    model_move.begin(NEW)
    with pytest.raises(MoveRefused, match="2 passages"):
        model_move.switch()
    assert model_move.status()["ready"] is False and search()[0] == "Key"
    models[NEW].stuck.set()
    until(filled)
    assert model_move.switch()["in_use"] == NEW


@pytest.mark.parametrize("places", [1, 4])
def test_questions_go_before_the_new_vectors(models, monkeypatch, places):
    """Both need the processor. Without a turn for each, searches were twice as slow during a move."""
    monkeypatch.setattr(ModelRegistry.reranker_gate, "places", places)  # 4: the reranker takes four questions at once
    library()
    with ModelRegistry.reranker_gate.use():  # a question is being answered
        model_move.begin(NEW)
        time.sleep(0.3)
        assert model_move.status()["missing"] == model_move.status()["passages"] > 0
    until(filled)


def test_a_model_that_breaks_changes_nothing_for_the_questions(models):
    library()
    models[NEW].broken = True
    model_move.begin(NEW)
    until(lambda: model_move.status()["error"])
    assert "out of memory" in model_move.status()["error"]
    with pytest.raises(RuntimeError):
        model_move.switch()
    assert search()[0] == "Key" and ModelRegistry.embedding_model() == OLD
    models[NEW].broken = False
    assert model_move.finish()["other"] is None


@pytest.mark.parametrize(
    "model, reason", [(OLD, "in use already"), (f"sentence-transformers/{OLD}", "in use already"), ("org/unknown", "licence")]
)
def test_which_models_are_refused(models, model, reason):
    library()
    with pytest.raises(MoveRefused, match=reason):
        model_move.begin(model)


def test_steps_in_the_wrong_order_are_refused(models):
    with pytest.raises(MoveRefused, match="no passages"):
        model_move.begin(NEW)
    library()
    for step in (model_move.switch, model_move.finish):
        with pytest.raises(MoveRefused, match="No move"):
            step()
    begin()
    with pytest.raises(MoveRefused, match="A move is open"):
        model_move.begin(NEW)


def test_documents_that_come_and_go_during_the_move(models):
    library()
    begin()
    add("The meeting room is on the third floor.", "Room")
    plants = next(chunk.doc_id for chunk in retrieval_engine._chunks_by_id.values() if chunk.title == "Plants")
    erase_document(plants)
    until(filled)
    model_move.switch()
    assert search("Where is the meeting room?")[0] == "Room"
    add("The printer needs green paper.", "Printer")
    until(filled)  # the thread now looks after the old model
    model_move.switch()
    assert search("What does the printer need?")[0] == "Printer" and similarity("green paper") > 0.3
    kept = set(retrieval_engine._chunks_by_id)
    assert set(retrieval_engine.other.vectors) == set(retrieval_engine._dense_vectors) == kept


def test_late_chunking_mixes_the_same_document_into_the_new_vectors(models):
    add("Badges are blue. " * 40 + "The door code is long. " * 40, "Doors", enable_late_chunking=True)
    begin()
    for cid, new in retrieval_engine.other.vectors.items():
        old = retrieval_engine._dense_vectors[cid]
        assert np.allclose(new[HALF:], old[:HALF], atol=0.02), "the same words, in the other half"


@pytest.fixture
def searches(monkeypatch):
    """For each search the models of the question, of the vectors in the memory and of the collection in Milvus."""
    seen, original = [], retrieval_engine._dense_rankings

    def watched(index, vectors, authorized, tenant_id, stored):
        halves = [int(np.argmax(vector)) // HALF for vector in (vectors[0], index.vectors[0])]
        seen.append((*halves, int(stored.model == NEW)))
        return original(index, vectors, authorized, tenant_id, stored)

    monkeypatch.setattr(retrieval_engine, "_dense_rankings", watched)
    return seen


@pytest.mark.parametrize("moment", ["before the model reads the question", "after it", "while Milvus searches"])
def test_a_switch_in_the_middle_of_a_search(milvus, models, searches, monkeypatch, moment):
    """The search began with the old model, so it must end with it."""
    library()
    begin()
    switched = []

    def switch_once(result=None):
        if not switched:
            switched.append(threading.Thread(target=model_move.switch))
            switched[0].start()
            switched[0].join(5)
            assert not switched[0].is_alive(), "a switch must not wait for the searches"
        return result

    if moment.startswith("before"):
        original = hybrid.extract_entities
        monkeypatch.setattr(hybrid, "extract_entities", lambda text: switch_once(original(text)))
    elif moment.startswith("after"):
        embed = models[OLD].embed_query
        monkeypatch.setattr(models[OLD], "embed_query", lambda text: switch_once(embed(text)))
    else:
        part = milvus.parts[settings.milvus_collection]
        look = part.search
        monkeypatch.setattr(part, "search", lambda *names, **options: switch_once(look(*names, **options)))
    assert search() == ("Key", "milvus") and switched and searches == [(0, 0, 0)]
    assert milvus.parts[settings.milvus_collection].searches
    assert search() == ("Key", "milvus") and searches[-1] == (1, 1, 1)


def test_all_questions_get_an_answer_while_everything_changes(milvus, searches):
    """Four threads ask all the time. Each answer must be right, and every search must stay with one model."""
    library()
    wrong, asked = [], []
    end = threading.Event()

    def keep_asking():
        while not end.is_set():
            title, where = search()
            asked.append(where)
            if title != "Key":
                wrong.append((title, where))

    threads = [threading.Thread(target=keep_asking) for _ in range(4)]
    try:
        for thread in threads:
            thread.start()
        for number in range(3):
            begin()
            for _ in range(3):
                until(filled)
                model_move.switch()
                erase_document(add(f"Note {number} about the weather.", "Weather"))
            until(filled)
            model_move.switch()
            until(filled)
            model_move.finish()
    finally:
        end.set()
        for thread in threads:
            thread.join()
    assert set(searches) == {(0, 0, 0), (1, 1, 1)} and not wrong and len(asked) > 50


# --- Milvus ---


def test_each_model_has_its_own_collection(milvus):
    library()
    base = settings.milvus_collection
    begin()
    assert set(milvus.parts) == {base, f"{base}__org_new_model"} and not milvus.second_names
    assert search() == ("Key", "milvus") and milvus.parts[base].searches
    model_move.switch()
    assert search() == ("Key", "milvus") and milvus.parts[f"{base}__org_new_model"].searches
    assert milvus.second_names == {base + milvus_copy.IN_USE: f"{base}__org_new_model"}
    model_move.finish()
    assert set(milvus.parts) == {f"{base}__org_new_model"} and search() == ("Key", "milvus")


@pytest.mark.parametrize("finished", [True, False])
def test_after_a_restart_the_app_uses_the_new_model(milvus, models, monkeypatch, finished):
    library()
    begin()
    model_move.switch()
    if finished:
        model_move.finish()
    restart(monkeypatch, milvus.notes)
    models[NEW].embed_documents = lambda texts: [models[NEW]._vector(text) for text in texts]
    assert search() == ("Key", "milvus") and similarity() > 0.3
    assert ModelRegistry.embedding_model() == NEW and ModelRegistry.get_embeddings() is models[NEW]


def test_a_restart_before_the_switch_keeps_the_old_model(milvus, monkeypatch):
    library()
    begin()
    restart(monkeypatch, milvus.notes)
    assert search() == ("Key", "milvus") and ModelRegistry.embedding_model() == OLD
    begin()  # over what the first try has left
    assert model_move.switch()["in_use"] == NEW and search() == ("Key", "milvus")


def test_documents_added_before_milvus_answers_also_get_the_new_model(milvus, monkeypatch):
    library()
    begin()
    model_move.switch()
    model_move.finish()
    milvus.up = False
    restart(monkeypatch, milvus.notes)
    add("The meeting room is on the third floor.", "Room")
    assert ModelRegistry.embedding_model() == OLD, "nobody can know better yet"
    milvus.up = True
    assert search() == ("Key", "milvus") and search("Where is the meeting room?") == ("Room", "milvus")
    assert similarity("meeting room third floor") > 0.3
    halves = {int(np.argmax(row["vector"])) // HALF for part in milvus.parts.values() for row in part.rows.values()}
    assert halves == {1}


def test_no_switch_while_milvus_is_down(milvus):
    library()
    begin()
    milvus.up = False
    add("The meeting room is on the third floor.", "Room")
    until(lambda: model_move.status()["missing"] == 0)
    with pytest.raises(MoveRefused, match="Milvus"):
        model_move.switch()
    with pytest.raises(MoveRefused, match="Milvus"):
        model_move.finish()
    assert search() == ("Key", "memory") and ModelRegistry.embedding_model() == OLD
    milvus.up = True
    until(lambda: retrieval_engine.other.stored._settled)
    model_move.switch()
    assert search("Where is the meeting room?") == ("Room", "milvus")


@pytest.mark.parametrize("restarted", [True, False])
def test_an_erasure_reaches_the_vectors_of_both_models(milvus, monkeypatch, restarted):
    doc_id = add("Anna has the spare key.", "Anna")
    library()
    begin()
    if restarted:  # the other collection is then only a leftover
        restart(monkeypatch, milvus.notes)
        search()
    assert erase_document(doc_id)["stored_copy"] == "erased"
    assert len(milvus.parts) == 2
    assert not [row for part in milvus.parts.values() for row in part.rows.values() if "Anna" in str(row)]
    assert restarted or "Anna" not in str([retrieval_engine._chunks_by_id[cid] for cid in retrieval_engine.other.vectors])


def test_clearing_the_corpus_ends_the_move(milvus, monkeypatch):
    library()
    begin()
    model_move.switch()
    until(filled)
    assert retrieval_engine.clear_everywhere() == "erased"
    assert milvus.parts == {} and milvus.second_names == {} and model_move.status()["other"] is None
    library()
    assert search() == ("Key", "milvus")
    restart(monkeypatch, milvus.notes)
    assert search() == ("Key", "milvus") and ModelRegistry.embedding_model() == NEW


def test_a_collection_of_another_program_is_left_alone(milvus):
    library()
    foreign = f"{settings.milvus_collection}__backup"
    milvus.create_collection(foreign, MilvusClient.create_schema(description="mine"), None, 1)
    begin()
    retrieval_engine.clear_everywhere()
    assert set(milvus.parts) == {foreign}


# --- others who keep vectors ---


def test_the_cache_compares_only_questions_of_the_same_model(models):
    cache, scope = SemanticQueryCache(similarity_threshold=0.5), dict(
        tenant_id="default", user_roles=["public"], retrieval_mode="hybrid", enable_web_search=False
    )  # fmt: skip
    cache.store(KEY, response_payload={"answer": "Under the pot."}, doc_ids=set(), **scope)
    assert cache.lookup("Where is the spare key now?", **scope)
    ModelRegistry.use_embeddings(NEW, models[NEW])
    monkey = models[NEW].start
    models[NEW].start = models[OLD].start  # even if the numbers happen to look alike
    assert cache.lookup("Where is the spare key now?", **scope) is None
    assert cache.lookup(KEY, **scope)["answer"] == "Under the pot.", "the same words need no model"
    models[NEW].start = monkey
    ModelRegistry.use_embeddings(OLD, models[OLD])
    assert cache.lookup("Where is the spare key now?", **scope)


def test_the_monitor_starts_a_new_reference(models, tmp_path, monkeypatch):
    from app.observability import quality

    monkeypatch.setattr(quality, "WINDOW", 3)
    monitor = QualityMonitor(str(tmp_path / "reference.json"))
    for _ in range(5):
        monitor._watch(KEY, 0.5, False)
    assert monitor._centre is not None and len(monitor._current["query_embedding"]) == 2
    ModelRegistry.use_embeddings(NEW, models[NEW])
    monitor._watch(KEY, 0.5, False)
    assert monitor._centre is None and not monitor._current["query_embedding"] and len(monitor._first_vectors) == 1


def test_an_operator_can_do_all_steps_through_the_api(models):
    import main
    from api_client import signed_client

    from app.guardrails.audit import audit_logger

    library()
    admin = signed_client(main.app, "admin")
    assert admin.post("/ops/embedding-move", json={"step": "switch"}).status_code == 409
    assert admin.post("/ops/embedding-move", json={"step": "begin", "model": NEW}).json()["other"] == NEW
    until(filled)
    assert admin.get("/ops/embedding-move").json()["ready"] is True
    assert admin.post("/ops/embedding-move", json={"step": "switch"}).json()["in_use"] == NEW
    assert admin.post("/ops/embedding-move", json={"step": "finish"}).json()["other"] is None
    assert audit_logger.get_logs(limit=1)["events"][0]["event_type"] == "embedding_move"


def test_a_move_without_milvus_mixes_nothing_when_milvus_comes_back(milvus, models, monkeypatch):
    library()
    milvus.up = False
    restart(monkeypatch, milvus.notes)
    add("The meeting room is on the third floor.", "Room")
    begin()
    model_move.switch()
    model_move.finish()
    assert search("Where is the meeting room?") == ("Room", "memory")
    milvus.up = True
    for question, title in ((KEY, "Key"), ("Where is the meeting room?", "Room")):
        assert search(question) == (title, "milvus") and similarity(question) > 0.3
    restart(monkeypatch, milvus.notes)
    for question, title in ((KEY, "Key"), ("Where is the meeting room?", "Room")):
        assert search(question) == (title, "milvus") and similarity(question) > 0.3


def test_an_earlier_date_is_searched_with_the_model_in_use(models, monkeypatch):
    from app.models import CDCEventRequest

    monkeypatch.setattr(settings, "document_history", True)
    for day, floor in ((datetime(2026, 1, 1).timestamp(), "third"), (datetime(2026, 3, 1).timestamp(), "ninth")):
        event = {"external_id": "page", "title": floor, "content": f"The meeting room is on the {floor} floor."}
        ingestion_pipeline.process_cdc_event(CDCEventRequest(**event, updated_at=day))
    seen = []
    original = type(retrieval_engine)._similar_in_memory
    monkeypatch.setattr(
        type(retrieval_engine), "_similar_in_memory",
        staticmethod(lambda index, vector, ids, limit: seen.append(original(index, vector, ids, limit)) or seen[-1]),
    )  # fmt: skip
    begin()
    for model in (NEW, OLD):
        assert model_move.switch()["in_use"] == model
        found = retrieval_engine.retrieve(["Where is the meeting room?"], mode="dense", as_of="2026-02-01")
        assert [chunk.title for chunk in found] == ["third"] and max(seen[-1].values()) > 0.3
