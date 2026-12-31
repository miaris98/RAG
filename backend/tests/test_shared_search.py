"""PASSAGES_IN=milvus: only Milvus holds the passages, so several API processes find the same (specification 003, step 4).

Most tests use the stand-in for Milvus from test_stored_copy.py. evals/reports/shared-search-dev.md has the numbers of a
real one, and test_two_processes.py starts two real processes.
"""

import json

import pytest
from api_client import signed_client
from test_random_access_rights import ROLES, Forbidden, World, empty_afterwards, plant  # noqa: F401
from test_stored_copy import FakeMilvus, add, milvus, titles  # noqa: F401
from test_web_ui_experiments import ui  # noqa: F401

import main
from app.agent.graph import execute_rag_pipeline, stream_rag_pipeline_sse
from app.config import RAGSettings
from app.data.erasure import erase_document
from app.ingestion import entry_check
from app.ingestion.pipeline import ingestion_pipeline
from app.models import CDCEventRequest, QueryInput
from app.retrieval import milvus_copy, shared
from app.retrieval.entity_graph import entity_graph
from app.retrieval.explain import explain_search
from app.retrieval.hybrid import HybridRetrievalEngine, retrieval_engine
from app.retrieval.milvus_copy import StoreDown
from app.retrieval.model_move import MoveRefused
from app.retrieval.shared import SharedRetrievalEngine, SharedStore

NAMES = [role for role in ROLES if "," not in role]  # a role with a comma is refused, see below
MODES = ["dense", "sparse", "hybrid_rrf", "hybrid_rerank", "hybrid_graph_rerank"]
TEXTS = {
    "Key": "The spare key is under the blue flower pot.",
    "Plants": "Plants need water twice a week.",
    "Ledger": "ERR_LEDGER_9042 means that the ledger is full.",
    "Books": "The ledger of the library is a green book.",
}


def world(seed):
    """clear() leaves Milvus alone, but each of the random worlds has to begin empty."""
    retrieval_engine.clear_everywhere()
    return World(seed, roles=NAMES)


@pytest.fixture
def store(milvus, monkeypatch, tmp_path):  # noqa: F811
    """All modules hold the same engine object, so the object changes its kind."""
    monkeypatch.setattr(retrieval_engine, "__class__", SharedRetrievalEngine)
    monkeypatch.setattr(retrieval_engine, "_checked", None, raising=False)
    monkeypatch.setattr(retrieval_engine, "_stored", SharedStore(str(milvus.notes)))
    return milvus


def another_process(milvus):  # noqa: F811
    """A second engine shares nothing with the first one but Milvus and the notes on the disk."""
    other = SharedRetrievalEngine()
    other._stored = SharedStore(str(milvus.notes))
    return other


def found(question, engine=retrieval_engine, roles=("public",), **options):
    return [chunk.title for chunk in engine.retrieve([question], user_roles=list(roles), **options)]


def fill():
    for title, text in TEXTS.items():
        add(text, title)
    for number in range(25):
        # Each one is longer than the last. Otherwise the simple embeddings of CI find many equally similar, and the order
        # of equal ones is chance
        more = " ".join(f"word{number}x{place}" for place in range(number))
        add(f"Fact number {number} is about topic {number * 7}. {more}", f"Fact {number}", access_roles=[("public", "law")[number % 2]])


def test_nothing_stays_in_the_memory_of_the_process(store):
    fill()
    assert len(store.rows) == 29 and found("Where is the spare key?")[0] == "Key"
    engine = retrieval_engine
    held = (engine._chunks_by_id, engine._words, engine._dense_vectors, engine._index.order, engine._shard_index, engine._semantic_clusters)
    assert not any(held) and engine._index.bm25 is None and engine._stored.not_stored == set()
    assert entity_graph.stats()["total_linked_chunks"] == 0


@pytest.mark.parametrize("mode", MODES[:4])  # the last mode adds the entity graph in the memory
def test_the_search_finds_the_same_as_in_the_memory(milvus, monkeypatch, mode):  # noqa: F811
    questions = ["Where is the spare key?", "What does ERR_LEDGER_9042 mean?", "ledger", "the of"]
    results = []
    for kind, copy in ((HybridRetrievalEngine, milvus_copy.MilvusCopy), (SharedRetrievalEngine, SharedStore)):
        milvus.rows = None
        retrieval_engine.clear()
        monkeypatch.setattr(retrieval_engine, "__class__", kind)
        monkeypatch.setattr(retrieval_engine, "_checked", None, raising=False)
        monkeypatch.setattr(retrieval_engine, "_stored", copy(":memory:"))
        fill()
        results.append(
            [
                [
                    (chunk.title, chunk.dense_rank, chunk.sparse_rank, chunk.sparse_score, chunk.rrf_score)
                    for chunk in retrieval_engine.retrieve([question], mode=mode, top_k=2, user_roles=roles)
                    if chunk.dense_rank or chunk.sparse_rank  # the search in the memory shows any passage if it found none
                ]
                for question in questions
                for roles in (["public"], ["law"])
            ]
        )
    assert results[0] == results[1] and results[1][0][0][0] == "Key" and results[1][2][0][0] == "Ledger"


def test_the_lists_say_the_same_as_in_the_memory(milvus, monkeypatch):  # noqa: F811
    seen = []
    for kind, copy in ((HybridRetrievalEngine, milvus_copy.MilvusCopy), (SharedRetrievalEngine, SharedStore)):
        milvus.rows = None
        retrieval_engine.clear()
        monkeypatch.setattr(retrieval_engine, "__class__", kind)
        monkeypatch.setattr(retrieval_engine, "_checked", None, raising=False)
        monkeypatch.setattr(retrieval_engine, "_stored", copy(":memory:"))
        fill()
        long = add("\n\n".join(f"## Part {n}\n\n" + f"The pump {n} needs oil every {n} weeks. " * 40 for n in range(6)), "Long")
        documents = sorted(retrieval_engine.list_documents(), key=lambda document: document["title"])
        for document in documents:
            assert len(document.pop("sample_chunk_ids")) == min(3, document["parent_windows_count"]) or kind is HybridRetrievalEngine
        numbers = retrieval_engine.stats()
        del numbers["entity_graph"]
        texts = retrieval_engine.texts_of_documents("default", ["law"])
        seen.append([documents, numbers, retrieval_engine.get_shards_and_clusters(), {key: sorted(some) for key, some in texts.items()},
                     retrieval_engine.all_document_ids(), retrieval_engine.missing_documents([long, "doc_x"])])  # fmt: skip
    assert seen[0] == seen[1] and any(document["chunk_count"] > 6 for document in seen[0][0])


def test_two_processes_find_the_same_and_an_erased_document_is_gone_in_both(store):
    second = another_process(store)
    key = add(TEXTS["Key"], "Key")
    assert found("Where is the spare key?") == found("Where is the spare key?", second) == ["Key"]
    assert [document["title"] for document in second.list_documents()] == ["Key"]
    assert erase_document(key)["stored_copy"] == "erased" and store.rows == {}
    assert found("Where is the spare key?", second) == [] and second.missing(["chk_x"]) == ["chk_x"]


def test_forbidden_passages_cannot_crowd_out_the_allowed_one(store):
    """All the best passages are secret, for the keywords too. If the rights came after the search, nothing would be left."""
    add("The spare key hangs in the kitchen.", "Kitchen")
    for number in range(40):
        add(f"spare key spare key {number}", f"Secret {number}", access_roles=["admin"])
        add(f"spare key spare key {number} here", f"Foreign {number}", tenant_id="other")
    for mode in ("dense", "sparse"):
        assert found("Where is the spare key?", mode=mode) == ["Kitchen"]
    returned = [hit["entity"]["title"] for answer in (store.searches[-1], store.word_searches[-1]) for hits in answer for hit in hits]
    assert set(returned) == {"Kitchen"}, "Milvus itself left the others out"
    assert found("Where is the spare key?", roles=()) == [] == found("Where is the spare key?", roles=("nobody",))


def test_nobody_ever_sees_a_forbidden_passage(store):
    cases = sum(world(seed).run(steps=60) for seed in range(300, 308))
    assert cases >= 300 and len(store.searches) >= 100 and len(store.word_searches) >= 100


def test_a_wrong_condition_is_caught_by_the_second_check_and_both_together_by_the_test(store, monkeypatch):
    plant(monkeypatch, shared, "readable_by", " and \".join(parts)", " and \".join(parts[:1])")
    assert world(400).run(steps=60) > 40, "the second check hides what Milvus should not have returned"
    plant(monkeypatch, shared.SharedView, "_may_read", "bool(clean_roles(chunk.access_roles) & self._roles)", "True")
    with pytest.raises(Forbidden):
        for seed in range(400, 410):
            world(seed).run(steps=60)


def test_a_document_erased_during_the_search_is_not_shown(store, monkeypatch):
    key, rerank = add(TEXTS["Key"], "Key"), retrieval_engine._reranker.rerank

    def meanwhile(*arguments, **options):
        ranked = rerank(*arguments, **options)
        another_process(store).erase_document(key)
        return ranked

    monkeypatch.setattr(retrieval_engine._reranker, "rerank", meanwhile, raising=False)
    assert found("Where is the spare key?") == []


def test_names_cannot_change_the_condition(store):
    odd = 'x" or tenant_id != "'
    add(TEXTS["Key"], "Foreign", tenant_id=odd, access_roles=[odd, "gr\\öße"])
    assert found("Where is the spare key?") == [] and found("Where is the spare key?", tenant_id=odd, roles=("GR\\ÖSSE",)) == []
    assert found("Where is the spare key?", tenant_id=odd, roles=(odd,)) == ["Foreign"]
    assert found("Where is the spare key?", tenant_id=odd, roles=("gr\\ÖßE",)) == ["Foreign"]


def test_a_group_of_similar_passages_can_be_searched(store):
    fill()
    group = next(row["semantic_id"] for row in store.rows.values() if row["title"] == "Key")
    assert "Key" in found("Where is the spare key?", semantic_id_prefix=group)
    for other in ("sem.%", "sem_", group[:-1] + "_"):
        assert found("Where is the spare key?", semantic_id_prefix=other) == [], "these letters have no special meaning"


# --- without Milvus ---


def test_without_milvus_a_search_answers_and_says_what_is_missing(store):
    fill()
    found("Where is the spare key?")
    store.up = False
    assert found("Where is the spare key?") == [] and retrieval_engine.documents_missing
    store.up = True
    assert found("Where is the spare key?")[0] == "Key" and not retrieval_engine.documents_missing


def test_without_milvus_the_api_says_so_and_nothing_is_lost(store):
    api, document = signed_client(main.app), {"title": "Key", "content": TEXTS["Key"]}
    store.up = False
    for reply in (api.get("/documents"), api.post("/ingest", json=document), api.delete("/documents/doc_x"), api.get("/corpus")):
        assert reply.status_code == 503 and "does not answer" in reply.json()["detail"] and reply.headers["Retry-After"]
    assert api.get("/health").json()["corpus"]["milvus_connected"] is False
    store.up = True
    assert titles() == [] and api.post("/ingest", json=document).json()["chunks_indexed_new"] == 1
    assert titles() == ["Key"]


def test_half_a_document_does_not_stay(store, monkeypatch):
    """Milvus stops in the middle of a long document. The user sees an error, so nothing of it may be found later."""
    monkeypatch.setattr(milvus_copy, "BATCH", 2)
    upsert, calls = FakeMilvus.upsert, []

    def breaks(self, collection_name, data, timeout):
        calls.append(1)
        if len(calls) == 2:
            raise ConnectionError("gone")
        upsert(self, collection_name, data, timeout)

    monkeypatch.setattr(FakeMilvus, "upsert", breaks)
    long = "\n\n".join(f"## Part {n}\n\nThe pump {n} needs oil every {n + 2} weeks." * 9 for n in range(6))
    with pytest.raises(StoreDown):
        add(long, "Long")
    assert titles() == [] and store.rows == {}
    assert add(long, "Long") and titles() == ["Long"], "and it can be added again"


def test_an_erasure_that_milvus_missed_hides_the_document_until_it_is_done(store, monkeypatch):
    add(TEXTS["Plants"], "Plants")
    key = add(TEXTS["Key"], "Key")
    monkeypatch.setattr(FakeMilvus, "delete", lambda *args, **options: 1 / 0)
    assert erase_document(key)["stored_copy"] == "waiting for Milvus" and len(store.rows) == 2
    for engine in (retrieval_engine, another_process(store)):
        assert "Key" not in found("Where is the spare key?", engine)
        assert [document["title"] for document in engine.list_documents()] == ["Plants"]
    monkeypatch.undo()


def test_clearing_everything_reaches_every_process(store):
    second = another_process(store)
    fill()
    assert found("Where is the spare key?", second)
    assert signed_client(main.app).delete("/corpus").json()["stored_copy"] == "erased"
    assert found("Where is the spare key?", second) == [] and second.stats()["total_chunks"] == 0
    add(TEXTS["Key"], "Key")
    assert found("Where is the spare key?", second) == ["Key"]


# --- the other parts of the app ---


def test_a_change_event_replaces_the_old_version(store):
    page = {"external_id": 'page "1"', "title": "Page"}
    ingestion_pipeline.process_cdc_event(CDCEventRequest(**page, content="The old price is 10 euros.", version=3))
    late = ingestion_pipeline.process_cdc_event(CDCEventRequest(**page, content="The first price is 5 euros.", version=2))
    assert late["status"] == "outdated" and late["newest_version"] == 3
    ingestion_pipeline.process_cdc_event(CDCEventRequest(**page, content="The new price is 12 euros.", version=4))
    [row] = store.rows.values()
    assert "12 euros" in row["content"] and row["external_id"] == 'page "1"'


def test_the_search_for_near_copies_reads_each_text_only_once(store, monkeypatch):
    monkeypatch.setattr(entry_check, "known", entry_check.KnownDocuments())
    text = " ".join(f"Rule {number} says that door {number * 3} stays closed after hour {number * 5}." for number in range(20))
    add(text, "Rules")
    read, rows = [], SharedStore.rows

    def counted(self, condition, fields):
        answer = rows(self, condition, fields)
        read.extend(row["doc_id"] for row in answer if "parent_content" in row)
        return answer

    monkeypatch.setattr(SharedStore, "rows", counted)
    for number in range(2):
        copy = {"title": f"Copy {number}", "content": text + f" Copy {number}."}
        reply = signed_client(main.app).post("/ingest", json=copy).json()
        assert str(reply["document_check"]).count("near_duplicate") == number + 1
    passages = {doc_id: sum(row["doc_id"] == doc_id for row in store.rows.values()) for doc_id in set(read)}
    assert len(passages) == 2 and len(read) == sum(passages.values()), "the third document is new, and nobody compared with it yet"


def test_the_same_document_for_other_readers_is_refused(store):
    add(TEXTS["Key"], "Key")
    assert add(TEXTS["Key"], "Key") and len(store.rows) == 1
    with pytest.raises(ValueError, match="other readers"):
        add(TEXTS["Key"], "Key", access_roles=["law"])
    for odd in ({"title": "Key" * 800}, {"access_roles": ["ops,eng"]}):
        with pytest.raises(ValueError, match="too long for Milvus, or a role holds a comma"):
            add("Another text.", **odd)


def test_an_explanation_names_the_stage_and_hides_what_the_caller_may_not_read(store):
    fill()
    secret = add("The spare key of the safe is red.", "Safe", access_roles=["law"])
    key = next(row["doc_id"] for row in store.rows.values() if row["title"] == "Key")
    asked = {"query": "Where is the spare key?", "tenant_id": "default", "user_roles": ["public"]}
    told = explain_search(retrieval_engine, **asked, document_id=key)
    assert told["passages"][0]["stage"] == "in_the_result" and told["searches"] == {"dense": True, "bm25": True, "graph": False}
    assert explain_search(retrieval_engine, **asked, document_id=secret) is None
    assert explain_search(retrieval_engine, **{**asked, "user_roles": []}, document_id=key) is None


def test_the_web_ui_and_the_trace_do_not_show_a_number_that_nobody_counted(store, ui):  # noqa: F811
    fill()
    found("Where is the spare key?")
    funnel = retrieval_engine.get_last_funnel()
    shown = ui.format_pipeline_trace_markdown({"retrieval_funnel": funnel}, [])
    assert "Corpus: not counted" in shown and "RBAC Authorized: not counted" in shown


@pytest.mark.parametrize("stream", [False, True])
def test_a_saved_answer_is_checked_before_it_is_shown(store, working_model, stream):
    """Another process has erased the document, so the cache of this one does not know it."""
    question = QueryInput(text="Where is the spare key?", enable_web_search=False)

    def ask():
        return "".join(stream_rag_pipeline_sse(question)) if stream else json.dumps(execute_rag_pipeline(question))

    key = add(TEXTS["Key"], "Key")
    ask()
    assert '"cache_hit": true' in ask() and "flower pot" in ask()
    another_process(store).erase_document(key)
    after = ask()
    assert '"cache_hit": true' not in after and "flower pot" not in after


def test_vectors_of_another_model_are_not_mixed_with_new_ones(store, capsys):
    fill()
    for row in store.rows.values():
        row["vector"] = row["vector"][::-1]
    second = another_process(store)
    assert "Key" in found("Where is the spare key?", second), "the keywords still find it"
    assert second.get_last_funnel()["dense_search_in"] is None and "EMBEDDING_MODEL" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="another embedding model"):
        second.add_chunks([retrieval_engine.asked_for({}, "default", ["public"], None, row["doc_id"]) and milvus_copy.chunk_of(row)])


def test_a_collection_without_the_keyword_fields_is_left_alone(milvus, monkeypatch, capsys):  # noqa: F811
    milvus.fields = [name for name in milvus_copy.FIELDS if name not in (*milvus_copy.FOR_SEARCHES, milvus_copy.READERS)]
    add(TEXTS["Key"], "Key")
    engine = another_process(milvus)
    assert found("Where is the spare key?", engine) == [] and engine.documents_missing
    assert "older version" in capsys.readouterr().err and len(milvus.rows) == 1


# --- what needs all passages in one process ---


@pytest.mark.parametrize("wrong", [{"correct_typos": True}, {"document_history": True}, {"passages_in": "disk"}])
def test_the_settings_refuse_what_cannot_work(wrong):
    with pytest.raises(ValueError, match="PASSAGES_IN"):
        RAGSettings(**{"passages_in": "milvus", **wrong})
    assert RAGSettings(passages_in="milvus", processes=4, redis_url="redis://somewhere").passages_in == "milvus"
    if "passages_in" not in wrong:
        assert RAGSettings(passages_in="memory", processes=1, **wrong)


def test_several_processes_with_their_own_documents_are_refused():
    with pytest.raises(ValueError, match="PASSAGES_IN=milvus"):
        RAGSettings(passages_in="memory", processes=2)


def test_earlier_dates_and_a_move_to_another_model_are_refused(store):
    with pytest.raises(ValueError, match="no old versions"):
        found("Where is the spare key?", as_of="2026-01-01T00:00:00Z")
    with pytest.raises(MoveRefused, match="PASSAGES_IN=memory"):
        retrieval_engine.open_space("other", None)


def test_the_conditions_hold_names_as_json():
    assert json.dumps('a"b') in shared.readable_by('a"b', ["x"]) and json.dumps(['r"1']) in shared.readable_by("t", ['r"1'])
