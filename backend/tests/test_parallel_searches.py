"""Searches run at the same time, and adding a document neither stops them nor the rest of the API."""

import inspect
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from api_client import signed_client
from test_stored_copy import milvus  # noqa: F401

import main
from app.guardrails.security import SecurityGuardrails
from app.ingestion.pipeline import ingestion_pipeline
from app.models import DocumentInput
from app.retrieval.embeddings import ModelGate, ModelRegistry
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.milvus_copy import MilvusCopy

KEY = "Where is the spare key?"


def add(content, title="Memo", **options):
    return ingestion_pipeline.ingest(DocumentInput(content=content, title=title, **options))["doc_id"]


def search(question=KEY, tenant="default"):
    return [chunk.title for chunk in retrieval_engine.retrieve([question], user_roles=["public"], tenant_id=tenant)]


@pytest.fixture
def library():
    retrieval_engine.clear()
    add("The spare key is under the blue flower pot.", "Key")
    add("The spare key of the other company is in the safe.", "Their secret plan", tenant_id="other")
    yield
    retrieval_engine.clear()


@pytest.fixture
def pool():
    with ThreadPoolExecutor(4) as threads:
        yield threads


def pause(monkeypatch, owner, name):
    """The method waits at its start until the test lets it go on."""
    reached, go_on, original = threading.Event(), threading.Event(), getattr(owner, name)

    def waits(self, *args, **options):
        reached.set()
        assert go_on.wait(20)
        return original(self, *args, **options)

    monkeypatch.setattr(owner, name, waits)
    return reached, go_on


def test_two_searches_are_in_the_reranker_at_the_same_time(library, pool, monkeypatch):
    together, reranker = threading.Barrier(2, timeout=10), type(retrieval_engine._reranker)
    original = reranker.rerank
    monkeypatch.setattr(reranker, "rerank", lambda self, *args, **options: together.wait() and 0 or original(self, *args, **options))
    assert [run.result(20) for run in (pool.submit(search), pool.submit(search))] == [["Key"], ["Key"]]


def test_a_search_does_not_wait_until_a_document_is_embedded(library, pool, monkeypatch):
    reached, go_on = pause(monkeypatch, type(ModelRegistry.get_embeddings()), "embed_documents")
    adding = pool.submit(add, "The third spare key is in the garage.", "Garage")
    assert reached.wait(10)
    try:
        assert pool.submit(search).result(5) == ["Key"]
    finally:
        go_on.set()
    adding.result(20)
    assert "Garage" in search()


def test_each_search_sees_only_its_own_details(library, pool):
    """They were kept in one place for all. So a question of one company could show the titles of another in its trace."""
    search()
    pool.submit(search, "Where is the safe?", "other").result(10)
    assert retrieval_engine.get_last_funnel()["routed_shards"] == [
        shard for shard in retrieval_engine.get_shards_and_clusters()["shards"] if "default" in shard
    ]
    assert "other" not in str(retrieval_engine.get_last_funnel())


def test_a_document_erased_during_a_search_is_not_returned(library, pool, monkeypatch):
    erased = add("The third spare key is in the garage.", "Garage")
    reached, go_on = pause(monkeypatch, type(retrieval_engine._reranker), "rerank")
    running = pool.submit(search)
    assert reached.wait(10)
    try:
        assert pool.submit(retrieval_engine.erase_document, erased).result(5)[0] == 1
    finally:
        go_on.set()
    assert running.result(20) == ["Key"]


def test_an_erasure_waits_until_the_document_is_completely_added(library, pool, monkeypatch):
    """Otherwise the end of the adding would store the document in Milvus after it was erased there."""
    reached, go_on = pause(monkeypatch, type(retrieval_engine._stored), "save")
    adding = pool.submit(add, "The third spare key is in the garage.", "Garage")
    assert reached.wait(10)
    clearing = pool.submit(retrieval_engine.clear_everywhere)
    time.sleep(0.3)
    assert not clearing.done()
    go_on.set()
    adding.result(20), clearing.result(20)
    assert retrieval_engine.stats()["total_chunks"] == 0


def test_milvus_still_does_the_search_while_it_erases_a_document(milvus, pool, monkeypatch):  # noqa: F811
    retrieval_engine.clear()
    add("The spare key is under the blue flower pot.", "Key")
    erased = add("The third spare key is in the garage.", "Garage")
    reached, go_on = pause(monkeypatch, MilvusCopy, "_finish_erasures")
    erasing = pool.submit(retrieval_engine.erase_document, erased)
    assert reached.wait(10)
    try:
        assert search() == ["Key"] and retrieval_engine.get_last_funnel()["dense_search_in"] == "milvus"
    finally:
        go_on.set()
    assert erasing.result(20) == (1, "erased")


def test_many_searches_and_changes_at_once(library, pool):
    """Without a plan for shared data, a search fails here because a list changes while it is read."""
    def change(number):
        for step in range(6):
            retrieval_engine.erase_document(add(f"Note {number}-{step} about the spare key and topic {step}.", f"Note {number}"))

    changes = [pool.submit(change, number) for number in range(2)]
    searches = [pool.submit(search) for _ in range(30)]
    assert all("Key" in run.result(60) for run in searches)
    assert [run.result(60) for run in changes] == [None, None]
    assert search() == ["Key"] and retrieval_engine.stats()["total_chunks"] == 2


def test_many_searches_read_the_open_erasures_at_once(pool, tmp_path):
    """SQLite mixes up the rows if two threads use one connection. This happened with a real Milvus."""
    copy = MilvusCopy(str(tmp_path / "erasures.sqlite"))
    copy._open_erasures()

    def read():
        return all(copy._open_erasures() in ([], ["d1"]) for _ in range(3000))

    def write():
        for _ in range(150):
            copy._note("d1")
            copy._cross_out("d1")
        return True

    assert all(run.result(60) for run in [pool.submit(read), pool.submit(read), pool.submit(read), pool.submit(write)])
    copy._notes.close()


# --- one model, many users ---


def test_only_one_thread_uses_a_model_and_questions_go_first(pool):
    gate, order, first_in = ModelGate(), [], threading.Event()

    def use(name, urgent, hold=0.0):
        with gate.use(urgent):
            first_in.set()
            order.append(name)
            time.sleep(hold)

    first = pool.submit(use, "first part of a document", False, 0.4)
    assert first_in.wait(5)
    rest = pool.submit(use, "second part", False)
    time.sleep(0.1)
    question = pool.submit(use, "question", True)
    [run.result(5) for run in (first, rest, question)]
    assert order == ["first part of a document", "question", "second part"]


def test_work_that_wants_the_model_alone_waits_for_all_questions_and_then_gets_its_turn(pool):
    gate, order, go_on = ModelGate(patience=0.3, places=2), [], threading.Event()

    def use(name, wait=None, **options):
        with gate.use(**options):
            order.append(name)
            if wait:
                wait.wait(5)

    question = pool.submit(use, "question", go_on)
    time.sleep(0.1)
    move = pool.submit(use, "move", urgent=False, alone=True)
    time.sleep(0.1)
    pool.submit(use, "second question").result(5)  # there is a place for it, and it goes first
    time.sleep(0.4)
    late = pool.submit(use, "late question")  # the move has waited longer than its patience
    time.sleep(0.1)
    assert order == ["question", "second question"]
    go_on.set()
    [run.result(5) for run in (question, move, late)]
    assert order == ["question", "second question", "move", "late question"]
    assert gate._busy == 0


def test_a_document_is_not_kept_waiting_forever(pool, monkeypatch):
    gate, stop = ModelGate(patience=0.3), threading.Event()

    def ask_all_the_time():
        while not stop.is_set():
            with gate.use():
                time.sleep(0.01)

    questions = [pool.submit(ask_all_the_time) for _ in range(3)]
    try:
        with gate.use(urgent=False):
            pass
    finally:
        stop.set()
    [run.result(5) for run in questions]


# --- the API ---


def test_the_health_check_answers_while_a_document_is_added(pool, monkeypatch):
    reached, go_on = pause(monkeypatch, type(ingestion_pipeline), "ingest")
    with signed_client(main.app) as api:
        adding = pool.submit(api.post, "/ingest", json={"title": "Key", "content": "The key is in the car."})
        assert reached.wait(10)
        try:
            assert pool.submit(api.get, "/health").result(5).status_code == 200
        finally:
            go_on.set()
        assert adding.result(20).status_code == 200


def test_no_endpoint_blocks_the_others():
    """Python runs all `async def` endpoints in one thread. The only one of ours gives its work to another thread."""
    waits_for_the_body = [
        route
        for route in main.app.routes
        if getattr(route, "endpoint", None).__module__ == "main" and inspect.iscoroutinefunction(route.endpoint)
    ]
    assert [route.path for route in waits_for_the_body] == ["/a2a"]
    assert "await run_in_threadpool(" in inspect.getsource(waits_for_the_body[0].endpoint)


def test_only_one_thread_uses_the_name_detector(pool):
    """Its tokenizer fails if two threads use it. Then only the fixed rules hide personal data."""
    together, most = set(), []

    class Detector:
        def predict_entities(self, text, labels, threshold):
            together.add(text)
            most.append(len(together))
            time.sleep(0.05)
            together.discard(text)
            return []

    guard = SecurityGuardrails(ner_model=Detector())
    [run.result(10) for run in [pool.submit(guard.sanitize_text, f"Note {number} about the garden.") for number in range(4)]]
    assert most == [1, 1, 1, 1]
