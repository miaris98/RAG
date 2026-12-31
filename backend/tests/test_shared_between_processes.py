"""What two API processes must share, tested inside one: a second object stands for the second process, and Redis (or its
stand-in) is between them. test_two_processes.py starts two real ones (specification 003, step 5)."""

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_shared_state import at_once

import main
from app import shared_state
from app.config import RAGSettings, settings
from app.data import erasure, kept_texts
from app.gateway.middleware import GatewayRateLimiter
from app.guardrails.audit import TamperEvidentAuditLogger, audit_logger
from app.ingestion.pipeline import ingestion_pipeline
from app.models import DocumentInput
from app.observability.tracing import trace_collector
from app.retrieval import semantic_cache
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.milvus_copy import MilvusCopy
from app.retrieval.semantic_cache import SemanticQueryCache
from app.security.zero_trust import MCP_AUDIENCE, ZeroTrustError, ZeroTrustTokenAuthority, zero_trust_auth
from app.shared_state import StateDown
from app.worker import consumer

KEY = "k" * 40


@pytest.fixture
def redis_gone(monkeypatch):
    gone = shared_state.Connection("redis://127.0.0.1:1/0")
    monkeypatch.setattr(shared_state, "connection", gone)
    return gone


# --- used tokens ---


def test_a_used_token_is_refused_by_the_other_process(redis_used):
    first, second = ZeroTrustTokenAuthority(KEY), ZeroTrustTokenAuthority(KEY)
    token = first.issue_token("anna")
    assert first.verify_token(token)["sub"] == "anna"
    for authority in (second, first):
        with pytest.raises(ZeroTrustError, match="replay"):
            authority.verify_token(token)


def test_redis_forgets_a_token_when_it_is_too_old_anyway(redis_used):
    authority = ZeroTrustTokenAuthority(KEY)
    authority.verify_token(authority.issue_token("anna", ttl_sec=100))
    (key,) = redis_used.ask(lambda client: client.keys("rag:used-token:*"))
    assert 90 < redis_used.ask(lambda client: client.ttl(key)) <= 101


def test_without_redis_nobody_gets_in_with_a_one_time_token(redis_gone):
    """It cannot be checked, so safety comes first. The caller sees that it is not the fault of the token."""
    with pytest.raises(StateDown):
        ZeroTrustTokenAuthority(KEY).verify_token(ZeroTrustTokenAuthority(KEY).issue_token("anna"))
    client = TestClient(main.app)
    reply = client.get("/documents", headers={"X-Service-Token": zero_trust_auth.issue_token("anna")})
    assert reply.status_code == 503 and int(reply.headers["Retry-After"]) > 0 and "Redis" in reply.json()["detail"]
    assert client.get("/health").status_code == 200


def test_a_token_for_many_requests_does_not_need_redis(redis_gone):
    authority = ZeroTrustTokenAuthority(KEY)
    token = authority.issue_token("anna", audience=MCP_AUDIENCE)
    assert authority.verify_token(token, expected_audience=MCP_AUDIENCE, prevent_replay=False)["sub"] == "anna"


def test_a_forged_token_is_refused_before_anybody_asks_redis(redis_gone):
    with pytest.raises(ZeroTrustError, match="signature"):
        ZeroTrustTokenAuthority(KEY).verify_token(ZeroTrustTokenAuthority("x" * 40).issue_token("anna"))


# --- the rate limit ---


def test_the_limit_counts_the_requests_of_both(redis_used):
    first, second = (GatewayRateLimiter(max_requests_per_window=4) for _ in range(2))
    assert [limiter.allow("a")[0] for limiter in (first, second, first, second)] == [True] * 4
    for limiter in (first, second):
        allowed, retry_after = limiter.allow("a")
        assert not allowed and 1 <= retry_after <= 60
    assert first.allow("b") == (True, 0), "another caller has a limit of their own"
    assert first.stats()["total_rejected"] == second.stats()["total_rejected"] == 1


def test_a_refused_request_does_not_count(redis_used):
    """Otherwise somebody who asks too often would never get in again."""
    limiter = GatewayRateLimiter(max_requests_per_window=2, window_sec=1)
    assert [limiter.allow("a")[0] for _ in range(6)] == [True, True, False, False, False, False]
    time.sleep(1.05)
    assert limiter.allow("a") == (True, 0)


def test_without_redis_each_process_counts_for_itself(redis_gone):
    """A limit that is too generous for a moment is better than an API that refuses everybody."""
    limiter = GatewayRateLimiter(max_requests_per_window=2)
    assert [limiter.allow("a")[0] for _ in range(3)] == [True, True, False]


# --- the answer cache ---

ASKED = {"tenant_id": "default", "user_roles": ["public"], "retrieval_mode": "dense", "enable_web_search": False}
SOUP = "The canteen serves soup on Tuesdays."


def keep(cache, question="When is there soup?", answer="On Tuesdays.", documents=("d1",), **more):
    payload = {"answer": answer, "tools": ["search"], "trace": {"citations": [{"doc_id": "d1", "chunk_id": "c1"}]}}
    cache.store(question, **ASKED, response_payload=payload, doc_ids=set(documents), **more)


def arrives(cache, text, roles=("public",)):
    embedder = ModelRegistry.get_embeddings()
    return cache.document_arrived("default", roles, [text], np.asarray(embedder.embed_documents([text])), embedder)


@pytest.fixture
def caches(redis_used):
    return SemanticQueryCache(), SemanticQueryCache()


def test_an_answer_that_one_process_saved_is_found_by_the_other(caches):
    first, second = caches
    keep(first)
    found = second.lookup("when is there SOUP?", **ASKED)
    assert found["answer"] == "On Tuesdays." and found["cache_similarity"] == 1.0 and found["trace"]["citations"][0]["doc_id"] == "d1"
    assert second.lookup("When is there soup", **ASKED)["cache_similarity"] > 0.92, "also in slightly other words"
    for other in ({"user_roles": ["law"]}, {"tenant_id": "other"}, {"retrieval_mode": "sparse"}, {"enable_web_search": True}):
        assert second.lookup("When is there soup?", **{**ASKED, **other}) is None
    assert first.stats()["cached_entries"] == 1 and (second.stats()["hits"], second.stats()["misses"]) == (2, 4)


def test_an_erasure_and_a_new_document_clear_the_answers_of_all(caches):
    first, second = caches
    keep(first)
    keep(first, "Where is the key?", "Under the pot.", documents=["d2"])
    assert second.invalidate_by_doc_id("d2") == 1 and first.lookup("Where is the key?", **ASKED) is None
    assert arrives(second, "Parking is free.", roles=["law"]) == 0, "nobody with this answer may read the new document"
    assert first.lookup("When is there soup?", **ASKED) and arrives(second, SOUP) == 1
    assert first.lookup("When is there soup?", **ASKED) is None


@pytest.mark.parametrize("place", ["memory", "redis"])
def test_a_document_that_is_erased_right_after_it_arrived_does_no_harm(place, request):
    """Then the search holds no vector and no model any more. Without them, every answer of these readers has to go."""
    if place == "redis":
        request.getfixturevalue("redis_used")
    cache = SemanticQueryCache()
    keep(cache)
    assert cache.document_arrived("default", ["public"], ["Parking is free."], np.empty((0, 0)), None) == 1


def test_an_answer_is_not_saved_if_another_process_got_a_document_meanwhile(caches):
    first, second = caches
    before = first.arrivals
    arrives(second, SOUP)
    keep(first, arrivals=before)
    assert first.stats()["cached_entries"] == 0
    keep(first, arrivals=first.arrivals)
    assert second.stats()["cached_entries"] == 1


def test_the_cache_keeps_the_newest_and_nothing_old(redis_used, monkeypatch):
    cache = SemanticQueryCache(max_entries=2)
    for number in range(4):
        keep(cache, f"question number {number}", f"{number}")
    assert [bool(cache.lookup(f"question number {n}", **ASKED)) for n in (2, 3)] == [True, True] and cache.stats()["cached_entries"] == 2
    left = redis_used.ask(lambda client: client.keys("rag:answers:item:*"))
    assert len(left) == 2 and all(redis_used.ask(lambda client: client.ttl(key)) > 0 for key in left)
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 25 * 3600)
    assert cache.lookup("question number 3", **ASKED) is None


@pytest.mark.parametrize("changed", ["setting", "code", "prompt"])
def test_after_an_update_nobody_gets_an_answer_of_the_old_version(caches, monkeypatch, changed):
    """A restart used to empty the cache. Redis outlives it, and during an update both versions run at the same time."""
    first, second = caches
    keep(first)
    if changed == "setting":
        monkeypatch.setattr(settings, "relevance_threshold", 0.9)
    elif changed == "code":
        monkeypatch.setattr(semantic_cache, "_code", lambda: "another version")
    else:
        monkeypatch.setenv("PROMPT_VERSIONS", "agent_rules=v2")
    assert second.lookup("When is there soup?", **ASKED) is None
    assert second.invalidate_by_doc_id("d1") == 1, "but an erasure reaches the answers of every version"


def test_the_fingerprint_does_not_depend_on_where_the_process_runs(monkeypatch):
    before = semantic_cache.behind_the_answers()
    for name, value in (("redis_url", "redis://elsewhere"), ("milvus_host", "elsewhere"), ("erasures_db", "x"), ("llm_api_key", "x")):
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr(settings, "agent_write_roles", frozenset(sorted(settings.agent_write_roles, reverse=True)))
    assert semantic_cache.behind_the_answers() == before


def test_without_redis_there_is_no_cache_but_an_erasure_says_that_it_is_not_finished(caches, monkeypatch):
    first, second = caches
    keep(first)
    working = shared_state.connection
    monkeypatch.setattr(shared_state, "connection", shared_state.Connection("redis://127.0.0.1:1/0"))
    assert first.lookup("When is there soup?", **ASKED) is None and first.stats()["cached_entries"] is None
    keep(first, arrivals=first.arrivals)
    with pytest.raises(StateDown):
        first.invalidate_by_doc_id("d1")
    assert arrives(first, SOUP) == 0
    monkeypatch.setattr(shared_state, "connection", working)
    assert first.lookup("When is there soup?", **ASKED) is None, "the new document could have changed any answer"


# --- the audit log ---


def test_the_audit_log_is_one_chain_for_all(redis_used):
    first, second = TamperEvidentAuditLogger(), TamperEvidentAuditLogger()
    at_once(4, lambda number: [(first, second)[number % 2].log_event("test", summary=f"{number}/{turn}") for turn in range(5)])
    logs = [logger.get_logs(limit=100) for logger in (first, second)]
    assert logs[0] == logs[1] and logs[0]["chain_valid"] and logs[0]["total_events"] == 20
    assert [event["seq"] for event in logs[0]["events"]] == list(range(20, 0, -1))
    assert TamperEvidentAuditLogger().log_event("after a restart")["prev_hash"] == logs[0]["head_hash"]


@pytest.mark.parametrize("change", ["another text", "the newest is gone", "one in the middle is gone"])
def test_a_change_in_redis_is_noticed(redis_used, change):
    logger = TamperEvidentAuditLogger()
    for number in range(4):
        logger.log_event("test", summary=f"event {number}")
    events = redis_used.ask(lambda client: client.lrange("rag:audit:events", 0, -1))
    if change == "another text":
        redis_used.ask(lambda client: client.lset("rag:audit:events", 1, events[1].replace("event 1", "event 7")))
    elif change == "the newest is gone":
        redis_used.ask(lambda client: client.rpop("rag:audit:events"))
    else:
        redis_used.ask(lambda client: client.lrem("rag:audit:events", 1, events[2]))
    assert not logger.verify_chain()


@pytest.mark.parametrize("place", ["memory", "redis"])
def test_the_numbers_go_on_when_the_oldest_events_leave(place, request):
    if place == "redis":
        request.getfixturevalue("redis_used")
    logger = TamperEvidentAuditLogger(max_events=3)
    assert [logger.log_event("test")["seq"] for _ in range(5)] == [1, 2, 3, 4, 5]
    assert logger.get_logs()["total_events"] == 3 and logger.verify_chain()


def test_without_redis_nothing_happens_unlogged(redis_gone):
    with pytest.raises(StateDown):
        TamperEvidentAuditLogger().log_event("test")


def test_without_redis_the_monitoring_still_answers_and_says_why(redis_gone):
    """The alerts need these numbers most when something is down."""
    reply = TestClient(main.app).get("/metrics/prometheus")
    assert reply.status_code == 200 and "\nrag_shared_state_connected 0\n" in reply.text
    assert "rag_audit_chain_valid 1" not in reply.text, "nobody has checked it"
    assert "rag_audit_chain_valid 0" not in reply.text, "that would raise the alarm for a changed log"


def test_without_redis_no_open_address_fails_with_an_error_of_the_app(redis_gone):
    """Whoever needs Redis gets a 503. The two that say if the app is alive must not, or a cluster would restart it."""
    client = TestClient(main.app, raise_server_exceptions=False)
    paths = [route.path for route in main.app.routes if "GET" in (getattr(route, "methods", None) or ()) and "{" not in route.path]
    codes = {path: client.get(path).status_code for path in paths}
    assert codes["/health"] == codes["/health/resilience"] == 200
    assert not {path: code for path, code in codes.items() if code not in (200, 307, 401, 403, 404, 422, 503)}
    asked = client.post("/query-stream", json={"text": "When is there soup?", "enable_web_search": False})
    assert '"event": "error"' in asked.text and "Redis" in asked.text, "a stream has begun with 200, so it must say it itself"
    message = {"parts": [{"type": "text", "text": "When is there soup?"}]}
    call = {"jsonrpc": "2.0", "id": 1, "method": "tasks/sendSubscribe", "params": {"id": "t", "message": message}}
    assert '"code": -32000' in client.post("/a2a", json=call).text


def test_the_monitoring_says_if_redis_is_there_or_not_used(redis_used, monkeypatch):
    client = TestClient(main.app)
    assert "\nrag_shared_state_connected 1\n" in client.get("/metrics/prometheus").text
    monkeypatch.setattr(shared_state, "connection", None)
    text = client.get("/metrics/prometheus").text
    assert "rag_shared_state_connected" not in text and "\nrag_audit_chain_valid 1\n" in text


# --- erasures that something interrupts ---


@pytest.fixture
def quoted(redis_used):
    """A document, and a text in Redis that quotes it."""
    retrieval_engine.clear()
    doc_id = ingestion_pipeline.ingest(DocumentInput(title="Vault", content="The vault opens with 7431."))["doc_id"]
    trace_collector._kept.put("t1", {"trace_id": "t1", "query": "7431?", "retrieved_doc_ids": [doc_id]}, documents=[doc_id])
    yield doc_id
    retrieval_engine.clear()


class Stopped(BaseException):
    """The program ends."""


def is_clean():
    return trace_collector.get_trace("t1")["query"] == "" and not erasure._begun.keys()


def newest_event():
    event = audit_logger.get_logs(limit=1)["events"][0]
    return event["event_type"], event["doc_ids"]


def test_without_redis_an_erasure_does_not_begin(quoted, monkeypatch):
    """Otherwise the document would be gone, and the next try would not find what to erase."""
    with monkeypatch.context() as away:
        away.setattr(shared_state, "connection", shared_state.Connection("redis://127.0.0.1:1/0"))
        for erase in (lambda: erasure.erase_document(quoted), erasure.erase_everything):
            with pytest.raises(StateDown):
                erase()
        assert retrieval_engine.all_document_ids() == [quoted]
    assert erasure.erase_document(quoted)["kept_texts_deleted"]["traces"] == 1 and is_clean()


def test_if_redis_goes_away_during_an_erasure_it_is_finished_when_redis_is_back(quoted, redis_used, monkeypatch):
    erase, working = retrieval_engine.erase_document, redis_used._client
    gone = shared_state.Connection("redis://127.0.0.1:1/0")._client

    def then_redis_goes(*given):
        monkeypatch.setattr(redis_used, "_client", gone)
        return erase(*given)

    monkeypatch.setattr(retrieval_engine, "erase_document", then_redis_goes)
    with pytest.raises(StateDown):
        erasure.erase_document(quoted)
    monkeypatch.setattr(redis_used, "_client", working)
    monkeypatch.setattr(redis_used, "_next_try", 0.0)
    assert trace_collector.get_trace("t1")["query"] == "7431?", "the first question after the break finds the text"
    until = time.monotonic() + 5
    while not is_clean():
        assert time.monotonic() < until
        time.sleep(0.02)
    assert newest_event() == ("erasure_finished_later", [quoted]), "nobody could write it down at that time"


@pytest.mark.parametrize("all_of_it", [False, True])
def test_if_the_program_ends_during_an_erasure_the_next_start_finishes_it(quoted, monkeypatch, all_of_it):
    """The texts used to be gone with the process. In Redis they outlive it."""

    def crash(*_):
        raise Stopped

    with monkeypatch.context() as crashing, pytest.raises(Stopped):
        crashing.setattr(erasure, "_forget_texts", crash)
        erasure.erase_everything() if all_of_it else erasure.erase_document(quoted)
    assert retrieval_engine.all_document_ids() == [] and trace_collector.get_trace("t1")["query"] == "7431?"
    with TestClient(main.app):
        assert is_clean() and newest_event() == ("erasure_finished_later", [quoted])


def test_an_erasure_that_milvus_finishes_late_does_not_fail_because_of_redis(redis_gone, monkeypatch, capsys):
    """An error here would look as if Milvus was down. The request itself is in the audit log already."""
    copy = MilvusCopy.__new__(MilvusCopy)
    monkeypatch.setattr(copy, "_finish_erasures", lambda client: ["d1"], raising=False)
    copy._finish_late_erasures(None)
    assert "audit log" in capsys.readouterr().err


def test_an_erasure_from_another_program_reaches_the_same_stores_as_one_from_the_api():
    """The MCP server over stdio is a process of its own. It does not import the jobs, but in Redis it finds them."""
    code = "from app.data import erasure, kept_texts; erasure._forget_texts([]); kept_texts.forget_document('d'); " \
        "print(sorted(kept_texts._stores), sorted(kept_texts._stores_by_person))"
    backend = Path(main.__file__).parent
    run = subprocess.run([sys.executable, "-c", code], cwd=backend, env={**os.environ, "PYTHONPATH": "."}, capture_output=True, text=True)
    assert run.stdout.splitlines()[-1:] == [f"{sorted(kept_texts._stores)} {sorted(kept_texts._stores_by_person)}"], run.stderr[-500:]


# --- jobs ---


def test_the_worker_goes_on_after_redis_was_away(monkeypatch):
    """Without an answer to RabbitMQ, the message comes again."""
    rounds = []

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            rounds.append("closed")

        def channel(self):
            return SimpleNamespace(
                queue_declare=lambda **_: None, basic_qos=lambda **_: None, basic_consume=lambda **_: None, start_consuming=self.start
            )

        def start(self):
            raise StateDown() if len(rounds) < 2 else Stopped

    pika = SimpleNamespace(
        ConnectionParameters=lambda **_: None, BlockingConnection=lambda _: Connection(),
        exceptions=SimpleNamespace(AMQPConnectionError=ConnectionError),
    )  # fmt: skip
    monkeypatch.setattr(consumer, "pika", pika)
    monkeypatch.setattr(consumer.time, "sleep", lambda _: None)
    with pytest.raises(Stopped):
        consumer.consume_messages_forever()
    assert len(rounds) == 3, "each connection is closed, or RabbitMQ would wait for its answer"


# --- the settings ---


def test_several_processes_need_redis():
    with pytest.raises(ValueError, match="REDIS_URL"):
        RAGSettings(passages_in="milvus", processes=2, redis_url="")
    assert RAGSettings(passages_in="milvus", processes=2, redis_url="redis://somewhere").processes == 2
