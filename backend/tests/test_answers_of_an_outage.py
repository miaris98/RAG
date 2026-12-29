"""An answer that was made during an outage is not kept for the next person."""

import time

import pytest
from test_stored_copy import *  # noqa: F401,F403  the stand-in for Milvus and its fixtures
from test_time_budget import FakeModel, passage, pipeline, stuck  # noqa: F401

from app.agent.graph import execute_rag_pipeline
from app.config import settings
from app.models import QueryInput
from app.retrieval.semantic_cache import SemanticQueryCache, semantic_cache


@pytest.fixture(autouse=True)
def empty_cache():
    semantic_cache.clear()
    yield
    semantic_cache.clear()


def ask(pipeline):  # noqa: F811
    return pipeline.ask(budget=None, enable_semantic_cache=True)


def test_copied_passages_are_not_kept_when_the_model_failed(pipeline):  # noqa: F811
    pipeline.model = FakeModel(call=lambda timeout: 1 / 0)
    assert ask(pipeline)["trace"]["degraded"] == ["model_failed"]
    from app.agent import nodes

    nodes.llm_circuit_breaker.record_success()  # the server is back
    pipeline.model = FakeModel()
    second, third = ask(pipeline), ask(pipeline)
    assert second["answer"].startswith("The backup runs at night [Doc 1].") and not second["trace"]["cache_hit"]
    assert third["trace"]["cache_hit"], "a real answer is kept"
    assert semantic_cache.stats()["refused"] == 1


def test_copied_passages_are_not_kept_while_the_model_is_switched_off(pipeline):  # noqa: F811
    from app.agent import nodes

    nodes.llm_circuit_breaker.record_failure(), nodes.llm_circuit_breaker.record_failure()
    assert ask(pipeline)["trace"]["degraded"] == ["model_off"]
    assert semantic_cache.stats()["cached_entries"] == 0


def test_answers_that_were_not_kept_do_not_count_as_prepared(pipeline):  # noqa: F811
    pipeline.model = FakeModel(call=lambda timeout: 1 / 0)
    reply = signed_client(main.app).post("/cache/prewarm", json={"queries": ["When does the backup run?"]}).json()  # noqa: F405
    assert (reply["prewarmed_count"], reply["not_kept_count"]) == (0, 1)


def test_an_answer_is_not_kept_for_ever(monkeypatch):
    monkeypatch.setattr(settings, "cache_max_age_hours", 1)
    cache = SemanticQueryCache()
    scope = dict(query="How long?", tenant_id="t", user_roles=["public"], retrieval_mode="dense", enable_web_search=False)
    cache.store(**scope, response_payload={"answer": "35 days"}, doc_ids={"d"})
    assert cache.lookup(**scope)["answer"] == "35 days"
    cache._entries[0].created_at = time.time() - 3_601
    assert cache.lookup(**scope) is None and cache.stats()["cached_entries"] == 0


def test_not_found_is_not_kept_while_the_stored_documents_are_missing(milvus, monkeypatch):  # noqa: F811
    question = QueryInput(text="Which colour does the spare key box have?", enable_web_search=False, user_roles=["public"])
    add("The spare key box in the hall is bright yellow.", "Key")  # noqa: F405
    restart(monkeypatch, milvus)  # noqa: F405
    milvus.up = False
    first = execute_rag_pipeline(question)
    assert "yellow" not in first["answer"] and "documents_missing" in first["trace"]["degraded"]
    milvus.up = True
    assert "yellow" in execute_rag_pipeline(question)["answer"]


def test_documents_that_come_back_from_milvus_clear_the_answers_that_they_change(milvus, monkeypatch):  # noqa: F811
    add("The spare key box in the hall is bright yellow.", "Key")  # noqa: F405
    restart(monkeypatch, milvus)  # noqa: F405
    milvus.up = False
    scope = dict(tenant_id="default", user_roles=["public"], retrieval_mode="dense", enable_web_search=False)
    semantic_cache.store("Which colour does the spare key box have?", **scope, response_payload={"answer": "?"}, doc_ids=set())
    milvus.up = True
    assert titles() == ["Key"]  # noqa: F405  this loads the stored copy
    assert semantic_cache.stats()["cached_entries"] == 0
