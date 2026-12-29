"""Phase 2: the API and the agent erase a document in the same way."""

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from app.agent.graph import execute_rag_pipeline, stream_rag_pipeline_sse
from app.data.cqrs import cqrs_read_model
from app.data.erasure import erase_document
from app.data.saga import execute_ingestion_saga
from app.guardrails.audit import audit_logger
from app.models import DocumentInput, QueryInput
from app.observability.metrics import llm_circuit_breaker
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.semantic_cache import semantic_cache


@pytest.fixture
def stored_document():
    llm_circuit_breaker.record_success()  # an earlier test may have switched the model off
    retrieval_engine.clear()
    cqrs_read_model.clear()
    saga = execute_ingestion_saga(DocumentInput(title="Old memo", content="The spare key is under the blue flower pot in the yard."))
    yield saga["doc_id"]
    retrieval_engine.clear()
    cqrs_read_model.clear()


def test_erasure_reaches_every_store_and_the_audit_log(stored_document):
    assert cqrs_read_model.snapshot()["total_documents"] == 1
    result = erase_document(stored_document, actor_tenant="default", actor_roles=["compliance"], requested_by="test")
    assert result["chunks_deleted"] >= 1
    assert retrieval_engine.list_documents() == []
    assert cqrs_read_model.snapshot()["total_documents"] == 0
    event = audit_logger.get_logs(limit=1)["events"][0]
    assert event["event_type"] == "gdpr_article17_erasure" and event["doc_ids"] == [stored_document]


def test_the_api_uses_the_same_erasure(stored_document):
    from api_client import signed_client

    from main import app

    assert signed_client(app).delete(f"/documents/{stored_document}").status_code == 200
    assert cqrs_read_model.snapshot()["total_documents"] == 0


@pytest.mark.parametrize("streamed", [False, True])
def test_an_answer_from_a_document_erased_meanwhile_is_not_cached(stored_document, monkeypatch, streamed):
    """The erasure looks into the cache before the answer is there, so the saving has to check again."""
    monkeypatch.setattr(ModelRegistry, "_llm", SimpleNamespace(invoke=erase_and_answer(stored_document)))
    semantic_cache.clear()
    question = QueryInput(text="Where is the spare key?", user_roles=["public"], enable_web_search=False)
    if streamed:
        final = json.loads(list(stream_rag_pipeline_sse(question))[-1].removeprefix("data: "))
    else:
        final = execute_rag_pipeline(question)
    assert "flower pot" in final["answer"], "without this passage in the prompt the test shows nothing"
    assert semantic_cache.stats()["cached_entries"] == 0


def test_an_answer_from_a_document_that_is_still_there_is_cached(stored_document, monkeypatch):
    monkeypatch.setattr(ModelRegistry, "_llm", SimpleNamespace(invoke=lambda prompt: AIMessage("Under the pot [Doc 1].")))
    semantic_cache.clear()
    execute_rag_pipeline(QueryInput(text="Where is the spare key?", user_roles=["public"], enable_web_search=False))
    assert semantic_cache.stats()["cached_entries"] == 1


def erase_and_answer(doc_id):
    def invoke(prompt):
        erase_document(doc_id)
        return AIMessage("It is under the blue flower pot [Doc 1].")

    return invoke
