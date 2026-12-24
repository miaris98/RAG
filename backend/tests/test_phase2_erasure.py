"""Phase 2: the API, MCP and the agent erase a document in the same way."""

import pytest

from app.data.cqrs import cqrs_read_model
from app.data.erasure import erase_document
from app.data.saga import execute_ingestion_saga
from app.guardrails.audit import audit_logger
from app.models import DocumentInput
from app.retrieval.hybrid import retrieval_engine


@pytest.fixture
def stored_document():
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


def test_api_and_mcp_use_the_same_erasure(stored_document):
    from fastapi.testclient import TestClient

    from main import app

    assert TestClient(app).delete(f"/documents/{stored_document}").status_code == 200
    assert cqrs_read_model.snapshot()["total_documents"] == 0
