"""Who may do what in the HTTP API. Before, a caller could write any role and any tenant into the request."""

import json
import os

import pytest
from api_client import signed_client
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

import main
from app.data.cqrs import cqrs_read_model
from app.gateway import middleware
from app.ingestion.pipeline import ingestion_pipeline
from app.memory.conversation import conversation_memory
from app.models import (
    DocumentInput,
    OrchestrateRequest,
    PrewarmCacheRequest,
    QueryInput,
    RetrieveDebugRequest,
    StructuredQueryRequest,
)
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.semantic_cache import semantic_cache
from app.security import access
from app.security.zero_trust import zero_trust_auth

SECRET = "The vault code for the Helsinki office is KIWI-7731."
QUESTION = "What is the vault code for the Helsinki office?"
anonymous = TestClient(main.app)
reader, compliance = signed_client(main.app, "engineering"), signed_client(main.app, "compliance")
admin = signed_client(main.app, "admin")
other_admin = signed_client(main.app, "admin", "compliance", tenant="acme")


def add(content, *roles, title="Vault", tenant="default"):
    return ingestion_pipeline.ingest(
        DocumentInput(content=content, title=title, access_roles=list(roles), tenant_id=tenant)
    )["doc_id"]


@pytest.fixture(autouse=True)
def documents():
    def empty():
        for store in (retrieval_engine, semantic_cache, cqrs_read_model, conversation_memory):
            store.clear()

    empty()
    add("Visitors must wear a badge in the Helsinki office.", "public", title="Visitors")
    yield {"secret": add(SECRET, "compliance"), "foreign": add("Acme pays 12 euros for lunch.", "public", title="Lunch", tenant="acme")}
    empty()


DOCUMENT = {"content": "A new text about office plants.", "title": "Plants"}
CHANGES = [
    ("POST", "/ingest", DOCUMENT),
    ("POST", "/ingest-async", DOCUMENT),
    ("POST", "/ingest/cdc", {"external_id": "x", "content": "A new text."}),
    ("POST", "/saga/ingest", DOCUMENT),
    ("DELETE", "/documents/some-id", None),
    ("POST", "/cache/prewarm", {"queries": ["What is a badge?"]}),
]
OPERATIONS = [
    ("DELETE", "/corpus", None),
    ("POST", "/ingest-sample", None),
    ("POST", "/evaluate", {"seed_golden_corpus": False}),
    ("POST", "/ops/feature-flags", {"flag_name": "x"}),
    ("POST", "/ops/chaos", {"enabled": False}),
    ("GET", "/ops/embedding-move", None),
    ("POST", "/ops/embedding-move", {"step": "finish"}),
    ("POST", "/discovery/register", {"service_name": "x", "instance_id": "1", "host": "h", "port": 1}),
    ("POST", "/discovery/heartbeat/x/1", None),
    ("POST", "/security/token", {"subject": "eve", "roles": ["admin"]}),
]
OTHER_PEOPLES_DATA = ["/audit-logs", "/compliance/audit-report", "/traces", "/traces/x", "/feedback", "/corpus/shards-and-clusters"]


def status(client, method, path, body=None):
    return client.request(method, path, json=body).status_code


@pytest.mark.parametrize("method, path, body", CHANGES + OPERATIONS)
def test_only_the_right_role_may_change_something(method, path, body):
    assert status(anonymous, method, path, body) == 401
    assert status(reader, method, path, body) == 403
    if (method, path, body) in OPERATIONS:
        assert status(compliance, method, path, body) == 403, "writing documents is not running the platform"
        assert status(other_admin, method, path, body) == 403, "an administrator of one customer"
    assert len(retrieval_engine.list_documents()) == 3


@pytest.mark.parametrize("path", OTHER_PEOPLES_DATA)
def test_questions_and_logs_of_others_are_for_auditors(path):
    assert status(anonymous, "GET", path) == 401
    assert status(reader, "GET", path) == status(other_admin, "GET", path) == 403
    assert status(compliance, "GET", path) == (404 if path == "/traces/x" else 200)


READING = [
    ("/retrieve", {"query": QUESTION}),
    ("/query-stream", {"text": QUESTION, "enable_web_search": False}),
    ("/submit-job", {"text": QUESTION, "enable_web_search": False}),
    ("/query-structured", {"text": QUESTION, "allowed_labels": ["office", "other"]}),
    ("/agent/orchestrate", {"query": QUESTION}),
]


@pytest.mark.parametrize("path, body", READING)
def test_nobody_gets_more_rights_by_asking_for_them(path, body):
    for client in (anonymous, reader):
        answer = client.post(path, json={**body, "user_roles": ["public", "compliance"]})
        assert answer.status_code == 403 and "compliance" in answer.json()["detail"]
        assert client.post(path, json={**body, "tenant_id": "acme"}).status_code == 403


@pytest.mark.parametrize("path, body", [item for item in READING if item[0] != "/submit-job"])
def test_without_roles_in_the_request_the_token_decides(path, body):
    assert "KIWI" not in anonymous.post(path, json=body).text
    assert "KIWI" not in reader.post(path, json=body).text


def test_the_token_opens_exactly_its_documents():
    assert "KIWI" in compliance.post("/retrieve", json={"query": QUESTION}).text
    fewer = compliance.post("/retrieve", json={"query": QUESTION, "user_roles": ["public"]})
    assert fewer.status_code == 200 and "KIWI" not in fewer.text, "a caller may ask with fewer rights"
    assert "12 euros" in other_admin.post("/retrieve", json={"query": "What does lunch cost?"}).text
    assert "12 euros" not in compliance.post("/retrieve", json={"query": "What does lunch cost?"}).text


def test_a_document_goes_to_the_tenant_of_its_author():
    assert compliance.post("/ingest", json={**DOCUMENT, "tenant_id": "acme"}).status_code == 403
    added = other_admin.post("/ingest", json=DOCUMENT).json()["doc_id"]
    assert next(d for d in retrieval_engine.list_documents() if d["doc_id"] == added)["tenant_id"] == "acme"
    form = {"tenant_id": "acme", "title": "x"}
    assert compliance.post("/ingest/pdf", files={"file": ("a.pdf", b"x")}, data=form).status_code == 403


def test_a_document_of_somebody_else_looks_like_one_that_does_not_exist(documents):
    unknown = compliance.delete("/documents/doc_unknown")
    foreign = compliance.delete(f"/documents/{documents['foreign']}")
    assert unknown.status_code == foreign.status_code == 404 and unknown.json() == foreign.json()
    assert other_admin.delete(f"/documents/{documents['secret']}").status_code == 404
    assert len(retrieval_engine.list_documents()) == 3
    assert compliance.delete(f"/documents/{documents['secret']}").status_code == 200
    assert admin.delete(f"/documents/{documents['foreign']}").status_code == 200, "the operator erases for every tenant"


@pytest.mark.parametrize("path", ["/documents", "/cqrs/read-model", "/corpus", "/health"])
def test_lists_do_not_show_titles_of_hidden_documents(path):
    assert "Vault" not in anonymous.get(path).text and "Lunch" not in anonymous.get(path).text
    assert "Vault" not in reader.get(path).text
    if path != "/health":
        assert "Visitors" in anonymous.get(path).text
        assert "Vault" in compliance.get(path).text


def test_counts_do_not_name_the_other_customers():
    for client in (anonymous, compliance, admin):
        counts = client.get("/cqrs/read-model").json()["documents_by_tenant"]
        assert ("acme" in counts) == (client is not anonymous)
    assert set(other_admin.get("/cqrs/read-model").json()["documents_by_tenant"]) == {"acme"}


def test_adding_a_document_does_not_show_the_titles_of_others():
    for path, body in (("/ingest", DOCUMENT), ("/ingest/cdc", {"external_id": "x", "content": "A new text."})):
        answer = other_admin.post(path, json=body)
        assert answer.status_code == 200 and "Vault" not in answer.text and "Visitors" not in answer.text


def test_a_change_event_replaces_only_documents_that_its_author_may_read():
    event = {"external_id": "page-1", "title": "Salaries", "content": "The salaries of the managers.", "access_roles": ["admin"]}
    assert admin.post("/ingest/cdc", json=event).status_code == 200
    for action in ("upsert", "delete"):
        assert compliance.post("/ingest/cdc", json={**event, "action": action}).status_code == 403
    assert other_admin.post("/ingest/cdc", json={**event, "action": "delete"}).json()["deleted_chunks"] == 0
    assert "Salaries" in admin.get("/documents").text
    assert admin.post("/ingest/cdc", json={**event, "action": "delete"}).json()["deleted_chunks"] > 0


def test_a_forgotten_role_gives_no_rights():
    for model in (QueryInput, RetrieveDebugRequest, StructuredQueryRequest, PrewarmCacheRequest, OrchestrateRequest):
        assert model.model_fields["user_roles"].get_default(call_default_factory=True) == ["public"], model.__name__


def test_another_name_in_a_header_does_not_reset_the_rate_limit(monkeypatch):
    monkeypatch.setattr(middleware, "gateway_rate_limiter", middleware.GatewayRateLimiter(max_requests_per_window=3))
    answers = [anonymous.get("/metrics", headers={"X-Tenant-Id": f"t{n}"}).status_code for n in range(4)]
    assert answers == [200, 200, 200, 429]


def test_a_job_belongs_to_the_caller_who_started_it(monkeypatch):
    monkeypatch.setattr("app.worker.consumer.execute_rag_pipeline", lambda query: {"answer": SECRET, "tools": [], "trace": {}})
    job = compliance.post("/submit-job", json={"text": QUESTION}).json()["job_id"]
    colleague = signed_client(main.app, "compliance", subject="colleague")
    assert compliance.get(f"/get-job/{job}").status_code == 200
    assert signed_client(main.app, "public").get(f"/get-job/{job}").status_code == 200, "the same caller, another token"
    assert "owner" not in compliance.get(f"/get-job/{job}").json()
    for client in (anonymous, colleague, signed_client(main.app, "compliance", tenant="acme")):
        assert client.get(f"/get-job/{job}").status_code == 404


def test_a_session_id_does_not_open_the_memory_of_somebody_else(monkeypatch):
    seen = []
    monkeypatch.setattr(main, "stream_rag_pipeline_sse", lambda query: seen.append(query.session_id) or iter([""]))
    for client in (compliance, compliance, reader, signed_client(main.app, "compliance", subject="colleague"), anonymous):
        client.post("/query-stream", json={"text": QUESTION, "session_id": "s1"})
    assert seen[0] == seen[1] and len({seen[0], seen[2], seen[3], seen[4]}) >= 3
    assert seen[0] != seen[3] and seen[0] != seen[4] and "s1" not in seen


def test_feedback_is_logged_with_the_real_roles():
    reader.post("/feedback", json={"rating": "up", "query": "q", "user_roles": ["admin"]})
    event = compliance.get("/audit-logs").json()["events"][0]  # the newest one
    assert event["event_type"] == "user_feedback_recorded" and "admin" not in event["actor_roles"]


def test_a_rating_does_not_show_the_ratings_of_others():
    secret = {"rating": "down", "query": "When does the merger start?", "comment": "The board said May."}
    compliance.post("/feedback", json=secret)
    for client in (anonymous, reader):
        answer = client.post("/feedback", json={"rating": "up", "query": "Mine", "comment": "Good"})
        assert "merger" not in answer.text and "board" not in answer.text
        assert answer.json()["feedback"]["query"] == "Mine" and answer.json()["summary"]["total_feedback"] >= 2
    assert "merger" in compliance.get("/feedback").text


def ask_as_peer(client, roles, headers=None):
    task = {"metadata": {"skill_id": "enterprise_rag_qa", "user_roles": roles}, "message": {"parts": [{"type": "text", "text": QUESTION}]}}
    return client.post("/a2a", headers=headers, json={"id": 1, "method": "tasks/send", "params": task})


def test_another_agent_must_sign_to_use_its_name():
    header = {"X-Peer-Agent-Id": "peer-compliance-auditor"}
    assert ask_as_peer(anonymous, ["compliance"], header).status_code == 401
    assert ask_as_peer(compliance, ["compliance"], header).status_code == 403, "the token belongs to somebody else"
    unnamed = ask_as_peer(anonymous, ["compliance"])
    assert unnamed.status_code == 200 and "KIWI" not in unnamed.text
    auditor = signed_client(main.app, "compliance", subject="peer-compliance-auditor")
    assert "KIWI" in ask_as_peer(auditor, ["compliance"]).text
    only_public = signed_client(main.app, "public", subject="peer-compliance-auditor")
    assert "KIWI" not in ask_as_peer(only_public, ["compliance"]).text, "the token may hold less than the ceiling"


def test_a_task_of_another_agent_is_not_shown():
    auditor = signed_client(main.app, "compliance", subject="peer-compliance-auditor")
    task = ask_as_peer(auditor, ["compliance"]).json()["result"]["id"]
    for method in ("tasks/get", "tasks/cancel"):
        body = {"id": 2, "method": method, "params": {"id": task}}
        assert anonymous.post("/a2a", json=body).json()["error"]["code"] == -32001
    assert "KIWI" in auditor.post("/a2a", json={"id": 2, "method": "tasks/get", "params": {"id": task}}).text


def test_every_endpoint_has_a_decision_about_its_callers():
    """A new endpoint fails here until somebody decides who may call it."""
    checks = {access.caller, access.writer, access.auditor, access.operator}

    def protected(dependant):
        return any(part.call in checks or protected(part) for part in dependant.dependencies)

    routes = [route for route in main.app.routes if isinstance(route, APIRoute)]
    open_routes = {f"{method} {route.path}" for route in routes for method in route.methods if not protected(route.dependant)}
    assert open_routes == access.OPEN_TO_EVERYBODY


def test_a_token_is_not_accepted_in_the_name_of_a_header():
    assert anonymous.get("/audit-logs", headers={"X-User-Roles": "admin", "X-Tenant-Id": "default"}).status_code == 401


@pytest.mark.parametrize("token", ["nonsense", "a.b.c", b"\xe9.\xe9.\xe9", "Bearer "])
def test_a_broken_token_is_refused_and_never_an_error_of_the_server(token):
    assert anonymous.get("/audit-logs", headers={"X-Service-Token": token}).status_code == 401


def test_the_operator_can_sign_for_others_but_not_for_mcp():
    made = admin.post("/security/token", json={"subject": "bot", "roles": ["engineering"]}).json()["token"]
    assert zero_trust_auth.verify_token(made)["roles"] == ["engineering"]
    assert admin.post("/security/token", json={"subject": "bot", "audience": "rag-mcp"}).status_code == 403


def test_the_answers_of_the_api_hold_no_key():
    texts = json.dumps([admin.get(path).json() for path in ("/audit-logs", "/health")])
    assert os.environ["ZERO_TRUST_JWT_SECRET"] not in texts
