"""Tests must not touch what belongs to this computer.

They sign with a key of their own, and they neither read from nor write to a Milvus or a Redis that is running here.
They do not load the detector for names and addresses either: it is 1.1 GB large and slow on a CPU.
"""

import os
import secrets
import threading
from types import SimpleNamespace

os.environ["ZERO_TRUST_JWT_SECRET"] = secrets.token_hex(32)
os.environ["MILVUS_PORT"] = "1"
os.environ["REDIS_URL"] = ""
os.environ["ERASURES_DB"] = ":memory:"
os.environ["ENABLE_GLINER_PII"] = "false"

import pytest  # noqa: E402

from app import shared_state  # noqa: E402
from app.security.zero_trust import zero_trust_auth  # noqa: E402


@pytest.fixture(scope="session")
def redis_address():
    """A stand-in that speaks the language of Redis over a port, so that the real client is tested. With TEST_REDIS_PORT,
    the tests use a real Redis. They empty its database number 9."""
    if port := os.getenv("TEST_REDIS_PORT"):
        yield f"redis://127.0.0.1:{port}/9"
        return
    from fakeredis import TcpFakeServer

    server = TcpFakeServer(("127.0.0.1", 0), server_type="redis")
    server.daemon_threads = True  # otherwise the open connections keep the test run from ending
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"redis://127.0.0.1:{server.server_address[1]}/9"


@pytest.fixture
def redis_used(redis_address, monkeypatch):
    """Everything that the processes share lies in Redis."""
    connection = shared_state.Connection(redis_address)
    connection.ask(lambda client: client.flushdb())
    monkeypatch.setattr(shared_state, "connection", connection)
    return connection


@pytest.fixture
def working_model(monkeypatch):
    """A language model that answers with the documents of its prompt. Answers without a model are not kept in the cache."""
    from app.agent import nodes
    from app.observability.metrics import CircuitBreaker
    from app.retrieval.embeddings import ModelRegistry

    def invoke(prompt, **options):
        documents = prompt.split("Cross-Encoder Reranking):")[1].split("EXTERNAL INTERNET SEARCH RESULTS:")[0].strip()
        return SimpleNamespace(content=documents, usage_metadata={"input_tokens": 9, "output_tokens": 3})

    monkeypatch.setattr(ModelRegistry, "get_llm", classmethod(lambda cls: SimpleNamespace(invoke=invoke)))
    monkeypatch.setattr(nodes, "llm_circuit_breaker", CircuitBreaker("test"))


@pytest.fixture(autouse=True)
def the_same_signing_key(monkeypatch):
    """Some measurements use a key of their own. Without this, the tests after them would sign with the wrong one."""
    monkeypatch.setattr(zero_trust_auth, "_secret", None)
