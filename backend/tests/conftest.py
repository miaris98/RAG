"""Tests must not touch what belongs to this computer.

They sign with a key of their own, and they neither read from nor write to a Milvus that is running here.
They do not load the detector for names and addresses either: it is 1.1 GB large and slow on a CPU.
"""

import os
import secrets
from types import SimpleNamespace

os.environ["ZERO_TRUST_JWT_SECRET"] = secrets.token_hex(32)
os.environ["MILVUS_PORT"] = "1"
os.environ["ERASURES_DB"] = ":memory:"
os.environ["ENABLE_GLINER_PII"] = "false"

import pytest  # noqa: E402

from app.security.zero_trust import zero_trust_auth  # noqa: E402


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
