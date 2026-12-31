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


# --- the settings ---


def test_several_processes_need_redis():
    with pytest.raises(ValueError, match="REDIS_URL"):
        RAGSettings(passages_in="milvus", processes=2, redis_url="")
    assert RAGSettings(passages_in="milvus", processes=2, redis_url="redis://somewhere").processes == 2
