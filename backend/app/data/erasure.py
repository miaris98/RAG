"""GDPR Article 17 erasure. The API, the MCP tool and the agent all use this one function (constitution, Article V)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

from app.agent.sessions import agent_sessions
from app.data import kept_texts
from app.data.cqrs import cqrs_read_model
from app.guardrails.audit import audit_logger
from app.observability.metrics import metrics_collector
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.semantic_cache import semantic_cache


def remove_everywhere(doc_id: str, keep_until: Optional[float] = None) -> Dict[str, Any]:
    """Removes a document and all texts that quote it. Every way to erase or replace a document uses this function.

    Its old versions go too. With `keep_until`, the document is only replaced, and its passages move to the history.
    The texts that quote an old version go in both cases, because the new version may have other readers.
    """
    versions = retrieval_engine.versions_of(doc_id)
    chunks, stored_copy = retrieval_engine.erase_document(doc_id, keep_until)  # first, see kept_texts.check
    cached = sum(semantic_cache.invalidate_by_doc_id(version) for version in versions)
    cqrs_read_model.remove_document(doc_id)
    sessions = sum(agent_sessions.forget_document(version) for version in versions)
    kept: Counter = Counter()
    for version in versions:
        kept.update(kept_texts.forget_document(version))
    return {
        "chunks_deleted": chunks,
        "cache_evicted": cached,
        "agent_sessions_deleted": sessions,
        "kept_texts_deleted": dict(kept),
        "stored_copy": stored_copy,
    }


def erase_document(
    doc_id: str, actor_tenant: str = "default", actor_roles: Optional[List[str]] = None, requested_by: str = "api"
) -> Dict[str, Any]:
    """Removes a document from every store. Calling it twice does no harm."""
    removed = remove_everywhere(doc_id)
    kept = sum(removed["kept_texts_deleted"].values())
    metrics_collector.record_gdpr_erasure()
    event = audit_logger.log_event(
        event_type="gdpr_article17_erasure",
        actor_tenant=actor_tenant,
        actor_roles=actor_roles,
        doc_ids=[doc_id],
        summary=(
            f"Erased doc_id={doc_id} ({removed['chunks_deleted']} chunks, {removed['cache_evicted']} cache entries, "
            f"{removed['agent_sessions_deleted']} agent sessions, {kept} other kept texts)"
        ),
        metadata={**removed, "requested_by": requested_by},
    )
    return {**removed, "audit_event_hash": event["event_hash"]}
