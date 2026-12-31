"""GDPR Article 17 erasure. The API, the MCP tool and the agent all use this one function (constitution, Article V)."""

from __future__ import annotations

import uuid
from collections import Counter
from typing import Any, Dict, Iterable, List, NamedTuple, Optional

from app.agent.sessions import agent_sessions, person_key
from app.data import kept_texts
from app.data.cqrs import cqrs_read_model
from app.guardrails.audit import audit_logger
from app.models import ChunkRecord
from app.observability.metrics import metrics_collector
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.semantic_cache import semantic_cache
from app.shared_state import Shelf, StateDown, forget_old_bytes, when_back

# Erasures that are not finished. Texts in Redis outlive the process, and Redis can go away in the middle of an erasure.
# Then the document is gone, so a second try would not find it, and nobody would remove the texts that quote it
_begun = Shelf("erasures")


def _begin(documents: List[str]) -> str:
    """If Redis does not answer, this fails before anything is erased, and the caller can try again."""
    note = uuid.uuid4().hex
    _begun.put(note, {"documents": documents})
    return note


class _Forgotten(NamedTuple):
    answers: int
    sessions: int
    kept: Counter


def _forget_texts(documents: Iterable[str]) -> _Forgotten:
    answers, sessions, kept = 0, 0, Counter()
    for doc_id in documents:
        answers += semantic_cache.invalidate_by_doc_id(doc_id)
        cqrs_read_model.remove_document(doc_id)
        sessions += agent_sessions.forget_document(doc_id)
        kept.update(kept_texts.forget_document(doc_id))
    forget_old_bytes()
    return _Forgotten(answers, sessions, kept)


def finish_erasures() -> None:
    """At the start, and as soon as Redis is back. It may do again what another process is just doing, without harm."""
    try:
        for note in _begun.keys():
            documents = (_begun.get(note) or {"documents": []})["documents"]
            _forget_texts(documents)
            audit_logger.log_event(
                event_type="erasure_finished_later",
                doc_ids=documents,
                summary=f"The erasure or the update of {len(documents)} documents was interrupted. No text of them is left now.",
            )
            _begun.delete([note])
    except StateDown:
        pass  # it runs again when Redis is back


when_back.append(finish_erasures)


def remove_everywhere(doc_id: str, keep_until: Optional[float] = None) -> Dict[str, Any]:
    """Removes a document and all texts that quote it. Every way to erase or replace a document uses this function.

    Its old versions go too. With `keep_until`, the document is only replaced, and its passages move to the history.
    The texts that quote an old version go in both cases, because the new version may have other readers.
    """
    versions = retrieval_engine.versions_of(doc_id)
    for version in versions:
        agent_sessions.note_erasure(version)  # on the disk, so that a crash leaves no session that quotes it
    note = _begin(versions)
    # Before the other stores, see kept_texts.check
    chunks, stored_copy = retrieval_engine.erase_document(doc_id, keep_until)
    gone = _forget_texts(versions)
    _begun.delete([note])
    return {
        "chunks_deleted": chunks,
        "cache_evicted": gone.answers,
        "agent_sessions_deleted": gone.sessions,
        "kept_texts_deleted": dict(gone.kept),
        "stored_copy": stored_copy,
    }


def clear_outdated_answers(chunks: List[ChunkRecord], added: int) -> int:
    """After a document was added: clears the saved answers that used it, and those that it could change."""
    if not chunks:
        return 0
    first = chunks[0]
    cleared = semantic_cache.invalidate_by_doc_id(first.doc_id)
    if added:  # else the search finds nothing that it did not find before
        vectors, embedder = retrieval_engine.vectors_of([chunk.chunk_id for chunk in chunks])
        texts = [chunk.content for chunk in chunks]
        cleared += semantic_cache.document_arrived(first.tenant_id, first.access_roles, texts, vectors, embedder)
    return cleared


def erase_everything(
    actor_tenant: str = "default", actor_roles: Optional[List[str]] = None, requested_by: str = "api"
) -> Dict[str, Any]:
    """Removes all documents of all tenants, their old versions, and all texts that quote them."""
    with retrieval_engine.writing:  # nobody adds a document between the list and the erasure
        documents = retrieval_engine.all_document_ids()
        for doc_id in documents:
            agent_sessions.note_erasure(doc_id)
        note = _begin(documents)
        stored_copy = retrieval_engine.clear_everywhere()
    semantic_cache.clear()
    _, sessions, kept = _forget_texts(documents)
    _begun.delete([note])
    removed = {"agent_sessions_deleted": sessions, "kept_texts_deleted": dict(kept), "stored_copy": stored_copy}
    metrics_collector.record_gdpr_erasure()
    audit_logger.log_event(
        event_type="corpus_erased",
        actor_tenant=actor_tenant,
        actor_roles=actor_roles,
        doc_ids=documents,
        summary=f"Erased the whole corpus ({len(documents)} documents, {sessions} agent sessions, {kept.total()} other kept texts)",
        metadata={**removed, "requested_by": requested_by},
    )
    return removed


def erase_person(tenant_id: str, subject: str, requested_by: str = "the person") -> Dict[str, Any]:
    """Removes what the app keeps under the name of a person: remembered facts, agent sessions, conversations, jobs,
    tasks of agents and the texts of ratings.

    The audit log keeps who approved or erased something, because it has to prove that. The documents that a person
    added stay as well, with the name as their source. They belong to the company, and `erase_document` removes them.
    Questions in the traces and in the answer cache stay, because nothing there says who asked.
    """
    from app.agent import user_memory

    removed = {
        "facts_deleted": user_memory.forget(agent_sessions, tenant_id, subject),
        "agent_sessions_deleted": agent_sessions.forget_person(person_key(tenant_id, subject)),
        "kept_texts_deleted": kept_texts.forget_person(tenant_id, subject),
    }
    forget_old_bytes()
    metrics_collector.record_gdpr_erasure()
    audit_logger.log_event(
        event_type="gdpr_article17_person_erased",
        actor_tenant=tenant_id,
        summary=f"Erased a person: {removed['facts_deleted']} facts, {removed['agent_sessions_deleted']} agent sessions",
        metadata={**removed, "requested_by": requested_by},
    )
    return removed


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
