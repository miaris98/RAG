"""Stores that keep answers for a while: traces, conversations, results of jobs and tasks of other agents.

An answer can quote a document, so an erasure must reach these stores too (constitution, Article V). Each one keeps the
ids of the documents behind an answer and registers a function here that forgets a document. They register themselves,
because most of them import the pipeline, and the erasure cannot import them back at the top of its file.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Callable, Dict, List, Mapping, Optional

from app.retrieval.hybrid import retrieval_engine

# The API imports all of them anyway. Another program, such as the MCP server over stdio, does not, but if the texts are in
# Redis, its erasures must reach them too
STORES = (
    "app.a2a.server",
    "app.evaluation.candidates",
    "app.ingestion.entry_check",
    "app.memory.conversation",
    "app.observability.feedback",
    "app.observability.tracing",
    "app.worker.consumer",
)
_stores: Dict[str, Callable[[str], int]] = {}
_stores_by_person: Dict[str, Callable[[str, str], int]] = {}


def register(
    name: str, forget_document: Callable[[str], int], forget_person: Optional[Callable[[str, str], int]] = None
) -> None:
    """A store that knows whose text it keeps also registers a function that forgets a person (tenant and name)."""
    _stores[name] = forget_document
    if forget_person:
        _stores_by_person[name] = forget_person


def _import_all() -> None:
    for module in STORES:
        import_module(module)


def forget_document(doc_id: str) -> Dict[str, int]:
    """How many texts each store has deleted."""
    _import_all()
    return {name: forget(doc_id) for name, forget in _stores.items()}


def forget_person(tenant_id: str, subject: str) -> Dict[str, int]:
    _import_all()
    return {name: forget(tenant_id, subject) for name, forget in _stores_by_person.items()}


def documents_behind(trace: Mapping[str, Any]) -> Dict[str, str]:
    """The passages that an answer is made from, each with its document."""
    rows = [row for key in ("retrieved_chunks", "citations") for row in trace.get(key) or []]
    return {row["chunk_id"]: row["doc_id"] for row in rows if row.get("chunk_id") and row.get("doc_id")}


def check(
    documents: Mapping[str, str],
    as_of: Optional[str] = None,
    tenant_id: str = "default",
    user_roles: Optional[List[str]] = None,
) -> None:
    """Call this after keeping a text. A document that was erased while the model wrote has already been looked for in
    the stores, before this text was there. The check comes after the keeping, so that an erasure at this moment either
    finds the text or is found here. An answer about the past also needs its date and the rights of its reader."""
    missing = retrieval_engine.missing(documents, as_of, tenant_id, user_roles)
    for doc_id in {documents[chunk_id] for chunk_id in missing}:
        forget_document(doc_id)
