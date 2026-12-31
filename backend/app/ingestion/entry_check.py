"""Runs the checks of quality.py for every document that somebody adds. `DOCUMENT_CHECK` says what follows:

    warn     (default) the findings stand in the answer and in the audit log, and the document enters
    refuse   a text that is useless does not enter: no words, or broken from beginning to end
    off      nothing is checked

Refusing is the decision of the operator, because a rule can be wrong and the author may have only this copy.
"""

from __future__ import annotations

import threading
from collections import Counter
from typing import Any, Dict, FrozenSet, List, Optional, Sequence

from app.config import settings
from app.data import kept_texts
from app.guardrails.audit import audit_logger
from app.ingestion.quality import SAME_FROM, Finding, check_pages, check_text, similarity, sketch
from app.models import DocumentInput
from app.retrieval.hybrid import retrieval_engine

MANY_COPIES = 5  # an answer names no more than these


class DocumentRefused(ValueError):
    """The text is useless for a search, and the operator wants to keep such texts out."""


class KnownDocuments:
    """The sketch of each document, made when it is first needed. It holds hashes and no words."""

    def __init__(self) -> None:
        self._sketches: Dict[str, FrozenSet[int]] = {}
        self._lock = threading.Lock()

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._sketches

    def forget(self, doc_id: str) -> int:
        with self._lock:
            return int(self._sketches.pop(doc_id, None) is not None)

    def like(self, text: str, doc_id: str, tenant_id: str, roles: Sequence[str]) -> List[Finding]:
        """Compares only with documents that these roles may read. Otherwise the answer would tell somebody that a text
        exists which they may not see, and they could guess what it says."""
        own = sketch([text])
        if not own:
            return []
        there = retrieval_engine.texts_of_documents(tenant_id, roles, known=list(self._sketches))
        found = []
        for other, texts in there.items():
            if other == doc_id:
                continue
            known = self._sketches.get(other)
            if known is None:
                known = sketch(texts)
                with self._lock:
                    self._sketches[other] = known
            if (share := similarity(own, known, SAME_FROM)) >= SAME_FROM:
                found.append((share, other))
        for gone in retrieval_engine.missing_documents(list(self._sketches)):  # erased while this ran, or all cleared
            self.forget(gone)
        found.sort(reverse=True)
        reason = "About {:.0%} of the word groups are the same as in this document. The search would find both."
        return [Finding("near_duplicate", "warn", other, reason.format(share)) for share, other in found[:MANY_COPIES]]


known = KnownDocuments()
kept_texts.register("document_sketches", known.forget)


def check(doc: DocumentInput, pages: Optional[Sequence[str]] = None) -> List[Finding]:
    """Call this before anything is stored or replaced."""
    if settings.document_check == "off":
        return []
    findings = check_text(doc.content) if pages is None else check_pages(pages)
    useless = [finding for finding in findings if finding.severity == "refuse"]
    if useless and settings.document_check == "refuse":
        audit_logger.log_event(
            event_type="document_refused",
            actor_tenant=doc.tenant_id,
            actor_roles=doc.access_roles,
            summary=f"Refused '{doc.title}'",
            metadata={"document_check": for_audit(findings)},
        )
        raise DocumentRefused("This document was refused. " + " ".join(finding.reason for finding in useless))
    return findings


def near_duplicates(text: str, doc_id: Optional[str], tenant_id: str, roles: Sequence[str]) -> List[Finding]:
    """`text` as it will be stored, so without personal data, and the roles of the person who adds it."""
    return known.like(text, doc_id, tenant_id, roles) if doc_id and settings.document_check != "off" else []


def for_answer(findings: Sequence[Finding]) -> Dict[str, Any]:
    return {"mode": settings.document_check, "findings": [finding.as_dict() for finding in findings]}


def for_audit(findings: Sequence[Finding]) -> Dict[str, int]:
    """Only kinds and numbers, because nothing can be erased from the audit log."""
    return dict(Counter(finding.kind for finding in findings))
