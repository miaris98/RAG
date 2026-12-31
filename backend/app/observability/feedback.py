"""Zendesk-inspired User Feedback Loop store linked to trace_id, retrieved chunks, and RBAC roles."""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Dict, Iterable, List, Literal, Optional

from app.agent.sessions import person_key
from app.data import kept_texts
from app.observability.tracing import trace_collector
from app.shared_state import Shelf


class FeedbackStore:
    """User feedback store for thumbs-up/down satisfaction telemetry."""

    def __init__(self, max_items: int = 500):
        self._lock = threading.Lock()
        self._kept = Shelf("ratings", most=max_items)
        # Since the start of this process, because Prometheus adds the processes up. The shelf only keeps the newest ones
        self._ever = {"up": 0, "down": 0}

    def record(
        self,
        rating: Literal["up", "down"],
        query: str,
        trace_id: Optional[str] = None,
        chunk_ids: Optional[List[str]] = None,
        user_roles: Optional[List[str]] = None,
        comment: str = "",
        person: Optional[str] = None,
    ) -> Dict[str, Any]:
        entry = {
            "feedback_id": f"fb_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}",
            "timestamp": round(time.time(), 3),
            "rating": rating,
            "query": query[:300],
            "trace_id": trace_id,
            "chunk_ids": list(chunk_ids or [])[:10],
            "user_roles": list(user_roles or ["public"]),
            "comment": (comment or "")[:500],
        }
        trace = (trace_collector.get_trace(trace_id) if trace_id else None) or {}
        documents = trace.get("retrieved_doc_ids") or ()  # the ones behind the rated answer
        self._kept.put(entry["feedback_id"], entry, documents, person or "")
        with self._lock:
            self._ever[rating] += 1
        if (trace_collector.get_trace(trace_id or "") or {}).get("text_erased"):  # after or during the lines above
            self._forget([entry["feedback_id"]])
            entry.update(query="", comment="", chunk_ids=[])
        return entry

    def _forget(self, ratings: Iterable[str]) -> int:
        """The rating still counts, but the texts are gone."""
        with_text = [one for one in ratings if (kept := self._kept.get(one)) and (kept["query"] or kept["comment"])]
        for one in with_text:
            self._kept.change(one, lambda rating: rating.update(query="", comment="", chunk_ids=[]), emptied=True)
        return len(with_text)

    def forget_document(self, doc_id: str) -> int:
        return self._forget(self._kept.quoting(doc_id))

    def forget_person(self, tenant_id: str, subject: str) -> int:
        return self._forget(self._kept.of(person_key(tenant_id, subject)))

    def ratings_ever(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._ever)

    def summary(self, limit: int = 25) -> Dict[str, Any]:
        ratings = self._kept.newest()
        total = len(ratings)
        up = sum(1 for one in ratings if one["rating"] == "up")
        down = total - up
        rate = round(up / total, 4) if total else None  # nobody has said anything yet
        return {
            "total_feedback": total,
            "thumbs_up": up,
            "thumbs_down": down,
            "satisfaction_rate": rate,
            "ratings_ever": self.ratings_ever(),
            "recent_feedback": ratings[: max(1, limit)],
        }

    def clear(self) -> None:
        self._kept.clear()


feedback_store = FeedbackStore()
kept_texts.register("feedback", feedback_store.forget_document, feedback_store.forget_person)
