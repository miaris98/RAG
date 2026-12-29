"""Zendesk-inspired User Feedback Loop store linked to trace_id, retrieved chunks, and RBAC roles."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Collection, Dict, List, Literal, NamedTuple, Optional

from app.agent.sessions import person_key
from app.data import kept_texts
from app.observability.tracing import trace_collector


class _Rating(NamedTuple):
    shown: Dict[str, Any]
    documents: Collection[str]  # the ones behind the rated answer
    person: Optional[str]


class FeedbackStore:
    """Thread-safe in-memory user feedback store for thumbs-up/down satisfaction telemetry."""

    def __init__(self, max_items: int = 500):
        self._lock = threading.Lock()
        self._items: List[_Rating] = []
        self._max_items = max_items
        self._ever = {"up": 0, "down": 0}  # since the start. The list only keeps the newest ones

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
            "feedback_id": f"fb_{int(time.time() * 1000)}_{len(self._items) + 1}",
            "timestamp": round(time.time(), 3),
            "rating": rating,
            "query": query[:300],
            "trace_id": trace_id,
            "chunk_ids": list(chunk_ids or [])[:10],
            "user_roles": list(user_roles or ["public"]),
            "comment": (comment or "")[:500],
        }
        trace = (trace_collector.get_trace(trace_id) if trace_id else None) or {}
        with self._lock:
            self._items.append(_Rating(entry, set(trace.get("retrieved_doc_ids") or ()), person))
            self._ever[rating] += 1
            if len(self._items) > self._max_items:
                self._items = self._items[-self._max_items :]
        if (trace_collector.get_trace(trace_id or "") or {}).get("text_erased"):  # after or during the lines above
            self._forget(lambda item: item.shown is entry)
        return dict(entry)

    def _forget(self, about: Callable[[_Rating], bool]) -> int:
        """The rating still counts, but the texts are gone."""
        with self._lock:
            found = [item for item in self._items if about(item) and (item.shown["query"] or item.shown["comment"])]
            for item in found:
                item.shown.update(query="", comment="", chunk_ids=[])
            return len(found)

    def forget_document(self, doc_id: str) -> int:
        return self._forget(lambda item: doc_id in item.documents)

    def forget_person(self, tenant_id: str, subject: str) -> int:
        person = person_key(tenant_id, subject)
        return self._forget(lambda item: item.person == person)

    def summary(self, limit: int = 25) -> Dict[str, Any]:
        with self._lock:
            total = len(self._items)
            up = sum(1 for item in self._items if item.shown["rating"] == "up")
            down = total - up
            rate = round(up / total, 4) if total else None  # nobody has said anything yet
            recent = [dict(item.shown) for item in reversed(self._items[-max(1, limit) :])]
            ever = dict(self._ever)
        return {
            "total_feedback": total,
            "thumbs_up": up,
            "thumbs_down": down,
            "satisfaction_rate": rate,
            "ratings_ever": ever,
            "recent_feedback": recent,
        }

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


feedback_store = FeedbackStore()
kept_texts.register("feedback", feedback_store.forget_document, feedback_store.forget_person)
