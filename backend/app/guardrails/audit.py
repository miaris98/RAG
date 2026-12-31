"""Tamper-Evident SHA-256 Hash-Chained Audit Logger for GDPR, EU AI Act & SOC2 Compliance."""

import hashlib
import hmac
import json
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from app import shared_state
from app.guardrails.security import guardrails
from app.security.zero_trust import secrets_provider, zero_trust_auth


def fingerprint(text: str) -> str:
    """Stands for a text that a person wrote. Nothing can be erased from the log, so the text itself must not get in.

    Whoever holds the key of the app can check if a certain question was asked. The hash alone tells nothing.
    """
    digest = hmac.new(zero_trust_auth.key_for("audit log"), text.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{len(text)} characters, {digest[:16]}"


EVENTS, HEAD = shared_state.name("audit", "events"), shared_state.name("audit", "head")
BEGINNING = (0, "0" * 64)


def _hash(event: Dict[str, Any]) -> str:
    body = {name: value for name, value in event.items() if name != "event_hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


class TamperEvidentAuditLogger:
    """Append-only, PII-safe, SHA-256 hash-chained audit trail for ingestion, queries, and GDPR erasures.

    With REDIS_URL, all processes write into one chain. If Redis does not answer, StateDown follows: what cannot be
    written down does not get an answer.
    """

    def __init__(self, max_events: int = 2000):
        self._lock = threading.RLock()
        self._events: List[Dict[str, Any]] = []
        self._head: Tuple[int, str] = BEGINNING  # number and hash of the newest event
        self.max_events = max_events

    def log_event(
        self,
        event_type: str,
        actor_tenant: str = "default",
        actor_roles: Optional[List[str]] = None,
        doc_ids: Optional[List[str]] = None,
        chunk_ids: Optional[List[str]] = None,
        summary: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Records a PII-sanitized and secret-redacted audit event chained to the previous event's SHA-256 digest."""
        # Managed secrets go first: the PII model may mask only part of one, and the exact match would then miss the rest.
        clean_summary = secrets_provider.redact_secrets(summary)
        clean_summary, _ = guardrails.sanitize_text(clean_summary, redact_pii=True, block_injections=True)
        event = {
            "event_type": event_type,
            "actor_tenant": actor_tenant,
            "actor_roles": list(actor_roles or []),
            "doc_ids": list(doc_ids or []),
            "chunk_ids": list(chunk_ids or []),
            "summary": clean_summary,
            "metadata": dict(metadata or {}),
        }
        if shared_state.connection:
            return self._append_for_all(event)
        with self._lock:
            chained = self._chained(event, self._head)
            self._head = (chained["seq"], chained["event_hash"])
            self._events = [*self._events[-self.max_events + 1 :], chained] if self.max_events > 1 else [chained]
            return dict(chained)

    @staticmethod
    def _chained(event: Dict[str, Any], head: Tuple[int, str]) -> Dict[str, Any]:
        chained = {"seq": head[0] + 1, "timestamp": round(time.time(), 3), **event, "prev_hash": head[1]}
        return {**chained, "event_hash": _hash(chained)}

    def _append_for_all(self, event: Dict[str, Any]) -> Dict[str, Any]:
        def step(pipe: Any) -> Dict[str, Any]:
            """Redis runs it again if another process has written an event in the meantime, so no two follow the same one."""
            head = json.loads(pipe.get(HEAD) or json.dumps(BEGINNING))
            chained = self._chained(event, head)
            pipe.multi()
            pipe.rpush(EVENTS, json.dumps(chained))
            pipe.ltrim(EVENTS, -self.max_events, -1)
            pipe.set(HEAD, json.dumps([chained["seq"], chained["event_hash"]]))
            return chained

        return shared_state.connection.ask(lambda client: client.transaction(step, HEAD, value_from_callable=True))

    def _all(self) -> Tuple[List[Dict[str, Any]], Tuple[int, str]]:
        if not shared_state.connection:
            with self._lock:
                return list(self._events), self._head

        def read(client: Any) -> Any:
            with client.pipeline() as pipe:  # both in the same moment
                return pipe.lrange(EVENTS, 0, -1).get(HEAD).execute()

        events, head = shared_state.connection.ask(read)
        return [json.loads(event) for event in events], tuple(json.loads(head)) if head else BEGINNING

    @staticmethod
    def _is_whole(events: List[Dict[str, Any]], head: Tuple[int, str]) -> bool:
        """Each event names the hash of the one before it, and the head names the newest one. Only the oldest may leave."""
        if not events:
            return head == BEGINNING
        follows = all(later["prev_hash"] == earlier["event_hash"] for earlier, later in zip(events, events[1:]))
        return follows and events[-1]["event_hash"] == head[1] and all(_hash(event) == event["event_hash"] for event in events)

    def verify_chain(self) -> bool:
        """Recomputes SHA-256 hashes across all retained events to detect any tampering."""
        return self._is_whole(*self._all())

    def get_logs(self, limit: int = 100) -> Dict[str, Any]:
        events, head = self._all()
        return {
            "chain_valid": self._is_whole(events, head),
            "total_events": len(events),
            "head_hash": head[1],
            "events": list(reversed(events[-limit:])),
        }

    def clear(self) -> None:
        if shared_state.connection:
            shared_state.connection.ask(lambda client: client.delete(EVENTS, HEAD))
        with self._lock:
            self._events, self._head = [], BEGINNING


audit_logger = TamperEvidentAuditLogger()
