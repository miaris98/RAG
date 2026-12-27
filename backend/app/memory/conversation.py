"""Session-scoped Conversational Memory & Coreference Contextualizer."""

import re
import threading
from collections import defaultdict, deque
from typing import Deque, Dict, Iterable, List, Set

from app.agent.sessions import person_key
from app.data import kept_texts
from app.retrieval.entity_graph import extract_entities


PRONOUN_PATTERN = re.compile(r"\b(it|its|they|their|them|this|that|those|the same|that error)\b", re.IGNORECASE)


class ConversationMemoryStore:
    """Thread-safe sliding-window turn & entity memory keyed by session_id."""

    def __init__(self, max_turns: int = 6):
        self._lock = threading.RLock()
        self._sessions: Dict[str, Deque[Dict[str, str]]] = defaultdict(lambda: deque(maxlen=max_turns))
        self._session_entities: Dict[str, List[str]] = defaultdict(list)
        self._session_documents: Dict[str, Set[str]] = defaultdict(set)

    def resolve_query(self, session_id: str, query: str) -> str:
        """Resolves pronouns in follow-up queries using the most recent salient entities in the session."""
        if not session_id or not query:
            return query
        with self._lock:
            entities = self._session_entities.get(session_id) or []
            if not entities:
                return query
            if PRONOUN_PATTERN.search(query):
                anchor_entities = ", ".join(entities[-3:])
                return f"{query} (context: {anchor_entities})"
            return query

    def record_turn(self, session_id: str, query: str, answer: str, doc_ids: Iterable[str] = ()) -> None:
        if not session_id:
            return
        with self._lock:
            self._session_documents[session_id].update(doc_ids)
            self._sessions[session_id].append({"query": query, "answer": answer[:400]})
            # Prioritize entities explicitly mentioned in the user's query as most salient
            query_ents = extract_entities(query)
            answer_ents = extract_entities(answer[:500])
            existing = self._session_entities[session_id]
            for ent in answer_ents + query_ents:
                if ent in existing:
                    existing.remove(ent)
                existing.append(ent)
            self._session_entities[session_id] = existing[-10:]

    def forget_document(self, doc_id: str) -> int:
        """Deletes every conversation that used this document: also its names are part of the next questions."""
        with self._lock:
            return self._forget([name for name, documents in self._session_documents.items() if doc_id in documents])

    def forget_person(self, tenant_id: str, subject: str) -> int:
        """The API puts the key of the person in front of each session id, see `within_rights`."""
        with self._lock:
            return self._forget([name for name in self._sessions if name.startswith(person_key(tenant_id, subject))])

    def _forget(self, sessions: List[str]) -> int:
        for store in (self._sessions, self._session_entities, self._session_documents):
            for name in sessions:
                store.pop(name, None)
        return len(sessions)

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()
            self._session_entities.clear()
            self._session_documents.clear()


conversation_memory = ConversationMemoryStore()
kept_texts.register("conversations", conversation_memory.forget_document, conversation_memory.forget_person)
