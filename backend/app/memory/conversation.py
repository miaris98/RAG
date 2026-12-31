"""Session-scoped Conversational Memory & Coreference Contextualizer."""

import re
from typing import Any, Dict, Iterable, List

from app.agent.sessions import person_key
from app.data import kept_texts
from app.retrieval.entity_graph import extract_entities
from app.shared_state import Shelf


PRONOUN_PATTERN = re.compile(r"\b(it|its|they|their|them|this|that|those|the same|that error)\b", re.IGNORECASE)


class ConversationMemoryStore:
    """Sliding-window turn & entity memory keyed by session_id."""

    def __init__(self, max_turns: int = 6, max_sessions: int = 5000):
        self._max_turns = max_turns
        self._kept = Shelf("conversations", most=max_sessions)

    def resolve_query(self, session_id: str, query: str) -> str:
        """Resolves pronouns in follow-up queries using the most recent salient entities in the session."""
        if not session_id or not query:
            return query
        entities = (self._kept.get(session_id) or {}).get("entities")
        if entities and PRONOUN_PATTERN.search(query):
            anchor_entities = ", ".join(entities[-3:])
            return f"{query} (context: {anchor_entities})"
        return query

    def record_turn(self, session_id: str, query: str, answer: str, doc_ids: Iterable[str] = ()) -> None:
        if not session_id:
            return
        # Prioritize entities explicitly mentioned in the user's query as most salient
        named = list(extract_entities(answer[:500])) + list(extract_entities(query))

        def add(session: Dict[str, Any]) -> None:
            session["turns"] = [*session["turns"], {"query": query, "answer": answer[:400]}][-self._max_turns :]
            for entity in named:
                session["entities"] = [one for one in session["entities"] if one != entity] + [entity]
            session["entities"] = session["entities"][-10:]

        self._kept.change(session_id, add, documents=doc_ids, start={"turns": [], "entities": []})

    def forget_document(self, doc_id: str) -> int:
        """Deletes every conversation that used this document: also its names are part of the next questions."""
        return self._kept.delete(self._kept.quoting(doc_id))

    def forget_person(self, tenant_id: str, subject: str) -> int:
        """The API puts the key of the person in front of each session id, see `within_rights`."""
        return self._kept.delete([name for name in self._kept.keys() if name.startswith(person_key(tenant_id, subject))])

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        return (self._kept.get(session_id) or {}).get("turns", [])

    def clear(self) -> None:
        self._kept.clear()


conversation_memory = ConversationMemoryStore()
kept_texts.register("conversations", conversation_memory.forget_document, conversation_memory.forget_person)
