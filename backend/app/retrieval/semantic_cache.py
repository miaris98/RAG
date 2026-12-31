"""Role-Scoped Semantic Query Cache with Ingestion-Aware Cache Invalidation.

Why this matters in Staff RAG Interviews:
- A naive query cache keys only on exact string match and ignores RBAC roles or document updates.
- Our SemanticQueryCache:
  1. Keys entries by (tenant_id, sorted user_roles, retrieval_mode, enable_web_search, A/B test variant, as_of).
  2. Computes cosine similarity between the incoming query embedding and cached queries (>= 0.92).
  3. Tracks contributing `doc_id`s per cache entry so re-ingesting/updating a document
     automatically invalidates only affected cache entries.
  4. Clears the answers that a new document could change, although they never used it.

With REDIS_URL, all API processes share the answers. Then a restart does not empty the cache any more, so an answer is only
given to a process with the same code and the same settings.
"""

import hashlib
import json
import math
import os
import threading
import time
import uuid
import weakref
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Optional, Set, Tuple

import numpy as np

from app import shared_state
from app.config import settings
from app.retrieval import shared_answers
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.reranker import tokenize_content_words
from app.shared_state import StateDown

# When does a new passage concern a saved question? Too often costs one new answer, too rarely leaves a wrong one.
# On the dev questions, 0.25 catches 131 of the 132 passages that hold evidence (docs/BASELINE.md).
RELATED = 0.25  # similarity
SHARED_WORDS = 0.5  # share of the words of the question that the passage holds. No dev question needed it

# These settings only say where something is. All others can change an answer, and so can those that somebody adds later
ONLY_PLACES = {"llm_api_key", "redis_url", "processes", "milvus_host", "milvus_port", "rabbitmq_host", "rabbitmq_port"}


@lru_cache(maxsize=1)
def _code() -> str:
    """All files of the app, because a repaired fault or a new prompt also changes the answers."""
    digest, folder = hashlib.sha256(), Path(__file__).resolve().parents[1]
    for file in sorted(folder.rglob("*")):
        if file.is_file() and "__pycache__" not in file.parts:
            digest.update(file.relative_to(folder).as_posix().encode("utf-8") + file.read_bytes())
    return digest.hexdigest()


def behind_the_answers() -> str:
    """The same for two processes if they would answer in the same way."""
    chosen = {
        name: sorted(value) if isinstance(value, frozenset) else value
        for name, value in asdict(settings).items()
        if name not in ONLY_PLACES and not name.endswith("_db")
    }
    text = json.dumps([_code(), chosen, settings.llm_api_base, os.getenv("PROMPT_VERSIONS", "")], sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _cosine(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    return (dot / (na * nb)) if (na > 0.0 and nb > 0.0) else 0.0


@dataclass
class SemanticCacheEntry:
    cache_key_scope: Tuple[Any, ...]
    query_text: str
    query_vector: List[float]
    made_by: Any  # the embedding model, see _maker_of. The vectors of another one cannot be compared
    response_payload: Optional[Dict[str, Any]]  # None if it is in Redis
    doc_ids: Set[str] = field(default_factory=set)
    created_at: float = field(default_factory=time.time)
    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex)


def _maker_of(embedder: Any) -> Any:
    """Another process has another object for the same model, so there the name has to do."""
    if shared_state.connection:
        return f"{type(embedder).__name__} {ModelRegistry.embedding_model()}"
    return weakref.ref(embedder) if embedder else None  # None: all documents were erased in this moment


class SemanticQueryCache:
    """Thread-safe semantic query cache with RBAC scoping and doc-level invalidation."""

    def __init__(self, similarity_threshold: float = 0.92, max_entries: int = 256):
        self._lock = threading.RLock()
        self._entries: List[SemanticCacheEntry] = []
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self._hits = 0
        self._misses = 0
        self._arrivals = 0
        self._refused = 0
        self._missed_a_document = False  # Redis was away when one came, so nobody knows which answers it changes

    @property
    def arrivals(self) -> int:
        """How many times new documents came. Note it before a search, and give it to store()."""
        if shared_state.connection:
            try:
                return shared_answers.arrivals()
            except StateDown:
                return -1  # never right, so the answer is not saved
        return self._arrivals

    # --- where the answers are ---

    def _held(self) -> List[SemanticCacheEntry]:
        """All answers that are not too old, the oldest first. The age is a safety net for every reason that nobody
        thought of."""
        oldest = time.time() - 3600 * settings.cache_max_age_hours if settings.cache_max_age_hours > 0 else 0
        if not shared_state.connection:
            with self._lock:
                self._entries = [entry for entry in self._entries if entry.created_at >= oldest]
                return list(self._entries)
        if self._missed_a_document:
            shared_answers.drop([entry["entry_id"] for entry in shared_answers.held()])
            self._missed_a_document = False
        return [
            SemanticCacheEntry(
                cache_key_scope=self._scope_of(*entry["scope"]),
                query_text=entry["question"],
                query_vector=entry["vector"],
                made_by=entry["made_by"],
                response_payload=None,
                doc_ids=set(entry["doc_ids"]),
                created_at=entry["created_at"],
                entry_id=entry["entry_id"],
            )
            for entry in shared_answers.held()
            if entry["created_at"] >= oldest
        ]

    def _drop(self, concerned: Callable[[SemanticCacheEntry], bool]) -> int:
        if shared_state.connection:
            return shared_answers.drop([entry.entry_id for entry in self._held() if concerned(entry)])
        with self._lock:
            before = len(self._entries)
            self._entries = [entry for entry in self._entries if not concerned(entry)]
            return before - len(self._entries)

    @staticmethod
    def _scope_of(tenant_id: str, roles: Collection[str], *more: Any) -> Tuple[Any, ...]:
        return (tenant_id, tuple(roles), *more)

    @staticmethod
    def _make_scope(
        tenant_id: str,
        user_roles: List[str],
        retrieval_mode: str,
        enable_web_search: bool,
        variant: str = "",
        as_of: Optional[str] = None,
    ) -> Tuple[Any, ...]:
        normalized_roles = tuple(sorted({r.strip().lower() for r in user_roles if r and r.strip()}))
        version = behind_the_answers() if shared_state.connection else ""
        return (tenant_id, normalized_roles, retrieval_mode, bool(enable_web_search), variant, as_of or "", version)

    # --- reading and saving ---

    def lookup(
        self,
        query: str,
        tenant_id: str,
        user_roles: List[str],
        retrieval_mode: str,
        enable_web_search: bool,
        variant: str = "",
        as_of: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Finds a semantically matching cached response within the exact same RBAC & mode scope."""
        scope = self._make_scope(tenant_id, user_roles, retrieval_mode, enable_web_search, variant, as_of)
        try:
            found = self._best(query, scope)
        except StateDown:
            found = None  # the question is answered anew
        with self._lock:
            self._hits += found is not None
            self._misses += found is None
        return found

    def _best(self, query: str, scope: Tuple[Any, ...]) -> Optional[Dict[str, Any]]:
        norm_query = query.strip().lower()
        scoped_entries = [entry for entry in self._held() if entry.cache_key_scope == scope]
        # Fast path: exact normalized string match avoids running a Bi-Encoder forward pass
        best = next((entry for entry in scoped_entries if entry.query_text.strip().lower() == norm_query), None)
        best_sim = 1.0
        if best is None and scoped_entries:
            embedder = ModelRegistry.get_embeddings()
            q_vec, maker = embedder.embed_query(query), _maker_of(embedder)
            compared = [(_cosine(q_vec, entry.query_vector), entry) for entry in scoped_entries if entry.made_by == maker]
            best_sim, best = max(compared, key=lambda one: one[0], default=(0.0, None))
            if best_sim < self.similarity_threshold:
                return None
        if best is None:
            return None
        answer = best.response_payload or shared_answers.answer(best.entry_id)
        if answer is None:  # it has just been cleared
            return None
        return {
            "answer": answer["answer"],
            "tools": list(answer.get("tools", [])),
            "trace": dict(answer.get("trace", {})),
            "cache_similarity": round(best_sim, 4),
        }

    def store(
        self,
        query: str,
        tenant_id: str,
        user_roles: List[str],
        retrieval_mode: str,
        enable_web_search: bool,
        response_payload: Dict[str, Any],
        doc_ids: Set[str],
        variant: str = "",
        as_of: Optional[str] = None,
        arrivals: Optional[int] = None,
    ) -> None:
        """Stores a completed RAG response along with its contributing doc_ids for future invalidation.

        Nothing is stored if a document came since `arrivals` was noted, because the search may have missed it.
        """
        scope = self._make_scope(tenant_id, user_roles, retrieval_mode, enable_web_search, variant, as_of)
        embedder = ModelRegistry.get_embeddings()
        entry = SemanticCacheEntry(
            cache_key_scope=scope,
            query_text=query,
            query_vector=embedder.embed_query(query),
            made_by=_maker_of(embedder),
            response_payload={
                "answer": response_payload["answer"],
                "tools": list(response_payload.get("tools", [])),
                "trace": dict(response_payload.get("trace", {})),
            },
            doc_ids=set(doc_ids),
        )
        if shared_state.connection:
            try:
                self._store_for_all(entry, arrivals)
            except StateDown:
                pass  # the next person with this question waits a little longer
            return
        with self._lock:
            if arrivals is not None and arrivals != self._arrivals:
                return
            if len(self._entries) >= self.max_entries:
                self._entries.pop(0)
            self._entries.append(entry)

    def _store_for_all(self, entry: SemanticCacheEntry, arrivals: Optional[int]) -> None:
        about = {
            "entry_id": entry.entry_id,
            "scope": entry.cache_key_scope,
            "question": entry.query_text,
            "vector": entry.query_vector,
            "made_by": entry.made_by,
            "doc_ids": sorted(entry.doc_ids),
            "created_at": entry.created_at,
        }
        if shared_answers.add(about, entry.response_payload or {}, arrivals):
            kept = {one.entry_id for one in self._held()[-self.max_entries :]}  # neither too many nor too old
            shared_answers.drop([one["entry_id"] for one in shared_answers.held() if one["entry_id"] not in kept])

    def refuse(self) -> None:
        """An answer that must not be kept, for example because the language model was down."""
        with self._lock:
            self._refused += 1

    # --- clearing ---

    def invalidate_by_doc_id(self, doc_id: Optional[str]) -> int:
        """Evicts all cached answers that depended on a given doc_id. StateDown if nobody can tell whether they are gone."""
        if not doc_id:
            return 0
        return self._drop(lambda entry: doc_id in entry.doc_ids)

    def document_arrived(
        self, tenant_id: str, access_roles: Collection[str], passages: List[str], vectors: np.ndarray, embedder: Any
    ) -> int:
        """Clears the answers that these new passages could change. Call it when the search can already find them."""
        readers = {role.strip().lower() for role in access_roles}
        words = [set(tokenize_content_words(passage)) for passage in passages]
        maker = _maker_of(embedder)

        def could_change(entry: SemanticCacheEntry) -> bool:
            tenant, roles, *_ = entry.cache_key_scope
            if tenant != tenant_id or not readers & set(roles):
                return False
            if not entry.doc_ids or entry.made_by != maker:
                return True
            question = np.asarray(entry.query_vector)
            if len(vectors) and (vectors @ question).max() >= RELATED * np.linalg.norm(question):
                return True
            asked = set(tokenize_content_words(entry.query_text))
            return bool(asked) and max(len(asked & held) for held in words) >= SHARED_WORDS * len(asked)

        if shared_state.connection:
            try:
                shared_answers.arrived()  # first, so that nobody saves an answer that the next line does not see
                return self._drop(could_change)
            except StateDown:
                self._missed_a_document = True
                return 0
        with self._lock:
            self._arrivals += 1
            return self._drop(could_change)

    def stats(self) -> Dict[str, Any]:
        """The number of answers counts for all processes, and is None if Redis does not answer. The rest is of this one."""
        try:
            entries: Optional[int] = shared_answers.number() if shared_state.connection else len(self._entries)
        except StateDown:
            entries = None
        with self._lock:
            return {
                "cached_entries": entries,
                "hits": self._hits,
                "misses": self._misses,
                "refused": self._refused,
                "similarity_threshold": self.similarity_threshold,
            }

    def clear(self) -> None:
        self._drop(lambda entry: True)
        with self._lock:
            self._hits = 0
            self._misses = 0
            self._refused = 0


semantic_cache = SemanticQueryCache()
