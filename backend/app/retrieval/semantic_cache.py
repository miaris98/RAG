"""Role-Scoped Semantic Query Cache with Ingestion-Aware Cache Invalidation.

Why this matters in Staff RAG Interviews:
- A naive query cache keys only on exact string match and ignores RBAC roles or document updates.
- Our SemanticQueryCache:
  1. Keys entries by (tenant_id, sorted user_roles, retrieval_mode, enable_web_search, A/B test variant, as_of).
  2. Computes cosine similarity between the incoming query embedding and cached queries (>= 0.92).
  3. Tracks contributing `doc_id`s per cache entry so re-ingesting/updating a document
     automatically invalidates only affected cache entries.
  4. Clears the answers that a new document could change, although they never used it.
"""

import math
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Collection, Dict, List, Optional, Set, Tuple

import numpy as np

from app.config import settings
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.reranker import tokenize_content_words

# When does a new passage concern a saved question? Too often costs one new answer, too rarely leaves a wrong one.
# On the dev questions, 0.25 catches 131 of the 132 passages that hold evidence (docs/BASELINE.md).
RELATED = 0.25  # similarity
SHARED_WORDS = 0.5  # share of the words of the question that the passage holds. No dev question needed it


def _cosine(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    return (dot / (na * nb)) if (na > 0.0 and nb > 0.0) else 0.0


@dataclass
class SemanticCacheEntry:
    cache_key_scope: Tuple[str, Tuple[str, ...], str, bool, str, str]
    query_text: str
    query_vector: List[float]
    made_by: Any  # a weak reference to the embedding model. The vectors of another one cannot be compared
    response_payload: Dict[str, Any]
    doc_ids: Set[str] = field(default_factory=set)
    created_at: float = field(default_factory=time.time)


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

    @property
    def arrivals(self) -> int:
        """How many times new documents came. Note it before a search, and give it to store()."""
        return self._arrivals

    @staticmethod
    def _make_scope(
        tenant_id: str,
        user_roles: List[str],
        retrieval_mode: str,
        enable_web_search: bool,
        variant: str = "",
        as_of: Optional[str] = None,
    ) -> Tuple[str, Tuple[str, ...], str, bool, str, str]:
        normalized_roles = tuple(sorted({r.strip().lower() for r in user_roles if r and r.strip()}))
        return (tenant_id, normalized_roles, retrieval_mode, bool(enable_web_search), variant, as_of or "")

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
        norm_query = query.strip().lower()

        self._throw_away_old_ones()
        # Fast path: exact normalized string match avoids running a Bi-Encoder forward pass
        with self._lock:
            scoped_entries = [e for e in self._entries if e.cache_key_scope == scope]
            for entry in scoped_entries:
                if entry.query_text.strip().lower() == norm_query:
                    self._hits += 1
                    return {
                        "answer": entry.response_payload["answer"],
                        "tools": list(entry.response_payload.get("tools", [])),
                        "trace": dict(entry.response_payload.get("trace", {})),
                        "cache_similarity": 1.0,
                    }

        if not scoped_entries:
            with self._lock:
                self._misses += 1
            return None

        embedder = ModelRegistry.get_embeddings()
        q_vec = embedder.embed_query(query)

        with self._lock:
            best_entry: Optional[SemanticCacheEntry] = None
            best_sim = -1.0

            for entry in self._entries:
                if entry.cache_key_scope != scope:
                    continue
                if entry.made_by() is not embedder:
                    continue
                sim = _cosine(q_vec, entry.query_vector)
                if sim >= self.similarity_threshold and sim > best_sim:
                    best_sim = sim
                    best_entry = entry

            if best_entry is not None:
                self._hits += 1
                return {
                    "answer": best_entry.response_payload["answer"],
                    "tools": list(best_entry.response_payload.get("tools", [])),
                    "trace": dict(best_entry.response_payload.get("trace", {})),
                    "cache_similarity": round(best_sim, 4),
                }

            self._misses += 1
            return None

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
        q_vec = embedder.embed_query(query)

        with self._lock:
            if arrivals is not None and arrivals != self._arrivals:
                return
            if len(self._entries) >= self.max_entries:
                self._entries.pop(0)
            self._entries.append(
                SemanticCacheEntry(
                    cache_key_scope=scope,
                    query_text=query,
                    query_vector=q_vec,
                    made_by=weakref.ref(embedder),
                    response_payload={
                        "answer": response_payload["answer"],
                        "tools": list(response_payload.get("tools", [])),
                        "trace": dict(response_payload.get("trace", {})),
                    },
                    doc_ids=set(doc_ids),
                )
            )

    def _throw_away_old_ones(self) -> None:
        """A safety net for every reason that nobody thought of."""
        if settings.cache_max_age_hours > 0:
            oldest = time.time() - 3600 * settings.cache_max_age_hours
            with self._lock:
                self._entries = [entry for entry in self._entries if entry.created_at >= oldest]

    def refuse(self) -> None:
        """An answer that must not be kept, for example because the language model was down."""
        with self._lock:
            self._refused += 1

    def invalidate_by_doc_id(self, doc_id: Optional[str]) -> int:
        """Evicts all cached answers that depended on a given doc_id."""
        if not doc_id:
            return 0
        with self._lock:
            before = len(self._entries)
            self._entries = [e for e in self._entries if doc_id not in e.doc_ids]
            return before - len(self._entries)

    def document_arrived(
        self, tenant_id: str, access_roles: Collection[str], passages: List[str], vectors: np.ndarray, embedder: Any
    ) -> int:
        """Clears the answers that these new passages could change. Call it when the search can already find them."""
        readers = {role.strip().lower() for role in access_roles}
        words = [set(tokenize_content_words(passage)) for passage in passages]

        def could_change(entry: SemanticCacheEntry) -> bool:
            tenant, roles, *_ = entry.cache_key_scope
            if tenant != tenant_id or not readers & set(roles):
                return False
            if not entry.doc_ids or entry.made_by() is not embedder:
                return True
            question = np.asarray(entry.query_vector)
            if len(vectors) and (vectors @ question).max() >= RELATED * np.linalg.norm(question):
                return True
            asked = set(tokenize_content_words(entry.query_text))
            return bool(asked) and max(len(asked & held) for held in words) >= SHARED_WORDS * len(asked)

        with self._lock:
            self._arrivals += 1
            before = len(self._entries)
            self._entries = [entry for entry in self._entries if not could_change(entry)]
            return before - len(self._entries)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "cached_entries": len(self._entries),
                "hits": self._hits,
                "misses": self._misses,
                "refused": self._refused,
                "similarity_threshold": self.similarity_threshold,
            }

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0
            self._refused = 0


semantic_cache = SemanticQueryCache()
