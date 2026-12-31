"""Tri-Modal Hybrid Retrieval Engine with Pre-Filtered RBAC:
- Stage 0: Pre-Filtered Multi-Tenant & Role-Based Access Control (prevents recall starvation)
- Stage 1A: Dense Vector Similarity Search (in Milvus, with the rights in the query; in memory if Milvus cannot)
- Stage 1B: Sparse Lexical Search (BM25Okapi over technical/alphanumeric tokens)
- Stage 1C: Entity Knowledge Graph 1-Hop Traversal (GraphRAG)
- Stage 1D: Reciprocal Rank Fusion (RRF, k=60) + Parent-Child Small-to-Big Promotion
- Stage 2: Cross-Encoder Joint Reranking + Calibrated Relevance Gating

Many threads search at the same time. A search takes a snapshot of the index and needs no lock after that. Changes are
made one after the other (`writing`), and the searches only stop while the finished new index is put in place (`_lock`).
The snapshot also holds the embedding model and the collection in Milvus, because vectors of two models cannot be compared.
"""

import math
import re
import threading
import time
from datetime import datetime
from typing import Any, Collection, Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from app.config import settings
from app.models import ChunkRecord, RetrievalMode, RetrievedChunk, point_in_time
from app.observability import otel
from app.resilience.time_budget import HALF, OutOfTime, TimeBudget, within
from app.retrieval import spelling
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.entity_graph import EntityKnowledgeGraph, entity_graph, extract_entities
from app.retrieval.explain import SearchWatch
from app.retrieval.history import DocumentHistory, Identity, NotInMilvus, Passage, identity_of, valid_from
from app.retrieval.milvus_copy import EVERYTHING, SAMPLE, MilvusCopy, Stored, of_length_one, stored_roles
from app.retrieval.model_move import LATE_WINDOW, ModelMove, MoveRefused, Space, vectors_for
from app.retrieval.poisoning import limit_floods
from app.retrieval.postprocessor import context_postprocessor
from app.retrieval.reranker import CrossEncoderReranker, tokenize_content_words
from app.retrieval.semantic_ids import compute_semantic_id, compute_shard_id


class PurePythonBM25Okapi:
    """Zero-dependency BM25Okapi implementation (k1=1.5, b=0.75)."""

    def __init__(self, corpus_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus_tokens = corpus_tokens
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus_tokens)
        self.doc_len = [len(doc) for doc in corpus_tokens]
        self.avgdl = (sum(self.doc_len) / self.corpus_size) if self.corpus_size else 1.0
        self.doc_freqs: List[Dict[str, int]] = []
        self.idf: Dict[str, float] = {}

        df: Dict[str, int] = {}
        for doc in corpus_tokens:
            frequencies: Dict[str, int] = {}
            for token in doc:
                frequencies[token] = frequencies.get(token, 0) + 1
            self.doc_freqs.append(frequencies)
            for token in frequencies:
                df[token] = df.get(token, 0) + 1

        for token, freq in df.items():
            # Robertson-Sparck Jones IDF with smoothing so small corpora never yield negative IDF
            self.idf[token] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

    def get_scores(self, query_tokens: List[str]) -> List[float]:
        scores = [0.0] * self.corpus_size
        for q in query_tokens:
            if q not in self.idf:
                continue
            q_idf = self.idf[q]
            for idx, doc_freq in enumerate(self.doc_freqs):
                tf = doc_freq.get(q, 0)
                if tf == 0:
                    continue
                dl = self.doc_len[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[idx] += q_idf * (tf * (self.k1 + 1.0)) / denom
        return scores


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Computes cosine similarity in [-1.0, 1.0] between two dense vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


Ranking = List[Tuple[str, float]]
SPARE = 3  # the dense search asks for so many times more passages than it needs, to replace copies


class Index(NamedTuple):
    """What the searches read. It is replaced and never changed, so nobody has to wait for anybody."""

    order: List[str]
    bm25: Optional[PurePythonBM25Okapi]
    rows: Dict[str, int]
    vectors: np.ndarray  # one row of length 1 for each passage in `order`
    vocabulary: spelling.Vocabulary


class MemoryView:
    """What one search may see, and the ways to search it. Here everything is in the memory of this process, and the
    vectors are compared in Milvus if it answers. The view of shared.py has the same methods and asks only Milvus."""

    def __init__(
        self, engine: "HybridRetrievalEngine", tenant_id: str, user_roles: Optional[List[str]], semantic_id_prefix: Optional[str]
    ):
        with engine._lock:
            self.index, self.embedder = engine._index, engine._embedder
            stored = engine._stored
            self.records, shards, pruned = engine._authorized_chunk_ids(
                tenant_id, user_roles, semantic_id_prefix=semantic_id_prefix
            )
        self._engine, self._tenant_id = engine, tenant_id
        self._stored = None if semantic_id_prefix else stored  # this way does not ask Milvus for the semantic ids
        self.numbers: Dict[str, Any] = {
            "total_corpus_chunks": len(self.index.order),
            "rbac_authorized_chunks": len(self.records),
            "routed_shards": shards if self.index.order else [],
            "pruned_shards_count": pruned if self.index.order else 0,
        }

    @property
    def empty(self) -> bool:
        return not self.records

    def corrections(self, queries: List[str]) -> Dict[str, str]:
        return self.index.vocabulary.corrections(queries, self.records)

    def corrections_still_right(self, corrections: Dict[str, str]) -> Dict[str, str]:
        unchanged = lambda cid: self._engine.is_unchanged(self.records[cid])  # noqa: E731
        return self.index.vocabulary.still_right(corrections, self.records, unchanged)

    def similar(self, vectors: List[List[float]]) -> Tuple[List[Ranking], str]:
        return self._engine._dense_rankings(self.index, vectors, self.records, self._tenant_id, stored=self._stored)

    def with_words(self, questions: List[List[str]]) -> List[Ranking]:
        if self.index.bm25 is None:
            return []
        found = []
        for words in questions:
            scores = zip(self.index.order, self.index.bm25.get_scores(words))
            ranking = [(cid, float(score)) for cid, score in scores if score > 0.0 and cid in self.records]
            found.append(sorted(ranking, key=lambda hit: hit[1], reverse=True))
        return found

    def linked(self, queries: List[str]) -> Optional[Ranking]:
        return self._engine._graph.score_chunks(
            queries=queries, allowed_chunk_ids=set(self.records), top_k=SPARE * settings.retrieval_top_k_dense
        )

    def gone(self, ids: Iterable[str]) -> Set[str]:
        """Somebody may have erased a document, or changed its rights, while this search was running."""
        with self._engine._lock:
            return {cid for cid in ids if self._engine._chunks_by_id.get(cid) is not self.records[cid]}


class HybridRetrievalEngine:
    """Coordinates Pre-Filtered RBAC, Milvus Dense Search, BM25, Entity Graph, RRF, and Cross-Encoder Reranking."""

    def __init__(self):
        self.writing = threading.RLock()  # always taken before _lock
        self._lock = threading.RLock()
        self._chunks_by_id: Dict[str, ChunkRecord] = {}
        self._shard_index: Dict[str, Set[str]] = {}
        self._semantic_clusters: Dict[str, Set[str]] = {}
        self._dense_vectors: Dict[str, np.ndarray] = {}
        self._words: Dict[str, List[str]] = {}
        self._index = self._index_of([])
        self._reranker = CrossEncoderReranker(relevance_threshold=settings.relevance_threshold)
        self._stored = MilvusCopy()
        self._embedder: Any = None  # the model that made the vectors in the memory
        self.other: Optional[Space] = None  # the vectors of a second model during a move, see model_move.py
        self._loaded_from: Optional[MilvusCopy] = None
        self._funnels = threading.local()
        self._history = DocumentHistory()
        self._graph = entity_graph
        self._moment: Optional[float] = None  # set in an engine of the past, see _as_it_was

    def get_last_funnel(self) -> Dict[str, Any]:
        """The candidates and the times of the last retrieve() in this thread. Other threads may serve other tenants."""
        return dict(getattr(self._funnels, "last", {}))

    def add_chunks(
        self,
        chunks: List[ChunkRecord],
        document_context_text: Optional[str] = None,
        late_chunking_alpha: float = 0.25,
    ) -> Tuple[int, int]:
        """Idempotently indexes chunks into the local registry, BM25, Entity Graph, and Milvus.

        When document_context_text is supplied (Perplexity-style Late Chunking), each chunk's dense vector
        is blended with the full-document contextual embedding and re-normalized.
        """
        if not chunks:
            return 0, 0

        with self.writing:
            self._load_stored_copy()
            known = self._readers_of([chk.chunk_id for chk in chunks])
            for chk in chunks:
                if chk.chunk_id in known and set(known[chk.chunk_id]) != set(chk.access_roles):
                    raise ValueError("This document exists already with other readers. Erase it before you add it again.")
            # A document can repeat a text, and such passages have the same id
            new_chunks = list({chk.chunk_id: chk for chk in chunks if chk.chunk_id not in known}.values())
            skipped = len(chunks) - len(new_chunks)
            if not new_chunks:
                return 0, skipped

            embedder = self._embedder = ModelRegistry.get_embeddings()
            texts = [c.content for c in new_chunks]
            vectors = embedder.embed_documents(texts)

            if document_context_text and document_context_text.strip():
                doc_window = document_context_text.strip()[:LATE_WINDOW]
                doc_vec = embedder.embed_documents([doc_window])[0]
                alpha = max(0.05, min(0.5, float(late_chunking_alpha)))
                blended_vectors: List[List[float]] = []
                for chk, vec in zip(new_chunks, vectors):
                    raw_blend = [(1.0 - alpha) * c_v + alpha * d_v for c_v, d_v in zip(vec, doc_vec)]
                    norm = math.sqrt(sum(v * v for v in raw_blend)) or 1.0
                    blended_vectors.append([v / norm for v in raw_blend])
                    chk.metadata["late_chunking_applied"] = True
                    chk.metadata["late_chunking_alpha"] = alpha
                vectors = blended_vectors

            self._keep(list(zip(new_chunks, vectors)))
            return len(new_chunks), skipped

    def _readers_of(self, chunk_ids: List[str]) -> Dict[str, List[str]]:
        """The roles of those passages that are already there."""
        return {cid: self._chunks_by_id[cid].access_roles for cid in chunk_ids if cid in self._chunks_by_id}

    def _keep(self, stored: List[Stored]) -> None:
        self._stored.save(stored)  # first, so that no search asks Milvus for a passage that it does not have yet
        self._take_in(stored)

    def _index_of(self, order: List[str]) -> Index:
        if not order:
            return Index([], None, {}, np.empty((0, 0), dtype=np.float32), spelling.Vocabulary([], []))
        words = [self._words[cid] for cid in order]
        return Index(
            order,
            PurePythonBM25Okapi(words),
            {cid: row for row, cid in enumerate(order)},
            np.stack([self._dense_vectors[cid] for cid in order]),
            spelling.Vocabulary(order, words),
        )

    def _take_in(self, stored: List[Stored]) -> None:
        """Prepares everything first, because the searches wait for the last step."""
        for chk, vec in stored:
            chk.entities = entity_graph.add_chunk(chk.chunk_id, chk.parent_content)
            chk.semantic_id = compute_semantic_id(f"{chk.title} {chk.content}", vec, chk.entities)
            chk.shard_id = compute_shard_id(chk.tenant_id, chk.doc_id)
            self._words[chk.chunk_id] = tokenize_content_words(chk.content)
            self._dense_vectors[chk.chunk_id] = np.asarray(of_length_one(vec), dtype=np.float32)
        index = self._index_of(self._index.order + [chk.chunk_id for chk, _ in stored])
        with self._lock:
            for chk, _ in stored:
                self._chunks_by_id[chk.chunk_id] = chk
                self._shard_index.setdefault(chk.shard_id, set()).add(chk.chunk_id)
                self._semantic_clusters.setdefault(chk.semantic_id, set()).add(chk.chunk_id)
            self._index = index

    def _load_stored_copy(self, wait: bool = True) -> None:
        """Every public method that looks at the documents calls this first, so none of them misses a stored one.

        A search does not wait if somebody else is adding a document. Only the first load after a start stops all.
        """
        first = self._loaded_from is not self._stored
        if not (first or self._stored.behind) or not self.writing.acquire(blocking=wait or first):
            return
        try:
            if not self._stored.loaded and (model := self._stored.model_in_use()):
                self._start_with(model)
            stored = [one for one in self._stored.catch_up() if one[0].chunk_id not in self._chunks_by_id]
            if stored:
                stored = self._with_vectors_of_this_model(stored)
                self._take_in(stored)
                self._clear_outdated_answers(stored)
            self._loaded_from = self._stored
        finally:
            self.writing.release()

    def _clear_outdated_answers(self, stored: List[Stored]) -> None:
        """Milvus came back after the start, so answers from before may say that nothing was found."""
        from app.retrieval.semantic_cache import semantic_cache

        groups: Dict[Tuple[str, Tuple[str, ...]], List[Stored]] = {}
        for one in stored:
            groups.setdefault((one[0].tenant_id, tuple(one[0].access_roles)), []).append(one)
        for (tenant_id, roles), group in groups.items():
            vectors = np.asarray([of_length_one(vector) for _, vector in group])
            semantic_cache.document_arrived(tenant_id, roles, [chunk.content for chunk, _ in group], vectors, self._embedder)

    @property
    def documents_missing(self) -> bool:
        return self._stored.missing

    def state_of_milvus(self) -> Dict[str, float]:
        return self._stored.state()

    def _with_vectors_of_this_model(self, stored: List[Stored]) -> List[Stored]:
        """Somebody may have changed the embedding model. A sample shows it, and then all vectors are made again."""
        embedder = self._embedder = ModelRegistry.get_embeddings()
        sample = stored[:: max(1, len(stored) // SAMPLE)][:SAMPLE]
        fresh = embedder.embed_documents([chunk.content for chunk, _ in sample])
        if all(
            # late chunking mixes the vector of the whole document into each passage
            cosine_similarity(new, old) > (0.7 if chunk.metadata.get("late_chunking_applied") else 0.99)
            for new, (chunk, old) in zip(fresh, sample)
        ):
            return stored
        chunks = [chunk for chunk, _ in stored]
        renewed = list(zip(chunks, embedder.embed_documents([chunk.content for chunk in chunks])))
        if len(fresh[0]) == len(stored[0][1]) and self._stored.model in ("", ModelRegistry.embedding_model()):
            self._stored.save(renewed)
        else:
            self._stored.refuse_vectors()
        return renewed

    # --- a move to another embedding model, see model_move.py ---

    def open_space(self, model: str, embedder: Any) -> None:
        self._load_stored_copy()
        with self.writing:
            self.other = Space(model, embedder, self._stored.for_model(model))

    def missing_in(self, space: Space) -> List[ChunkRecord]:
        """The passages without a vector of this model, also those of old versions."""
        with self._lock:
            records = [self._chunks_by_id[cid] for cid in self._index.order]
            records += [one.record for old in self._history.versions for one in old.passages]
        return [record for record in records if record.chunk_id not in space.vectors]

    def beginnings(self, chunks: Iterable[ChunkRecord]) -> Dict[str, str]:
        """About the first 2500 letters of the documents with late chunking. Their whole text is not kept, so this puts
        the passages together again."""
        wanted = {chunk.doc_id for chunk in chunks if chunk.metadata.get("late_chunking_applied")}
        if not wanted:
            return {}
        texts: Dict[str, Dict[str, None]] = {doc_id: {} for doc_id in wanted}
        with self._lock:
            old = [one.record for version in self._history.versions for one in version.passages]
            for chunk in [*(self._chunks_by_id[cid] for cid in self._index.order), *old]:
                if chunk.doc_id in wanted:
                    texts[chunk.doc_id][chunk.parent_content] = None
        return {doc_id: "\n\n".join(parts)[:LATE_WINDOW] for doc_id, parts in texts.items()}

    def keep_in(self, space: Space, chunks: List[ChunkRecord], vectors: List[np.ndarray]) -> None:
        """Without the passages that somebody has erased since the model began to read them."""
        with self.writing:
            if self.other is not space:
                return
            old = {one.record.chunk_id for version in self._history.versions for one in version.passages}
            made = [(chunk, vector) for chunk, vector in zip(chunks, vectors)]
            current = [(chunk, vector) for chunk, vector in made if chunk.chunk_id in self._chunks_by_id]
            space.stored.save([(chunk, vector.tolist()) for chunk, vector in current])
            space.vectors.update({chunk.chunk_id: vector for chunk, vector in current})
            space.vectors.update({chunk.chunk_id: vector for chunk, vector in made if chunk.chunk_id in old})

    def change_model(self) -> None:
        """Puts the other model in the place of the current one. The caller holds `writing`, and no vector is missing."""
        new = self.other
        if self._stored.loaded and not new.stored.use_this():
            raise MoveRefused("Milvus does not answer or lacks a passage of the other model. Try again later.")
        self.other = self._put_in_place(new)

    def _put_in_place(self, new: Space) -> Space:
        """Everything is prepared first. A search sees either all of the old model or all of the new one."""
        order = self._index.order
        index = self._index._replace(vectors=np.stack([new.vectors[cid] for cid in order])) if order else self._index
        clusters: Dict[str, Set[str]] = {}
        names = {}
        for cid in order:
            chk = self._chunks_by_id[cid]
            names[cid] = compute_semantic_id(f"{chk.title} {chk.content}", new.vectors[cid].tolist(), chk.entities)
            clusters.setdefault(names[cid], set()).add(cid)
        old = Space(ModelRegistry.embedding_model(), self._embedder, self._stored, self._dense_vectors)
        versions = []
        for version in self._history.versions:
            old.vectors.update({one.record.chunk_id: one.vector for one in version.passages})
            passages = tuple(one._replace(vector=new.vectors[one.record.chunk_id]) for one in version.passages)
            versions.append(version._replace(passages=passages))
        with self._lock:
            self._index, self._dense_vectors, self._embedder = index, new.vectors, new.embedder
            self._stored, self._loaded_from = new.stored, new.stored
            self._history.versions, self._semantic_clusters = tuple(versions), clusters
            for cid, name in names.items():
                self._chunks_by_id[cid].semantic_id = name
            ModelRegistry.use_embeddings(new.model, new.embedder)
        return old

    def _start_with(self, model: str) -> None:
        """After a restart, Milvus says which model made its vectors. EMBEDDING_MODEL may still name the one before."""
        if model == ModelRegistry.embedding_model():
            return
        try:
            space = Space(model, ModelRegistry.load_embeddings(model), self._stored)
        except Exception as error:  # the memory then makes new vectors with the other model
            print(f"[HybridRetrievalEngine] The passages were moved to {model}, which does not load: {error}")
            return
        print(f"[HybridRetrievalEngine] The passages were moved to {model}, so this model is used.")
        chunks = [self._chunks_by_id[cid] for cid in self._index.order]  # added while Milvus did not answer
        if chunks:
            made = vectors_for(chunks, self.beginnings(chunks), space.embedder)
            space.vectors.update({chunk.chunk_id: vector for chunk, vector in zip(chunks, made)})
            self._stored.save([(chunk, vector.tolist()) for chunk, vector in zip(chunks, made)])
        self._put_in_place(space)
        self.other = None  # a move that began without Milvus

    @staticmethod
    def _similar_in_memory(index: Index, vector: List[float], ids: Collection[str], limit: int) -> Dict[str, float]:
        rows = np.sort(np.fromiter((index.rows[cid] for cid in ids), dtype=np.int64, count=len(ids)))
        # Rounded, because equal passages in different rows can differ in the last digit
        similar = np.round(index.vectors[rows] @ np.asarray(of_length_one(vector), dtype=np.float32), 6)
        return {index.order[rows[best]]: float(similar[best]) for best in np.argsort(-similar, kind="stable")[:limit]}

    def _dense_rankings(
        self,
        index: Index,
        vectors: List[List[float]],
        authorized: Dict[str, ChunkRecord],
        tenant_id: str,
        stored: Optional[MilvusCopy],
    ) -> Tuple[List[Ranking], str]:
        """For each vector the most similar passages, and where they were searched. `stored`: None if Milvus cannot filter."""
        limit, found = SPARE * settings.retrieval_top_k_dense, None
        extra = authorized.keys() & stored.not_stored if stored else set()  # Milvus does not have these
        if stored:
            roles = {stored_roles(chk) for chk in authorized.values()}
            found = stored.search(vectors, tenant_id, roles, authorized.keys() - extra, limit)
        where = "memory" if found is None else "milvus"
        if found is None:
            found = [self._similar_in_memory(index, vector, authorized, limit) for vector in vectors]
        elif extra:
            found = [
                {**hits, **self._similar_in_memory(index, vector, extra, limit)} for vector, hits in zip(vectors, found)
            ]
        return [sorted(hits.items(), key=lambda hit: hit[1], reverse=True)[:limit] for hits in found], where

    @staticmethod
    def _best(ranking: Ranking, authorized: Dict[str, ChunkRecord], limit: int) -> Ranking:
        """The first ones, with at most two near-copies of the same text. Otherwise one person could fill all places."""
        return limit_floods(ranking, text_of=lambda hit: authorized[hit[0]].content, limit=limit)

    def _authorized_chunk_ids(
        self,
        tenant_id: str,
        user_roles: Optional[List[str]],
        semantic_id_prefix: Optional[str] = None,
    ) -> Tuple[Dict[str, ChunkRecord], List[str], int]:
        """Stage 0 Pre-Filter + Airbnb Tenant Shard Routing + Optional Spotify Semantic ID Filter."""
        if user_roles is None:
            caller_roles = {"public", "engineering", "compliance"}
        else:
            caller_roles = {r.strip().lower() for r in user_roles if r and r.strip()}

        # Route strictly to shards belonging to tenant_id (pruning foreign tenant shards)
        tenant_prefix = f"shard_{tenant_id.strip().lower().replace('-', '_')}_"
        routed_shards = sorted(s for s in self._shard_index if s.startswith(tenant_prefix) and self._shard_index[s])
        total_nonempty_shards = sum(1 for s in self._shard_index.values() if s)
        pruned_shards_count = max(0, total_nonempty_shards - len(routed_shards))

        candidate_cids: Set[str] = set()
        if routed_shards:
            for shard_name in routed_shards:
                candidate_cids.update(self._shard_index[shard_name])
        else:
            candidate_cids = {cid for cid, chk in self._chunks_by_id.items() if chk.tenant_id == tenant_id}

        prefix_clean = (semantic_id_prefix or "").strip().lower()
        authorized: Dict[str, ChunkRecord] = {}
        for cid in candidate_cids:
            chk = self._chunks_by_id.get(cid)
            if chk is None or chk.tenant_id != tenant_id:
                continue
            if prefix_clean and not chk.semantic_id.lower().startswith(prefix_clean):
                continue
            chunk_roles = {r.strip().lower() for r in chk.access_roles}
            if chunk_roles & caller_roles:
                authorized[cid] = chk
        return authorized, routed_shards, pruned_shards_count

    def _view(self, tenant_id: str, user_roles: Optional[List[str]], semantic_id_prefix: Optional[str]) -> Any:
        return MemoryView(self, tenant_id, user_roles, semantic_id_prefix)

    @otel.span("retrieval")
    def retrieve(
        self,
        queries: List[str],
        mode: RetrievalMode = "hybrid_graph_rerank",
        top_k: int = settings.rerank_top_k,
        promote_parents: bool = True,
        tenant_id: str = "default",
        user_roles: Optional[List[str]] = None,
        dense_weight: float = settings.dense_weight,
        sparse_weight: float = settings.sparse_weight,
        graph_weight: float = 0.85,
        semantic_id_prefix: Optional[str] = None,
        watch: Optional[SearchWatch] = None,
        as_of: Optional[str] = None,
        budget: Optional[TimeBudget] = None,
    ) -> List[RetrievedChunk]:
        """Executes pre-filtered RBAC + Tenant Shard Routing + Tri-Modal retrieval + RRF + Reranking.

        `watch` writes down every step for an explanation. It changes nothing in the result.
        `as_of` searches the documents as they were at that time, see history.py.
        With a `budget`, a slow reranker is given up, and the passages keep the order of the first search.
        """
        otel.note(gen_ai__retrieval__top_k=top_k)
        self._funnels.last = {}
        self._load_stored_copy(wait=False)
        if as_of is not None:
            return self._retrieve_as_of(
                point_in_time(as_of), queries, tenant_id, user_roles, mode=mode, top_k=top_k,
                promote_parents=promote_parents, dense_weight=dense_weight, sparse_weight=sparse_weight,
                graph_weight=graph_weight, semantic_id_prefix=semantic_id_prefix, watch=watch, budget=budget,
            )  # fmt: skip
        substage_latencies: Dict[str, float] = {}
        t_rbac = time.perf_counter()
        view = self._view(tenant_id, user_roles, semantic_id_prefix)
        if watch is not None:
            watch.authorized = view.records
        substage_latencies["rbac_prefilter_ms"] = round((time.perf_counter() - t_rbac) * 1000.0, 3)
        if view.empty:
            self._funnels.last = {
                **view.numbers,
                "dense_candidates_count": 0,
                "sparse_candidates_count": 0,
                "graph_candidates_count": 0,
                "rrf_fused_pool_count": 0,
                "parent_promoted_count": 0,
                "reranked_pool_count": 0,
                "crag_relevant_count": 0,
                "returned_count": 0,
                "pruned_chunks": [],
                "spelling_corrections": {},
                "substage_latencies_ms": substage_latencies if view.numbers["total_corpus_chunks"] else {},
            }
            return []

        clean_queries = [q.strip() for q in queries if q and q.strip()]
        if not clean_queries:
            return []
        primary_query = clean_queries[0]

        corrections: Dict[str, str] = {}
        if settings.correct_typos:
            t_spelling = time.perf_counter()
            corrections = view.corrections(clean_queries)
            if corrections:
                clean_queries, primary_query = spelling.with_corrections(clean_queries, corrections)
            substage_latencies["spelling_ms"] = round((time.perf_counter() - t_spelling) * 1000.0, 3)

        query_terms_set = set(tokenize_content_words(" ".join(clean_queries)))
        query_entities_set = set()
        for q in clean_queries:
            query_entities_set.update(extract_entities(q))
            for tok in tokenize_content_words(q):
                if "_" in tok or "-" in tok:
                    query_entities_set.add(tok)

        # 1. Dense Bi-Encoder Rankings (Pre-Filtered to the authorized passages, guarded by Milvus Bulkhead & Chaos)
        t_dense = time.perf_counter()
        dense_ranks_per_chunk: Dict[str, int] = {}
        dense_scores_per_chunk: Dict[str, float] = {}
        dense_search_in = None
        if mode in ("dense", "hybrid_rrf", "hybrid_rerank", "hybrid_graph_rerank"):
            from app.resilience import bulkhead_registry, chaos_controller

            try:
                # Not in the slot: the searches wait for each other here, and a slot is lost after 0.2 s
                vectors = [(view.embedder or ModelRegistry.get_embeddings()).embed_query(q) for q in clean_queries]
                with bulkhead_registry.get("milvus_vector").slot(timeout_sec=0.2):
                    chaos_controller.maybe_inject("milvus")
                    rankings, dense_search_in = view.similar(vectors)
                for ranking in rankings:
                    best = self._best(ranking, view.records, settings.retrieval_top_k_dense)
                    if watch is not None:
                        watch.saw("dense", ranking, best, settings.retrieval_top_k_dense)
                    for rank_idx, (cid, sim) in enumerate(best, start=1):
                        if cid not in dense_ranks_per_chunk or rank_idx < dense_ranks_per_chunk[cid]:
                            dense_ranks_per_chunk[cid] = rank_idx
                        if cid not in dense_scores_per_chunk or sim > dense_scores_per_chunk[cid]:
                            dense_scores_per_chunk[cid] = sim
            except Exception as exc:
                print(f"[HybridRetrievalEngine] Dense/Milvus tier degraded gracefully: {exc}")
        substage_latencies["dense_search_ms"] = round((time.perf_counter() - t_dense) * 1000.0, 3)

        # 2. Sparse BM25 Rankings (Pre-Filtered to the authorized passages)
        t_bm25 = time.perf_counter()
        sparse_ranks_per_chunk: Dict[str, int] = {}
        sparse_scores_per_chunk: Dict[str, float] = {}
        if mode in ("sparse", "hybrid_rrf", "hybrid_rerank", "hybrid_graph_rerank"):
            for ranking in view.with_words([tokenize_content_words(q) for q in clean_queries]):
                best = self._best(ranking, view.records, settings.retrieval_top_k_sparse)
                if watch is not None:
                    watch.saw("bm25", ranking, best, settings.retrieval_top_k_sparse)
                for rank_idx, (cid, b_score) in enumerate(best, start=1):
                    if cid not in sparse_ranks_per_chunk or rank_idx < sparse_ranks_per_chunk[cid]:
                        sparse_ranks_per_chunk[cid] = rank_idx
                    if cid not in sparse_scores_per_chunk or b_score > sparse_scores_per_chunk[cid]:
                        sparse_scores_per_chunk[cid] = b_score
        substage_latencies["bm25_search_ms"] = round((time.perf_counter() - t_bm25) * 1000.0, 3)

        # 3. Entity Knowledge Graph 1-Hop Expansion (for Tri-Modal GraphRAG)
        t_graph = time.perf_counter()
        graph_ranks_per_chunk: Dict[str, int] = {}
        graph_scores_per_chunk: Dict[str, float] = {}
        graph_hits = view.linked(clean_queries) if mode == "hybrid_graph_rerank" else None
        if graph_hits is not None:
            best = self._best(graph_hits, view.records, settings.retrieval_top_k_dense)
            if watch is not None:
                watch.saw("graph", graph_hits, best, settings.retrieval_top_k_dense)
            for rank_idx, (cid, g_score) in enumerate(best, start=1):
                graph_ranks_per_chunk[cid] = rank_idx
                graph_scores_per_chunk[cid] = g_score
        substage_latencies["entity_graph_ms"] = round((time.perf_counter() - t_graph) * 1000.0, 3)

        # 4. Reciprocal Rank Fusion (RRF)
        t_rrf = time.perf_counter()
        candidate_ids = (
            set(dense_ranks_per_chunk.keys())
            | set(sparse_ranks_per_chunk.keys())
            | set(graph_ranks_per_chunk.keys())
        )
        if not candidate_ids and mode == "sparse":
            candidate_ids = set(list(view.records)[:top_k])

        candidates: List[RetrievedChunk] = []
        rrf_k = settings.rrf_k
        for cid in candidate_ids:
            record = view.records[cid]
            d_rank = dense_ranks_per_chunk.get(cid)
            d_score = dense_scores_per_chunk.get(cid)
            s_rank = sparse_ranks_per_chunk.get(cid)
            s_score = sparse_scores_per_chunk.get(cid)
            g_rank = graph_ranks_per_chunk.get(cid)
            g_score = graph_scores_per_chunk.get(cid)

            d_rrf = (dense_weight / (rrf_k + d_rank)) if (d_rank is not None and mode != "sparse") else 0.0
            s_rrf = (sparse_weight / (rrf_k + s_rank)) if (s_rank is not None and mode != "dense") else 0.0
            g_rrf = (graph_weight / (rrf_k + g_rank)) if (g_rank is not None and mode == "hybrid_graph_rerank") else 0.0

            # Without a bonus for new documents or high version numbers: evals/reports/bonuses-dev.md
            rrf_val = d_rrf + s_rrf + g_rrf

            initial_prob = 0.0
            if d_score is not None and s_score is not None:
                initial_prob = min(0.95, max(0.0, 0.5 * d_score + 0.5 * min(1.0, s_score / 8.0)))
            elif d_score is not None:
                initial_prob = max(0.0, min(0.95, d_score))
            elif s_score is not None:
                initial_prob = max(0.0, min(0.95, s_score / 8.0))

            chunk_terms = set(tokenize_content_words(record.parent_content))
            matched_terms = sorted(query_terms_set & chunk_terms)
            chunk_entities = set(record.entities or extract_entities(record.parent_content))
            matched_entities = sorted(query_entities_set & chunk_entities)

            candidates.append(
                RetrievedChunk(
                    chunk_id=record.chunk_id,
                    doc_id=record.doc_id,
                    parent_id=record.parent_id,
                    title=record.title,
                    source=record.source,
                    section=record.section,
                    tenant_id=record.tenant_id,
                    access_roles=list(record.access_roles),
                    content=record.content,
                    parent_content=record.parent_content if promote_parents else record.content,
                    dense_rank=d_rank,
                    dense_score=round(d_score, 4) if d_score is not None else None,
                    sparse_rank=s_rank,
                    sparse_score=round(s_score, 4) if s_score is not None else None,
                    graph_rank=g_rank,
                    graph_score=round(g_score, 4) if g_score is not None else None,
                    rrf_score=round(rrf_val, 6),
                    calibrated_prob=round(initial_prob, 4),
                    is_relevant=initial_prob >= settings.relevance_threshold,
                    matched_terms=matched_terms,
                    matched_entities=matched_entities,
                    rrf_breakdown={
                        "dense": round(d_rrf, 6),
                        "sparse": round(s_rrf, 6),
                        "graph": round(g_rrf, 6),
                    },
                    semantic_id=record.semantic_id,
                    shard_id=record.shard_id,
                )
            )

        raw_candidates_count = len(candidates)
        candidates.sort(
            key=lambda c: (c.rrf_score, c.dense_score or 0.0, c.sparse_score or 0.0),
            reverse=True,
        )

        if watch is not None:
            watch.fused = list(candidates)

        # 5. Small-to-Big Parent Deduplication
        if promote_parents:
            deduped_by_parent: Dict[str, RetrievedChunk] = {}
            for cand in candidates:
                pid = cand.parent_id or cand.chunk_id
                if pid not in deduped_by_parent:
                    deduped_by_parent[pid] = cand
                else:
                    existing = deduped_by_parent[pid]
                    existing.rrf_score = round(existing.rrf_score + 0.15 * cand.rrf_score, 6)
            candidates = list(deduped_by_parent.values())
            candidates.sort(
                key=lambda c: (c.rrf_score, c.dense_score or 0.0, c.sparse_score or 0.0),
                reverse=True,
            )
        deduped_candidates_count = len(candidates)
        if watch is not None:
            watch.merged, watch.threshold = list(candidates), settings.relevance_threshold
        substage_latencies["rrf_and_parent_promotion_ms"] = round((time.perf_counter() - t_rrf) * 1000.0, 3)

        # 6. Stage 2: Cross-Encoder Reranking + Negation Adjustment
        t_rerank, reranker_given_up = time.perf_counter(), False
        pruned_chunks: List[Dict[str, Any]] = []
        if mode in ("hybrid_rerank", "hybrid_graph_rerank"):
            pool_limit = max(top_k * 3, 12)
            pool = limit_floods(candidates, text_of=lambda c: c.content, limit=pool_limit)
            # It writes into the passages. If it is given up, it must not go on with those of the answer.
            own = pool if budget is None else [c.model_copy() for c in pool]
            try:
                ranked = within(
                    budget, "reranker", lambda: self._reranker.rerank(primary_query, own, top_k=len(own)), share=HALF
                )
            except OutOfTime:
                ranked, reranker_given_up = pool, True
            if watch is not None:
                watch.pool, watch.pool_limit, watch.threshold = pool, pool_limit, self._reranker.relevance_threshold
                watch.reranked = [(c.chunk_id, c.calibrated_prob) for c in ranked]
            reranked = ranked[: top_k * 2]
            reranked = context_postprocessor.apply_negation_adjustment(primary_query, reranked)
            # Similar passages are limited before the reranker (poisoning.py). Doing it here again hid the evidence when it
            # was in the second version of a document, see evals/reports/last-step.md
            final_chunks = reranked[:top_k]
            selected_ids = {c.chunk_id for c in final_chunks}
            for cand in reranked:
                if not cand.is_relevant:
                    pruned_chunks.append(
                        {
                            "chunk_id": cand.chunk_id,
                            "title": cand.title,
                            "calibrated_prob": cand.calibrated_prob,
                            "reason": "crag_below_threshold",
                        }
                    )
                elif cand.chunk_id not in selected_ids:
                    pruned_chunks.append(
                        {
                            "chunk_id": cand.chunk_id,
                            "title": cand.title,
                            "calibrated_prob": cand.calibrated_prob,
                            "reason": "others_were_better",
                        }
                    )
        else:
            pool = candidates
            final_chunks = candidates[:top_k]
            for cand in final_chunks:
                if not cand.is_relevant:
                    pruned_chunks.append(
                        {
                            "chunk_id": cand.chunk_id,
                            "title": cand.title,
                            "calibrated_prob": cand.calibrated_prob,
                            "reason": "below_threshold",
                        }
                    )
        substage_latencies["cross_encoder_ms"] = round((time.perf_counter() - t_rerank) * 1000.0, 3)

        gone = view.gone(candidate_ids)
        final_chunks = [c for c in final_chunks if c.chunk_id not in gone]
        pruned_chunks = [c for c in pruned_chunks if c["chunk_id"] not in gone]
        corrections = view.corrections_still_right(corrections) if corrections else {}
        if watch is not None:
            watch.corrections = corrections

        self._funnels.last = {
            **view.numbers,
            "semantic_clusters_hit": sorted({c.semantic_id for c in final_chunks if c.semantic_id}),
            "dense_candidates_count": len(dense_ranks_per_chunk),
            "dense_search_in": dense_search_in,
            "sparse_candidates_count": len(sparse_ranks_per_chunk),
            "graph_candidates_count": len(graph_ranks_per_chunk),
            "rrf_fused_pool_count": raw_candidates_count,
            "parent_promoted_count": deduped_candidates_count,
            "reranked_pool_count": len(pool),
            "reranker_given_up": reranker_given_up,
            "crag_relevant_count": sum(1 for c in final_chunks if c.is_relevant),
            "returned_count": len(final_chunks),
            "pruned_chunks": pruned_chunks[:5],
            "spelling_corrections": self._corrections_to_keep(corrections, final_chunks),
            "substage_latencies_ms": substage_latencies,
        }

        return final_chunks

    def _as_it_was(self, as_of: str, tenant_id: str, user_roles: Optional[List[str]]) -> "HybridRetrievalEngine":
        """An engine of its own with the passages of that time. It has no index yet, see _retrieve_as_of.

        An old version is only in it if the caller may read the current one. The search then also checks the readers
        that the old version had itself.
        """
        past = HybridRetrievalEngine()
        past._graph, past._stored, past._reranker = EntityKnowledgeGraph(), NotInMilvus(), self._reranker
        past._loaded_from, past._moment = past._stored, datetime.fromisoformat(as_of).timestamp()
        with self._lock:
            index, records, past._embedder = self._index, dict(self._chunks_by_id), self._embedder
            allowed = self._authorized_chunk_ids(tenant_id, user_roles)[0]
            forbidden = {identity_of(chk) for cid, chk in records.items() if cid not in allowed}
            old = self._history.at(past._moment, {identity_of(chk) for chk in allowed.values()} - forbidden)
        words = index.bm25.corpus_tokens if index.bm25 else []
        current = [Passage(records[cid], index.vectors[row], words[row]) for row, cid in enumerate(index.order)]
        for chk, vector, its_words in [one for one in current if valid_from(one.record) <= past._moment] + old:
            if chk.chunk_id not in past._chunks_by_id:
                past._chunks_by_id[chk.chunk_id] = chk
                past._shard_index.setdefault(chk.shard_id, set()).add(chk.chunk_id)
                past._dense_vectors[chk.chunk_id], past._words[chk.chunk_id] = vector, its_words
        return past

    def _retrieve_as_of(
        self, as_of: str, queries: List[str], tenant_id: str, user_roles: Optional[List[str]], **options: Any
    ) -> List[RetrievedChunk]:
        """The index of that time is built for this one question, so this is slower than a normal search."""
        past = self._as_it_was(as_of, tenant_id, user_roles)
        past._index = past._index_of(list(past._chunks_by_id))
        for chk in past._chunks_by_id.values():
            past._graph.add_chunk(chk.chunk_id, chk.parent_content, chk.entities)
        found = past.retrieve(queries, tenant_id=tenant_id, user_roles=user_roles, **options)
        funnel = past.get_last_funnel()
        pruned = funnel.get("pruned_chunks", [])
        shown = [chunk.chunk_id for chunk in found] + [one["chunk_id"] for one in pruned]
        gone = self.missing(shown, as_of, tenant_id, user_roles)  # a document can change during the search
        pruned = [one for one in pruned if one["chunk_id"] not in gone]
        found = [chunk for chunk in found if chunk.chunk_id not in gone]
        self._funnels.last = {
            **funnel,
            "pruned_chunks": pruned,
            "spelling_corrections": self._corrections_to_keep(funnel.get("spelling_corrections", {}), found),
            "as_of": as_of,
            "history_since": self._history.since,
        }
        return found

    def _identities(self, doc_id: str) -> Set[Identity]:
        with self._lock:
            found = {identity_of(chk) for chk in self._chunks_by_id.values() if chk.doc_id == doc_id}
        return {identity for identity in found if identity}

    def vectors_of(self, chunk_ids: Iterable[str]) -> Tuple[np.ndarray, Any]:
        """Their vectors, each of length 1, and the model that made them. Without those that somebody erased by now."""
        with self.writing:  # so that no move to another model comes in between
            found = [self._dense_vectors[cid] for cid in chunk_ids if cid in self._dense_vectors]
            return (np.stack(found) if found else np.empty((0, 0))), self._embedder

    def all_document_ids(self) -> List[str]:
        """Of all tenants, also of old versions."""
        self._load_stored_copy()
        with self._lock:
            current = {chk.doc_id for chk in self._chunks_by_id.values()}
            return sorted(current | {old.doc_id for old in self._history.versions})

    def updated_at(self, chunk_id: str) -> Optional[float]:
        """The date of its document. None without a date, or if the passage is gone by now."""
        with self._lock:
            chunk = self._chunks_by_id.get(chunk_id)
            date = chunk.metadata.get("updated_at") if chunk else None
            return float(date) if isinstance(date, (int, float)) else None

    def versions_of(self, doc_id: str) -> List[str]:
        """This document, and the ids of its old versions."""
        return sorted({doc_id, *(old.doc_id for old in self._history.related(doc_id, self._identities(doc_id)))})

    def current_version_of(self, doc_id: str) -> Optional[str]:
        """The document that took the place of this old version. None if `doc_id` is not an old version."""
        with self._lock:
            identities = {old.identity for old in self._history.versions if old.doc_id == doc_id}
            if not identities or any(chk.doc_id == doc_id for chk in self._chunks_by_id.values()):
                return None
            return next((chk.doc_id for chk in self._chunks_by_id.values() if identity_of(chk) in identities), None)
    @staticmethod
    def _corrections_to_keep(corrections: Dict[str, str], found: List[RetrievedChunk]) -> Dict[str, Optional[str]]:
        """Traces keep this, and an erasure only finds them by the documents of their passages. So a word that stands in
        none of these passages is left out (None)."""
        words = {word for chunk in found for word in re.findall(r"[a-z]+", chunk.content.lower())}
        return {typed: word if word in words else None for typed, word in corrections.items()}

    def find_doc_ids_by_external_id(self, external_id: str, tenant_id: str = "default") -> List[str]:
        """Finds all active doc_ids matching a CDC external_id within a tenant namespace.

        If only old versions are left, it returns those, so that the source can still delete them.
        """
        self._load_stored_copy()
        with self._lock:
            active = {
                chk.doc_id
                for chk in self._chunks_by_id.values()
                if chk.tenant_id == tenant_id and chk.metadata.get("external_id") == external_id
            }
            return sorted(active or {old.doc_id for old in self._history.related("", [(tenant_id, external_id)])})

    def newest_version(self, doc_ids: Collection[str]) -> int:
        """The highest version number that a source gave to one of these documents. 0 without any."""
        with self._lock:
            numbers = [chk.metadata.get("source_version") for chk in self._chunks_by_id.values() if chk.doc_id in doc_ids]
        return max((number for number in numbers if isinstance(number, int)), default=0)

    def delete_by_doc_id(self, doc_id: str) -> int:
        """GDPR Article 17 Surgical Erasure: removes all chunks of doc_id across Dense, BM25, Entity Graph, and Milvus."""
        return self.erase_document(doc_id)[0]

    def missing(
        self,
        chunk_ids: Iterable[str],
        as_of: Optional[str] = None,
        tenant_id: str = "default",
        user_roles: Optional[List[str]] = None,
    ) -> List[str]:
        """The passages that are no longer there. With `as_of`: that this reader no longer finds for that time."""
        if as_of is not None:
            past = self._as_it_was(as_of, tenant_id, user_roles)
            visible = past._authorized_chunk_ids(tenant_id, user_roles)[0]
            return [chunk_id for chunk_id in chunk_ids if chunk_id not in visible]
        with self._lock:
            return [chunk_id for chunk_id in chunk_ids if chunk_id not in self._chunks_by_id]

    def asked_for(
        self, found: Dict[str, ChunkRecord], tenant_id: str, user_roles: List[str], passage_id: Optional[str], document_id: Optional[str]
    ) -> Dict[str, ChunkRecord]:
        """For the explanation of a search: this passage, or those of this document. Only what the search itself was
        allowed to see (`found`), and only if nobody erased or changed it in the meantime."""
        return {
            cid: record
            for cid, record in found.items()
            if (cid == passage_id or (document_id and record.doc_id == document_id)) and self.is_unchanged(record)
        }

    def is_unchanged(self, chunk: ChunkRecord) -> bool:
        """False if somebody erased or replaced the passage since a search read it."""
        with self._lock:
            return self._chunks_by_id.get(chunk.chunk_id) is chunk

    def erase_document(self, doc_id: str, keep_until: Optional[float] = None) -> Tuple[int, str]:
        """The number of passages, and if the copy in Milvus is erased or still waiting for Milvus.

        Its old versions go too. With `keep_until`, the document is replaced at that time and becomes an old version.
        """
        with self.writing:
            self._load_stored_copy()
            old = self._history.erase(doc_id, self._identities(doc_id)) if keep_until is None else 0
            removed = self._remove_from_memory(doc_id, keep_until)
            if self.other:
                self.other.stored.forget_waiting(doc_id)
                self._forget_vectors()
            return old + removed, self._stored.erase(doc_id)

    def _forget_vectors(self) -> None:
        """The vectors of the other model, of passages that are no longer there."""
        old = {one.record.chunk_id for version in self._history.versions for one in version.passages}
        for cid in [cid for cid in self.other.vectors if cid not in self._chunks_by_id and cid not in old]:
            del self.other.vectors[cid]

    def _remove_from_memory(self, doc_id: str, keep_until: Optional[float] = None) -> int:
        with self.writing:
            gone = {cid for cid, chk in self._chunks_by_id.items() if chk.doc_id == doc_id}
            if not gone:
                return 0
            index = self._index_of([cid for cid in self._index.order if cid not in gone])
            replaced = [
                Passage(self._chunks_by_id[cid], self._dense_vectors[cid], self._words[cid])
                for cid in self._index.order
                if cid in gone
            ]
            with self._lock:
                if keep_until is not None:
                    self._history.keep(replaced, keep_until)
                for cid in gone:
                    chk = self._chunks_by_id.pop(cid)
                    for groups, name in ((self._shard_index, chk.shard_id), (self._semantic_clusters, chk.semantic_id)):
                        groups[name].discard(cid)
                        if not groups[name]:
                            del groups[name]
                self._index = index
            for cid in gone:
                del self._dense_vectors[cid], self._words[cid]
            entity_graph.remove_chunks(gone)
            return len(gone)

    def get_shards_and_clusters(self) -> Dict[str, Any]:
        """Returns active tenant shard buckets and Spotify-style Semantic ID cluster distributions."""
        with self._lock:
            shards = {name: len(cids) for name, cids in sorted(self._shard_index.items()) if cids}
            clusters = {sid: len(cids) for sid, cids in sorted(self._semantic_clusters.items()) if cids}
            return {
                "total_shards": len(shards),
                "shards": shards,
                "total_semantic_clusters": len(clusters),
                "semantic_clusters": clusters,
            }

    def stats(self) -> dict:
        with self._lock:
            unique_docs = {c.doc_id for c in self._chunks_by_id.values()}
            unique_parents = {c.parent_id for c in self._chunks_by_id.values()}
            return {
                "total_chunks": len(self._index.order),
                "total_parent_windows": len(unique_parents),
                "total_documents": len(unique_docs),
                "milvus_connected": self._stored.connected,
                "bm25_ready": self._index.bm25 is not None,
                "entity_graph": entity_graph.stats(),
            }

    def texts_of_documents(
        self, tenant_id: str, user_roles: Sequence[str], known: Collection[str] = ()
    ) -> Dict[str, List[str]]:
        """The passages of each document that these roles may read. Overlapping passages share some text. The texts of the
        `known` documents can be left out, because the caller does not need them."""
        self._load_stored_copy(wait=False)
        found: Dict[str, Dict[str, None]] = {}
        with self._lock:
            for chk in self._authorized_chunk_ids(tenant_id, list(user_roles))[0].values():
                found.setdefault(chk.doc_id, {})[chk.parent_content or chk.content] = None
        return {doc_id: list(texts) for doc_id, texts in found.items()}

    def missing_documents(self, doc_ids: Collection[str]) -> List[str]:
        with self._lock:
            there = {chk.doc_id for chk in self._chunks_by_id.values()}
        return [doc_id for doc_id in doc_ids if doc_id not in there]

    def list_documents(self) -> List[Dict[str, object]]:
        """Aggregates indexed chunks by doc_id for the Compliance & Document Inventory API."""
        self._load_stored_copy()
        with self._lock:
            grouped: Dict[str, Dict[str, object]] = {}
            for cid in self._index.order:
                chk = self._chunks_by_id[cid]
                if chk.doc_id not in grouped:
                    grouped[chk.doc_id] = {
                        "doc_id": chk.doc_id,
                        "title": chk.title,
                        "source": chk.source,
                        "tenant_id": chk.tenant_id,
                        "access_roles": list(chk.access_roles),
                        "chunk_count": 0,
                        "parent_ids": set(),
                        "sample_chunk_ids": [],
                    }
                entry = grouped[chk.doc_id]
                entry["chunk_count"] = int(entry["chunk_count"]) + 1  # type: ignore[arg-type]
                entry["parent_ids"].add(chk.parent_id)  # type: ignore[attr-defined]
                sample_list: List[str] = entry["sample_chunk_ids"]  # type: ignore[assignment]
                if len(sample_list) < 3:
                    sample_list.append(chk.chunk_id)

            documents: List[Dict[str, object]] = []
            for doc in grouped.values():
                parent_ids = doc.pop("parent_ids")
                doc["parent_windows_count"] = len(parent_ids)  # type: ignore[arg-type]
                documents.append(doc)
            return documents

    def clear_everywhere(self) -> str:
        """Also clears the copy in Milvus and ends a move. Tests and evaluations call clear(), which must not touch it."""
        with self.writing:
            self.clear()
            return self._stored.erase(EVERYTHING)

    def clear(self) -> None:
        with self.writing, self._lock:
            self._chunks_by_id.clear()
            self._shard_index.clear()
            self._semantic_clusters.clear()
            self._dense_vectors.clear()
            self._words.clear()
            self._index = self._index_of([])
            self._stored.forget()
            self._embedder = self.other = None
            self._history.clear()
            entity_graph.clear()


def _engine_of_the_settings() -> HybridRetrievalEngine:
    if settings.passages_in == "milvus":
        from app.retrieval.shared import SharedRetrievalEngine

        return SharedRetrievalEngine()
    return HybridRetrievalEngine()


retrieval_engine = _engine_of_the_settings()
model_move = ModelMove(retrieval_engine)
