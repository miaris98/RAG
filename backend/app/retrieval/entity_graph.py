"""Lightweight Tri-Modal Entity Knowledge Graph for GraphRAG 1-Hop Expansion.

Extracts technical entities (error codes like ERR_LEDGER_9042, service names like AegisPay/Milvus/MinIO,
rotation IDs like PD-EMEA-8821, ciphers like AES-256-GCM, and capitalized domain concepts) at ingestion
and builds a bipartite Chunk <-> Entity + Entity <-> Entity co-occurrence graph.
"""

import re
import threading
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple


TECHNICAL_CODE_PATTERN = re.compile(r"\b[A-Z]{2,}(?:_[A-Z0-9]+)+|\b[A-Z]{2,}-[A-Z0-9-]{2,}\b")
CAMEL_OR_PROPER_PATTERN = re.compile(r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]{3,}(?:\s+[A-Z][a-z]{3,})?)\b")

IGNORED_COMMON_CAPS = {
    "Document", "Source", "Section", "Overview", "Critical", "Internal",
    "External", "According", "Comparison", "General", "FixedChunk", "Persisted",
    "Untitled", "Main", "Because", "When", "What", "Which", "Where", "This",
}


def extract_entities(text: str) -> List[str]:
    """Extracts normalized technical entities and identifiers from text."""
    entities: Set[str] = set()

    for match in TECHNICAL_CODE_PATTERN.findall(text):
        entities.add(match.lower())

    for match in CAMEL_OR_PROPER_PATTERN.findall(text):
        if match in IGNORED_COMMON_CAPS:
            continue
        cleaned = match.strip().lower()
        if len(cleaned) >= 4:
            entities.add(cleaned)

    return sorted(entities)


class EntityKnowledgeGraph:
    """In-memory bipartite & entity-cooccurrence graph for 1-hop GraphRAG retrieval."""

    def __init__(self):
        self._lock = threading.RLock()
        self._entity_to_chunks: Dict[str, Set[str]] = defaultdict(set)
        self._chunk_to_entities: Dict[str, Set[str]] = defaultdict(set)

    def add_chunk(self, chunk_id: str, text: str, known: Optional[List[str]] = None) -> List[str]:
        """Extracts entities from chunk text and registers 1-hop co-occurrence edges. `known`: found before."""
        ents = extract_entities(text) if known is None else known
        with self._lock:
            for ent in ents:
                self._entity_to_chunks[ent].add(chunk_id)
                self._chunk_to_entities[chunk_id].add(ent)
        return ents

    def _neighbors(self, entity: str, allowed: Optional[Set[str]]) -> Set[str]:
        """Names that stand together with this one in a passage that the caller may read. They are looked up each time:
        a stored link would outlive an erased passage, and would show what a forbidden one says."""
        chunks = self._entity_to_chunks.get(entity, set())
        chunks = chunks if allowed is None else chunks & allowed
        return {other for cid in chunks for other in self._chunk_to_entities[cid]} - {entity}

    def score_chunks(
        self,
        queries: List[str],
        allowed_chunk_ids: Optional[Set[str]] = None,
        top_k: int = 10,
    ) -> List[Tuple[str, float]]:
        """Scores chunks by direct entity match (1.0) + 1-hop neighbor entity propagation (0.35)."""
        query_entities: Set[str] = set()
        for q in queries:
            query_entities.update(extract_entities(q))
            # Also match lowercase technical tokens directly against known graph entities
            for tok in re.findall(r"[a-z0-9_.-]{3,}", q.lower()):
                if tok in self._entity_to_chunks:
                    query_entities.add(tok)

        if not query_entities:
            return []

        with self._lock:
            chunk_scores: Dict[str, float] = defaultdict(float)

            for q_ent in query_entities:
                # Direct entity -> chunk hits
                for cid in self._entity_to_chunks.get(q_ent, ()):
                    if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                        continue
                    chunk_scores[cid] += 1.0

                # 1-hop entity -> neighbor entity -> chunk hits
                for neighbor in self._neighbors(q_ent, allowed_chunk_ids):
                    for cid in self._entity_to_chunks.get(neighbor, ()):
                        if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                            continue
                        chunk_scores[cid] += 0.35

            # Sets have no fixed order, so equal scores are ordered by chunk id. Rounding hides the order of the sums.
            ranked = sorted(chunk_scores.items(), key=lambda x: (-round(x[1], 6), x[0]))
            return ranked[:top_k]

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "total_entities": len(self._entity_to_chunks),
                "total_linked_chunks": len(self._chunk_to_entities),
            }

    def remove_chunks(self, chunk_ids: Set[str]) -> None:
        """Removes erased chunk_ids from the bipartite entity graph (GDPR Article 17)."""
        with self._lock:
            for cid in chunk_ids:
                ents = self._chunk_to_entities.pop(cid, set())
                for ent in ents:
                    cset = self._entity_to_chunks.get(ent)
                    if cset:
                        cset.discard(cid)
                        if not cset:
                            self._entity_to_chunks.pop(ent, None)

    def clear(self) -> None:
        with self._lock:
            self._entity_to_chunks.clear()
            self._chunk_to_entities.clear()


entity_graph = EntityKnowledgeGraph()
