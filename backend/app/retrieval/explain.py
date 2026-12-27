"""Says at which stage of a search each passage dropped out.

The engine writes down what it did in a `SearchWatch`, if it gets one. So the explanation cannot differ from the real
search, and there is no second copy of its rules. A passage that the caller may not read is treated exactly like a
passage that does not exist.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from pydantic import BaseModel, Field, model_validator

from app.models import ChunkRecord, RetrievalMode, RetrievedChunk

if TYPE_CHECKING:
    from app.retrieval.hybrid import HybridRetrievalEngine

Ranking = Sequence[Tuple[str, float]]
SEARCHES = ("dense", "bm25", "graph")
# From the last stage to the first. The answer lists the passages in this order.
STAGES = {
    "in_the_result": "The search returned it, and it is relevant enough for the model to read.",
    "below_the_threshold": "The search returned it, but its relevance is too low, so the model does not read it.",
    "not_chosen_after_reranking": "The reranker compared it, but other passages were better or added more that is new.",
    "not_among_the_first": "This mode has no reranker, and the joined ranking has better passages.",
    "cut_before_the_reranker": "A search found it, but its place in the joined ranking was too low for the reranker.",
    "near_copy": "Two better passages say nearly the same, so it was left out.",
    "same_section": "A better passage of the same section took its place. The model reads the whole section anyway.",
    "not_among_the_best": "No search put it among its best passages.",
    "not_searched": "No search ran, because there was nothing to search for or the only one of this mode failed.",
}


class SearchList(NamedTuple):
    """One ranking of one search for one version of the question."""

    ranking: List[Tuple[str, float]]  # before near-copies are left out. Some searches only return the first ones
    kept: List[Tuple[str, float]]
    limit: int


@dataclass
class SearchWatch:
    """What one search did. `HybridRetrievalEngine.retrieve` fills it."""

    authorized: Dict[str, ChunkRecord] = field(default_factory=dict)
    lists: Dict[str, List[SearchList]] = field(default_factory=dict)
    fused: List[RetrievedChunk] = field(default_factory=list)
    merged: List[RetrievedChunk] = field(default_factory=list)  # one passage for each section
    pool: Optional[List[RetrievedChunk]] = None  # what the reranker got, None without a reranker
    pool_limit: int = 0
    reranked: List[Tuple[str, float]] = field(default_factory=list)
    threshold: float = 0.0
    corrections: Dict[str, str] = field(default_factory=dict)  # typos, each with the word that was searched as well

    def saw(self, search: str, ranking: Ranking, kept: Ranking, limit: int) -> None:
        self.lists.setdefault(search, []).append(SearchList(list(ranking), list(kept), limit))

    def ranks(self, search: str) -> Dict[str, int]:
        """The rank of each passage that the search handed on. With several questions the best one counts."""
        best: Dict[str, int] = {}
        for one in self.lists.get(search, []):
            for rank, (cid, _) in enumerate(one.kept, start=1):
                best[cid] = min(rank, best.get(cid, rank))
        return best

    def places(self, search: str) -> Dict[str, Tuple[int, float]]:
        """The best place and the best score of each passage before near-copies were left out."""
        best: Dict[str, Tuple[int, float]] = {}
        for one in self.lists.get(search, []):
            for place, (cid, score) in enumerate(one.ranking, start=1):
                before = best.get(cid, (place, score))
                best[cid] = (min(place, before[0]), max(score, before[1]))
        return best

    def copies(self) -> set:
        """Passages that a search left out although it still had room when it came to them."""
        found = set()
        for one in (one for lists in self.lists.values() for one in lists):
            kept = {cid for cid, _ in one.kept}
            for cid, _ in one.ranking:
                if len(kept) >= one.limit and cid == one.kept[-1][0]:
                    break  # full: nobody looked at the rest
                if cid not in kept:
                    found.add(cid)
        return found


class Stages:
    """Where each passage ended. It looks from the last stage to the first, so each passage has exactly one."""

    def __init__(self, watch: SearchWatch, returned: Sequence[RetrievedChunk]):
        self.watch = watch
        self.returned = {chunk.chunk_id: chunk for chunk in returned}
        self.pool = {chunk.chunk_id: place for place, chunk in enumerate(watch.pool or [], start=1)}
        self.merged = {chunk.chunk_id: place for place, chunk in enumerate(watch.merged, start=1)}
        self.fused = {chunk.chunk_id: chunk for chunk in watch.fused}
        self.copies = watch.copies()

    def of(self, passage_id: str) -> str:
        if passage_id in self.returned:
            return "in_the_result" if self.returned[passage_id].is_relevant else "below_the_threshold"
        if passage_id in self.pool:
            return "not_chosen_after_reranking"
        if passage_id in self.merged:
            return self._before_the_reranker(self.merged[passage_id])
        if passage_id in self.fused:
            return "same_section"
        if passage_id in self.copies:
            return "near_copy"
        return "not_among_the_best" if self.watch.lists else "not_searched"

    def _before_the_reranker(self, place: int) -> str:
        if self.watch.pool is None:
            return "not_among_the_first"
        full = len(self.pool) >= self.watch.pool_limit
        last = self.merged[self.watch.pool[-1].chunk_id]
        return "cut_before_the_reranker" if full and place > last else "near_copy"


class ExplainRequest(BaseModel):
    """Why was this passage, or were the passages of this document, found or not found?"""

    query: str
    document_id: Optional[str] = None
    passage_id: Optional[str] = None
    retrieval_mode: RetrievalMode = "hybrid_graph_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    tenant_id: str = "default"
    user_roles: List[str] = Field(default_factory=lambda: ["public"])

    @model_validator(mode="after")
    def exactly_one_id(self) -> "ExplainRequest":
        if bool(self.document_id) == bool(self.passage_id):
            raise ValueError("Give either document_id or passage_id.")
        return self


def explain_search(
    engine: "HybridRetrievalEngine",
    query: str,
    tenant_id: str,
    user_roles: List[str],
    passage_id: Optional[str] = None,
    document_id: Optional[str] = None,
    mode: RetrievalMode = "hybrid_graph_rerank",
    top_k: int = 5,
) -> Optional[Dict[str, Any]]:
    """Runs the search and explains the passages. None if there is no such passage that the caller may read."""
    watch = SearchWatch()
    returned = engine.retrieve(
        [query], mode=mode, top_k=top_k, tenant_id=tenant_id, user_roles=user_roles, watch=watch
    )
    # Only what the search itself was allowed to see, and only if nobody erased or changed it in the meantime
    asked = {
        cid: record
        for cid, record in watch.authorized.items()
        if (cid == passage_id or (document_id and record.doc_id == document_id))
        and engine.is_unchanged(record)
    }
    if not asked:
        return None

    stages = Stages(watch, returned)
    ranks = {search: watch.ranks(search) for search in SEARCHES}
    places = {search: watch.places(search) for search in SEARCHES}
    reranked = {cid: (place, score) for place, (cid, score) in enumerate(watch.reranked, start=1)}
    results = {chunk.chunk_id: place for place, chunk in enumerate(returned, start=1)}
    best_of_section = {chunk.parent_id or chunk.chunk_id: chunk.chunk_id for chunk in watch.merged}

    def in_search(search: str, cid: str) -> Optional[Dict[str, Any]]:
        if cid not in places[search]:
            return None
        place, score = places[search][cid]
        return {"rank": ranks[search].get(cid), "place": place, "score": round(score, 4)}

    passages = []
    for cid, record in asked.items():
        stage, chunk = stages.of(cid), stages.fused.get(cid)
        place, score = reranked.get(cid, (None, None))
        passages.append(
            {
                "passage_id": cid,
                "document_id": record.doc_id,
                "title": record.title,
                "section": record.section,
                "stage": stage,
                "meaning": STAGES[stage],
                "in_result": cid in results,
                "result_rank": results.get(cid),
                **{search: in_search(search, cid) for search in SEARCHES},
                "fused_rank": stages.merged.get(cid),
                "fused_score": chunk.rrf_score if chunk else None,
                "represented_by": best_of_section[record.parent_id or cid] if stage == "same_section" else None,
                "reranker_rank": place,
                "reranker_score": score,
                "relevance": chunk.calibrated_prob if chunk else None,
                "relevant": chunk.is_relevant if chunk else None,
            }
        )
    order, places_shown = list(STAGES), ("result_rank", "reranker_rank", "fused_rank")
    passages.sort(key=lambda p: (order.index(p["stage"]), *(p[key] or 0 for key in places_shown), p["passage_id"]))
    return {
        "query": query,
        "retrieval_mode": mode,
        "top_k": top_k,
        "threshold": watch.threshold,
        "spelling_corrections": watch.corrections,
        "searches": {search: search in watch.lists for search in SEARCHES},
        "stages": dict(Counter(passage["stage"] for passage in passages)),
        "passages": passages,
    }
