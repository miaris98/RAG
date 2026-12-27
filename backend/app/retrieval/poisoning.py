"""Limits how many near-identical passages can take the places of a search result.

Somebody who may add documents can write many copies of a text that repeats an expected question. They fill all
places, and the right passage never reaches the model (see PoisonedRAG, Zou et al. 2024). So at most a few passages
with nearly the same text stay. The limit is not per document, because the evidence often lies in one long document.

What it does not stop:
- One well-written false document. It looks like any other document.
- Copies with different words around the question, which a language model writes easily.
- Forged copies of the right passage that rank higher: they use up the limit, and the original is dropped.
Who may add documents, and which sources are trusted, matters more than this limit.
"""

import re
from typing import Any, Callable, FrozenSet, List, Optional, Sequence, TypeVar

Passage = TypeVar("Passage")
WORDS_PER_PIECE = 5
MAX_SIMILAR = 2  # with 1, a new version of a document could hide the old one, and one forged copy the original
SIMILAR_FROM = 0.5
HEADER_RE = re.compile(r"^\[Document:[^\n]*\]\n")


def _pieces(text: str) -> FrozenSet[tuple]:
    """Every run of five words. A shorter text is one piece. The line with title and section is not compared: ingestion
    puts it before every passage, and it would make short passages of one section look like copies."""
    words = re.findall(r"\w+", HEADER_RE.sub("", text).lower())
    if not words:
        return frozenset()
    return frozenset(tuple(words[i:i + WORDS_PER_PIECE]) for i in range(max(1, len(words) - WORDS_PER_PIECE + 1)))


def _overlap(a: FrozenSet[tuple], b: FrozenSet[tuple]) -> float:
    """Compared with the shorter text, so that extra words around a copy do not hide it."""
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def similarity(text_a: str, text_b: str) -> float:
    """From 0 (no five words in a row are the same) to 1 (one text holds the other)."""
    return _overlap(_pieces(text_a), _pieces(text_b))


def _passage_text(passage: Any) -> str:
    return passage.parent_content or passage.content


def limit_floods(
    ranked_chunks: Sequence[Passage],
    max_similar: int = MAX_SIMILAR,
    similar_from: float = SIMILAR_FROM,
    text_of: Callable[[Passage], str] = _passage_text,
    limit: Optional[int] = None,
) -> List[Passage]:
    """Keeps the best `max_similar` passages of each group with nearly the same text, in the same order.

    Call it before a ranking is cut to its best hits, with `limit` as the number of hits. Afterwards it is too late:
    a flood has then already pushed the right passage out.
    """
    if max_similar < 1 or not 0 < similar_from <= 1:
        raise ValueError("max_similar must be at least 1, and similar_from above 0 and at most 1")
    kept: List[Passage] = []
    pieces_of_kept: List[FrozenSet[tuple]] = []
    for passage in ranked_chunks:
        if limit is not None and len(kept) >= limit:
            break
        pieces = _pieces(text_of(passage))
        if sum(_overlap(pieces, other) >= similar_from for other in pieces_of_kept) < max_similar:
            kept.append(passage)
            pieces_of_kept.append(pieces)
    return kept
