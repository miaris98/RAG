"""Post-Retrieval Context Optimization:
1. Lost-in-the-Middle U-Shaped Reordering (places highest-relevance chunks at start & end of context window).
2. Negation-Aware Consistency Check (detects polarity inversions like 'not', 'never', 'disabled').

Until December 2026 there was a third step, which preferred passages that differ from each other (MMR). It lost more
evidence than it brought, see evals/reports/last-step.md.
"""

from typing import List, Set

from app.models import RetrievedChunk

NEGATION_WORDS: Set[str] = {"not", "no", "never", "neither", "nor", "disabled", "cannot", "without"}


class ContextPostProcessor:
    """Applies the rule for questions with "not" and Lost-in-the-Middle U-shaped ordering."""

    @staticmethod
    def lost_in_the_middle_reorder(chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
        """Orders chunks in U-shaped attention layout: [Rank 1, Rank 3, ..., Rank 4, Rank 2]."""
        if len(chunks) <= 2:
            return list(chunks)
        left: List[RetrievedChunk] = []
        right: List[RetrievedChunk] = []
        for idx, chk in enumerate(chunks):
            if idx % 2 == 0:
                left.append(chk)
            else:
                right.append(chk)
        return left + list(reversed(right))

    @staticmethod
    def apply_negation_adjustment(query: str, chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
        """Penalizes chunks whose negation polarity contradicts an explicit negation in the query."""
        q_words = set(query.lower().split())
        q_has_neg = bool(q_words & NEGATION_WORDS)
        if not q_has_neg:
            return chunks
        for chk in chunks:
            c_words = set(chk.content.lower().split())
            c_has_neg = bool(c_words & NEGATION_WORDS)
            if not c_has_neg:
                chk.calibrated_prob = round(max(0.0, chk.calibrated_prob * 0.85), 4)
        return sorted(chunks, key=lambda c: c.calibrated_prob, reverse=True)


context_postprocessor = ContextPostProcessor()
