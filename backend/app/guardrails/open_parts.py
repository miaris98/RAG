"""Says which part of a question the documents do not answer.

People ask two things at once. If the documents know only one of them, a good answer says so. Models often skip the other
part without a word, or make something up. So this splits the question by rules and looks at each part alone:

1. The search runs again with only this part. No passage above the usual limit of the relevance: the part is open.
2. Otherwise the language model says if these passages answer the part.

It is a hint below the answer and changes nothing in it. "Nothing found" does not prove that the documents say nothing. It
costs one search and one short reply of the model for each part, and only for questions with several parts. OPEN_PARTS
turns it on. It is off, because most questions that the documents answer completely get a wrong hint with the small model
that was tested. See evals/reports/open-parts-dev.md
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, NamedTuple, Sequence, Tuple

from app.prompts import prompt

MOST_PARTS = 4
ASKS = r"(?:what|which|who|whom|whose|when|where|why|how|is|are|was|were|does|do|did|can|could|should|must|may|will|has|have)"
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
# "..., and who may read them": a new part begins after a joining word if a question word follows
JOINED_RE = re.compile(rf"(?:\s*[,;]\s*(?:and|or|but|also)?\s*|\s+(?:and|but)\s+)(?=(?:also\s+)?(?:for|in|at|on|by|from|to|under)?\s*{ASKS}\b)", re.IGNORECASE)
POINTS_BACK_RE = re.compile(r"\b(?:it|its|that|this|those|these|they|them|their|there|then|one|he|she|instead|same)\b", re.IGNORECASE)
GOES_ON_RE = re.compile(r"^(?:it|its|that|this|those|these|they|their|there|then|he|she|his|her)\b", re.IGNORECASE)
STARTS_RE = re.compile(rf"^(?:and|also|but|then|or)?\s*,?\s*(?:(?:for|in|at|on|by|from|to|under)\s+)?{ASKS}\b", re.IGNORECASE)
CONDITION_RE = re.compile(
    r"^(?:if|once|after|before|because|since|although|while|unless|as|when(?!\s+(?:is|are|was|were|do|does|did|can|could|should|must|may|"
    r"will|has|have)\b))\b",
    re.IGNORECASE,
)
FEWEST_WORDS = 2


class Part(NamedTuple):
    text: str  # as the user wrote it
    search: str  # understandable alone


def _pieces(sentence: str) -> List[str]:
    """The parts of one sentence. A piece that asks nothing by itself stays with the one before."""
    pieces: List[str] = []
    for piece in JOINED_RE.split(sentence.rstrip("?! ")):
        piece = piece.strip(" ,;")
        if pieces and (len(piece.split()) < FEWEST_WORDS or not STARTS_RE.match(piece)):
            pieces[-1] = f"{pieces[-1]}, {piece}"
        elif piece:
            pieces.append(piece)
    if len(pieces) > 1 and (CONDITION_RE.match(pieces[0]) or not re.search(rf"\b{ASKS}\b", pieces[0], re.IGNORECASE)):
        pieces[:2] = [f"{pieces[0]}, {pieces[1]}"]  # "If a laptop is lost, who do I call": a condition is no part
    return pieces


def split_parts(question: str) -> List[Part]:
    """One part for a simple question. A sentence that asks nothing tells the situation of the questions after it.

    A new situation after a question begins a new topic, unless its first word points back. A search with the situations
    of two topics at once finds neither.
    """
    topics: List[Tuple[List[str], List[Tuple[str, str]]]] = [([], [])]  # what is told, and each part with what it may point to
    for sentence in SENTENCE_RE.split(question.strip()):
        told, asked = topics[-1]
        if sentence.rstrip().endswith("?"):
            pieces = _pieces(sentence)
            earlier = asked[0][1] if asked else ""
            asked += [(pieces[0] if place else earlier, piece) for place, piece in enumerate(pieces)]
        elif not asked:
            told.append(sentence.strip())
        else:
            topics.append(([*(told if GOES_ON_RE.match(sentence) else []), sentence.strip()], []))
    if len(topics) > 1 and not topics[-1][1]:  # told after the last question, so it belongs to that one
        last = topics.pop()[0]
        topics[-1][0].extend(sentence for sentence in last if sentence not in topics[-1][0])
    if not topics[-1][1]:
        return [Part(question.strip(), question.strip())] if question.strip() else []
    parts = []
    for told, asked in topics:
        for first, text in asked:
            before = [f"{first}?"] if first and POINTS_BACK_RE.search(text) else []
            parts.append(Part(text, " ".join([*told, *before, f"{text}?"])))
    return parts[:MOST_PARTS]


def says_yes(reply: str) -> bool:
    return bool(re.match(r"\W*yes\b", reply.strip(), re.IGNORECASE))


Search = Callable[[str], Sequence[Dict[str, Any]]]  # the passages above the limit of the relevance


def is_open(part: Part, search: Search, ask: Callable[[str], str]) -> bool:
    found = search(part.search)
    if not found:
        return True
    passages = "\n\n---\n\n".join(chunk.get("parent_content") or chunk.get("content", "") for chunk in found)
    return not says_yes(ask(prompt("part_check").fill(passages=passages, question=part.search)))


def find_open_parts(question: str, search: Search, ask: Callable[[str], str]) -> List[str]:
    parts = split_parts(question)
    return [part.text for part in parts if is_open(part, search, ask)] if len(parts) > 1 else []


def note(open_parts: Sequence[str]) -> str:
    """The question comes from the user, so nothing foreign gets into the answer here."""
    if not open_parts:
        return ""
    lines = "\n".join(f"- {' '.join(part.split())}" for part in open_parts)
    return f"\n\n**I found nothing in the documents about this part of your question:**\n{lines}"
