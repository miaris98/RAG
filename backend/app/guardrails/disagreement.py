"""Notices that two documents state different values for the same thing, such as a password length of 8 and of 15.

The search finds an old and a new rule equally well. Without a hint, the model picks one of them or mixes both.

A pair of sentences has to pass three steps: both hold values with the same unit and share none of them, neither names a
condition that the other one contradicts (AAL2 and AAL3 may have different rules), and both are about the same thing.
Most flagged pairs of new facts were wrong in the test, so the user reads both sentences and decides. The check is off
by default: evals/reports/disagreement-check.md
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Sequence, Set

import numpy as np

from app.guardrails import number_check
from app.guardrails.sentence_check import BESIDES, SENTENCE_END

SECONDS = {"second": 1, "minute": 60, "hour": 3600, "day": 86_400, "week": 604_800, "month": 2_592_000, "year": 31_536_000}
SHORTEST = 6  # words. A shorter piece does not say what its value is about
SIMILAR = 0.55  # chosen with the dev half of the marked pairs, for all-MiniLM-L6-v2
MOST = 3  # hints for one question

# "Section 2 discusses" and "CSF 2.0 Functions" hold no amount of anything
_LABEL = r"(?:Sections?|Sec\.|Tables?|Fig\.|Figures?|Appendix|Chapter|Levels?|Tier|Step|Rev\.|Revision|Volume|Version|Part|CSF\)?|SP|FIPS|\[)\s*"
_NUMBER = re.compile(
    rf"(?P<label>{_LABEL}(?:\d+[-.])*)?(?P<n>{number_check._NUMBER})(?P<rest>(?:[\s-]+[A-Za-z]+){{1,4}})"
)
_HEADING = re.compile(r"^\W*\d+(?:\.\d+)+\s+[A-Z]")  # "10.2 Usability Considerations"
_ENDS_THE_AMOUNT = {"of", "and", "or", "to", "the", "in", "for", "with", "is", "are", "on", "at", "by", "from", "that"}
_NO_UNIT = {"this", "is", "was", "has", "as", "its", "various", "previous", "address", "access", "process", "analysis"}

_LEVEL = re.compile(r"\b([A-Z]{2,})(\d+)\b")  # AAL2
_LOWEST = re.compile(r"\b(?:at least|minimum|no (?:less|fewer) than|or (?:more|longer))\b", re.IGNORECASE)
_HIGHEST = re.compile(r"\b(?:no more than|maximum|at most|up to|within|less than|fewer than)\b", re.IGNORECASE)
_ROOM = re.compile(r"\b(?:allow|permit|support|accept)\w*\b[^.;|]*\bat least\b", re.IGNORECASE)  # "permit at least 64"

LONGEST = 300  # characters of a sentence in the note

Measures = Dict[str, FrozenSet[Decimal]]
Embed = Callable[[List[str]], Any]


@dataclass(frozen=True)
class Statement:
    document: str
    title: str
    sentence: str


@dataclass(frozen=True)
class Disagreement:
    first: Statement
    second: Statement
    similarity: float


def _unit(word: str) -> str:
    word = word.lower()
    if word in SECONDS or word in {"bit", "digit", "character"}:  # "a six-digit code"
        return word
    if len(word) < 4 or not word.endswith("s") or word.endswith("ss") or word in _NO_UNIT:
        return ""
    return word[:-3] + "y" if word.endswith("ies") else word[:-1]


def measures(sentence: str) -> Measures:
    """The values with a unit. All times count in seconds, so that 24 hours and 1 day are equal."""
    text = _HEADING.sub("", number_check._clean(sentence))
    found: Dict[str, set] = defaultdict(set)
    for match in number_check.PERCENTAGE.finditer(text):
        found["%"].add(number_check._amount(" ".join(match["n"].split())))
    for match in _NUMBER.finditer(text):
        unit = "" if match["label"] else _first_unit(match["rest"])
        if not unit or (match["n"].lower() == "one" and unit not in SECONDS):  # "one of the reasons"
            continue
        amount = number_check._amount(" ".join(match["n"].split()))
        found["time" if unit in SECONDS else unit].add(amount * SECONDS.get(unit, 1))
    return {unit: frozenset(values) for unit, values in found.items()}


def _first_unit(text: str) -> str:
    """The unit in "consecutive failed attempts" is attempt. In "of all users" nothing is counted."""
    for word in re.findall(r"[A-Za-z]+", text):
        if word.lower() in _ENDS_THE_AMOUNT:
            break
        if unit := _unit(word):
            return unit
    return ""


def _levels(sentence: str) -> Dict[str, Set[str]]:
    levels: Dict[str, Set[str]] = defaultdict(set)
    for family, number in _LEVEL.findall(sentence):
        levels[family].add(number)
    return levels


def _limit(sentence: str) -> str:
    if _ROOM.search(sentence):
        return "highest"
    lowest, highest = bool(_LOWEST.search(sentence)), bool(_HIGHEST.search(sentence))
    return "" if lowest == highest else "lowest" if lowest else "highest"


def different_units(first: str, second: str) -> FrozenSet[str]:
    theirs = measures(second)
    return frozenset(unit for unit, values in measures(first).items() if unit in theirs and not values & theirs[unit])


def may_disagree(first: str, second: str) -> bool:
    """The part of the check that needs no model."""
    if not different_units(first, second):
        return False
    here, there = _levels(first), _levels(second)
    if any(family in there and not numbers & there[family] for family, numbers in here.items()):
        return False  # one is about AAL2 and the other one about AAL3
    return {_limit(first), _limit(second)} != {"lowest", "highest"}  # at least 8 and at most 64 fit together


def similarities(pairs: Sequence[Sequence[str]], embed: Embed) -> List[float]:
    texts = sorted({text for pair in pairs for text in pair})
    vectors = np.asarray(embed(texts), dtype=float)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    row = {text: number for number, text in enumerate(texts)}
    return [float(vectors[row[first]] @ vectors[row[second]]) for first, second in pairs]


def find_disagreements(passages: Sequence[Mapping[str, Any]], embed: Embed) -> List[Disagreement]:
    """The most similar pairs first, and only one for two documents and the same unit."""
    statements = {}
    for passage in passages:
        text = passage.get("parent_content") or passage.get("content", "")
        for raw in SENTENCE_END.split(BESIDES.sub("", text)):
            sentence = (raw or "").strip(" -#|\t")
            if len(sentence.split()) >= SHORTEST and measures(sentence):
                statement = Statement(passage["doc_id"], passage.get("title", ""), sentence)
                statements[(statement.document, sentence)] = statement
    pairs = [
        (one, other) for one, other in combinations(statements.values(), 2)
        if one.document != other.document and may_disagree(one.sentence, other.sentence)
    ]  # fmt: skip
    if not pairs:
        return []
    scores = similarities([(one.sentence, other.sentence) for one, other in pairs], embed)
    found: Dict[Any, Disagreement] = {}
    for score, (one, other) in sorted(zip(scores, pairs), key=lambda item: -item[0]):
        if score >= SIMILAR:
            about = (frozenset({one.document, other.document}), different_units(one.sentence, other.sentence))
            found.setdefault(about, Disagreement(one, other, round(score, 3)))
    return list(found.values())[:MOST]


def note(found: Sequence[Disagreement]) -> str:
    """The hint below the answer. It decides nothing, because the check cannot know which document is right."""
    if not found:
        return ""
    lines = ["", "", "**Your documents may disagree.** Please check which statement applies to you:"]
    for number, one in enumerate(found, start=1):
        lines += [f"{number}. {_short(one.first)}", f"   {_short(one.second)}"]
    return "\n".join(lines)


def _short(statement: Statement) -> str:
    text = " ".join(statement.sentence.split())
    text = text if len(text) <= LONGEST else text[:LONGEST].rsplit(" ", 1)[0] + " …"
    return f'{statement.title or statement.document}: "{text}"'
