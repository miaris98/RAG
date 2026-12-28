"""Asks back if a question has several meanings, instead of guessing one.

Three rules look for it. They cost no call of a model:

- **missing subject**: "How long is it valid?" names nothing. In a session, the words before may name it, so this rule is
  only for a first question.
- **several versions**: the search finds the same subject in two versions of a document, and the question names none. The
  choices are the versions. One version often fills all places, so the search runs again with more places. This happens only
  if the best document has a version in its title and the question names none.
- **too general**: the question has no word of its own, only words that fit every document ("What is the policy?").

A wrong question back costs the user a turn, so in doubt the rules answer. ASK_BACK turns them on. See
evals/reports/unclear-questions.md
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Set

MISSING_SUBJECT, SEVERAL_VERSIONS, TOO_GENERAL = "missing subject", "several versions", "too general"
MOST_CHOICES = 4
PLACES = 15  # passages in the second search
SAME_SERIES = 0.3  # share of common words of two titles, without their versions
CLOSE = 0.4  # the best passage of the other version must be at least so good compared with the best one

SMALL_WORDS = frozenset(
    "a an the of to in on for and or but if is are was were be been do does did done have has had can could should must may might will "
    "would shall what which who whom whose when where why how many much long often far old i we you us our my me your one ones there "
    "so then than as at by from with without about into not no yes any some all each every please tell need use get make find happen "
    "happens go goes next still allowed after before during between first last new still also just ever start starts valid "
    "change changed".split()
)
POINTERS = frozenset("it its this that these those they them their he she his her".split())
# Words that fit nearly every document of a company, so they name no subject
VAGUE = frozenset(
    "policy policies rule rules process procedure list limit limits requirement requirements apply applies thing things test show "
    "shows result results report record records keep store security access risk risks device devices key keys recovery recover handle "
    "assess manage responsible approve approval colleague share fails fail log logs logged information data document documents number "
    "step steps way work works".split()
)
VERSION_RE = re.compile(
    r"\b(?:rev(?:ision|\.)? ?\d+|version ?\d[\d.]*|v\d[\d.]*|(?:19|20)\d\d|current(?:ly)?|latest|newest|today(?:'s)?|nowadays|now|"
    r"up-to-date|recent|old(?:er|est)?|previous|former(?:ly)?|earlier|original|replac\w+|edition|used to)\b|\b\d+[a-z]?-\d+[a-z]?-\d+\b",
    re.IGNORECASE,
)
IN_TITLE_RE = re.compile(VERSION_RE.pattern + r"|\b\d+\.\d+\b", re.IGNORECASE)
WORD_RE = re.compile(r"[A-Za-z][A-Za-z']+|\w*\d\w*")


class AskBack(NamedTuple):
    reason: str
    choices: List[str]


def _own_words(question: str) -> List[str]:
    """The words that name a subject."""
    words = [word.lower() for word in WORD_RE.findall(question)]
    return [word for word in words if word not in SMALL_WORDS and word not in POINTERS]


def names_no_subject(question: str) -> bool:
    words = {word.lower() for word in WORD_RE.findall(question)}
    return not _own_words(question) or bool(words & POINTERS) and not set(_own_words(question)) - VAGUE


def _title_words(title: str) -> Set[str]:
    return {word.lower() for word in re.findall(r"[A-Za-z]{4,}", title)} - {"nist", "version", "revision", "with", "from"}


def _publication(title: str) -> Set[str]:
    """Numbers such as 800-61, which stay the same when a new version gets another title."""
    return set(re.findall(r"(?<![\d-])\d{2,}-\d{2,}", title))


def _same_series(first: str, second: str) -> bool:
    if _publication(first) & _publication(second):
        return True
    a, b = _title_words(first), _title_words(second)
    return bool(a & b) and len(a & b) / len(a | b) >= SAME_SERIES


def _names_one(question: str, titles: Sequence[str]) -> bool:
    """A number that stands in only one of the titles, such as 2.0."""
    asked = set(re.findall(r"\d[\w.-]*\w|\d", question))
    return any(sum(number in title for title in titles) == 1 for number in asked)


def _best_of_each(passages: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """The best passage of each document, the best document first."""
    best: Dict[str, Dict[str, Any]] = {}
    for passage in sorted(passages, key=lambda p: -p["calibrated_prob"]):
        best.setdefault(passage["title"], passage)
    return best


def find(
    question: str,
    passages: Sequence[Dict[str, Any]],
    first_question: bool = True,
    any_version: bool = True,
    wider: Optional[Callable[[], Sequence[Dict[str, Any]]]] = None,
) -> Optional[AskBack]:
    """`passages` are the relevant ones of the search. None if the question is clear enough.

    `any_version` is false if the user already chose one, for example with `as_of`. `wider` searches again with more places.
    """
    best = _best_of_each(passages)
    ranked = list(best)
    if first_question and names_no_subject(question):
        return AskBack(MISSING_SUBJECT, ranked[:MOST_CHOICES])
    if first_question and not set(_own_words(question)) - VAGUE:
        return AskBack(TOO_GENERAL, ranked[:MOST_CHOICES])
    if not ranked or not any_version or VERSION_RE.search(question):
        return None
    if wider and IN_TITLE_RE.search(ranked[0]):
        best = _best_of_each([*passages, *wider()])
        ranked = list(best)
    top = best[ranked[0]]
    versions = [t for t in ranked[1:] if _same_series(ranked[0], t) and best[t]["calibrated_prob"] >= CLOSE * top["calibrated_prob"]]
    if versions and not _names_one(question, [ranked[0], *versions]):
        found = sorted([ranked[0], *versions], key=lambda title: -float(best[title].get("updated_at") or 0))
        return AskBack(SEVERAL_VERSIONS, found[:MOST_CHOICES])
    return None


def text(back: AskBack) -> str:
    """The question to the user. The titles come from documents, so their line breaks and signs of Markdown are removed."""
    choices = "\n".join(f"- {' '.join(re.sub(r'[*_`#<>|\[\]]', ' ', title).split())}" for title in back.choices)
    if back.reason == SEVERAL_VERSIONS:
        return f"There are several versions of this. Which one do you mean?\n{choices}\n\nPlease ask again and name the version."
    if not choices:
        return "I am not sure what you mean. Please ask again and name what your question is about."
    return f"I am not sure what you mean. Is it about one of these?\n{choices}\n\nPlease ask again and name what your question is about."
