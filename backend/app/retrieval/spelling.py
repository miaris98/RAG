"""Corrects typing errors in a question with the words of the passages that the caller may read.

BM25 only finds words that are written in the same way, so one wrong letter in the most important word loses it.

Rights: the index holds the words of all passages, but a word counts only as often as it stands in passages of this
caller. Without that, a correction would tell that a forbidden document holds a word.

What it does not do:
- It does not look at the words around a typo, and it does not find a typo that is itself a word of the documents.
- A right word that the documents do not hold can look like a typo of one that they do hold.
"""

import re
from collections import Counter
from functools import cached_property
from typing import Callable, Container, Dict, List, Sequence, Set, Tuple

import numpy as np

from app.retrieval.entity_graph import TECHNICAL_CODE_PATTERN
from app.retrieval.reranker import STOPWORDS

SHORTEST = 5  # shorter words have too many neighbours
SHORTEST_IN_CAPITALS = 6  # shorter ones are mostly abbreviations
TWO_MISTAKES_FROM = 9
LONGEST = 40
CLEARLY_MORE = 2  # the best word must stand in so many times more passages than the second best
MAX_WORDS = 40  # unknown words per search, so that nobody can keep the search busy with a long text
ENDINGS = ("s", "es", "ed", "er", "ly")

TOKEN_RE = re.compile(r"\S+")
WORD_RE = re.compile(r"[^\W\d_]+")
# Ids, addresses and file names: a digit, _ or @, or a dot or two slashes in the middle
PROTECTED_RE = re.compile(r"[\d_@\\]|\w\.\w|//")


def distance(a: str, b: str) -> int:
    """Letters to add, drop, replace or swap with the next one (Damerau-Levenshtein, no letter is changed twice)."""
    before: List[int] = []
    last = list(range(len(b) + 1))
    for i, letter in enumerate(a, start=1):
        row = [i]
        for j, other in enumerate(b, start=1):
            steps = min(last[j] + 1, row[j - 1] + 1, last[j - 1] + (letter != other))
            if i > 1 and j > 1 and letter == b[j - 2] and a[i - 2] == other:
                steps = min(steps, before[j - 2] + 1)
            row.append(steps)
        before, last = last, row
    return last[-1]


def _without_ending(word: str) -> Set[str]:
    found = {word} | {word[: -len(ending)] for ending in ENDINGS if word.endswith(ending) and not word.endswith("ss")}
    return found | ({word[:-1]} if word.endswith(("ed", "er")) else set())  # store and stored


def _other_ending(a: str, b: str) -> bool:
    """passwords is no typo of password. It is a right word that the documents only hold in another form."""
    return not _without_ending(a).isdisjoint(_without_ending(b))


def _letters(words: Sequence[str]) -> np.ndarray:
    """How often each letter from a to z stands in each word."""
    table = np.zeros((len(words), 26), dtype=np.int8)
    for row, word in enumerate(words):
        for letter, count in Counter(word).items():
            table[row, ord(letter) - 97] = count
    return table


def _may_be_a_typo(word: str) -> bool:
    if not SHORTEST <= len(word) <= LONGEST or not word.isascii():
        return False
    if word.isupper():
        return len(word) >= SHORTEST_IN_CAPITALS
    return word[1:].islower()


def _change_words(text: str, change: Callable[[str], str]) -> str:
    """Calls `change` for each word that may be a typo. The rest of the text stays as it is."""

    def in_token(token: re.Match) -> str:
        whole = token[0]
        if PROTECTED_RE.search(whole) or TECHNICAL_CODE_PATTERN.search(whole):
            return whole

        def in_word(found: re.Match) -> str:
            shortened = whole[found.end():found.end() + 2].lower() in ("'t", "\u2019t")  # wouldn't
            return found[0] if shortened or not _may_be_a_typo(found[0]) else change(found[0])

        return WORD_RE.sub(in_word, whole)

    return TOKEN_RE.sub(in_token, text)


class Vocabulary:
    """The words of an index. It is made at the first question that needs it, and never changed."""

    def __init__(self, order: Sequence[str], words: Sequence[Sequence[str]]):
        self._order, self._words_of = order, words

    @cached_property
    def _passages(self) -> Dict[str, List[str]]:
        """The passages of each word. The parts of a word such as phishing-resistant count as well."""
        passages: Dict[str, List[str]] = {}
        for passage_id, words in zip(self._order, self._words_of):
            for word in {part for word in set(words) for part in re.split(r"[._-]", word)}:
                if len(word) >= SHORTEST - 1 and word.isalpha():
                    passages.setdefault(word, []).append(passage_id)
        return passages

    @cached_property
    def _table(self) -> Tuple[List[str], np.ndarray]:
        words = sorted(self._passages.keys() | {word for word in STOPWORDS if len(word) >= SHORTEST - 1})
        return words, _letters(words)

    def __len__(self) -> int:
        return len(self._passages)

    def knows(self, word: str, readable: Container[str]) -> bool:
        return any(passage in readable for passage in self._passages.get(word, ()))

    def _count(self, word: str, readable: Container[str]) -> int:
        return sum(passage in readable for passage in self._passages.get(word, ()))

    def near(self, word: str, limit: int) -> List[Tuple[str, int]]:
        """Words of all passages within `limit` steps. Only the few with nearly the same letters are compared exactly."""
        words, table = self._table
        more = table - _letters([word])
        close = (np.maximum(more, 0).sum(axis=1) <= limit) & (np.maximum(-more, 0).sum(axis=1) <= limit)
        steps = ((words[row], distance(word, words[row])) for row in np.flatnonzero(close))
        return [(other, count) for other, count in steps if count <= limit]

    def _best(self, word: str, readable: Container[str]) -> str:
        """The word that was meant, or the same word if that is not clear."""
        near = self.near(word, 2 if len(word) >= TWO_MISTAKES_FROM else 1)
        near = [(other, steps) for other, steps in near if other in STOPWORDS or self.knows(other, readable)]
        fewest = min((steps for _, steps in near), default=0)
        best = [other for other, steps in near if steps == fewest]
        # A function word is no help for the search, and nobody knows if it was meant
        if not best or any(other in STOPWORDS or _other_ending(word, other) for other in best):
            return word
        counts = sorted(((self._count(other, readable), other) for other in best), reverse=True)
        return counts[0][1] if len(counts) == 1 or counts[0][0] >= CLEARLY_MORE * counts[1][0] else word

    def corrections(self, texts: Sequence[str], readable: Container[str]) -> Dict[str, str]:
        """Each typo in small letters, with the word of the passages in `readable` that was probably meant."""
        unknown: Dict[str, None] = {}

        def collect(word: str) -> str:
            small = word.lower()
            if len(unknown) < MAX_WORDS and small not in STOPWORDS and not self.knows(small, readable):
                unknown[small] = None
            return word

        for text in texts:
            _change_words(text, collect)
        best = {word: self._best(word, readable) for word in unknown}
        return {word: other for word, other in best.items() if other != word}

    def still_right(
        self, corrections: Dict[str, str], readable: Container[str], unchanged: Callable[[str], bool]
    ) -> Dict[str, str]:
        """Without the words whose passages were all erased, or got other readers, while the search was running."""
        return {
            typed: word
            for typed, word in corrections.items()
            if any(passage in readable and unchanged(passage) for passage in self._passages[word])
        }


def apply(text: str, corrections: Dict[str, str]) -> str:
    """The text with the right words. Capitals stay as they were typed."""

    def change(word: str) -> str:
        right = corrections.get(word.lower())
        if right is None:
            return word
        return right.upper() if word.isupper() else right.capitalize() if word[0].isupper() else right

    return _change_words(text, change)


def with_corrections(queries: List[str], corrections: Dict[str, str]) -> Tuple[List[str], str]:
    """What is searched, and the question for the reranker, which reads only one."""
    corrected = [apply(query, corrections) for query in queries]
    return list(dict.fromkeys([*queries, *corrected])), corrected[0]
