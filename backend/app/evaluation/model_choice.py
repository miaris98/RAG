"""Compares the search models of the app with other small ones: embeddings, word search and reranker.

This file holds the rule for the decision, the parts that need no model, and the report. The real models are in
`study_models.py`, so that the tests can use small stand-ins. The app itself changes nothing because of this.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Callable, Collection, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from app.evaluation.scoring import Estimate, bootstrap_difference

# The rule. It was committed before the first real run.
LARGEST_LOSS = 0.05  # a cheaper model may replace the current one only if the interval excludes a larger loss than this
CHEAPER = 0.5  # clearly cheaper: at most half of the time or half of the memory
OTHER_COST = 1.5  # and the other of the two costs may grow at most by this factor

SEARCHING = "Represent this sentence for searching relevant passages: "
# The first one is the model of the app. The prefixes come from the model cards.
EMBEDDING_MODELS: Tuple[Dict[str, str], ...] = (
    {"model": "sentence-transformers/all-MiniLM-L6-v2", "question": "", "passage": ""},
    {"model": "BAAI/bge-small-en-v1.5", "question": SEARCHING, "passage": ""},
    {"model": "intfloat/e5-small-v2", "question": "query: ", "passage": "passage: "},
    {"model": "Snowflake/snowflake-arctic-embed-s", "question": SEARCHING, "passage": ""},
    {"model": "ibm-granite/granite-embedding-small-english-r2", "question": "", "passage": ""},
)
SPARSE_MODELS: Tuple[Dict[str, str], ...] = (
    {"model": "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill"},
    {"model": "opensearch-project/opensearch-neural-sparse-encoding-doc-v2-mini"},
)
LATE_MODEL = {"model": "answerdotai/answerai-colbert-small-v1"}

Scores = Dict[str, Dict[str, float]]  # evidence_recall and mrr, each for every question


# --- the rule ---


class Cost(NamedTuple):
    ms: float  # for one question
    megabytes: float  # what must be in memory to answer questions: weights and stored passages


class Decision(NamedTuple):
    replace: bool
    reason: str


def difference(old: Scores, new: Scores, name: str, groups: Mapping[str, str]) -> Optional[Estimate]:
    """None if no question changed."""
    return None if old[name] == new[name] else bootstrap_difference(old[name], new[name], dict(groups))


def verdict(estimate: Optional[Estimate]) -> str:
    if estimate is None or estimate.low <= 0 <= estimate.high:
        return "not clear"
    return "better" if estimate.low > 0 else "worse"


def decide(old: Scores, new: Scores, groups: Mapping[str, str], old_cost: Cost, new_cost: Cost) -> Decision:
    """Looks only at the whole search: a better single search is worth nothing if the reranker levels it out."""
    recall, mrr = (difference(old, new, name, groups) for name in ("evidence_recall", "mrr"))
    if verdict(recall) == "worse":
        return Decision(False, "it finds clearly less evidence")
    if verdict(mrr) == "worse":
        return Decision(False, "the right passage is clearly lower in the list (MRR)")
    if verdict(recall) == "better":
        return Decision(True, "it finds clearly more evidence")
    if recall is not None and recall.low < -LARGEST_LOSS:
        return Decision(False, f"it is not clearly better, and a loss of {-recall.low:.3f} evidence recall is possible")
    ms, megabytes = new_cost.ms / old_cost.ms, new_cost.megabytes / old_cost.megabytes
    if min(ms, megabytes) <= CHEAPER and max(ms, megabytes) <= OTHER_COST:
        return Decision(True, "it loses little or no evidence and is clearly cheaper")
    return Decision(False, f"it is not clearly better, and the rule does not call it clearly cheaper ({ms:.2g}x time, {megabytes:.2g}x memory)")


# --- word search ---


def bm25_weights(bm25: Any) -> List[Dict[str, float]]:
    """What each word of each passage adds to the score of a question that has this word once."""
    weights = []
    for frequencies, length in zip(bm25.doc_freqs, bm25.doc_len):
        base = bm25.k1 * (1.0 - bm25.b + bm25.b * (length / bm25.avgdl))
        weights.append({word: bm25.idf[word] * tf * (bm25.k1 + 1.0) / (tf + base) for word, tf in frequencies.items()})
    return weights


class InvertedIndex:
    """For each word, the passages that have it, with their weights. BM25 and the learned models use the same index, so
    that the times compare the methods and not two programs."""

    def __init__(self, lists: Dict[Any, Tuple[np.ndarray, np.ndarray]], passages: int):
        self._lists, self._passages = lists, passages
        self.postings = sum(len(rows) for rows, _ in lists.values())
        self.nbytes = sum(rows.nbytes + weights.nbytes for rows, weights in lists.values())

    @classmethod
    def of(cls, passages: Iterable[Mapping[Any, float]], count: int) -> "InvertedIndex":
        lists: Dict[Any, Tuple[List[int], List[float]]] = {}
        for row, weights in enumerate(passages):
            for word, weight in weights.items():
                rows, values = lists.setdefault(word, ([], []))
                rows.append(row)
                values.append(weight)
        packed = {
            word: (np.array(rows, dtype=np.int32), np.array(values, dtype=np.float32))
            for word, (rows, values) in lists.items()
        }
        return cls(packed, count)

    def scores(self, question: Mapping[Any, float]) -> np.ndarray:
        total = np.zeros(self._passages, dtype=np.float32)
        for word, weight in question.items():
            if word in self._lists:
                rows, values = self._lists[word]
                total[rows] += weight * values
        return total


class Words(list):
    """The words of a question for BM25, together with the question itself."""

    text: str = ""


def remembering(tokenize: Callable[[str], List[str]]) -> Callable[[str], Words]:
    def words(text: str) -> Words:
        found = Words(tokenize(text))
        found.text = text
        return found

    return words


class LearnedWordSearch:
    """Takes the place of the BM25 object in the engine. It needs `remembering` around the function that finds words."""

    def __init__(self, index: InvertedIndex, question_weights: Callable[[str], Mapping[Any, float]]):
        self._index, self._weights = index, question_weights

    def get_scores(self, words: Words) -> List[float]:
        return self._index.scores(self._weights(words.text)).tolist()


# --- late interaction ---


CLS, SEP, MASK, QUESTION_MARK, PASSAGE_MARK = 101, 102, 103, 1, 2  # numbers of the tokens in the vocabulary of BERT
LATE_LONGEST = 512


def late_question(tokens: Sequence[int]) -> Tuple[List[int], List[int]]:
    """The tokens for ColBERT, and which of them the model reads. The masks at the end get vectors too: the model learned
    to put words there that would fit. The length is 32 or the next multiple of 16, as the model card recommends."""
    ids = [CLS, QUESTION_MARK, *tokens[: LATE_LONGEST - 3], SEP]
    empty = max(32, -(-len(ids) // 16) * 16) - len(ids)
    return ids + [MASK] * empty, [1] * len(ids) + [0] * empty


def late_passage(tokens: Sequence[int], skipped: Collection[int]) -> Tuple[List[int], List[int]]:
    """The tokens for ColBERT, and the places that get a vector. Punctuation gets none."""
    ids = [CLS, PASSAGE_MARK, *tokens[: LATE_LONGEST - 3], SEP]
    return ids, [place for place, token in enumerate(ids) if token not in skipped]


def maxsim(question: np.ndarray, passage: np.ndarray) -> float:
    """For each token of the question the most similar token of the passage, added up."""
    return float((question @ passage.astype(np.float32).T).max(axis=1).sum())


class LateReranker:
    """Has the same `predict` as a cross-encoder. The vectors of a passage do not depend on the question, so they are
    made once and kept."""

    def __init__(self, model: Any, turn: Callable[[float], float] = float):
        self.model, self.turn = model, turn
        self._passages: Dict[str, np.ndarray] = {}

    def prepare(self, texts: Iterable[str]) -> None:
        if missing := [text for text in dict.fromkeys(texts) if text not in self._passages]:
            self._passages.update(zip(missing, self.model.passages(missing)))

    def predict(self, pairs: Sequence[Tuple[str, str]]) -> List[float]:
        self.prepare(text for _, text in pairs)
        questions = {question: self.model.question(question) for question in dict.fromkeys(q for q, _ in pairs)}
        return [self.turn(maxsim(questions[question], self._passages[text])) for question, text in pairs]


def same_range(new: Sequence[float], old: Sequence[float]) -> Callable[[float], float]:
    """A straight line that gives the new scores the mean and the spread of the old ones. It uses no labels."""
    spread = float(np.std(new))
    slope = float(np.std(old)) / spread if spread else 0.0
    middle, target = float(np.mean(new)), float(np.mean(old))
    return lambda score: target + slope * (score - middle)


# --- time and length ---


def milliseconds(
    ways: Mapping[str, Callable[[Any], Any]],
    questions: Sequence[Any],
    rounds: int = 3,
    clock: Callable[[], float] = time.perf_counter,
) -> Dict[str, float]:
    """The median time for one question. The ways take turns, so that a hot and slow computer affects all of them."""
    for way in ways.values():
        way(questions[0])
    times: Dict[str, List[float]] = {name: [] for name in ways}
    for turn in range(rounds):
        for number, question in enumerate(questions):
            order = list(ways) if (turn + number) % 2 == 0 else list(reversed(list(ways)))
            for name in order:
                begin = clock()
                ways[name](question)
                times[name].append(clock() - begin)
    return {name: 1000.0 * median(values) for name, values in times.items()}


def cut_passages(lengths: Iterable[int], longest: int) -> int:
    return sum(length > longest for length in lengths)


# --- report ---


@dataclass(frozen=True)
class Row:
    """One model. The first row of a report is the model of the app."""

    name: str
    licence: str
    cost: Cost
    alone: Scores
    whole: Scores
    facts: Dict[str, str] = field(default_factory=dict)  # more columns for the table of costs


def _signed(value: float) -> str:
    return f"{round(value, 3) + 0.0:+.3f}"


def _score_table(rows: Sequence[Row], which: str, groups: Mapping[str, str]) -> List[str]:
    lines = ["| Search with | Evidence recall | Difference | Clear? | MRR | Difference | Clear? |", "|---|---:|---|---|---:|---|---|"]
    base: Scores = getattr(rows[0], which)
    for row in rows:
        scores, cells = getattr(row, which), []
        for name in ("evidence_recall", "mrr"):
            cells.append(f"{sum(scores[name].values()) / len(scores[name]):.3f}")
            d = difference(base, scores, name, groups)
            if row is rows[0]:
                cells += ["", ""]
            elif d is None:
                cells += ["none on any question", "not clear"]
            else:
                cells += [f"{_signed(d.mean)} ({_signed(d.low)} to {_signed(d.high)})", verdict(d)]
        lines.append(f"| {row.name} | " + " | ".join(cells) + " |")
    return [*lines, ""]


def report(
    title: str, measured: Sequence[str], rows: Sequence[Row], groups: Mapping[str, str], asked: int,
    notes: Sequence[str], limits: Sequence[str],
) -> str:  # fmt: skip
    base, facts = rows[0], list(rows[0].facts)
    count = len(base.whole["evidence_recall"])
    lines = [
        f"# {title}",
        "",
        "## What was measured",
        "",
        *(f"- {line}" for line in measured),
        f"- {count} of the {asked} `dev` questions count, because the documents answer them. The first row of each table is "
        "the app today. Brackets hold the 95 % interval of the difference to it. If it holds 0, the difference is not clear.",
        "",
        "## The rule",
        "",
        "This rule was fixed before the first run. It only looks at the whole search. A candidate can replace the current "
        "one if its MRR is not clearly worse, and one of these holds:",
        "",
        "- Its evidence recall is clearly better.",
        f"- It loses little or nothing, which means that the interval excludes a loss of more than {LARGEST_LOSS} evidence "
        f"recall. And it needs at most {CHEAPER:.0%} of the time or of the memory, and at most {OTHER_COST} times the other one.",
        "",
        "## Time and size",
        "",
        "| Search with | Licence | " + "".join(f"{fact} | " for fact in facts) + "ms per question | MB in memory |",
        "|---|---|" + "---:|" * (len(facts) + 2),
    ]
    for row in rows:
        cells = [row.name, row.licence, *(row.facts[fact] for fact in facts), f"{row.cost.ms:.2f}", f"{row.cost.megabytes:.1f}"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", *(line for note in notes for line in (note, ""))]
    lines += ["## One search alone", "", "What this part finds without the help of the others.", ""]
    lines += _score_table(rows, "alone", groups)
    lines += ["## The whole search", "", "All three searches joined and then reranked, as in the app. Only this table decides.", ""]
    lines += [*_score_table(rows, "whole", groups), "## Decision", ""]
    for row in rows[1:]:
        decision = decide(base.whole, row.whole, groups, base.cost, row.cost)
        result = f"a candidate to replace {base.name}" if decision.replace else f"keep {base.name}"
        lines.append(f"- **{row.name}:** {result}, because {decision.reason}.")
    lines += [
        "",
        "Nothing in the app was changed. A candidate must first be confirmed once on the `test` questions.",
        "",
        "## How far to trust this",
        "",
        f"- {count} questions are few. One question more or less changes a score by about {1 / count:.3f}.",
        f"- {len(rows) - 1} candidate{'s were' if len(rows) > 2 else ' was'} compared. The more there are, the more likely one looks better or worse by luck.",
        "- **Not clear** does not mean that there is no difference. So few questions cannot show a small one.",
        "- The questions were drafted by Claude. Real users may ask in other words.",
        "- The times were measured on the CPU of one laptop, on which other programs can run at the same time.",
        *(f"- {line}" for line in limits),
        "",
    ]
    return "\n".join(lines)
