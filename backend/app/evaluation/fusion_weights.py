"""Learns the weights of the three searches, and measures the gain on questions that were not used for learning.

The three rankings of a question never change, so they are taken once from the real search. Other weights only need
the fusion again, which `fuse` repeats. A test and the script compare it with the real search.

Two scores, fixed before any result was known:
- Main: evidence recall in the 15 passages that the reranker gets. The reranker sorts them again, so the weights
  matter for an answer only through this choice.
- Second: MRR in the same list, which looks at the exact place. It is more sensitive, but the reranker hides most of it.

Nested cross-validation usually has inner folds that choose a setting. Here nothing is trained for a setting, so its
mean over inner folds of equal weight is the same as its mean over all learning questions. That mean is used directly.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from app.evaluation.dataset import contains_quote
from app.evaluation.scoring import Estimate, bootstrap_difference
from app.retrieval.explain import SEARCHES, SearchWatch
from app.retrieval.poisoning import MAX_SIMILAR, SIMILAR_FROM, limit_floods, similarity

Weights = Tuple[float, float, float]
USUAL: Weights = (1.0, 1.0, 0.85)  # what the app uses for most questions
POOL = 15  # the reranker gets 3 times top_k passages
STEPS = 10
KS = (60, 10, 30, 100)
FOLDS = 5
REPEATS = 20
SCORES = {"recall": "Evidence recall in the 15 passages for the reranker (main score)", "mrr": "MRR in the same list"}


class Setting(NamedTuple):
    weights: Weights
    k: int


@dataclass(frozen=True)
class Candidate:
    id: str
    parent: str
    text: str
    ranks: Tuple[Optional[int], ...]  # in the order of SEARCHES, None if the search did not find it
    parts: frozenset  # the parts of the question that it answers
    boosts: Tuple[float, float] = (1.0, 1.0)  # for new documents and new versions
    ties: Tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    parts: int
    candidates: List[Candidate]
    app_weights: Weights
    copies: bool = field(init=False)  # if any passage is similar to two others. Otherwise the check can be skipped

    def __post_init__(self):
        texts = [candidate.text for candidate in self.candidates]
        near = Counter()
        for i, text in enumerate(texts):
            for j in range(i):
                if similarity(text, texts[j]) >= SIMILAR_FROM:
                    near.update((i, j))
        object.__setattr__(self, "copies", any(count >= MAX_SIMILAR for count in near.values()))


def case_from_watch(
    question_id: str, group: str, watch: SearchWatch, evidence: Sequence[Sequence[str]], app_weights: Weights
) -> Case:
    """`evidence` holds the accepted quotes for each part of the question."""
    ranks = [watch.ranks(search) for search in SEARCHES]
    candidates = [
        Candidate(
            id=chunk.chunk_id,
            parent=chunk.parent_id or chunk.chunk_id,
            text=chunk.content,
            ranks=tuple(rank.get(chunk.chunk_id) for rank in ranks),
            parts=frozenset(
                part
                for part, quotes in enumerate(evidence)
                if any(contains_quote(chunk.parent_content, quote) for quote in quotes)
            ),
            boosts=(chunk.freshness_boost, chunk.version_boost),
            ties=(chunk.dense_score or 0.0, chunk.sparse_score or 0.0),
        )
        for chunk in watch.fused
    ]
    return Case(question_id, group, len(evidence), candidates, app_weights)


def fuse(case: Case, weights: Weights, k: int, switch_off: bool = False) -> List[Candidate]:
    """The passages that the reranker would get, in the order of the joined ranking.

    In the app, passages of a search with weight 0 still fill the last places. `switch_off` leaves them out.
    """
    scored = []
    for candidate in case.candidates:
        joined = sum(weight / (k + rank) for weight, rank in zip(weights, candidate.ranks) if rank is not None)
        fresh, version = candidate.boosts
        scored.append((round(joined * fresh * version, 6), candidate))
    scored.sort(key=lambda one: (one[0], *one[1].ties), reverse=True)
    sections: Dict[str, list] = {}
    for score, candidate in scored:
        best = sections.setdefault(candidate.parent, [score, candidate])
        if best[1] is not candidate:
            best[0] = round(best[0] + 0.15 * score, 6)
    ordered = [c for _, c in sorted(sections.values(), key=lambda one: (one[0], *one[1].ties), reverse=True)]
    if switch_off:
        ordered = [c for c in ordered if any(w and r is not None for w, r in zip(weights, c.ranks))]
    return limit_floods(ordered, text_of=lambda c: c.text, limit=POOL) if case.copies else ordered[:POOL]


def score(case: Case, weights: Weights, k: int, switch_off: bool = False) -> Tuple[float, float]:
    """Evidence recall and MRR."""
    pool = fuse(case, weights, k, switch_off)
    found = frozenset().union(*(candidate.parts for candidate in pool))
    first = next((1 / rank for rank, candidate in enumerate(pool, start=1) if candidate.parts), 0.0)
    return len(found) / case.parts, first


def grid(ks: Sequence[int] = KS) -> List[Setting]:
    """All weights in steps of a tenth of their sum, and the usual ones. The closest to the usual ones come first."""
    total = sum(USUAL)
    weights = [
        tuple(total * share / STEPS for share in (a, b, STEPS - a - b))
        for a in range(STEPS + 1)
        for b in range(STEPS + 1 - a)
    ]
    settings = [Setting(w, k) for w in (USUAL, *weights) for k in ks]
    return sorted(settings, key=lambda s: (sum((a - b) ** 2 for a, b in zip(s.weights, USUAL)), abs(s.k - 60)))


def folds(groups: Sequence[str], count: int, seed: int) -> List[List[int]]:
    """Splits the questions into parts of similar size. All questions of a group stay together."""
    names = sorted(set(groups))
    random.Random(seed).shuffle(names)
    names.sort(key=lambda name: -groups.count(name))  # the large groups first, so that the parts get equal
    parts: List[List[int]] = [[] for _ in range(min(count, len(names)))]
    for name in names:
        min(parts, key=len).extend(number for number, group in enumerate(groups) if group == name)
    return parts


def cross_validate(
    scores: np.ndarray, groups: Sequence[str], repeats: int = REPEATS, count: int = FOLDS
) -> Tuple[np.ndarray, Counter]:
    """Learns the setting without the questions of each fold. `scores` has a row for each setting and a column for each
    question.

    Returns a table of the same shape with the share of the splits in which a question was tested with a setting, and
    how often each setting was chosen. Many random splits depend less on one lucky split.
    """
    used, chosen = np.zeros(scores.shape), Counter()
    for seed in range(repeats):
        for part in folds(groups, count, seed):
            learning = np.setdiff1d(np.arange(scores.shape[1]), part)
            best = int(np.argmax(np.round(scores[:, learning].mean(axis=1), 9)))  # the first one if several are equal
            chosen[best] += 1
            used[best, part] += 1 / repeats
    return used, chosen


def study(cases: List[Case], repeats: int = REPEATS, ks: Sequence[int] = KS) -> Dict[str, Dict[str, Any]]:
    settings, groups = grid(ks), [case.group for case in cases]
    table = np.array([[score(case, *setting) for case in cases] for setting in settings])
    fixed = {
        "usual": Setting(USUAL, 60),
        "equal": Setting((1.0, 1.0, 1.0), 60),
        "only_dense": Setting((1.0, 0.0, 0.0), 60),
        "only_bm25": Setting((0.0, 1.0, 0.0), 60),
        "only_graph": Setting((0.0, 0.0, 1.0), 60),
    }
    app = np.array([score(case, case.app_weights, 60) for case in cases])
    others = {
        name: np.array([score(case, *setting, switch_off=True) for case in cases]) for name, setting in fixed.items()
    }
    results = {}
    for column, name in enumerate(SCORES):
        scores = table[:, :, column]
        used, chosen = cross_validate(scores, groups, repeats)
        best = int(np.argmax(np.round(scores.mean(axis=1), 9)))
        results[name] = {
            "app": app[:, column],
            **{key: values[:, column] for key, values in others.items()},
            "held_out": (used * scores).sum(axis=0),
            "in_sample": scores[best],
            "used": {settings[index]: used[index] for index in chosen},
            "best": settings[best],
            "as_good": int(np.sum(scores.mean(axis=1) >= scores[best].mean() - 1e-9)),
            "settings": len(settings),
            "chosen": [(settings[index], count) for index, count in chosen.most_common()],
        }
    return results


# --- report ----------------------------------------------------------------------------------------------------------

NAMES = {
    "app": "The app today",
    "usual": "1 / 1 / 0.85 for every question",
    "equal": "All equal",
    "only_dense": "Only dense",
    "only_bm25": "Only BM25",
    "only_graph": "Only graph",
    "in_sample": "Learned, on the same questions",
    "held_out": "**Learned, on new questions**",
}
FinalScores = Dict[Setting, np.ndarray]  # evidence recall and MRR of the search result, one row for each question


def _gain(now: np.ndarray, values: np.ndarray, groups: Dict[str, str]) -> Optional[Estimate]:
    """None if nothing changed for any question."""
    if np.allclose(now, values):
        return None
    return bootstrap_difference(dict(zip(groups, map(float, now))), dict(zip(groups, map(float, values))), groups)


def _verdict(gain: Optional[Estimate]) -> str:
    return "no" if gain is None else "**better**" if gain.low > 0 else "**worse**" if gain.high < 0 else "no"


def _final_section(
    results: Dict[str, Dict[str, Any]], app: np.ndarray, final: FinalScores, groups: Dict[str, str]
) -> List[str]:
    lines = [
        "## What is left after the reranker",
        "",
        "The whole search with the learned weights and the real reranker, always on questions that were not used for "
        "learning. The scores are those of the 5 passages that the search returns. This table was added after the two "
        "tables above were known, to see if their gains reach the result.",
        "",
        "| Weights | Evidence recall | Gain | MRR | Gain |",
        "|---|---:|---|---:|---|",
        f"| The app today | {app[:, 0].mean():.3f} | | {app[:, 1].mean():.3f} | |",
    ]
    for key, label in (("recall", "Learned for evidence recall"), ("mrr", "Learned for MRR")):
        cells = []
        for column in (0, 1):
            values = sum(share * final[setting][:, column] for setting, share in results[key]["used"].items())
            gain = _gain(app[:, column], values, groups)
            text = "none"
            if gain is not None:
                text = f"{gain.mean:+.3f} ({gain.low:+.3f} to {gain.high:+.3f}), clear: {_verdict(gain)}"
            cells.append(f"{values.mean():.3f} | {text}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return [*lines, ""]


def _text(setting: Setting) -> str:
    return " / ".join(f"{weight:.2f}" for weight in setting.weights) + f", k = {setting.k}"


def fusion_report(
    results: Dict[str, Dict[str, Any]], cases: List[Case], asked: int, app: np.ndarray, final: FinalScores
) -> str:
    """`app` and `final` hold the scores of the whole search with the weights of today and with the learned ones."""
    groups = {case.id: case.group for case in cases}
    first = next(iter(results.values()))
    changed = sum(case.app_weights != USUAL for case in cases)
    lines = [
        "# Learned weights for the three searches",
        "",
        "## What was measured",
        "",
        "The app joins three rankings: dense (meaning), BM25 (words) and graph (names). A passage gets the weight of "
        "the search divided by k plus its rank, added over the searches. The app uses 1 / 1 / 0.85 and k = 60, "
        f"and changes the weights by rules for questions with an id or about a concept. This happens for {changed} of "
        "the questions below.",
        "",
        f"- {len(cases)} of the {asked} `dev` questions count, from {len(set(groups.values()))} groups on the same "
        "facts. The other questions have no passage to find.",
        "- The rankings come from the real search with the real embedding model. Only the fusion was computed again.",
        f"- Tried: {first['settings']} combinations of weights and k. One combination holds for all questions.",
        f"- **On new questions:** the questions are split into {FOLDS} parts. The weights are learned from four parts "
        f"and tested on the fifth. All questions of a group stay in one part. This is repeated with {REPEATS} random "
        "splits, and the table holds the mean.",
        "- **On the same questions:** the weights that are best for all questions, tested on these same questions. "
        "This number is too good, because luck helped to choose them.",
        "- **Only one search:** the other two are switched off. One search hands on at most 10 passages for each "
        "version of the question, so the reranker can get fewer than 15.",
        "",
        "The main score was fixed before any result was known. The reranker sorts the 15 passages again, so the "
        "weights matter mostly by choosing which 15 it gets.",
        "",
    ]
    for key, title in SCORES.items():
        result = results[key]
        lines += [
            f"## {title}",
            "",
            "| Weights | Score | Gain over the app today | 95 % interval | Clear? |",
            "|---|---:|---:|---|---|",
        ]
        for name, label in NAMES.items():
            line = f"| {label} | {result[name].mean():.3f} |"
            if name == "app":
                lines.append(line + " | | |")
                continue
            gain = _gain(result["app"], result[name], groups)
            if gain is None:
                lines.append(line + " +0.000 | the same for every question | no |")
                continue
            clear = "too good, do not use" if name == "in_sample" else _verdict(gain)
            lines.append(f"{line} {gain.mean:+.3f} | {gain.low:+.3f} to {gain.high:+.3f} | {clear} |")
        runs = sum(count for _, count in result["chosen"])
        often = ", ".join(f"{_text(setting)} ({count / runs:.0%})" for setting, count in result["chosen"][:3])
        lines += [
            "",
            f"Best on all questions (dense / BM25 / graph): {_text(result['best'])}. {result['as_good']} of the "
            f"{result['settings']} combinations are equally good there. Chosen most often in the {runs} learning runs: "
            f"{often}. {len(result['chosen'])} different combinations were chosen at least once.",
            "",
        ]
    lines += _final_section(results, app, final, groups)
    lines += ["## What it means", ""]
    for key, name in (("recall", "Evidence recall"), ("mrr", "MRR")):
        now, seen, new = (results[key][which].mean() for which in ("app", "in_sample", "held_out"))
        lines.append(
            f"- **{name} before the reranker:** the learned weights gain {seen - now:+.3f} on the questions that they "
            f"were learned from, and {new - now:+.3f} on new ones. The difference of {seen - new:.3f} is what one "
            "would promise too much."
        )
    lines += [
        "- **What counts is the table after the reranker.** The app should only change if a gain is clear there.",
        "",
        "## How far to trust this",
        "",
        f"- {len(cases)} questions are few. One question more or less changes a score by about {1 / len(cases):.3f}.",
        "- The intervals draw groups of questions, but they do not repeat the learning. The true uncertainty is a "
        "little larger.",
        "- Two scores were tested. The second one was named before the test, but only the main score was meant to "
        "decide.",
        "- The questions were drafted by Claude. Real users may ask in other words, and then other weights may "
        "be best.",
        "- Nothing in the app was changed because of this report.",
        "",
    ]
    return "\n".join(lines)
