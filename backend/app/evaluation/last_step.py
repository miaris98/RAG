"""Where the search loses evidence, and what to do about its last step, which prefers passages that differ.

The last step gets the 10 best passages of the reranker and returns 5. The ways to choose are compared on the passages
that the real search handed to this step, so only the choice differs.

This file was committed before the ways were compared on the generated questions. Known at that time, from the 48 `dev`
questions: today's step loses evidence for 2 questions and wins none.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from app.evaluation.model_choice import difference, verdict
from app.models import RetrievedChunk
from app.retrieval.postprocessor import jaccard_similarity

SHARE = 0.65  # today: 65 % for the score of a passage, 35 % against the words that it shares with a chosen one
SAME = 0.6  # a near-copy shares six of ten words with a better passage. Chosen without looking at any evidence: only
# 16 of 2,160 pairs of passages for the dev questions are that similar, and most share one or two of ten words

Passages = Sequence[RetrievedChunk]


# --- the ways to choose. All get the best passage first ---


def _likeness(passage: RetrievedChunk, chosen: Passages) -> float:
    return max((jaccard_similarity(passage.parent_content, one.parent_content) for one in chosen), default=0.0)


def mmr(offered: Passages, top_k: int, scores: Optional[Sequence[float]] = None) -> List[RetrievedChunk]:
    """Maximal marginal relevance with the numbers of the app, see `ContextPostProcessor.select_mmr`."""
    if len(offered) <= top_k:
        return list(offered)
    left = list(zip(offered, [one.calibrated_prob for one in offered] if scores is None else scores))
    chosen = [left.pop(0)[0]]
    while len(chosen) < top_k:
        best = max(range(len(left)), key=lambda n: SHARE * left[n][1] - (1 - SHARE) * _likeness(left[n][0], chosen))
        chosen.append(left.pop(best)[0])
    return chosen


def stretched_mmr(offered: Passages, top_k: int) -> List[RetrievedChunk]:
    """The same, but the best passage of the list counts as 1 and the last one as 0."""
    scores = [one.calibrated_prob for one in offered]
    span = (max(scores) - min(scores)) if scores else 0.0
    return mmr(offered, top_k, [(score - min(scores)) / span if span else 1.0 for score in scores])


def near_copies_last(offered: Passages, top_k: int) -> List[RetrievedChunk]:
    """The order of the scores. A near-copy of a better passage only gets a place that nobody else needs."""
    chosen: List[RetrievedChunk] = []
    copies: List[RetrievedChunk] = []
    for passage in offered:
        (copies if _likeness(passage, chosen) >= SAME else chosen).append(passage)
    return [*chosen, *copies][:top_k]


TODAY, COPIES_LAST, STRETCHED, ONLY_SCORE = (
    "Today: words shared with a chosen passage count against the score", "Near-copies last",
    "As today, with stretched scores", "Only the score",
)  # fmt: skip
WAYS: Dict[str, Callable[[Passages, int], List[RetrievedChunk]]] = {
    TODAY: mmr,
    COPIES_LAST: near_copies_last,
    STRETCHED: stretched_mmr,
    ONLY_SCORE: lambda offered, top_k: list(offered[:top_k]),
}
CANDIDATES = (COPIES_LAST, STRETCHED)  # the simpler one first. ONLY_SCORE is a yardstick: it lets every copy in


# --- scores ---


@dataclass(frozen=True)
class Case:
    """One question at the last step."""

    id: str
    group: str
    parts: int
    offered: List[RetrievedChunk]
    answers: List[frozenset]  # for each offered passage, the parts of the question that it answers
    steps: Dict[str, float]  # the share of the parts with evidence after each step of the search


def score(case: Case, chosen: Passages) -> Dict[str, float]:
    """`read` only counts passages above the relevance limit, because the model gets no others."""
    answers = {one.chunk_id: parts for one, parts in zip(case.offered, case.answers)}
    found = [answers[one.chunk_id] for one in chosen]
    read = [answers[one.chunk_id] for one in chosen if one.is_relevant]
    return {
        "evidence_recall": len(frozenset().union(*found)) / case.parts,
        "mrr": next((1 / rank for rank, parts in enumerate(found, start=1) if parts), 0.0),
        "read": len(frozenset().union(*read)) / case.parts,
        "copies": float(sum(_likeness(one, chosen[:place]) >= SAME for place, one in enumerate(chosen))),
    }


Scores = Dict[str, Dict[str, float]]  # for each score, the value of every question
Results = Mapping[str, Scores]  # for "generated" and "dev"


def measure(cases: Sequence[Case], top_k: int) -> Dict[str, Scores]:
    result: Dict[str, Scores] = {}
    for name, choose_from in WAYS.items():
        rows = {case.id: score(case, choose_from(case.offered, top_k)) for case in cases}
        result[name] = {key: {number: row[key] for number, row in rows.items()} for key in next(iter(rows.values()))}
    return result


# --- the rule ---


def mean(values: Mapping[str, float]) -> float:
    return sum(values.values()) / len(values)


class Decision(NamedTuple):
    replace: bool
    reason: str


def decide(today: Results, new: Results, groups: Mapping[str, str]) -> Decision:
    """The generated questions decide, because there are many of them. The dev questions must not get worse."""
    if verdict(difference(today["generated"], new["generated"], "evidence_recall", groups)) != "better":
        return Decision(False, "it does not find clearly more evidence for the generated questions")
    if mean(new["dev"]["evidence_recall"]) < mean(today["dev"]["evidence_recall"]):
        return Decision(False, "it finds less evidence for the dev questions")
    for name, text in (("mrr", "the right passage is clearly lower in the list (MRR)"), ("read", "clearly less evidence reaches the model")):
        for questions in ("generated", "dev"):
            if verdict(difference(today[questions], new[questions], name, groups)) == "worse":
                return Decision(False, f"{text}, {questions} questions")
    if mean(new["generated"]["copies"]) > mean(today["generated"]["copies"]):
        return Decision(False, "more near-copies get into the result")
    return Decision(True, "it finds clearly more evidence, and nothing else gets worse")


def choose(results: Mapping[str, Results], groups: Mapping[str, str]) -> Tuple[Optional[str], Dict[str, Decision]]:
    """The candidate with the most evidence among those that pass. With the same evidence, the simpler one."""
    decisions = {name: decide(results[TODAY], results[name], groups) for name in CANDIDATES}
    passed = [name for name in CANDIDATES if decisions[name].replace]
    best = max(passed, key=lambda name: mean(results[name]["generated"]["evidence_recall"]), default=None)
    return best, decisions


def confirmed(today: Scores, new: Scores) -> bool:
    """Asked once, for the chosen way: the test questions must not get worse. They are too few to show a clear gain."""
    return all(mean(new[name]) >= mean(today[name]) for name in ("evidence_recall", "read"))


def evidence_in(quotes: Mapping[Any, Sequence[str]], text: str) -> frozenset:
    """`quotes` holds the accepted quotes for each part of the question."""
    from app.evaluation.dataset import contains_quote

    return frozenset(part for part, accepted in quotes.items() if any(contains_quote(text, quote) for quote in accepted))


# --- report ---

STEPS = (
    "Found by one of the three searches", "One passage for each section", "The 15 passages for the reranker",
    "Its 5 best by the raw score", "5 best after adding shared words", "5 best after the rule for \"not\"",
)  # fmt: skip
SETS = {"dev": "`dev` questions", "generated": "generated questions"}


def _change(today: Scores, new: Scores, name: str, groups: Mapping[str, str]) -> str:
    estimate = difference(today, new, name, groups)
    if estimate is None:
        return "none on any question"
    return f"{estimate.mean:+.3f} ({estimate.low:+.3f} to {estimate.high:+.3f}), {verdict(estimate)}"


def _table(results: Mapping[str, Results], questions: str, groups: Mapping[str, str]) -> List[str]:
    lines = [
        "| Last step | Evidence found | Difference | MRR | Difference | Evidence that reaches the model | Difference | Near-copies per question |",
        "|---|---:|---|---:|---|---:|---|---:|",
    ]
    for way, result in results.items():
        cells = []
        for name in ("evidence_recall", "mrr", "read"):
            change = "" if way == TODAY else _change(results[TODAY][questions], result[questions], name, groups)
            cells.append(f"{mean(result[questions][name]):.3f} | {change}")
        lines.append(f"| {way} | " + " | ".join(cells) + f" | {mean(result[questions]['copies']):.2f} |")
    return lines


def last_step_report(cases: Mapping[str, Sequence[Case]], top_k: int, test: Optional[Sequence[Case]] = None) -> str:
    groups = {case.id: case.group for part in (*cases.values(), test or ()) for case in part}
    measured = {name: measure(part, top_k) for name, part in cases.items()}
    results = {way: {name: measured[name][way] for name in cases} for way in WAYS}
    best, decisions = choose(results, groups)
    counts = {name: len(part) for name, part in cases.items()}
    lines = [
        "# Where the search loses evidence",
        "",
        "## What was measured",
        "",
        "- The real search with the real models on the 5,167 passages. No language model ran.",
        f"- **{counts['dev']} `dev` questions** that the documents answer. Claude drafted them.",
        f"- **{counts['generated']} generated questions.** A small local model wrote them from passages that no evaluation "
        "question needs. They were made to train other models that the app does not use. No person has read them all. Each "
        "one was written while looking at its passage, so it is easier than a real question.",
        "- **Evidence found:** the share of the parts of a question with evidence among the 5 passages of the result.",
        "- **Evidence that reaches the model:** only counts passages above the relevance limit of 0.25.",
        f"- **Near-copy:** a passage that shares at least {SAME:.0%} of its words with a better one in the result.",
        "- Brackets hold the 95 % interval of the difference to today. If it holds 0, the difference is not clear.",
        "",
        "## Evidence after each step",
        "",
        "| Step | " + " | ".join(SETS[name] for name in cases) + " |",
        "|---|" + "---:|" * len(cases),
    ]
    for step in STEPS:
        lines.append(f"| {step} | " + " | ".join(f"{mean({c.id: c.steps[step] for c in part}):.3f}" for part in cases.values()) + " |")
    for text, name in (("After the last step, which is the result", "evidence_recall"), ("Of this, above the relevance limit", "read")):
        lines.append(f"| {text} | " + " | ".join(f"{mean(measured[part][TODAY][name]):.3f}" for part in cases) + " |")
    lines += [
        "",
        "## The rule",
        "",
        "This rule was committed before the ways were compared on the generated questions. What was known then: on the "
        "`dev` questions, today's step loses evidence for 2 of 48 questions and wins none. A way replaces today's step if",
        "",
        "- it finds clearly more evidence for the generated questions,",
        "- it does not find less for the `dev` questions,",
        "- MRR and the evidence that reaches the model are not clearly worse on either set,",
        "- and no more near-copies get into the result.",
        "",
        "After that, the `test` questions are asked once. They must not get worse.",
        "",
    ]
    for name in cases:
        title = SETS[name].replace("`", "")
        lines += [f"## The ways to choose, {title}", "", *_table(results, name, groups), ""]
    lines += [f"\"{ONLY_SCORE}\" is only there to compare. Nothing would hold back near-copies.", "", "## Decision", ""]
    for name, decision in decisions.items():
        lines.append(f"- **{name}:** {'passes' if decision.replace else 'does not pass'}, because {decision.reason}.")
    lines += ["", f"**Chosen: {best}.**" if best else "**Nothing passes, so nothing is changed.**", ""]
    if test and best:
        scores = measure(test, top_k)
        said = "They confirm the choice." if confirmed(scores[TODAY], scores[best]) else "**They do not confirm it, so nothing is changed.**"
        lines += [f"## The {len(test)} `test` questions, asked once", "", *_table({w: {"test": scores[w]} for w in (TODAY, best)}, "test", groups), "", said, ""]
    return "\n".join(lines)
