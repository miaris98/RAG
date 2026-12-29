"""Where the search loses evidence, and what to do about its last step, which prefers passages that differ.

The last step gets the 10 best passages of the reranker and returns 5. The ways to choose are compared on the passages
that the real search handed to this step, so only the choice differs.

There were two rounds, and the rule of each was committed before its run.

1. Two other ways to keep near-copies away were compared on `dev` and generated questions. Neither passed the rule. But
   the yardstick, the search without this step, found clearly more evidence.
2. The first round had overlooked that another limit already lets at most two similar passages into the reranker (see
   `poisoning.py`). It allows two because a new version of a document must not hide the old one, and the last step did
   exactly that. So the second round has one candidate: no last step. It was found in the results of the first round, so
   it is judged on questions that were not measured before.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from app.evaluation.model_choice import difference, verdict
from app.models import RetrievedChunk
from app.retrieval.reranker import tokenize_content_words

SHARE = 0.65  # the old step: 65 % for the score of a passage, 35 % against the words that it shares with a chosen one
SAME = 0.6  # a near-copy shares six of ten words with a better passage. Chosen without looking at any evidence: only
# 16 of 2,160 pairs of passages for the dev questions are that similar, and most share one or two of ten words

Passages = Sequence[RetrievedChunk]


# --- the ways to choose. All get the best passage first ---


@lru_cache(maxsize=20_000)
def _words(text: str) -> frozenset:
    return frozenset(tokenize_content_words(text))


def _shared(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _likeness(passage: RetrievedChunk, chosen: Passages) -> float:
    return max((_shared(_words(passage.parent_content), _words(one.parent_content)) for one in chosen), default=0.0)


def mmr(offered: Passages, top_k: int, scores: Optional[Sequence[float]] = None) -> List[RetrievedChunk]:
    """Maximal marginal relevance: a passage loses points for words that it shares with a chosen one."""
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
    "Old step: shared words count against a passage", "Near-copies last", "Old step with stretched scores",
    "No last step, only the score",
)  # fmt: skip
WAYS: Dict[str, Callable[[Passages, int], List[RetrievedChunk]]] = {
    TODAY: mmr,
    COPIES_LAST: near_copies_last,
    STRETCHED: stretched_mmr,
    ONLY_SCORE: lambda offered, top_k: list(offered[:top_k]),
}
CANDIDATES = (COPIES_LAST, STRETCHED)  # of the first round, the simpler one first. ONLY_SCORE was only a yardstick
IN_THE_APP = ONLY_SCORE  # since the second round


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


def decide_second_round(today: Results, new: Results, groups: Mapping[str, str]) -> Decision:
    """No last step. The questions in everyday words decide, because nothing was measured with them before.

    Near-copies are not counted here. What must hold is the protection itself, and `test_poisoning.py` attacks it.
    """
    if verdict(difference(today["everyday"], new["everyday"], "evidence_recall", groups)) != "better":
        return Decision(False, "it does not find clearly more evidence for the questions in everyday words")
    for name, text in (("mrr", "the right passage is clearly lower in the list (MRR)"), ("read", "clearly less evidence reaches the model")):
        if verdict(difference(today["everyday"], new["everyday"], name, groups)) == "worse":
            return Decision(False, text)
    return Decision(True, "it finds clearly more evidence, and nothing else gets worse")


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
SETS = {"dev": "`dev` questions", "generated": "generated questions", "everyday": "questions in everyday words"}
ROUNDS = {1: ("dev", "generated"), 2: ("everyday",)}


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


def _with_and_without(real: Sequence[Case], none: Sequence[Case], top_k: int, groups: Mapping[str, str]) -> List[str]:
    """The same questions, both without the last step: what does the reranker itself bring?"""
    a, b = (measure(cases, top_k)[ONLY_SCORE] for cases in (real, none))
    read = [[sum(one.is_relevant for one in case.offered[:top_k]) for case in cases] for cases in (real, none)]
    lines = ["| | With the reranker | Without it | Difference |", "|---|---:|---:|---|"]
    for text, name in (("Evidence found", "evidence_recall"), ("MRR", "mrr"), ("Evidence that reaches the model", "read")):
        lines.append(f"| {text} | {mean(a[name]):.3f} | {mean(b[name]):.3f} | {_change(a, b, name, groups)} |")
    average, nothing = [sum(n) / len(n) for n in read], [sum(one == 0 for one in n) for n in read]
    return [
        *lines,
        f"| Passages that the model reads | {average[0]:.2f} | {average[1]:.2f} | |",
        f"| Questions without any passage | {nothing[0]} of {len(real)} | {nothing[1]} of {len(none)} | |",
    ]


def last_step_report(
    cases: Mapping[str, Sequence[Case]], top_k: int, test: Optional[Sequence[Case]] = None,
    fallback: Optional[Mapping[str, Sequence[Case]]] = None,
) -> str:  # fmt: skip
    groups = {case.id: case.group for part in (*cases.values(), test or ()) for case in part}
    measured = {name: measure(part, top_k) for name, part in cases.items()}
    results = {way: {name: measured[name][way] for name in cases} for way in WAYS}
    _, first = choose(results, groups)
    second = decide_second_round(results[TODAY], results[ONLY_SCORE], groups)
    counts = {name: len(part) for name, part in cases.items()}
    lines = [
        "# Where the search loses evidence",
        "",
        "## What was measured",
        "",
        "- The real search with the real models on the 5,167 passages. No language model ran.",
        "- The last step of the search got the 10 best passages of the reranker and chose 5 of them. It preferred passages "
        "that share few words with the ones already chosen (maximal marginal relevance, MMR).",
        f"- **{counts['dev']} `dev` questions** that the documents answer. Claude drafted them.",
        f"- **{counts['generated']} generated questions.** A small local model wrote them from passages that no evaluation "
        "question needs. They were made to train other models that the app does not use. No person has read them all. Each "
        "one was written while looking at its passage, so it is easier than a real question.",
        f"- **{counts['everyday']} questions in everyday words.** A local model said some of the generated questions in other "
        "words. The question is new for the search, but the passage with the evidence is the same as before.",
        "- **Evidence found:** the share of the parts of a question with evidence among the 5 passages of the result.",
        "- **Evidence that reaches the model:** only counts passages above the relevance limit of 0.25.",
        f"- **Near-copy:** a passage that shares at least {SAME:.0%} of its words with a better one in the result.",
        "- Brackets hold the 95 % interval of the difference to the old step. If it holds 0, the difference is not clear.",
        "",
        "## Evidence after each step",
        "",
        "| Step | " + " | ".join(SETS[name] for name in cases) + " |",
        "|---|" + "---:|" * len(cases),
    ]
    for step in STEPS:
        lines.append(f"| {step} | " + " | ".join(f"{mean({c.id: c.steps[step] for c in part}):.3f}" for part in cases.values()) + " |")
    for text, name in (("After the old last step", "evidence_recall"), ("Of this, above the relevance limit", "read")):
        lines.append(f"| {text} | " + " | ".join(f"{mean(measured[part][TODAY][name]):.3f}" for part in cases) + " |")
    lines += [
        "",
        "## Round 1: other ways to keep near-copies away",
        "",
        "The rule was committed before the run. Known then: on the `dev` questions, the old step loses evidence for 2 of "
        "48 questions and wins none. Another way replaces it if",
        "",
        "- it finds clearly more evidence for the generated questions,",
        "- it does not find less for the `dev` questions,",
        "- MRR and the evidence that reaches the model are not clearly worse on either set,",
        "- and no more near-copies get into the result.",
        "",
    ]
    for name in ROUNDS[1]:
        lines += [f"**The {SETS[name].replace('`', '')}**", "", *_table(results, name, groups), ""]
    for name, decision in first.items():
        lines.append(f"- **{name}:** {'passes' if decision.replace else 'does not pass'}, because {decision.reason}.")
    lines += [
        "",
        "**What this round got wrong:** the search without the step was only shown to compare, because it seemed to have no "
        "protection against copies. But a limit before the reranker already lets at most two similar passages in. Two, "
        "because a new version of a document must not hide the old one. The last step did exactly that.",
        "",
        "## Round 2: no last step",
        "",
        "This idea comes from the results of round 1, so it needs questions that were not measured before. The new rule was "
        "committed before they were asked. The step goes if, for the questions in everyday words,",
        "",
        "- the search without it finds clearly more evidence,",
        "- MRR and the evidence that reaches the model are not clearly worse,",
        "- and if the [attack with copies](../../backend/tests/test_poisoning.py) is still stopped without it.",
        "",
        "After that, the `test` questions are asked once. They must not get worse.",
        "",
        *_table({way: results[way] for way in (TODAY, ONLY_SCORE)}, "everyday", groups),
        "",
        f"**{'The step goes' if second.replace else 'The step stays'}**, because {second.reason}.",
        "",
    ]
    if test and second.replace:
        scores = measure(test, top_k)
        said = "They confirm it." if confirmed(scores[TODAY], scores[ONLY_SCORE]) else "**They do not confirm it, so the step stays.**"
        table = _table({way: {"test": scores[way]} for way in (TODAY, ONLY_SCORE)}, "test", groups)
        lines += [f"## The {len(test)} `test` questions, asked once", "", *table, "", said, ""]
    if fallback:
        lines += [
            "## If the reranker is missing",
            "",
            "If the reranker cannot be loaded, the app scores a passage with the words that it shares with the question and "
            "with the places in the first searches. CI also works that way. This was measured after the decision, because "
            "the check in CI became worse. There, a small substitute without any sense for meaning replaces the search model.",
            "",
        ]
        for name, part in fallback.items():
            scores = {way: {name: values} for way, values in measure(part, top_k).items() if way in (TODAY, ONLY_SCORE)}
            lines += [f"**The {SETS[name].replace('`', '')}**", "", *_table(scores, name, groups), ""]
        lines += [
            "## An open question: what does the reranker bring?",
            "",
            "The same runs, compared in another way. Both sides have no last step. Nobody planned this comparison, so it is a "
            "lead and not a result.",
            "",
        ]
        for name, part in fallback.items():
            lines += [f"**The {SETS[name].replace('`', '')}**", "", *_with_and_without(cases[name], part, top_k, groups), ""]
        lines += [
            "More passages can bring more evidence to the model, but also more text that does not help. The two ways of "
            "scoring share one relevance limit that was not set for both. Whether the answers get better, and whether the app "
            "still says \"I do not know\" when it should, was not measured. That needs a language model.",
            "",
        ]
    return "\n".join(lines)
