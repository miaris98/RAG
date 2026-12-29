"""Combines a few grades from a person with many grades from the judge (prediction-powered inference).

The judge grades every answer, but it may be wrong. A person is right, but grades only a few. The estimate starts with
the mean of the judge and corrects it by the mistakes that the person found:

    trust * mean of the judge over all answers + mean of (person - trust * judge) over the answers of the person

`trust` is learned from the answers that both graded. A useless judge gets 0, and then only the person counts. So a bad
judge cannot make the estimate wrong, it only stops being a help. Method: Angelopoulos and others, "PPI++" (2023).

Two things differ from the paper:
- The answers for the person are not a plain random sample. Every question type gives about the same number of them, so
  rare types are graded more often. Each type is therefore estimated alone, and then weighted by its size.
- The interval is about these saved answers: what would the person say on average, if they graded all of them? It says
  nothing about other questions. The reports show that uncertainty separately.

Other AIs can take the place of the person. Then the result says what they would say, and it can only be as good as they are.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import NormalDist, fmean
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from app.evaluation.dataset import Question
from app.evaluation.experiment import reference_hash
from app.evaluation.labelling import answer_hash
from app.evaluation.scoring import Estimate, judged_scores

SHARED = 3  # how many labels the shared part counts for


@dataclass(frozen=True)
class Graded:
    kind: str  # the question type
    judge: float  # 1 if the judge says that the system did the right thing, otherwise 0
    person: Optional[float] = None  # the same from the person, or None without a label


def _t_limit(freedom: float, chance: float = 0.975) -> float:
    """The limit of Student's t distribution (Cornish-Fisher series). Few labels need a wider interval."""
    z, v = NormalDist().inv_cdf(chance), freedom
    return z + (z**3 + z) / (4 * v) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * v**2) + (
        3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z
    ) / (384 * v**3)


def _by_kind(answers: Sequence[Graded]) -> List[List[Graded]]:
    kinds: Dict[str, List[Graded]] = defaultdict(list)
    for answer in answers:
        kinds[answer.kind].append(answer)
    return list(kinds.values())


def _labelled(answers: Sequence[Graded]) -> List[Graded]:
    return [answer for answer in answers if answer.person is not None]


def learned_trust(answers: Sequence[Graded]) -> float:
    """How far the grades of the person follow those of the judge within a question type, from 0 to 1."""
    both = spread = 0.0
    for labelled in filter(None, map(_labelled, _by_kind(answers))):
        judge, person = fmean(a.judge for a in labelled), fmean(a.person for a in labelled)
        both += sum((a.judge - judge) * (a.person - person) for a in labelled)
        spread += sum((a.judge - judge) ** 2 for a in labelled)
    return min(1.0, max(0.0, both / spread)) if spread else 0.0


def combine(answers: Sequence[Graded], trust: Optional[float] = None) -> Optional[Estimate]:
    """The share of right answers with a 95 % interval, or None if a question type has no label from the person."""
    kinds = _by_kind(answers)
    if not kinds or not all(map(_labelled, kinds)):
        return None
    trust = learned_trust(answers) if trust is None else trust
    mean, squares, labels, parts = 0.0, [], 0, []
    for kind in kinds:
        labelled, weight = _labelled(kind), len(kind) / len(answers)
        corrections = [a.person - trust * a.judge for a in labelled]
        correction = fmean(corrections)
        mean += weight * (trust * fmean(a.judge for a in kind) + correction)
        squares.append(sum((value - correction) ** 2 for value in corrections))
        parts.append((len(labelled), weight**2 * (1 - len(labelled) / len(kind)) / len(labelled)))
        labels += len(labelled)
    # Two made-up mistakes of the judge, or ten labels without a mistake would promise that there is none at all.
    shared = (sum(squares) + 2) / (labels - len(kinds) + 2)
    # A few labels of one type say little about how much the corrections differ there, so all types share a part.
    errors = [(part * (own + SHARED * shared) / (count - 1 + SHARED), count) for own, (count, part) in zip(squares, parts)]
    error = sum(value for value, _ in errors)
    if not error:  # the person graded everything
        return Estimate(mean, mean, mean, labels)
    # One large type can decide alone, and then only its labels count for the certainty (Welch-Satterthwaite).
    freedom = error**2 / sum(value**2 / (count - 1 + SHARED) for value, count in errors)
    margin = _t_limit(freedom) * math.sqrt(error)
    return Estimate(mean, max(0.0, mean - margin), min(1.0, mean + margin), labels)


def graded_answers(
    runs: Mapping[str, Mapping], questions: Mapping[str, Question], labels: Sequence[Mapping]
) -> List[Graded]:
    """Every different answer of these runs once, with the grade of the judge and, if there is one, of the person."""
    person = {
        (label["id"], label["answer_hash"]): label["content"]
        for label in labels
        if label["id"] in questions and label["reference"] == reference_hash(questions[label["id"]])
    }
    found: Dict[Tuple[str, str], Graded] = {}
    for name in sorted(runs):
        for record in runs[name]["records"]:
            judge = record["scores"].get("correct", record["scores"].get("correct_refusal"))
            key = (record["id"], answer_hash(record))
            if record["model_failed"] or judge is None or key in found or record["id"] not in questions:
                continue
            grade = None
            if key in person:
                scores = judged_scores(questions[record["id"]], person[key], None)
                grade = scores.get("correct", scores.get("correct_refusal"))
            found[key] = Graded(record["type"], judge, grade)
    return list(found.values())


# --- simulation ------------------------------------------------------------------------------------------------------

# How often the simulated judge calls a wrong answer right, and a right one wrong.
JUDGES = {"good": (0.1, 0.05), "lenient": (0.4, 0.05), "guesses": (0.5, 0.5)}
RUNS = 2000


def _pick(kinds: Sequence[str], labels: int, rng: random.Random) -> set:
    """The same way in which `choose_answers` picks answers for the person: one of each question type in turn."""
    places: Dict[str, List[int]] = defaultdict(list)
    for place, kind in enumerate(kinds):
        places[kind].append(place)
    for items in places.values():
        rng.shuffle(items)
    chosen: set = set()
    while len(chosen) < min(labels, len(kinds)):
        for kind in sorted(places):
            if places[kind] and len(chosen) < labels:
                chosen.add(places[kind].pop())
    return chosen


def _simple_interval(values: Sequence[float]) -> Tuple[float, float]:
    """What one would write down without thinking about the way in which the answers were picked."""
    mean = fmean(values)
    margin = NormalDist().inv_cdf(0.975) * math.sqrt(mean * (1 - mean) / len(values))
    return mean - margin, mean + margin


def simulate(judge: str, sizes: Mapping[str, int], labels: int, runs: Optional[int] = None) -> Dict[str, Dict[str, float]]:
    """SIMULATED grades with a known truth: how often does each way of counting hold what its interval promises?

    In each run, every question type gets its own share of right answers, from 20 % to 100 %.
    """
    wrong_as_right, right_as_wrong = JUDGES[judge]
    rng = random.Random(0)
    runs = runs or RUNS
    kinds = [kind for kind, size in sizes.items() for _ in range(size)]
    totals = {name: [0, 0.0] for name in ("judge", "plain", "labels", "both")}
    for _ in range(runs):
        shares = {kind: rng.uniform(0.2, 1.0) for kind in sizes}
        truth = [float(rng.random() < shares[kind]) for kind in kinds]
        chosen = _pick(kinds, labels, rng)
        graded = [
            Graded(kind, float(rng.random() < (1 - right_as_wrong if right else wrong_as_right)), right if i in chosen else None)
            for i, (kind, right) in enumerate(zip(kinds, truth))
        ]
        alone, both = combine(graded, trust=0.0), combine(graded)
        intervals = {
            "judge": _simple_interval([a.judge for a in graded]),
            "plain": _simple_interval([a.person for a in _labelled(graded)]),
            "labels": (alone.low, alone.high),
            "both": (both.low, both.high),
        }
        for name, (low, high) in intervals.items():
            totals[name][0] += low <= fmean(truth) <= high
            totals[name][1] += (high - low) / 2
    return {name: {"holds": holds / runs, "margin": margin / runs} for name, (holds, margin) in totals.items()}


# --- report ----------------------------------------------------------------------------------------------------------

WAYS = {
    "judge": "Only the judge",
    "plain": "Only the labels, plain average",
    "labels": "Only the labels, each type weighted",
    "both": "**Labels and judge together**",
}


def _result_section(
    runs: Mapping[str, Mapping],
    questions: Mapping[str, Question],
    labels: Sequence[Mapping],
    grader: str,
    everything: Sequence[Mapping],
) -> List[str]:
    if not labels:
        return ["No person has graded an answer yet, so there is no real result. This command writes it here afterwards."]
    lines = [
        "The share of answers in which the system did the right thing. An interval is missing if a question type has no label.",
        "",
        f"| Saved run | Answers | Graded by {'a' if grader == 'person' else 'the'} {grader} | Only the judge | Labels and judge together |"
        + (" All answers graded |" if everything else ""),
        "|---|---:|---:|---:|---:|" + ("---:|" if everything else ""),
    ]
    held = []
    for name, chosen in [(f"`{name}`", {name: run}) for name, run in runs.items()] + [("All different answers", runs)]:
        graded = graded_answers(chosen, questions, labels)
        if not graded:
            continue
        both = combine(graded)
        cell = "too few labels" if both is None else f"{both.mean:.2f} ({both.low:.2f} to {both.high:.2f})"
        row = f"| {name} | {len(graded)} | {len(_labelled(graded))} | {fmean(a.judge for a in graded):.2f} | {cell} |"
        truth = [answer.person for answer in graded_answers(chosen, questions, everything)]
        if everything and None not in truth:
            row += f" {fmean(truth):.2f} |"
            if both:
                held.append(both.low - 1e-9 <= fmean(truth) <= both.high + 1e-9)
        elif everything:
            row += " not all |"
        lines.append(row)
    if held:
        lines += [
            "",
            f"**A test with real answers:** later, the same model graded all of them, see the last column. The interval from "
            f"{len(labels)} grades holds this value in {sum(held)} of {len(held)} rows. The rows share answers, so this is one "
            "example and no proof.",
        ]
    if grader != "person":
        lines += [
            "",
            f"**No person graded these answers.** The owner of the project accepted the {grader} instead. So the estimate says "
            "what these AIs would say if they graded all answers. If they share a mistake, it is in the result, and the interval "
            "does not show it.",
        ]
    return lines


def few_labels_report(
    runs: Mapping[str, Mapping],
    questions: Mapping[str, Question],
    labels: Sequence[Mapping],
    grader: str = "person",
    everything: Sequence[Mapping] = (),
) -> str:
    """`everything` holds the grades of all answers, if there are any, to see how close the estimate from a few came."""
    sizes = Counter(answer.kind for answer in graded_answers(runs, questions, []))
    total = sum(sizes.values())
    lines = [
        "# A few grades of a person and many of the judge",
        "",
        f"The judge graded all {total} different answers of the saved runs, but nobody knows how often it is wrong. A person "
        "can grade 50 of them. Together they give one interval: what would the person say on average, if they graded all "
        "of them? The method is prediction-powered inference ([code](../../backend/app/evaluation/few_labels.py)).",
        "",
        "## Result",
        "",
        *_result_section(runs, questions, labels, grader, everything),
        "",
        "## Does the method keep its promise?",
        "",
        f"**Everything below is simulated.** The truth is then known, so one can count how often it lies in the interval. The "
        f"promise is 95%. The simulation has as many answers of each question type as the saved runs ({min(sizes.values())} to "
        f"{max(sizes.values())}), picks them for the person in the same way, and repeats this {RUNS:,} times.",
        "",
        "- **Good judge:** calls 10% of the wrong answers right, and 5% of the right ones wrong.",
        "- **Lenient judge:** calls 40% of the wrong answers right, and 5% of the right ones wrong.",
        "- **Judge that guesses:** throws a coin.",
        "",
        "Each cell shows how often the truth was in the interval, and the average distance from the middle to its end.",
        "",
        "| 50 labels | Good judge | Lenient judge | Judge that guesses |",
        "|---|---:|---:|---:|",
    ]
    results = {judge: simulate(judge, sizes, 50) for judge in JUDGES}
    for way, name in WAYS.items():
        cells = [f"{results[judge][way]['holds']:.0%}, ±{results[judge][way]['margin']:.2f}" for judge in JUDGES]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    lines += [
        "",
        "- **Only the judge** always looks exact, but its interval knows nothing about its own mistakes. With a good judge that "
        "goes well. Without labels, nobody can tell which judge one has.",
        "- **The plain average** holds less often than promised, because each question type gives about the same number of "
        "answers to the person. Rare types then count too much.",
        "- **Together** the interval holds, and it is never much wider than without the judge. The better the judge, the "
        "narrower it gets.",
        "",
        "## How many labels are needed?",
        "",
        "The distance from the middle to the end of the interval, again simulated:",
        "",
        "| Labels | Without a judge | With the lenient judge | With the good judge |",
        "|---:|---:|---:|---:|",
    ]
    for count in (50, 100, 150):
        lenient, good = simulate("lenient", sizes, count), simulate("good", sizes, count)
        margins = (good["labels"], lenient["both"], good["both"])
        lines.append(f"| {count} | " + " | ".join(f"±{margin['margin']:.2f}" for margin in margins) + " |")
    lines += [
        "",
        "## Limits",
        "",
        "- The interval is about these saved answers. Other questions could turn out differently, and that uncertainty is not in it.",
        "- It takes the person as the truth. A person makes mistakes too.",
        "- Two versions share the labels, but each one is estimated alone. With few labels for one version, its interval is wide.",
        "",
    ]
    return "\n".join(lines)
