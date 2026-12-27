"""Decides which answers to hold back, and what can be promised about the answers that are given."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.evaluation.failures import grades_note, is_right
from app.evaluation.scoring import RESAMPLES, Estimate

SIGNALS = {
    "best": "Best passage: the highest relevance of a found passage",
    "mean": "Mean: the average relevance of the passages in the prompt, 0 if there is none",
    "gap": "Gap: the best passage minus the second best",
}
# Fixed before looking at any result. Thresholds that are chosen from the data would need another proof.
THRESHOLDS = tuple(step / 10 for step in range(10))
WORLDS = ("errors fall with confidence", "always just above the limit")


@dataclass(frozen=True)
class Answer:
    group: str
    confidence: float
    wrong: bool


def signals(record: Dict[str, Any]) -> Dict[str, float]:
    """Three guesses at how sure the app can be, from the relevance of the passages (0 to 1)."""
    probs = sorted((item["prob"] for item in record["retrieved"]), reverse=True)
    read = [item["prob"] for item in record["retrieved"] if item["in_prompt"]]
    first, second = (probs + [0.0, 0.0])[:2]
    return {"best": first, "mean": sum(read) / len(read) if read else 0.0, "gap": first - second}


def given_answers(records: List[Dict[str, Any]], signal: str) -> List[Answer]:
    """Every graded answer except the refusals of the model.

    A refusal gives no answer, so there is nothing to hold back. If a question should be refused and the model did
    not refuse, its answer counts as wrong.
    """
    return [
        Answer(record["group"], signals(record)[signal], wrong=not is_right(record))
        for record in records
        if is_right(record) is not None
        and not record["scores"].get("over_refusal")
        and not record["scores"].get("correct_refusal")
    ]


# --- risk and coverage -----------------------------------------------------------------------------------------------

def curve(answers: Sequence[Answer]) -> List[float]:
    """The share of wrong answers among the 1, 2, ... n most confident ones.

    Answers with equal confidence have no order, so each takes the average of all possible orders.
    """
    risks: List[float] = []
    wrong_before = 0.0
    ordered = sorted(answers, key=lambda answer: -answer.confidence)
    for _, tied in groupby(ordered, key=lambda answer: answer.confidence):
        block = [answer.wrong for answer in tied]
        before = len(risks)
        rate = sum(block) / len(block)
        risks += [(wrong_before + i * rate) / (before + i) for i in range(1, len(block) + 1)]
        wrong_before += sum(block)
    return risks


def area_under_curve(answers: Sequence[Answer]) -> Optional[float]:
    """AURC, the mean of the curve. 0 is perfect. A random order gives the share of wrong answers."""
    risks = curve(answers)
    return sum(risks) / len(risks) if risks else None


def best_area(answers: Sequence[Answer]) -> Optional[float]:
    """The area if a perfect signal put every right answer before every wrong one."""
    return area_under_curve([Answer(answer.group, float(not answer.wrong), answer.wrong) for answer in answers])


def _by_group(answers: Sequence[Answer]) -> List[List[Answer]]:
    groups = defaultdict(list)
    for answer in answers:
        groups[answer.group].append(answer)
    return list(groups.values())


def _estimate(mean: float, values: List[float], n: int) -> Estimate:
    values = sorted(values)
    return Estimate(mean, values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1], n)


def area_with_interval(answers: Sequence[Answer]) -> Optional[Tuple[Estimate, Estimate]]:
    """The area, and how much smaller it is than with a random order, each with a 95 % interval.

    Draws whole groups like scoring.bootstrap_mean. None if all answers are right or all are wrong: every order is then
    the same, and an interval of width 0 would look like certainty.
    """
    if len({answer.wrong for answer in answers}) < 2:
        return None

    def measure(items: Sequence[Answer]) -> Tuple[float, float]:
        area = area_under_curve(items)
        return area, sum(item.wrong for item in items) / len(items) - area

    groups = _by_group(answers)
    rng = random.Random(0)
    drawn = [measure([a for group in rng.choices(groups, k=len(groups)) for a in group]) for _ in range(RESAMPLES)]
    area, gain = measure(answers)
    areas, gains = zip(*drawn)
    return _estimate(area, areas, len(answers)), _estimate(gain, gains, len(answers))


# --- a threshold with a guarantee ------------------------------------------------------------------------------------

def _at_most(wrong: int, n: int, rate: float) -> float:
    """The chance of at most `wrong` wrong answers among n, if each is wrong with the chance `rate`."""
    if rate <= 0 or wrong >= n:
        return 1.0
    if rate >= 1:
        return 0.0
    ways = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) for k in range(wrong + 1)]
    return math.fsum(math.exp(way + k * math.log(rate) + (n - k) * math.log1p(-rate)) for k, way in enumerate(ways))


@lru_cache(maxsize=100_000)
def upper_bound(wrong: int, n: int, delta: float) -> float:
    """Exact upper limit for an error rate (Clopper-Pearson). The true rate is higher with a chance of at most delta."""
    if wrong >= n:
        return 1.0
    low, high = wrong / n, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if _at_most(wrong, n, middle) > delta else (low, middle)
    return high


def one_per_group(answers: Sequence[Answer]) -> List[Answer]:
    """One answer of each group, by a fixed random choice that does not look at the grade."""
    rng = random.Random(0)
    return [rng.choice(group) for group in _by_group(answers)]


@dataclass(frozen=True)
class ThresholdTest:
    threshold: float
    given: int
    wrong: int
    bound: float


def _counts(answers: Sequence[Answer]) -> List[Tuple[float, int, int]]:
    """For each threshold: how many answers reach it, and how many of these are wrong."""
    rows = []
    for threshold in THRESHOLDS:
        kept = [answer.wrong for answer in answers if answer.confidence >= threshold]
        rows.append((threshold, len(kept), sum(kept)))
    return rows


def check_thresholds(answers: Sequence[Answer], delta: float) -> List[ThresholdTest]:
    """The limit of the error rate for each threshold. All limits hold together with probability 1 - delta.

    Trying ten thresholds gives ten chances to be lucky. So each one may only fail with probability delta / 10
    (Bonferroni). Testing from the strictest threshold on would need no such split, but the strictest thresholds keep
    so few answers here that the first test could never pass.
    """
    each = delta / len(THRESHOLDS)
    return [ThresholdTest(t, given, wrong, upper_bound(wrong, given, each)) for t, given, wrong in _counts(answers)]


def safe_threshold(answers: Sequence[Answer], alpha: float, delta: float) -> Optional[float]:
    """The lowest threshold with an error rate of at most alpha, or None. This is wrong with a chance of at most delta.

    The answers must be independent, see one_per_group. "The upper limit is at most alpha" is the same as
    "so few mistakes have a chance of at most delta if the rate is alpha", which needs no search for the limit.
    """
    each = delta / len(THRESHOLDS)
    return min((t for t, given, wrong in _counts(answers) if _at_most(wrong, given, alpha) <= each), default=None)


def answers_needed(alpha: float, delta: float, error_rate: float, most: int = 100_000) -> Optional[int]:
    """How many given answers prove a rate of at most alpha, if the share `error_rate` of them is wrong."""
    if error_rate >= alpha:
        return None
    return next((n for n in range(1, most) if _at_most(math.ceil(n * error_rate), n, alpha) <= delta), None)


def simulate_guarantee(world: str, alpha: float, delta: float, size: int, runs: int) -> Dict[str, float]:
    """SIMULATED answers with a known error rate, to count how often the promise is broken.

    Returns also how often it is broken by the simple method: the lowest threshold whose observed rate is at most alpha.
    """
    if world not in WORLDS:
        raise ValueError(f"unknown world {world!r}")
    falling = world == WORLDS[0]
    rng = random.Random(0)

    def true_rate(threshold: float) -> float:
        """Confidence is spread evenly from 0 to 1, so this is the mean chance of an error above the threshold."""
        return 0.3 * (1 - threshold) if falling else alpha + 0.001

    broken = found = simple_broken = 0
    for _ in range(runs):
        confidences = [rng.random() for _ in range(size)]
        answers = [Answer("", c, rng.random() < (0.6 * (1 - c) if falling else alpha + 0.001)) for c in confidences]
        chosen = safe_threshold(answers, alpha, delta)
        simple = min((t for t, given, wrong in _counts(answers) if wrong <= alpha * given), default=None)
        found += chosen is not None
        broken += chosen is not None and true_rate(chosen) > alpha
        simple_broken += simple is not None and true_rate(simple) > alpha
    shares = {"found": found, "broken": broken, "broken_without_correction": simple_broken}
    return {"runs": runs, **{name: count / runs for name, count in shares.items()}}


# --- report ----------------------------------------------------------------------------------------------------------

DELTA = 0.1
ALPHAS = (0.05, 0.1, 0.2, 0.3)
COVERAGES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def _curve_section(answers: Dict[str, List[Answer]]) -> List[str]:
    anyone = answers["best"]
    n, wrong = len(anyone), sum(answer.wrong for answer in anyone)
    lines = [
        "## Risk and coverage",
        "",
        "Coverage is the share of the answers that the app shows. Risk is the share of wrong ones among them. The app "
        "would show the most confident answers and hold back the rest. A useful signal has a low risk at low "
        "coverage.",
        "",
        *(f"- **{text.split(':')[0]}**:{text.split(':')[1]}" for text in SIGNALS.values()),
        "",
        "| Coverage | Answers shown | " + " | ".join(f"Risk, {key}" for key in SIGNALS) + " |",
        "|---:|---:|" + "---:|" * len(SIGNALS),
    ]
    curves = {key: curve(items) for key, items in answers.items()}
    for coverage in COVERAGES:
        shown = math.ceil(round(coverage * n, 6))
        risks = " | ".join(f"{curves[key][shown - 1]:.2f}" for key in SIGNALS)
        lines.append(f"| {coverage:.0%} | {shown} | {risks} |")
    lines += [
        "",
        "Answers with the same confidence have no order. The table then holds the average of all orders.",
        "",
        "**Area under the curve (AURC)**: the mean risk over all coverages. Lower is better. The brackets hold the 95 "
        "% interval, which draws whole groups of questions on the same facts.",
        "",
        "| Order | AURC | Better than random order by | Clear? |",
        "|---|---|---|---|",
        f"| Random | {wrong / n:.2f} | | |",
    ]
    for key, items in answers.items():
        measured = area_with_interval(items)
        if measured is None:
            lines.append(f"| {key} | {area_under_curve(items):.2f} | – | every order is the same |")
            continue
        area, gain = measured
        clear = "**yes**" if gain.low > 0 else "**yes, but worse**" if gain.high < 0 else "no"
        lines.append(
            f"| {key} | {area.mean:.2f} ({area.low:.2f} to {area.high:.2f}) | {gain.mean:+.2f} ({gain.low:+.2f} to "
            f"{gain.high:+.2f}) | {clear} |"
        )
    lines.append(f"| Best possible | {best_area(anyone):.2f} | {wrong / n - best_area(anyone):+.2f} | |")
    return lines


def _guarantee_section(answers: List[Answer], question_groups: int) -> List[str]:
    independent = one_per_group(answers)
    rows = check_thresholds(independent, DELTA)
    each = DELTA / len(THRESHOLDS)
    lines = [
        "## A threshold with a guarantee",
        "",
        "The goal: among the answers that the app shows, at most a share alpha is wrong. This may fail with a chance "
        f"of at most {DELTA:.0%}. The signal is the best passage, because the app already compares it with a threshold "
        "of 0.25. It was chosen for this reason and not because of its result.",
        "",
        "The upper limit is exact for counts (Clopper-Pearson): it asks which error rate could still produce so few "
        f"mistakes by luck. {len(THRESHOLDS)} fixed thresholds are tried, so each gets a tenth of the allowed chance "
        f"of failure ({each:.0%}, called Bonferroni).",
        "",
        "Questions in one group are not independent. So only one answer of each group is used, picked by a fixed "
        f"random choice. This leaves {len(independent)} of {len(answers)} answers.",
        "",
        "| Best passage at least | Answers shown | Wrong | Share wrong | Upper limit |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        share = f"{row.wrong / row.given:.2f}" if row.given else "–"
        lines.append(f"| {row.threshold:.1f} | {row.given} | {row.wrong} | {share} | {row.bound:.2f} |")
    lines += [
        "",
        "| Allowed share of wrong answers | Safe threshold | Shown answers needed if none is wrong | Needed if the "
        "share of wrong ones is half the allowed one |",
        "|---:|---|---:|---:|",
    ]
    safe = {alpha: safe_threshold(independent, alpha, DELTA) for alpha in ALPHAS}
    for alpha in ALPHAS:
        found = "none" if safe[alpha] is None else f"{safe[alpha]:.1f}"
        needed = " | ".join(str(answers_needed(alpha, each, rate)) for rate in (0, alpha / 2))
        lines.append(f"| {alpha:.0%} | {found} | {needed} |")
    if all(threshold is None for threshold in safe.values()):
        promising = min(rows, key=lambda row: row.bound)
        needed = answers_needed(0.1, each, 0.05)
        questions = math.ceil(needed * question_groups / max(1, promising.given))
        lines += [
            "",
            f"**No threshold is safe, not even for {max(ALPHAS):.0%} wrong answers.** The questions are too few for a "
            f"useful guarantee. The most promising threshold is {promising.threshold:.1f}, and only {promising.given} "
            f"answers reach it, from {question_groups} independent groups of questions. To prove at most 10% wrong "
            f"answers there, if 5% are truly wrong, about {needed} shown answers and so roughly {questions} "
            "independent questions would be needed. This is a rough estimate, because the share of answers that reach "
            "the threshold is itself uncertain.",
        ]
    lowest = min((row.wrong / row.given for row in rows if row.given >= 10), default=0.0)
    if lowest > max(ALPHAS):
        lines += [
            "",
            "At a lower threshold, more questions alone would not help. Among the thresholds that at least 10 answers "
            f"reach, the lowest share of wrong answers is {lowest:.0%}, and no number of questions can prove a rate "
            "below the true one.",
        ]
    lines += [
        "",
        "### Does the method keep its promise? (simulated data)",
        "",
        "The true error rate of real answers is unknown. So the method was also tried on simulated answers with a "
        "known rate, for 10% allowed wrong answers and a 10% chance of failure.",
        "",
        "| Simulated world | Answers per run | Runs | Found a threshold | Promise broken | Broken without the upper "
        "limit |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for world in WORLDS:
        result = simulate_guarantee(world, alpha=0.1, delta=DELTA, size=1000, runs=400)
        lines.append(
            f"| {world} | 1000 | {result['runs']} | {result['found']:.1%} | {result['broken']:.1%} | "
            f"{result['broken_without_correction']:.1%} |"
        )
    lines += ["", "The last column takes the lowest threshold whose observed share is low enough, without a margin."]
    return lines


def selective_report(run: Dict[str, Any]) -> str:
    records = run["records"]
    answers = {key: given_answers(records, key) for key in SIGNALS}
    n, wrong = len(answers["best"]), sum(answer.wrong for answer in answers["best"])
    refused = sum(is_right(record) is not None for record in records) - n
    lines = [f"# Holding back uncertain answers of {run['version']['name']}", "", grades_note(run), ""]
    if not n:
        return "\n".join([*lines, "No graded answers."]) + "\n"
    lines += [
        "## What is counted",
        "",
        f"- {len(records)} questions of the `{run['split']}` set. In {refused} cases the model refused by itself. A "
        "refusal is no answer, so these cases are left out.",
        f"- The other {n} texts are answers, and {wrong} of them are wrong. An answer to a question that should be "
        "refused always counts as wrong.",
        "- A held-back answer is neither right nor wrong. The report does not count the loss when a right answer is "
        "held back, but coverage shows it.",
        "",
        *_curve_section(answers),
        "",
        *_guarantee_section(answers["best"], len({record["group"] for record in records})),
        "",
        "## How far to trust this",
        "",
        "- The guarantee would only hold for questions of the same kind as these. They were drafted by Claude and are "
        "no random sample of real users.",
        "- It would speak about the grades of the AI judge. If the judge is wrong, the guarantee is wrong too.",
        "- Which texts are refusals was also decided by the AI judge.",
        "- Three signals were compared on the same few answers. The best of three looks a little better than it is, "
        "and this report does not test the signals against each other.",
        "- Nothing in the app was changed because of this report.",
    ]
    return "\n".join(lines) + "\n"
