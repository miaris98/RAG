"""Asks a small model first, and a larger one only if the small one seems unsure. How much does it save, and what does it cost?

Both models answer every question once. Every threshold can then be computed from these answers, without asking again.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, NamedTuple, Optional, Sequence

from app.evaluation.dataset import Question
from app.evaluation.scoring import RESAMPLES, is_refusal, score_answer

SHARES = tuple(step / 10 for step in range(11))


class Row(NamedTuple):
    id: str
    group: str
    search: float  # relevance of the best passage, known before any model is asked
    words: float  # how likely the small model found its own words
    small_right: bool
    large_right: bool
    small_seconds: float
    large_seconds: float


class Signal(NamedTuple):
    title: str
    asks_both: bool  # a signal of the small model itself is only known after paying for it


SIGNALS = {
    "words": Signal("How sure the small model was of its own words", asks_both=True),
    "search": Signal("How well the best passage fits (known before any model is asked)", asks_both=False),
}


class Point(NamedTuple):
    share: float  # of the questions that go to the larger model
    right: float
    seconds: float


def is_right(question: Question, answer: str) -> bool:
    """Without a judge: all key facts, or a refusal if the documents hold no answer."""
    if question.expected == "refuse":
        return is_refusal(answer)
    return score_answer(question, answer)["key_facts"] == 1.0


def sureness(reply: Any) -> Optional[float]:
    """The mean probability of the words, from 0 to 1. None if the server does not tell."""
    tokens = ((getattr(reply, "response_metadata", None) or {}).get("logprobs") or {}).get("content") or []
    return math.exp(sum(token["logprob"] for token in tokens) / len(tokens)) if tokens else None


def _point(rows: Sequence[Row], larger: int, asks_both: bool) -> Point:
    """The first `larger` rows go to the larger model."""
    right = sum(row.large_right for row in rows[:larger]) + sum(row.small_right for row in rows[larger:])
    seconds = sum(row.large_seconds for row in rows[:larger]) + sum(row.small_seconds for row in rows[larger:])
    if asks_both:
        seconds += sum(row.small_seconds for row in rows[:larger])
    return Point(larger / len(rows), right / len(rows), seconds / len(rows))


def curve(rows: Sequence[Row], signal: str) -> List[Point]:
    """The least sure answers go to the larger model first."""
    ordered = sorted(rows, key=lambda row: (getattr(row, signal), row.id))
    return [_point(ordered, larger, SIGNALS[signal].asks_both) for larger in range(len(rows) + 1)]


def gain_over_chance(rows: Sequence[Row], signal: str) -> float:
    """Mean share of right answers over all thresholds, minus the one if chance picked the questions."""
    points = curve(rows, signal)
    return sum(point.right for point in points) / len(points) - (points[0].right + points[-1].right) / 2


def gain_interval(rows: Sequence[Row], signal: str, resamples: int = RESAMPLES // 5) -> tuple:
    """95 %, from drawing whole groups of questions on the same facts."""
    by_group: Dict[str, List[Row]] = {}
    for row in rows:
        by_group.setdefault(row.group, []).append(row)
    groups, rng = list(by_group.values()), random.Random(0)
    found = sorted(gain_over_chance([row for group in rng.choices(groups, k=len(groups)) for row in group], signal) for _ in range(resamples))
    return found[int(0.025 * resamples)], found[int(0.975 * resamples) - 1]


def cheapest_as_good(points: Sequence[Point]) -> Point:
    """The cheapest point with at least as many right answers as the larger model alone."""
    return min((point for point in points if point.right >= points[-1].right), key=lambda point: point.seconds)


def _percent(value: float) -> str:
    return f"{100 * value:.0f} %"


def cascade_report(results: Dict[str, List[Row]], large: str) -> str:
    """`results` holds the rows by the name of the small model."""
    rows = next(iter(results.values()))
    alone = sum(row.large_seconds for row in rows) / len(rows)
    lines = [
        "# A Small Model First, a Larger One Only if Needed",
        "",
        f"Measured with `scripts/evaluate.py cascade`: {len(rows)} `dev` questions with the search and the prompt of the app. "
        f"`{large}` is the model of the app and the larger one here. An answer is right if it holds all key facts, or if it "
        "refuses a question that the documents do not answer. These are rules, not a judge. The cost is the time of the "
        "graphics card, from the question to the last word.",
        "",
        "| Model alone | Right answers | Seconds for each question |",
        "| :-- | --: | --: |",
        *(
            f"| `{name}` | {sum(row.small_right for row in found)} of {len(found)} | {sum(row.small_seconds for row in found) / len(found):.1f} |"
            for name, found in results.items()
        ),
        f"| `{large}` | {sum(row.large_right for row in rows)} of {len(rows)} | {alone:.1f} |",
    ]
    for name, found in results.items():
        only_small = sum(row.small_right and not row.large_right for row in found)
        only_large = sum(row.large_right and not row.small_right for row in found)
        curves = {signal: curve(found, signal) for signal in SIGNALS}
        lines += [
            "",
            f"## `{name}` first",
            "",
            f"Only the small model is right in {only_small} cases, only the larger one in {only_large}.",
            "",
            "| Go to the larger model | " + " | ".join(f"Right, by {s} | Seconds, by {s}" for s in SIGNALS) + " | Right, by chance |",
            "| --: |" + " --: | --: |" * len(SIGNALS) + " --: |",
        ]
        for share in SHARES:
            points = [curves[signal][round(share * len(found))] for signal in SIGNALS]
            low, high = curves["words"][0].right, curves["words"][-1].right
            cells = " | ".join(f"{_percent(point.right)} | {point.seconds:.1f}" for point in points)
            lines.append(f"| {_percent(share)} | {cells} | {_percent(low + share * (high - low))} |")
        lines.append("")
        for signal, (title, asks_both) in SIGNALS.items():
            low, high = gain_interval(found, signal)
            best = cheapest_as_good(curves[signal])
            verdict = "clearly better" if low > 0 else "clearly worse" if high < 0 else "not clear"
            lines.append(
                f"- **{signal}**: {title}. Over all thresholds, it gives {100 * gain_over_chance(found, signal):+.1f} points of right "
                f"answers compared with chance ({100 * low:+.1f} to {100 * high:+.1f}, {verdict}). To be as good as the larger model "
                f"alone, {_percent(best.share)} of the questions must go there. That costs {best.seconds:.1f} s instead of {alone:.1f} s"
                f"{', because an unsure answer is paid twice' if asks_both else ''}."
            )
    lines += [
        "",
        "## How far to trust this",
        "",
        "- The best threshold is read from the same questions on which it would be judged, so with new questions it would do worse.",
        "- With so few questions, one more or less is already 1 to 2 points.",
        "- The time to load a model is not counted. If the card cannot hold both at once, each change of the model costs more than "
        "this saves.",
        "- One question ran at a time. On a server that answers many at once, the larger model also makes others wait.",
        "",
    ]
    return "\n".join(lines)
