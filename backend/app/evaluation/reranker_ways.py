"""Six ways to rerank, compared for speed (specification 003, step 2). The rule was committed before the run.

1. Only ways that keep the evidence count: on the `dev` questions, the 95 % interval of the difference to today must
   exclude a loss of more than 0.05 (SC-5).
2. The fastest one wins. Speed means questions per second while eight people ask at the same time.
3. Another program or the graphics card is one more part that can break. If a way with fewer parts reaches at least 80 %
   of the speed, it wins. Today's way is one of them.
4. A way whose scores mean something else gets its own relevance limit: the one that lets as many passages through as
   today. No label is used for that.
5. The search without a reranker is always the fastest. So it must also show with a language model that its answers are
   not clearly worse, and that it answers no more of the questions that the documents do not answer.
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from app.evaluation.model_choice import difference, verdict

LARGEST_LOSS = 0.05
ENOUGH = 0.8  # of the speed of the fastest way
CALLERS = 8
CONFIRMED = "\n## Once more with the test questions\n"


@dataclass(frozen=True)
class Way:
    name: str
    speed: float  # questions per second while CALLERS ask at the same time
    parts: int  # what has to run besides the API: another program, the graphics card
    recall: Mapping[str, float]  # the evidence recall of the whole search for each dev question
    ms: Optional[float] = None  # one question alone
    megabytes: Optional[float] = None
    same_passages: Optional[float] = None  # the share of the questions with the same passages as today
    largest_difference: Optional[float] = None  # of the raw score of one passage
    needs_answers: bool = False
    answers_hold: Optional[bool] = None


def keeps_the_evidence(today: Way, new: Way, groups: Mapping[str, str]) -> bool:
    estimate = difference({"recall": today.recall}, {"recall": new.recall}, "recall", groups)
    return estimate is None or estimate.low >= -LARGEST_LOSS


def decide(today: Way, candidates: Sequence[Way], groups: Mapping[str, str]) -> Tuple[str, Dict[str, str]]:
    """The name of the winner, and for every candidate why it won or not."""
    reasons: Dict[str, str] = {}
    allowed = [today]
    for way in candidates:
        if not keeps_the_evidence(today, way, groups):
            reasons[way.name] = f"a loss of more than {LARGEST_LOSS} of the evidence is possible"
        elif way.needs_answers and way.answers_hold is not True:
            shown = "were not measured" if way.answers_hold is None else "do not hold"
            reasons[way.name] = f"it is fast, but its answers {shown}"
        else:
            allowed.append(way)
    fastest = max(allowed, key=lambda way: way.speed)
    close = [way for way in allowed if way.speed >= ENOUGH * fastest.speed]
    winner = min(close, key=lambda way: (way.parts, -way.speed))
    for way in allowed:
        if way is winner:
            reasons[way.name] = "it is the fastest" if way is fastest else "it needs fewer parts, and the fastest leads by less than 20 %"
        elif way in close:
            reasons[way.name] = f"it leads {winner.name} by less than 20 % and needs more parts" if way.speed > winner.speed else "it is slower"
        else:
            reasons[way.name] = f"it is more than 20 % slower than {fastest.name}"
    return winner.name, reasons


def same_number_of_passages(today: Sequence[Sequence[float]], limit: float, new: Sequence[Sequence[float]]) -> float:
    """The limit for new scores that lets as many passages through as `limit` does for the scores of today."""
    wanted = sum(score >= limit for scores in today for score in scores)
    ordered = sorted((score for scores in new for score in scores), reverse=True)
    if wanted == 0:
        return ordered[0] + 1e-6
    return ordered[min(wanted, len(ordered)) - 1]


def questions_per_second(
    rerank: Callable[[Any], Any], questions: Sequence[Any], callers: int = CALLERS, seconds: float = 6.0
) -> float:
    """Each caller sends the next question as soon as it has an answer, so there is always something to do."""
    numbers, errors, finished = itertools.count(), [], [0] * callers
    start = time.perf_counter()

    def ask(caller: int) -> None:
        try:
            while time.perf_counter() - start < seconds and not errors:
                rerank(questions[next(numbers) % len(questions)])
                finished[caller] += 1
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=ask, args=(number,)) for number in range(callers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    return sum(finished) / (time.perf_counter() - start)


def with_confirmation(text: str, today: Way, new: Way, groups: Mapping[str, str]) -> str:
    """The report with the `test` questions, which had no part in the decision. The same rule for the evidence holds."""
    old, recall = (sum(way.recall.values()) / len(way.recall) for way in (today, new))
    estimate = difference({"recall": today.recall}, {"recall": new.recall}, "recall", groups)
    change = "no question changed" if estimate is None else f"{estimate.mean:+.3f}, 95 % interval {estimate.low:+.3f} to {estimate.high:+.3f}"
    said = "They confirm the decision." if keeps_the_evidence(today, new, groups) else (
        f"They do not confirm it: a loss of more than {LARGEST_LOSS} of the evidence is possible."
    )  # fmt: skip
    return text.split(CONFIRMED)[0] + CONFIRMED + (
        f"\nThe {len(new.recall)} `test` questions that the documents answer had no part in the decision, and they were asked once. "
        f"Evidence recall is {old:.3f} for {today.name} and {recall:.3f} for {new.name} ({change}). {said}\n"
    )


def _number(value: Optional[float], form: str) -> str:
    return "-" if value is None else format(value, form)


def report(rows: Sequence[Way], groups: Mapping[str, str], measured: Sequence[str]) -> str:
    today, candidates = rows[0], rows[1:]
    winner, reasons = decide(today, candidates, groups)
    lines: List[str] = [
        "# Six Ways to Rerank",
        "",
        "Step 2 of [specification 003](../../specs/003-scale-out/plan.md). The rule was committed before the run, and it "
        "stands at the top of [`reranker_ways.py`](../../backend/app/evaluation/reranker_ways.py).",
        "",
        "## What was measured",
        "",
        *[f"- {line}" for line in measured],
        "",
        f"| Way | Questions per second, {CALLERS} people ask | One question alone | More memory | Other parts | "
        "Same passages as today | Largest difference of a score |",
        "| :-- | --: | --: | --: | --: | --: | --: |",
    ]
    for way in rows:
        speed = "no limit" if way.speed == float("inf") else f"{way.speed:.1f}"
        lines.append(
            f"| {way.name} | {speed} | {_number(way.ms, '.0f')} ms | {_number(way.megabytes, ',.0f')} MB | {way.parts} | "
            f"{_number(way.same_passages, '.0%')} | {_number(way.largest_difference, '.3f')} |"
        )
    lines += ["", "## The evidence", "", "| Way | Evidence recall, `dev` | Difference to today |", "| :-- | --: | :-- |"]
    for way in rows:
        estimate = None if way is today else difference({"recall": today.recall}, {"recall": way.recall}, "recall", groups)
        change = "" if way is today else "none on any question"
        if estimate is not None:
            change = f"{estimate.mean:+.3f} ({estimate.low:+.3f} to {estimate.high:+.3f}), {verdict(estimate)}"
        lines.append(f"| {way.name} | {sum(way.recall.values()) / len(way.recall):.3f} | {change} |")
    lines += ["", "## Decision", "", f"The app uses **{winner}**.", ""]
    lines += [f"- **{name}:** {reason}." for name, reason in reasons.items()]
    return "\n".join(lines) + "\n"
