"""Asks the agent every question several times, because one right answer may have been luck.

`pass^k` is the chance that k tries are all right. It is what a user cares about who relies on the agent each day.
`pass@k` is the chance that at least one of k tries is right. It only helps if somebody notices the wrong ones.
"""

from __future__ import annotations

import json
from math import comb
from typing import Any, Callable, Dict, List, Sequence

from app.evaluation.dataset import Question
from app.evaluation.scoring import bootstrap_mean
from app.evaluation.stability import change_question

Record = Dict[str, Any]
Tries = List[List[Record]]  # one list for each try, with one record for each question

K = (1, 2, 3, 4)
SAME, WARM, TYPED = "Same words", "Same words, temperature 0.7", "Typed differently"
WAYS = {
    SAME: "Exactly the same question, and temperature 0 as in the app",
    WARM: "Exactly the same question, but the model may pick less likely words",
    TYPED: "Temperature 0, and each try changes the question by rules: one typo, no punctuation, lower case, polite words "
    "around it, two typos. The meaning stays the same",
}
WARM_TEMPERATURE = 0.7
CHANGES = ("one typo", "no punctuation", "lower case", "polite words around it", "two typos")


def _checked(tries: Sequence[bool], k: int) -> int:
    if k > len(tries):
        raise ValueError(f"{len(tries)} tries cannot say what happens in {k}")
    return sum(map(bool, tries))


def all_right(tries: Sequence[bool], k: int) -> float:
    """pass^k of one question: the share of all choices of k tries in which each try is right."""
    return comb(_checked(tries, k), k) / comb(len(tries), k)


def any_right(tries: Sequence[bool], k: int) -> float:
    """pass@k of one question: the share of all choices of k tries with at least one that is right."""
    return 1 - comb(len(tries) - _checked(tries, k), k) / comb(len(tries), k)


def passed(record: Record) -> bool:
    """All key facts are in the answer, and the agent used the tools that hold them. No judge is needed for that."""
    return record["scores"]["key_facts"] == 1.0 and record["scores"]["needed_tools"] == 1.0


def _typed_differently(question: Question, number: int) -> Question:
    kinds = CHANGES[number % len(CHANGES):] + CHANGES[:number % len(CHANGES)]
    for kind in kinds:
        changed = change_question(kind, question.question, seed=number)
        if changed and changed.text != question.question:
            return question.model_copy(update={"question": changed.text})
    raise ValueError(f"{question.id} cannot be changed")


def ask_again(
    questions: Sequence[Question],
    tries: int,
    run: Callable[[List[Question]], List[Record]],
    model: Any,
    log: Callable[[str], None] = print,
) -> Dict[str, Tries]:
    """`run` asks all questions once. `model` is the client of the language model, whose temperature is changed."""
    usual, results = model.temperature, {}
    try:
        for way in WAYS:
            model.temperature = WARM_TEMPERATURE if way == WARM else 0.0
            results[way] = []
            for number in range(tries):
                asked = [_typed_differently(q, number) if way == TYPED else q for q in questions]
                results[way].append(run(asked))
                log(f"{way}, try {number + 1} of {tries}: {sum(map(passed, results[way][-1]))} of {len(questions)} right")
    finally:
        model.temperature = usual
    return results


def _by_question(tries: Tries) -> Dict[str, List[bool]]:
    return {record["id"]: [passed(one[place]) for one in tries] for place, record in enumerate(tries[0])}


def _steps(record: Record) -> str:
    return json.dumps([(call["tool"], call["arguments"]) for call in record["tool_calls"]], sort_keys=True)


def _percent(value: float) -> str:
    return f"{100 * value:.0f} %"


def _broken_by_words(by_way: Dict[str, Dict[str, List[bool]]]) -> List[str]:
    """Questions that always work in their usual words, but not in others. Some of them are then never right."""
    usual, typed = by_way.get(SAME), by_way.get(TYPED)
    if not usual or not typed:
        return []
    safe = [name for name, right in usual.items() if all(right)]
    broken = [f"`{name}` {sum(typed[name])} of {len(typed[name])}" for name in safe if not all(typed[name])]
    lines = [
        "",
        "## What other words break",
        "",
        f"Of the {len(safe)} questions that are always right in their usual words, {len(broken)} fail at least once when "
        f"typed differently: {', '.join(broken) or 'none'}.",
        "",
        "| Change | Right |",
        "| :-- | --: |",
    ]
    for number in range(len(next(iter(typed.values())))):
        right = sum(tries[number] for tries in typed.values())
        lines.append(f"| {CHANGES[number % len(CHANGES)]} | {right} of {len(typed)} |")
    return lines


def reliability_report(results: Dict[str, Tries], questions: Sequence[Question], model: str) -> str:
    groups, number = {q.id: q.group for q in questions}, len(next(iter(results.values())))
    lines = [
        "# Is the Agent Reliable, or Was It Lucky?",
        "",
        f"Measured with `scripts/evaluate.py reliability`: the agent with `{model}` got each of the {len(questions)} "
        f"questions that need a certain tool (`tools`) {number} times in each of {len(results)} ways. A try is right if "
        "the answer holds all key facts and the agent used the needed tools. No judge takes part. The live data and the "
        "web results are simulated, and an AI wrote and checked the questions.",
        "",
        "| Way | Questions that are right | The same steps in every try | What changes between two tries |",
        "| :-- | :-- | --: | :-- |",
    ]
    by_way = {way: _by_question(tries) for way, tries in results.items()}
    for way, tries in results.items():
        shares = [sum(right) / number for right in by_way[way].values()]
        always, never = shares.count(1.0), shares.count(0.0)
        same = sum(len({_steps(one[place]) for one in tries}) == 1 for place in range(len(questions)))
        lines.append(
            f"| {way} | {always} always, {len(shares) - always - never} sometimes, {never} never "
            f"| {same} of {len(questions)} | {WAYS[way]} |"
        )
    for way, rights in by_way.items():
        average = sum(all_right(right, 1) for right in rights.values()) / len(rights)
        lines += [
            "",
            f"## {way}",
            "",
            "| k | All k tries are right (pass^k) | At least one is right (pass@k) | If only luck decided |",
            "| --: | :-- | --: | --: |",
        ]
        for k in (k for k in K if k <= number):
            every = bootstrap_mean({name: all_right(right, k) for name, right in rights.items()}, groups)
            one = sum(any_right(right, k) for right in rights.values()) / len(rights)
            lines.append(
                f"| {k} | {_percent(every.mean)} ({_percent(every.low)} to {_percent(every.high)}) | {_percent(one)} "
                f"| {_percent(average ** k)} |"
            )
        mixed = [f"`{name}` {sum(right)} of {number}" for name, right in rights.items() if 0 < sum(right) < number]
        lines += ["", f"Sometimes right: {', '.join(mixed) or 'none'}."]
    lines += _broken_by_words(by_way)
    lines += [
        "",
        "## How to read this",
        "",
        "- The interval comes from drawing the questions again, not the tries. So it says how much another set of "
        "questions could change the number.",
        "- **If only luck decided**, each question would have the same chance, and k right answers in a row would have "
        "the average to the power of k. If pass^k is much higher, some questions always work and others never do. More "
        "tries do not help with those, but a better tool or description can.",
        "- The check looks for the key facts only. An answer that holds them and also says something wrong counts as "
        "right.",
    ]
    return "\n".join(lines) + "\n"
