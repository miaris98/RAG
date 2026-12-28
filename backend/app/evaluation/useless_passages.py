"""Does more context help? The model gets the passage that holds the answer, and more and more passages that do not.

The right passage moves from the first to the middle and to the last place, because models are said to overlook the middle.
Everything else is the app: its prompt, its model and its way to show passages.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence

from app.evaluation.dataset import Question, contains_quote
from app.evaluation.scoring import bootstrap_difference, bootstrap_mean, is_refusal, score_answer

Passage = Dict[str, Any]
SHOWN_SCORE = 0.9  # the app shows a score with each passage, and a lower one would give the useless ones away
MOST = 10


class Setting(NamedTuple):
    kind: str  # "related" passages were found by the search for this question, "other" ones are drawn from all documents
    extra: int
    place: str


ALONE = Setting("related", 0, "alone")
PLACES = ("first", "middle", "last")
SETTINGS = (ALONE, *(Setting("related", n, place) for n in (2, 5, MOST) for place in PLACES), Setting("other", MOST, "middle"))


class Case(NamedTuple):
    question: Question
    right: Passage
    related: List[Passage]
    other: List[Passage]


def holds_answer(question: Question, text: str) -> bool:
    """One of the marked quotes for each part of the answer."""
    parts = {evidence.part for evidence in question.evidence}
    return bool(parts) and parts == {e.part for e in question.evidence if contains_quote(text, e.quote)}


def _is_useless(question: Question, text: str) -> bool:
    if any(contains_quote(text, evidence.quote) for evidence in question.evidence):
        return False
    return score_answer(question, text).get("key_facts") != 1.0  # it may hold the answer in other words


def _distinct(passages: Iterable[Passage]) -> List[Passage]:
    first: Dict[str, Passage] = {}
    for passage in passages:
        first.setdefault(passage["parent_content"], passage)
    return list(first.values())


def make_case(question: Question, found: Sequence[Passage], everything: Sequence[Passage]) -> Optional[Case]:
    """`found` is what the search returns, best first. None if no single passage holds the whole answer."""
    right = next((p for p in everything if holds_answer(question, p["parent_content"])), None)
    related = _distinct(p for p in found if _is_useless(question, p["parent_content"]))[:MOST]
    if right is None or len(related) < MOST:
        return None
    known = {passage["parent_content"] for passage in related}
    rest = [p for p in _distinct(everything) if p["parent_content"] not in known and _is_useless(question, p["parent_content"])]
    return Case(question, right, related, random.Random(question.id).sample(rest, MOST))


def arrange(case: Case, setting: Setting) -> List[Passage]:
    passages = (case.related if setting.kind == "related" else case.other)[:setting.extra]
    place = {"first": 0, "middle": setting.extra // 2, "last": setting.extra, "alone": 0}[setting.place]
    return [{**p, "calibrated_prob": SHOWN_SCORE} for p in [*passages[:place], case.right, *passages[place:]]]


def measure(
    cases: Sequence[Case], ask: Callable[[str, List[Passage]], Dict[str, Any]], log: Callable[[str], None] = print
) -> List[Dict[str, Any]]:
    """`ask` returns `answer`, `tokens_in`, `seconds` and `stuck`. All settings of a question come one after the other, so a hot
    machine slows them all."""
    rows = []
    for number, case in enumerate(cases, start=1):
        for setting in SETTINGS:
            reply = ask(case.question.question, arrange(case, setting))
            rows.append({
                "id": case.question.id, **setting._asdict(), "tokens_in": reply["tokens_in"], "seconds": reply["seconds"],
                "right": score_answer(case.question, reply["answer"])["key_facts"],
                "refused": float(is_refusal(reply["answer"])), "stuck": float(reply["stuck"]),
            })  # fmt: skip
        log(f"{number}/{len(cases)} questions")
    return rows


def _values(rows: Sequence[Dict[str, Any]], key: str, **wanted: Any) -> Dict[str, float]:
    """The mean per question over all settings that fit."""
    found: Dict[str, List[float]] = {}
    for row in rows:
        if row[key] is not None and all(row[name] in value if isinstance(value, tuple) else row[name] == value for name, value in wanted.items()):
            found.setdefault(row["id"], []).append(row[key])
    return {name: sum(values) / len(values) for name, values in found.items()}


def _mean(values: Dict[str, float]) -> float:
    return sum(values.values()) / len(values)


def _change(before: Dict[str, float], after: Dict[str, float], groups: Dict[str, str]) -> str:
    change = bootstrap_difference(before, after, groups)
    clear = "" if change.low <= 0 <= change.high else " **clear**"
    return f"{100 * change.mean:+.0f} points ({100 * change.low:+.0f} to {100 * change.high:+.0f}){clear}"


def context_report(rows: Sequence[Dict[str, Any]], groups: Dict[str, str], model: str, asked: int) -> str:
    alone = _values(rows, "right", extra=0)
    lines = [
        "# Does More Context Help?",
        "",
        f"Measured with `scripts/evaluate.py context`: {len(alone)} of the {asked} `dev` questions that the documents answer. "
        f"For these, one passage holds the whole answer. `{model}` got this passage alone, and then together with passages "
        "that do not hold the answer. An answer is right if it holds all key facts. No judge takes part. A model can get "
        "stuck in a loop and write the same word until the server stops it. That counts as a wrong answer.",
        "",
        "| Useless passages | Place of the right one | Right answers | Says that it does not know | Stuck in a loop | Tokens of the prompt | Seconds |",
        "| :-- | :-- | :-- | --: | --: | --: | --: |",
    ]
    for setting in SETTINGS:
        wanted = setting._asdict()
        right = bootstrap_mean(_values(rows, "right", **wanted), groups)
        kind = {"related": "that the search found", "other": "from anywhere"}[setting.kind]
        tokens = _values(rows, "tokens_in", **wanted)
        lines.append(
            f"| {f'{setting.extra} {kind}' if setting.extra else 'none'} | {setting.place} "
            f"| {100 * right.mean:.0f} % ({100 * right.low:.0f} to {100 * right.high:.0f}) "
            f"| {100 * _mean(_values(rows, 'refused', **wanted)):.0f} % | {sum(_values(rows, 'stuck', **wanted).values()):.0f} "
            f"| {f'{_mean(tokens):,.0f}' if tokens else 'n/a'} "
            f"| {_mean(_values(rows, 'seconds', **wanted)):.1f} |"
        )
    lines += ["", "## How much it changes", "", "| Compared | Change of right answers, 95 % interval |", "| :-- | :-- |"]
    for extra in sorted({setting.extra for setting in SETTINGS} - {0}):
        now = _values(rows, "right", kind="related", extra=extra)
        lines.append(f"| {extra} useless passages instead of none (all places) | {_change(alone, now, groups)} |")
    many = {place: _values(rows, "right", kind="related", place=place) for place in PLACES}
    lines += [
        f"| Right passage in the middle instead of first | {_change(many['first'], many['middle'], groups)} |",
        f"| Right passage last instead of first | {_change(many['first'], many['last'], groups)} |",
        f"| {MOST} passages from anywhere instead of {MOST} related ones (middle) | "
        f"{_change(_values(rows, 'right', kind='related', extra=MOST, place='middle'), _values(rows, 'right', kind='other'), groups)} |",
        "",
        "## How to read this",
        "",
        "- **Clear** means that the interval does not hold zero.",
        "- The app shows a score with each passage. Here, all have the same score, because a low one would give the useless "
        "passages away.",
        "- A useless passage holds no marked quote and not all key facts. It can still hold a part of the answer in other "
        "words, or the rule of an older version, as in a real search.",
        "",
    ]
    return "\n".join(lines)
