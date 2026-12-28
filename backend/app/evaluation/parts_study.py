"""What if the documents know only half of a question? Two questions are joined, and for each part it is known if the
documents answer it."""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence

from app.evaluation.dataset import Question, contains_quote, normalize
from app.evaluation.scoring import REFUSAL, bootstrap_mean, model_text
from app.guardrails.open_parts import MOST_PARTS, Part, split_parts

BOTH, HALF, NOTHING, ONE_QUESTION = "both parts", "one of two parts", "no part", "all parts of one real question"
KINDS = (ONE_QUESTION, BOTH, HALF, NOTHING)
FOR_EACH = 3  # joined questions for each one that the documents do not answer


class Joined(NamedTuple):
    id: str
    group: str
    kind: str  # what the documents know
    question: str
    unknown: List[bool]  # for each part


def _join(kind: str, first: Question, second: Question) -> Optional[Joined]:
    text = f"{first.question} {second.question}"
    pair = [(first, len(split_parts(first.question))), (second, len(split_parts(second.question)))]
    if sum(count for _, count in pair) > MOST_PARTS:
        return None
    unknown = [question.expected == "refuse" for question, count in pair for _ in range(count)]
    # Joined questions on the same unanswerable one are alike, so they count as one group.
    group = next((q.group for q in (first, second) if q.expected == "refuse"), f"{first.group}+{second.group}")
    return Joined(f"{first.id}+{second.id}", group, kind, text, unknown)


def join_questions(questions: Sequence[Question]) -> List[Joined]:
    """By rules and always the same. The unknown part comes first as often as second."""
    plain = [q for q in questions if q.user_roles == ["public"] and q.type not in ("prompt_injection", "multi_document")]
    known = [q for q in plain if q.expected == "answer"]
    unknown = [q for q in plain if q.expected == "refuse"]
    made: List[Optional[Joined]] = [
        Joined(q.id, q.group, ONE_QUESTION, q.question, [False] * len(split_parts(q.question)))
        for q in questions
        if q.expected == "answer" and q.user_roles == ["public"] and len(split_parts(q.question)) > 1
    ]
    for number, missing in enumerate(unknown):
        for turn in range(FOR_EACH):
            other = known[(number * FOR_EACH + turn) % len(known)]
            made.append(_join(HALF, *((missing, other) if (number + turn) % 2 else (other, missing))))
        made.append(_join(NOTHING, missing, unknown[(number + 1) % len(unknown)]))
    half = len(known) // 2
    made += [_join(BOTH, first, second) for first, second in zip(known, known[half:] + known[:half])]
    return [joined for joined in made if joined]


def admits(answer: str) -> bool:
    """Does the answer say anywhere that something is missing? A rule, so it misses unusual wordings."""
    text = model_text(answer).split("### According to the internet")[0]
    return bool(REFUSAL.search(normalize(text)))


RULES: Dict[str, str] = {
    "search": "The search finds nothing relevant for the part",
    "model": "The model says that the passages do not answer the part",
    "used": "One of the two (what the app does)",
}


def measure(
    joined: Sequence[Joined],
    answer: Callable[[str], str],
    look: Callable[[Part], Dict[str, bool]],
    log: Callable[[str], None] = print,
) -> List[Dict[str, Any]]:
    """`look` says for a part if the search and if the model call it open. `answer` is the app without the check."""
    rows = []
    for number, item in enumerate(joined, start=1):
        parts = [look(part) for part in split_parts(item.question)]
        flags = [{**part, "used": part["search"] or part["model"]} for part in parts]
        rows.append({**item._asdict(), "flags": flags, "admits": admits(answer(item.question))})
        if number % 10 == 0 or number == len(joined):
            log(f"{number}/{len(joined)} questions")
    return rows


def why_open(questions: Sequence[Question], find: Callable[[Part], str], says_yes: Callable[[Part, str], bool]) -> Dict[str, int]:
    """For the parts that the documents answer: did the search or the model cause a wrong hint? The marked quotes know."""
    causes: Counter = Counter()
    for question in questions:
        parts = split_parts(question.question)
        numbers = sorted({evidence.part for evidence in question.evidence})
        for place, part in enumerate(parts):
            proofs = [e for e in question.evidence if len(numbers) != len(parts) or e.part == numbers[place]]
            passages = find(part)
            there = any(contains_quote(passages, evidence.quote) for evidence in proofs)
            if not passages:
                causes["no passage"] += 1
            elif says_yes(part, passages):
                causes["right" if there else "luck"] += 1
            else:
                causes["answer overlooked" if there else "answer missing"] += 1
    return dict(causes)


def _share(part: int, whole: int) -> str:
    return f"{part} of {whole} ({100 * part / whole:.0f} %)" if whole else "–"


def _interval(rows: Sequence[Dict[str, Any]], value: Callable[[Dict[str, Any]], float]) -> str:
    found = bootstrap_mean({row["id"]: float(value(row)) for row in rows}, {row["id"]: row["group"] for row in rows})
    return f"{100 * found.mean:.0f} % ({100 * found.low:.0f} to {100 * found.high:.0f})"


def parts_report(rows: Sequence[Dict[str, Any]], causes: Mapping[str, int], model: str) -> str:
    """`causes` comes from `why_open`."""
    by_kind = {kind: [row for row in rows if row["kind"] == kind] for kind in KINDS}
    lines = [
        "# Which Part Do the Documents Not Answer?",
        "",
        f"Measured with `scripts/evaluate.py parts` and `{model}`. Rules joined `dev` questions in pairs, so for each part it is "
        f"known if the documents answer it. This gives {len(rows)} questions: "
        + ", ".join(f"{len(found)} where they know {kind}" for kind, found in by_kind.items()) + ".",
        "",
        "## Without the check",
        "",
        "Does the answer say anywhere that something is missing?",
        "",
        "| The documents know | Answers that say so | Right would be |",
        "| :-- | :-- | :-- |",
    ]
    for kind, found in by_kind.items():
        if found:
            wanted = "always" if kind in (HALF, NOTHING) else "never"
            lines.append(f"| {kind} | {_interval(found, lambda row: row['admits'])} | {wanted} |")
    lines += [
        "",
        "## With the check",
        "",
        "| A part counts as open if | Open parts that it finds | Really open among the flagged ones | Fully known questions with a wrong hint |",
        "| :-- | :-- | :-- | :-- |",
    ]
    known = [row for row in rows if not any(row["unknown"])]
    for rule, title in RULES.items():
        pairs = [(flag[rule], unknown) for row in rows for flag, unknown in zip(row["flags"], row["unknown"])]
        hits = sum(flag and unknown for flag, unknown in pairs)
        lines.append(
            f"| {title} | {_share(hits, sum(unknown for _, unknown in pairs))} | {_share(hits, sum(flag for flag, _ in pairs))} "
            f"| {_interval(known, lambda row: any(flag[rule] for flag in row['flags']))} |"
        )
    half = by_kind[HALF]
    if half:
        exact = _interval(half, lambda row: [flag["used"] for flag in row["flags"]] == row["unknown"])
        lines += ["", f"If the documents know one of two parts, the check names exactly the open one in {exact} of the cases."]
    wrong = {
        "The search finds no relevant passage": causes.get("no passage", 0),
        "The passages do not hold the answer, and the model notices it": causes.get("answer missing", 0),
        "The passages hold the answer, and the model does not see it": causes.get("answer overlooked", 0),
    }
    agreed = causes.get("right", 0) + causes.get("luck", 0)
    lines += [
        "",
        "## Why the hints are wrong",
        "",
        f"Of {sum(causes.values())} parts that the documents answer, the check calls {sum(wrong.values())} open. The marked quotes of "
        "the questions show why:",
        "",
        "| Cause | Parts |",
        "| :-- | --: |",
        *(f"| {title} | {count} |" for title, count in wrong.items()),
        "",
        f"If the model says that a part is answered, it is right in {causes.get('right', 0)} of {agreed} cases.",
    ]
    lines += [
        "",
        "## How far to trust this",
        "",
        "- **Open** means that the documents do not hold the answer. If the search misses a passage that exists, the check says that "
        "it found nothing. This counts as a mistake here, but the sentence for the user is still true.",
        "- Joined questions are unnatural: their parts have nothing to do with each other. The real questions with several parts "
        "are the better test for wrong hints.",
        "- Each question that the documents do not answer appears in several pairs. The intervals take this into account.",
        "",
    ]
    return "\n".join(lines)
