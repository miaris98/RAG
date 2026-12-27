"""Grades the way of the agent and not only its answer: did each tool call bring something?

It needs no language model. The saved run holds the calls and the passages in the order in which they were found, and
the question set says which passages hold evidence and which tools a question needs.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from app.evaluation.failures import is_right

SEARCH = "search_documents"

USEFUL = "Found new evidence, or used a needed tool"
NO_EVIDENCE = "New passages, but no new evidence in them"
EMPTY = "Nothing new"
REPEATED = "Exactly the same call again"
FAILED = "Failed"
NOT_NEEDED = "Tool that the question does not need"
GRADES = {
    USEFUL: "For a question that the documents do not answer, the first search counts here.",
    NO_EVIDENCE: "Often the price of trying. The agent cannot know this before it searches.",
    EMPTY: "The search found only passages that the agent already had, or none that was relevant enough.",
    REPEATED: "The app answers it without searching, but it costs one call of the model.",
    FAILED: "The tool gave an error.",
    NOT_NEEDED: "By the list of tools in the question set.",
}

Record = Dict[str, Any]


def _new_passages(call: Dict[str, Any]) -> int:
    return int(call["result"].split()[0]) if call["tool"] == SEARCH and call["status"] == "ok" else 0


def grade_calls(record: Record, needed: Sequence[str] = (SEARCH,)) -> List[str]:
    """One grade per call. The passages that the model saw are handed out to the searches in the order of the calls."""
    calls = record["tool_calls"]
    shown = [passage for passage in record["retrieved"] if passage["in_prompt"]]
    if sum(map(_new_passages, calls)) != len(shown):
        raise ValueError(f"{record['id']}: the calls and the saved passages do not fit together")
    grades: List[str] = []
    done: List[Tuple[str, Any]] = []
    position = 0
    for call in calls:
        found = shown[position:position + _new_passages(call)]
        position += len(found)
        same = (call["tool"], call["arguments"])
        if same in done:
            grades.append(REPEATED)
        elif call["status"] != "ok":
            grades.append(FAILED)
            continue  # trying again is right
        elif call["tool"] not in needed:
            grades.append(NOT_NEEDED)
        elif call["tool"] != SEARCH or any(passage["evidence"] for passage in found):
            grades.append(USEFUL)
        elif record["expected"] == "refuse" and SEARCH not in [tool for tool, _ in done]:
            grades.append(USEFUL)
        else:
            grades.append(NO_EVIDENCE if found else EMPTY)
        done.append(same)
    return grades


def missing_tools(record: Record, needed: Sequence[str]) -> List[str]:
    used = {call["tool"] for call in record["tool_calls"] if call["status"] == "ok"}
    return [tool for tool in needed if tool not in used]


def reach_by_call(records: Sequence[Record]) -> List[Tuple[int, int, int, int]]:
    """For the first, second, ... call: how many there were, how many brought evidence, and how many the first one.

    Only questions that the documents answer.
    """
    made, useful, first = Counter(), Counter(), Counter()
    for record in records:
        if record["expected"] != "answer":
            continue
        found = False
        for number, grade in enumerate(grade_calls(record), start=1):
            made[number] += 1
            if grade == USEFUL:
                useful[number] += 1
                first[number] += not found
                found = True
    return [(number, made[number], useful[number], first[number]) for number in sorted(made)]


def stopping_after(idle: int, graded: Sequence[Sequence[str]]) -> Tuple[int, int, int, int]:
    """If the agent had to answer after `idle` calls in a row without anything new, in how many questions would it stop,
    how many calls would it not make, how many useful ones would it lose, and for how many questions the first evidence?
    """
    stopped = saved = useful = first = 0
    for grades in graded:
        in_a_row = 0
        for number, grade in enumerate(grades, start=1):
            in_a_row = in_a_row + 1 if grade in (EMPTY, REPEATED, FAILED) else 0
            if in_a_row == idle:
                rest = grades[number:]
                stopped, saved, useful = stopped + 1, saved + len(rest), useful + rest.count(USEFUL)
                first += USEFUL in rest and USEFUL not in grades[:number]
                break
    return stopped, saved, useful, first


def _share(part: float, whole: float) -> str:
    return f"{part / whole:.0%}" if whole else "–"


def _grade_table(titles: Sequence[str], graded: Sequence[List[List[str]]]) -> List[str]:
    counts = [Counter(grade for grades in run for grade in grades) for run in graded]
    lines = [f"| Grade of the call | {' | '.join(titles)} | What it means |", "|---|" + "---:|" * len(titles) + "---|"]
    for grade, meaning in GRADES.items():
        lines.append(f"| {grade} | " + " | ".join(f"{c[grade]} ({_share(c[grade], c.total())})" for c in counts) + f" | {meaning} |")
    return lines + ["| **All calls** | " + " | ".join(f"**{c.total()}**" for c in counts) + " | |"]


def _by_result(records: Sequence[Record], graded: Sequence[List[str]]) -> List[str]:
    lines = ["| Answers | Number | Calls per question | Share of useful calls | Ended at the step limit |", "|---|---:|---:|---:|---:|"]
    for title, wanted in (("Right", True), ("Wrong", False)):
        rows = [(record, grades) for record, grades in zip(records, graded) if is_right(record) is wanted]
        calls = sum(len(grades) for _, grades in rows)
        useful = sum(grades.count(USEFUL) for _, grades in rows)
        stopped = sum(record["stop_reason"] == "step_limit" for record, _ in rows)
        lines.append(
            f"| {title} | {len(rows)} | {calls / len(rows) if rows else 0:.1f} | {_share(useful, calls)} "
            f"| {stopped} of {len(rows)} |"
        )
    return lines


def path_report(documents: Sequence[Record], tools: Sequence[Record], needed: Mapping[str, Sequence[str]]) -> str:
    """`needed` holds the tools of each question in the second run. The first one needs only the search."""
    graded = [grade_calls(record) for record in documents]
    graded_tools = [grade_calls(record, needed[record["id"]]) for record in tools]
    missing = sum(bool(missing_tools(record, needed[record["id"]])) for record in tools)
    everything = [*documents, *tools]
    calls = sum(record["model_calls"] for record in everything)
    tokens = sum(record["tokens_in"] + record["tokens_out"] for record in everything)
    reach = reach_by_call(documents)
    answerable = reach[0][1] if reach else 0
    late = sum(useful for number, _, useful, _ in reach if number > 1)
    never = answerable - sum(first for *_, first in reach)
    again = sum(first for number, _, _, first in reach if number > 1)
    after_first = sum(made for number, made, *_ in reach if number > 1)
    return "\n".join([
        "# The way of the agent",
        "",
        f"Every tool call of the saved agent runs, graded without a language model: {len(documents)} questions on the "
        f"documents (`dev`) and {len(tools)} questions that need a certain tool. What counts as evidence, and which tool "
        "a question needs, comes from the question set. An AI wrote and checked it.",
        "",
        "## What the calls brought",
        "",
        *_grade_table(("Document questions", "Tool questions"), (graded, graded_tools)),
        "",
        f"A needed tool was missing in {missing} of {len(tools)} tool questions. One call of the model costs "
        f"{tokens / calls if calls else 0:,.0f} tokens on average, because each step sends everything again.",
        "",
        "## Does searching again pay off?",
        "",
        f"The {answerable} questions that the documents answer:",
        "",
        "| Call | Questions that made it | Brought new evidence | Brought the first evidence |",
        "|---:|---:|---:|---:|",
        *(f"| {number} | {made} | {useful} ({_share(useful, made)}) | {first} |" for number, made, useful, first in reach),
        "",
        f"After the first call, {late} of {after_first} calls brought new evidence. For {again} of {answerable} questions, "
        f"the agent found its first evidence only because it searched again. For {never}, no call brought any.",
        "",
        "## When should the agent stop?",
        "",
        "If it had to answer after some calls in a row that brought nothing new (a repeated, a failed or an empty one):",
        "",
        "| Idle calls in a row | Questions stopped | Calls saved | Useful calls lost | Questions that lose their first evidence |",
        "|---:|---:|---:|---:|---:|",
        *(f"| {n} | " + " | ".join(map(str, stopping_after(n, graded + graded_tools))) + " |" for n in (1, 2, 3)),
        "",
        "The app stops after two steps in a row (`MAX_IDLE_STEPS`). The rule was chosen on these same runs, and they were "
        "made without it, so they do not prove that it helps with other questions.",
        "",
        "## Right and wrong answers to the document questions",
        "",
        "The grades of the answers come from an AI judge (`qwen3:4b`), not from a person, so they are provisional.",
        "",
        *_by_result(documents, graded),
        "",
        "## How far to trust this",
        "",
        "- The number of a call and its use are linked in both directions: hard questions need more calls. So the last "
        "table does not show that more calls make an answer wrong.",
        "- Evidence means the marked passage of the question set. Another passage may hold the same fact.",
        "- It is one run of each question. How much the way changes from run to run is not measured here.",
        "",
    ])
