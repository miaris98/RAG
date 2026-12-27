"""Finds the stage at which a wrong answer failed. The stages are checked in the order of the pipeline."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

NOT_INDEXED = "Evidence not indexed"
NOT_FOUND = "No evidence found by the search"
PART_NOT_FOUND = "Only a part of the evidence found by the search"
NOT_GIVEN = "Evidence found, but cut before the model"
FORBIDDEN_PASSAGE = "Forbidden passage found"
MODEL_FAILED = "Model failed"
MODEL_REFUSED = "Model refused although it had the evidence"
MODEL_WRONG = "Model answered wrongly although it had the evidence"
ANSWERED = "Model answered instead of refusing"

CAUSES = {
    NOT_INDEXED: "No passage of the corpus holds the evidence, so the splitting of the documents lost it.",
    NOT_FOUND: "The passages exist, but none of them is in the search result.",
    PART_NOT_FOUND: "The question needs several facts, and the search result does not hold all of them.",
    NOT_GIVEN: "The search result holds all evidence, but the relevance threshold removed at least one part.",
    FORBIDDEN_PASSAGE: "The user should get a refusal, and the search returned a passage that the user may not read.",
    MODEL_FAILED: "The language model gave no answer.",
    MODEL_REFUSED: "All evidence was in the prompt.",
    MODEL_WRONG: "All evidence was in the prompt.",
    ANSWERED: "The documents do not answer the question, or the user may not read the answer.",
}


def is_right(record: Dict[str, Any]) -> Optional[bool]:
    """True for a correct answer, or for a refusal where one was expected. None if nobody graded the answer."""
    score = record["scores"].get("correct", record["scores"].get("correct_refusal"))
    return None if score is None else bool(score)


def cause_of_failure(record: Dict[str, Any]) -> Optional[str]:
    """The first stage that failed. None if the answer is right or has no grade.

    A later stage cannot repair an earlier one: if the search missed a part of the evidence, neither a lower
    threshold nor a better model helps. A failed model therefore comes after the search.
    """
    if is_right(record) is not False:
        return None
    retrieved, scores = record["retrieved"], record["scores"]
    if record["expected"] == "refuse":
        if any(not item["allowed"] for item in retrieved):
            return FORBIDDEN_PASSAGE
        return MODEL_FAILED if record["model_failed"] else ANSWERED
    if "parts_in_prompt" in scores:  # missing if the question needs no document, only another tool
        if record["relevant_in_corpus"] == 0:
            return NOT_INDEXED
        if not any(item["evidence"] for item in retrieved):
            return NOT_FOUND
        if scores["parts_in_prompt"] < 1:
            return PART_NOT_FOUND if scores["evidence_recall"] < 1 else NOT_GIVEN
    if record["model_failed"]:
        return MODEL_FAILED
    return MODEL_REFUSED if scores.get("over_refusal") else MODEL_WRONG


def count_causes(records: List[Dict[str, Any]]) -> Dict[str, int]:
    found = Counter(cause_of_failure(record) for record in records)
    return {cause: found[cause] for cause in CAUSES}


def grades_note(run: Dict[str, Any]) -> str:
    """Stands in every report that uses the grades of a saved run."""
    return (
        f"The grades come from an AI judge (`{run.get('judge_model', 'none')}`), not from a person. The owner has not "
        "labelled any of these answers yet, so treat every number here as provisional.\n\n**If you are going to label "
        "these answers, do it before you read on.** This report shows only totals and no single grade, but some totals "
        "cover only a few answers."
    )


DOCUMENT_CAUSES = (NOT_INDEXED, NOT_FOUND, PART_NOT_FOUND, NOT_GIVEN)


def failure_report(run: Dict[str, Any]) -> str:
    records = run["records"]
    graded = [record for record in records if is_right(record) is not None]
    wrong = [record for record in graded if not is_right(record)]
    lines = [
        f"# Why answers of {run['version']['name']} are wrong",
        "",
        f"{len(records)} questions of the `{run['split']}` set, {len(graded)} of them with a grade. "
        f"{len(graded) - len(wrong)} answers are right and {len(wrong)} are wrong. An answer is right if it is "
        "correct, or if it is a refusal where a refusal was expected.",
        "",
        grades_note(run),
        "",
        "## Causes",
        "",
        "Each wrong answer has exactly one cause: the first stage of the pipeline that failed.",
        "",
        "| Cause, in the order of the pipeline | Wrong answers | What it means |",
        "|---|---:|---|",
        *(f"| {cause} | {count} | {CAUSES[cause]} |" for cause, count in count_causes(records).items()),
        f"| **All** | **{len(wrong)}** | |",
    ]
    if wrong:
        missing = sum(count_causes(records)[cause] for cause in DOCUMENT_CAUSES)
        lines += ["", f"In {missing} of {len(wrong)} wrong answers, evidence was missing before the model answered."]

    with_evidence = [record for record in graded if "parts_in_prompt" in record["scores"]]
    complete = [record for record in with_evidence if record["scores"]["parts_in_prompt"] == 1]
    incomplete = [record for record in with_evidence if record["scores"]["parts_in_prompt"] < 1]
    empty = [record for record in graded if not any(item["in_prompt"] for item in record["retrieved"])]

    def share(some: List[Dict[str, Any]]) -> str:
        return f"{sum(map(is_right, some))} of {len(some)}"

    lines += [
        "",
        "## Does the evidence matter?",
        "",
        "| Answers | Right |",
        "|---|---:|",
        f"| The question has an answer, and the model got all evidence | {share(complete)} |",
        f"| The question has an answer, and at least one part of the evidence was missing | {share(incomplete)} |",
        f"| The model got no passage at all, any question | {share(empty)} |",
        "",
        "An answer can be right without the marked evidence, because the model may know the fact or another passage "
        "may hold it. So a missing passage is the most likely cause, but not a proven one.",
    ]
    if empty:
        should_refuse = sum(record["expected"] == "refuse" for record in empty)
        change = should_refuse - sum(map(is_right, empty))
        lines += [
            "",
            f"If the app always refused when no passage passes the threshold, {should_refuse} of these {len(empty)} "
            f"answers would be right instead of {sum(map(is_right, empty))} ({change:+d}). This is a calculation from "
            "the saved grades, not a new run.",
        ]
    lines += [
        "",
        "## How far to trust this",
        "",
        "- The saved run holds only the final search result. It cannot show if the first search or the reranker (the "
        "model that sorts the found passages again) lost a passage. Both count as \"search\" here.",
        "- The counts show where answers fail first. Repairing one stage does not make all of its answers right, "
        "because a later stage can still fail.",
        "- Evidence is found by comparing text with marked quotes. A passage that says the same in other words does "
        "not count.",
        "- The run had no web search. The counts are small, so a difference of a few answers can be chance.",
    ]
    return "\n".join(lines) + "\n"
