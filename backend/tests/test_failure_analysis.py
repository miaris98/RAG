"""N01: every wrong answer has exactly one cause, and the report shows only totals."""

import pytest

from app.evaluation.failures import (
    ANSWERED,
    FORBIDDEN_PASSAGE,
    MODEL_FAILED,
    MODEL_REFUSED,
    MODEL_WRONG,
    NOT_FOUND,
    NOT_GIVEN,
    NOT_INDEXED,
    PART_NOT_FOUND,
    cause_of_failure,
    count_causes,
    failure_report,
    is_right,
)


def passage(evidence=False, in_prompt=False, allowed=True):
    return {"evidence": evidence, "in_prompt": in_prompt, "allowed": allowed, "prob": 0.5}


def record(retrieved=(), right=False, expected="answer", indexed=1, failed=False, kind="single_fact", **scores):
    base = {"correct": float(right), "over_refusal": 0.0, "evidence_recall": 1.0, "parts_in_prompt": 1.0}
    if expected == "refuse":
        base = {"correct_refusal": float(right)}
    return {
        "id": "sf-900", "type": kind, "group": "example", "expected": expected, "retrieved": list(retrieved),
        "relevant_in_corpus": indexed, "model_failed": failed, "scores": {**base, **scores},
    }


READ = passage(evidence=True, in_prompt=True)
CUT = passage(evidence=True)


@pytest.mark.parametrize("wrong, cause", [
    (record(indexed=0), NOT_INDEXED),
    (record([passage(in_prompt=True)], evidence_recall=0.0, parts_in_prompt=0.0), NOT_FOUND),
    (record([], evidence_recall=0.0, parts_in_prompt=0.0), NOT_FOUND),
    (record([READ], evidence_recall=0.5, parts_in_prompt=0.5), PART_NOT_FOUND),
    (record([CUT], parts_in_prompt=0.0), NOT_GIVEN),
    (record([READ, CUT], parts_in_prompt=0.5), NOT_GIVEN),
    (record([READ], failed=True), MODEL_FAILED),
    (record([READ], over_refusal=1.0), MODEL_REFUSED),
    (record([READ]), MODEL_WRONG),
    (record([passage(in_prompt=True)], expected="refuse", indexed=0), ANSWERED),
    (record([passage(allowed=False)], expected="refuse"), FORBIDDEN_PASSAGE),
    (record([], expected="refuse", failed=True), MODEL_FAILED),
])
def test_each_stage_is_recognised(wrong, cause):
    assert cause_of_failure(wrong) == cause


def test_the_first_stage_that_failed_is_the_cause():
    """One part was never found and the other was cut: a lower threshold alone would not have helped."""
    assert cause_of_failure(record([CUT], evidence_recall=0.5, parts_in_prompt=0.0, over_refusal=1.0)) == PART_NOT_FOUND
    assert cause_of_failure(record([CUT], parts_in_prompt=0.0, failed=True)) == NOT_GIVEN


def test_a_right_answer_has_no_cause_even_without_evidence():
    assert cause_of_failure(record([], right=True, parts_in_prompt=0.0)) is None
    assert cause_of_failure(record([], right=True, expected="refuse")) is None


def test_a_question_without_document_evidence_does_not_blame_the_search():
    live_data = record([], indexed=0)
    del live_data["scores"]["parts_in_prompt"], live_data["scores"]["evidence_recall"]
    assert cause_of_failure(live_data) == MODEL_WRONG


def test_an_answer_without_a_grade_is_neither_right_nor_wrong():
    ungraded = record([READ])
    del ungraded["scores"]["correct"]
    assert is_right(ungraded) is None
    assert cause_of_failure(ungraded) is None


def test_the_counts_add_up_to_the_wrong_answers():
    records = [record([READ], right=True), record([READ]), record([READ]), record([], indexed=0)]
    counts = count_causes(records)
    assert counts[MODEL_WRONG] == 2 and counts[NOT_INDEXED] == 1
    assert sum(counts.values()) == 3
    assert sum(count_causes([]).values()) == 0


def run_of(records):
    return {"version": {"name": "baseline"}, "split": "dev", "judge_model": "some-judge", "records": records}


def test_the_report_names_the_judge_and_no_single_question():
    text = failure_report(run_of([record([READ], right=True), record([CUT], parts_in_prompt=0.0)]))
    assert NOT_GIVEN in text
    assert "some-judge" in text and "not labelled" in text
    assert "sf-900" not in text


@pytest.mark.parametrize("records", [[], [record([READ], right=True)], [record([READ])]])
def test_the_report_works_without_answers_or_without_mistakes(records):
    assert failure_report(run_of(records)).startswith("# ")
