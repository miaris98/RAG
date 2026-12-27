"""N36: numbers, dates, percentages and identifiers in an answer must stand in its sources."""

import pytest

from app.evaluation.number_accuracy import flag_quality, number_report
from app.guardrails.number_check import find_values, unsupported_values


def missing(answer, *sources):
    return [value.text for value in unsupported_values(answer, sources)]


@pytest.mark.parametrize("answer, source", [
    ("It lasts 10,000 rounds.", "at least 10000 iterations"),
    ("It lasts 10000 rounds.", "at least 10,000 iterations"),
    ("About 15 percent fail.", "15 % of them"),
    ("About 15% fail.", "15 per cent of them"),
    ("About 10% fail.", "10 to 15 percent of them"),
    ("Five users", "5 users"),
    ("12 hours", "twelve hours"),
    ("18 months", "eighteen months"),
    ("24 hours", "twenty-four hours"),
    ("a 45-minute limit", "45 minutes"),
    ("a limit of **45** minutes", "45 minutes"),
    ("2 million users", "2,000,000 users"),
    ("The 3rd try", "3 tries"),
    ("since 1 August 2025", "2025-08-01"),
    ("since August 1, 2025", "1 Aug. 2025"),
    ("since 08/01/2025", "August 1st, 2025"),
    ("in August 2025", "2025-08-01"),
    ("in 2025", "August 1, 2025"),
    ("SP 800-61 says", "NIST.SP.800-61r2.pdf"),
    ("SP 800\u201161 says", "NIST SP 800-61 Rev. 2"),
    ("NIST SP 800-63B Revision 3", "NIST SP 800-63B (Rev. 3)"),
    ("Control AC-2", "see ac-2(1)"),
    ("Control DE.CM-1", "DE.CM-01"),
    ("AAL2 needs it", "AAL 2"),
    ("Section 3.2.5", "as in 3.2.5."),
    ("Section 3.1.8", "03.01.08 Unsuccessful Logon Attempts"),
    ("CSF 2.0", "Version 2.0"),
    ("See https://example.org/a?page=7.", "Source: https://example.org/a?page=7 | Section"),
])
def test_the_same_value_in_another_form_is_supported(answer, source):
    assert find_values(answer)
    assert missing(answer, source) == []


@pytest.mark.parametrize("answer, source, value", [
    ("60 minutes", "160 minutes, 60.5 minutes", "60"),
    ("15 percent", "15 users", "15 percent"),
    ("since 2 August 2025", "1 August 2025", "2 August 2025"),
    ("in 2012", "in 2021", "2012"),
    ("SP 800-53 says", "SP 800-61", "SP 800-53"),
    ("SP 800-6 says", "SP 800-61", "SP 800-6"),
    ("Revision 5", "Revision 4", "Revision 5"),
    ("Control AC-2", "AC-20 and AC-3", "AC-2"),
    ("Clause A.5", "a 5 day limit", "A.5"),
    ("Section 3.2.5", "Section 3.2.4", "3.2.5"),
    ("seven days", "six days", "seven"),
    ("See https://example.org/a7", "https://example.org/a8", "https://example.org/a7"),
])
def test_a_value_that_is_not_there_is_reported(answer, source, value):
    assert missing(answer, source) == [value]


@pytest.mark.parametrize("answer", [
    "", "No numbers here.",
    "1. First\n2. Second\n  - 3) Third",
    "**1. First**\n### 2. Second",
    "It says so [Doc 2]. See (Doc 1) and Doc 3, [Doc 4: Some Title 99 \u00a72.1] and `[Doc 5]`.",
    "Docs 1 and 2 agree.",
    "One of them is enough.",
])
def test_list_numbers_and_citation_marks_are_no_facts(answer):
    assert find_values(answer) == []


def test_a_section_heading_is_not_a_list_number():
    assert missing("#### 4.3.4 Security Controls", "nothing") == ["4.3.4"]


def test_list_numbers_count_in_the_source():
    assert missing("It is step 3.", "3. Contain the incident") == []


def test_the_question_counts_as_a_source_and_repeats_are_reported_once():
    assert missing("In 2017 it was 5 and 5 and 6.", "passage with 6", "What was it in 2017?") == ["5"]


def test_kinds():
    text = "On 2025-08-01, 5% of 300 users broke AC-2."
    assert {value.text: value.kind for value in find_values(text)} == {
        "2025-08-01": "date", "5%": "percentage", "300": "number", "AC-2": "identifier",
    }


# --- how good is the check as a predictor? ---------------------------------------------------------------------------

def test_precision_and_recall_match_a_hand_calculation():
    quality = flag_quality(flagged=[True, True, True, False, False], bad=[True, True, False, True, False])
    assert (quality["both"], quality["flagged"], quality["bad"], quality["n"]) == (2, 3, 3, 5)
    assert quality["precision"] == pytest.approx(2 / 3)
    assert quality["recall"] == pytest.approx(2 / 3)


def test_precision_and_recall_are_undefined_without_cases():
    assert flag_quality([], [])["precision"] is None
    assert flag_quality([False], [False])["recall"] is None


def record(answer, faithful, correct, in_prompt=True):
    return {
        "id": "sf-900", "group": "g", "expected": "answer", "answer": answer, "question": "How long?",
        "retrieved": [{"chunk": "c1", "doc": "d", "prob": 0.5, "in_prompt": in_prompt}],
        "scores": {"faithful": faithful, "correct": correct},
    }


def run_of(records):
    return {
        "version": {"name": "baseline"}, "split": "dev", "judge_model": "some-judge", "records": records,
        "passages": {"c1": {"doc": "d", "text": "It takes 45 minutes."}},
    }


def test_the_report_counts_and_names_no_single_question():
    records = [record("45 minutes", 1.0, 1.0), record("77 minutes", 0.0, 0.0), record("45 minutes", 0.0, 0.0, False)]
    text = number_report(run_of(records), {"sf-900": "How long?"}, {"d": "Title"})
    assert "some-judge" in text and "not labelled" in text
    assert "sf-900" not in text and "77" not in text


def test_the_report_works_without_answers():
    assert number_report(run_of([]), {}, {}).startswith("# ")
