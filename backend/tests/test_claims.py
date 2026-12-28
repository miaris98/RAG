"""N07: is the search or the model to blame? Single claims can say it, one grade for a whole answer cannot."""

import re

import pytest
from app.evaluation.claims import claims_report, known_cases, proof_of, quality, split, study_answer
from app.evaluation.dataset import chunk_documents, load_corpus, load_questions
from app.evaluation.experiment import parent_passages
from app.evaluation.judge_bias import wrong_answers

QUESTIONS = [q for q in load_questions("dev") if q.expected == "answer"]
QUESTION = next(q for q in QUESTIONS if q.id == "pi-002").model_copy(
    update={"reference_answer": "Every reset is logged in HD-RESET. The log is kept for 18 months."}
)
IN_QUEUE, MONTHS = "Every reset is logged in HD-RESET.", "The log is kept for 18 months."


def by_sentence(text, fields):
    """A perfect helper for texts in which each sentence is one claim."""
    if "claims" in fields:
        return {"claims": re.split(r"(?<=\.)\s+", text.split("TEXT:\n")[1])}
    source, claim = text.split("TEXT:\n")[1].split("\n\nCLAIM:\n")
    if claim in source:
        return {"label": "stated"}
    return {"label": "contradicted" if "6 months" in claim else "not stated"}


def passage(text, evidence=False):
    return {"text": text, "evidence": evidence}


def study(answer, *passages):
    return study_answer(QUESTION, answer, passages, by_sentence, reason=False)


def test_a_claim_that_no_passage_holds_is_missing_because_of_the_search():
    row = study(IN_QUEUE, passage(IN_QUEUE, evidence=True))
    assert [(c["found"], c["told"]) for c in row["wanted"]] == [(True, True), (False, False)]


def test_a_claim_that_the_prompt_held_is_missing_because_of_the_model():
    row = study(IN_QUEUE, passage(f"{IN_QUEUE} {MONTHS}", evidence=True))
    assert [(c["found"], c["told"]) for c in row["wanted"]] == [(True, True), (True, False)]


def test_a_wrong_claim_is_traced_to_the_passage_that_misled_the_model():
    wrong = "The log is kept for 6 months."
    row = study(f"{IN_QUEUE} {wrong} We like cats.", passage(IN_QUEUE, evidence=True), passage(wrong))
    assert [(c["proof"], c["reference"]) for c in row["made"]] == [
        ("evidence", "stated"), ("other", "contradicted"), ("none", "not stated"),
    ]  # fmt: skip


def test_claims_that_lost_a_key_fact_are_noticed():
    def forgets(text, fields):
        return {"claims": [IN_QUEUE]} if "claims" in fields else by_sentence(text, fields)

    row = study_answer(QUESTION, f"{IN_QUEUE} {MONTHS}", [], forgets, reason=False)
    assert row["facts_kept"] == [False, False]
    assert study(f"{IN_QUEUE} {MONTHS}")["facts_kept"] == [True, True]


def test_repeated_and_empty_claims_count_once():
    assert split("?", "text", lambda *_: {"claims": ["One.", " One. ", "", "Two."]}) == ["One.", "Two."]


@pytest.fixture(scope="module")
def cases():
    parents = parent_passages(chunk_documents(load_corpus()))
    return known_cases(QUESTIONS, wrong_answers(QUESTIONS), {q.id: proof_of(q, parents) for q in QUESTIONS})


def test_the_checker_is_tested_on_claims_with_known_truth(cases):
    assert len(cases) == 2 * len(QUESTIONS) and all(case["text"] for case in cases)
    truth = {case["claim"]: case["true"] for case in cases}

    def knows(text, fields):
        assert list(fields) == ["reason", "label"], "the reason must come first, or it cannot help"
        return {"label": "stated" if truth[text.split("CLAIM:\n")[1]] else "contradicted"}

    assert quality(cases, knows, reason=True)["score"] == 1.0
    assert quality(cases, lambda *_: {"label": "stated"}, reason=False)["score"] == 0.5


def test_a_reply_that_was_cut_off_counts_as_not_stated(cases):
    def broken(text, fields):
        raise ValueError("no JSON")

    assert quality(cases[:2], broken, reason=False)["true"] == {"not stated": 1}


def test_the_report_blames_the_right_part_and_shows_no_claim():
    rows = [
        study(IN_QUEUE, passage(IN_QUEUE, evidence=True)) | {"id": "a"},
        study(IN_QUEUE, passage(f"{IN_QUEUE} {MONTHS}", evidence=True)) | {"id": "b"},
        {"id": "c", "expected": "refuse", "wanted": [], "facts_kept": None, "made": [{"claim": "x", "proof": "none", "reference": None}]},
    ]
    test = {"reason": True, "true": {"stated": 40, "not stated": 8}, "false": {"stated": 6, "contradicted": 42}, "score": 82 / 96}
    models = {"writer": "granite", "checker": "qwen"}
    text = claims_report(rows, [test], test, {"a": "a", "b": "b"}, models, in_prompt={"a": 0.5, "b": 1.0})
    assert "Of 2 missing claims, the search is to blame for 1 and the model for 1." in text
    assert "| gives a reason first (used) | 40 of 48 | 6 of 48 | 85 % |" in text
    assert "| 0 | 1 | 0 |" in text, "a part of the evidence of question a was in the prompt, so this fact may have been missing"
    certain = claims_report(rows, [test], test, {"a": "a", "b": "b"}, models, in_prompt={"a": 0.0, "b": 1.0})
    mistake = claims_report(rows, [test], test, {"a": "a", "b": "b"}, models, in_prompt={"a": 1.0, "b": 1.0})
    assert "| 1 | 0 | 0 |" in certain and "| 0 | 0 | 1 |" in mistake
    assert "HD-RESET" not in text and "no passage states 1 of them" in text
