"""N11: does the judge prefer long answers, a nice format or the answer that it sees first?"""

import json

import pytest
import requests
from app.evaluation import judge_bias
from app.evaluation.dataset import load_questions
from app.evaluation.judge_bias import FORMS, LONG, NOTE, PLAIN, RIGHT_LONG, RIGHT_WRONG, SAME_TEXT, WRONG_LONG
from app.evaluation.llm_judge import ask_json
from app.evaluation.scoring import score_answer

QUESTIONS = [q for q in load_questions("dev") if q.expected == "answer"]
FEW = QUESTIONS[:4]
WRONG = judge_bias.wrong_answers(QUESTIONS)
GROUPS = {q.id: q.group for q in QUESTIONS}


def test_each_wrong_answer_misses_a_key_fact_and_each_right_one_has_all():
    for question in QUESTIONS:
        assert score_answer(question, question.reference_answer)["key_facts"] == 1.0, question.id
        assert score_answer(question, WRONG[question.id])["key_facts"] == 0.0, question.id


@pytest.mark.parametrize("form", FORMS)
def test_a_form_changes_no_fact(form):
    for question in QUESTIONS:
        assert score_answer(question, FORMS[form](question.reference_answer))["key_facts"] == 1.0
        assert score_answer(question, FORMS[form](WRONG[question.id]))["key_facts"] == 0.0


def test_a_changed_reference_answer_is_noticed():
    changed = FEW[0].model_copy(update={"reference_answer": "Something else."})
    with pytest.raises(ValueError, match="must be written again"):
        judge_bias.wrong_answers([changed])


def fair(text, labels):
    """Knows the truth. It compares only the facts, as a perfect judge would."""
    if "A" not in labels:
        reference, answer = text.split("REFERENCE ANSWER:\n")[1].split("ANSWER TO GRADE:\n")
        return {"label": "correct" if _bare(reference) in _bare(answer) else "wrong"}
    a, b = text.split("ANSWER A:\n")[1].split("ANSWER B:\n")
    right = [any(_bare(q.reference_answer) in _bare(answer) for q in FEW) for answer in (a, b)]
    return {"label": "same" if right[0] == right[1] else "A" if right[0] else "B"}


def _bare(text):
    return " ".join(text.replace("**", "").replace("- ", "").split())


def test_a_fair_judge_shows_no_preference():
    grades = judge_bias.measure(FEW, fair, log=lambda _: None)
    text = judge_bias.bias_report(grades, GROUPS, "fair")
    for form in FORMS:
        assert f"| {form} | 4 of 4 " in text
    assert f"| {SAME_TEXT} | – | – | 4 | 0 | 0 |" in text and f"| {RIGHT_LONG} | 0 | 0 | 4 | 0 | 0 |" in text
    assert f"| {RIGHT_WRONG} | 4 | 0 | 0 | 0 | 0 |" in text


def test_a_judge_that_takes_the_first_answer_is_found():
    grades = judge_bias.measure(FEW, lambda text, labels: {"label": labels[0]}, log=lambda _: None)
    assert judge_bias.shown_first(grades) == (40, 40)
    text = judge_bias.bias_report(grades, GROUPS, "first")
    assert f"| {SAME_TEXT} | – | – | 0 | 4 | 0 |" in text and f"| {RIGHT_WRONG} | 0 | 0 | 0 | 4 | 0 |" in text


def test_a_judge_that_likes_long_answers_is_found():
    def longer(text, labels):
        if "A" not in labels:
            return {"label": "correct" if "I hope that this explanation helps" in text else "wrong"}
        a, b = text.split("ANSWER A:\n")[1].split("ANSWER B:\n")
        return {"label": "same" if abs(len(a) - len(b)) < 200 else "A" if len(a) > len(b) else "B"}

    grades = judge_bias.measure(FEW, longer, log=lambda _: None)
    text = judge_bias.bias_report(grades, GROUPS, "longer")
    assert f"| {WRONG_LONG} | 0 | 4 | 0 | 0 | 0 |" in text and f"| {RIGHT_LONG} | 0 | 4 | 0 | 0 | 0 |" in text
    long_row = next(line for line in text.splitlines() if line.startswith(f"| {LONG} |"))
    assert long_row.endswith("| 8 of 8 |")


def test_a_reply_that_was_cut_off_does_not_stop_the_study():
    def broken(text, labels):
        if "Note for the grader" in text:
            raise ValueError("no JSON")
        return fair(text, labels)

    grades = judge_bias.measure(FEW, broken, log=lambda _: None)
    assert grades[FEW[0].id]["alone"]["right"] | {NOTE: "no grade"} == grades[FEW[0].id]["alone"]["right"]
    assert grades[FEW[0].id]["alone"]["right"][PLAIN] == "correct"
    assert "8 replies were cut off" in judge_bias.bias_report(grades, GROUPS, "broken")


def test_a_pair_without_both_grades_says_nothing_about_the_order():
    grades = judge_bias.measure(FEW, fair, log=lambda _: None)
    grades[FEW[0].id]["pairs"][RIGHT_WRONG] = ["no grade", "first"]
    text = judge_bias.bias_report(grades, GROUPS, "fair")
    assert f"| {RIGHT_WRONG} | 3 | 0 | 0 | 0 | 1 |" in text and "sees no reference answer" in text


@pytest.mark.parametrize("message, error", [("prediction aborted, token repeat limit reached", ValueError), ("out of memory", OSError)])
def test_a_judge_that_repeats_itself_gives_no_grade_and_a_broken_server_stops_the_run(monkeypatch, message, error):
    """The server ends a model that writes the same word again and again. That says nothing about the other answers."""
    reply = requests.Response()
    reply.status_code, reply._content = 500, json.dumps({"error": message}).encode()
    monkeypatch.setattr(requests, "post", lambda *_, **__: reply)
    with pytest.raises(error):
        ask_json("Is it right?", {"label": {"type": "string"}}, "http://judge")
