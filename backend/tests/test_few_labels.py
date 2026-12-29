"""Specification 002, N04: a few grades of a person and many of the judge give one honest interval.

All grades of "persons" in this file are made up. Real ones can only come from the owner.
"""

import pytest

from app.evaluation import few_labels
from app.evaluation.few_labels import Graded, combine, few_labels_report, graded_answers, learned_trust, simulate


def answers(kind, both, only_judge=()):
    """`both` holds pairs (judge, person)."""
    return [Graded(kind, judge, person) for judge, person in both] + [Graded(kind, judge) for judge in only_judge]


def test_if_the_person_graded_everything_the_result_is_their_mean_without_any_doubt():
    result = combine(answers("a", [(1, 1), (1, 0), (0, 0), (1, 1)]))
    assert (result.mean, result.low, result.high, result.n) == (0.5, 0.5, 0.5, 4)


def test_the_mistakes_that_the_person_finds_correct_the_judge():
    """The judge says 100 %, but the person finds that 4 of 10 are wrong."""
    result = combine(answers("a", [(1, 1)] * 6 + [(1, 0)] * 4, [1] * 90))
    assert result.mean == pytest.approx(0.6)
    assert result.high < 1


def test_rare_question_types_do_not_count_more_because_more_of_them_were_graded():
    common = answers("common", [(1, 1)] * 5, [1] * 85)
    rare = answers("rare", [(0, 0)] * 5, [0] * 5)
    assert combine(common + rare).mean == pytest.approx(0.9)
    assert combine(common + rare, trust=0.0).mean == pytest.approx(0.9), "also without the judge"


def test_a_useless_judge_gets_no_trust_and_a_perfect_one_gets_full_trust():
    assert learned_trust(answers("a", [(1, 1), (1, 0), (0, 1), (0, 0)])) == 0
    assert learned_trust(answers("a", [(1, 0), (0, 1)])) == 0, "a judge that is always wrong is not used backwards"
    assert learned_trust(answers("a", [(1, 1), (0, 0)] * 3)) == 1
    assert learned_trust(answers("a", [(1, 1), (1, 1)])) == 0, "nothing to learn from equal grades"


def test_a_difference_between_question_types_does_not_make_the_judge_look_good():
    """The judge only sees that one type is easier. Within each type it guesses."""
    easy = [(1, 1), (1, 1), (1, 0), (0, 1)]
    hard = [(0, 0), (0, 0), (1, 0), (0, 1)]
    assert learned_trust(answers("easy", easy) + answers("hard", hard)) == 0


def test_ten_labels_without_a_mistake_do_not_prove_a_perfect_judge():
    result = combine(answers("a", [(1, 1)] * 5 + [(0, 0)] * 5, [1, 0] * 200))
    assert result.high - result.mean > 0.1


def test_a_question_type_without_a_label_gives_no_result():
    assert combine(answers("a", [(1, 1)] * 5) + answers("b", [], [1, 0])) is None
    assert combine([]) is None


@pytest.mark.parametrize("freedom, limit", [(3, 3.182), (5, 2.571), (10, 2.228), (30, 2.042)])
def test_the_limits_for_few_labels_match_the_known_table(freedom, limit):
    assert few_labels._t_limit(freedom) == pytest.approx(limit, abs=0.03)


SIZES = {"a": 80, "b": 40, "c": 20, "d": 15}


@pytest.mark.parametrize("judge", few_labels.JUDGES)
def test_the_true_share_lies_in_the_interval_about_as_often_as_promised(judge):
    result = simulate(judge, SIZES, labels=48, runs=400)
    assert result["both"]["holds"] >= 0.92  # 95 % promised, and 400 runs vary by about 2 points
    assert result["both"]["margin"] <= result["labels"]["margin"] * 1.02, "the judge never makes it much worse"


def test_the_two_simple_ways_break_their_promise():
    result = simulate("lenient", SIZES, labels=48, runs=400)
    assert result["judge"]["holds"] < 0.5
    assert result["plain"]["holds"] < 0.92


def test_a_good_judge_saves_labels():
    result = simulate("good", SIZES, labels=48, runs=200)
    assert result["both"]["margin"] < 0.75 * result["labels"]["margin"]


# --- the saved answers ---


def record(number, kind, answer, judge, failed=False):
    key = "correct" if kind != "unanswerable" else "correct_refusal"
    return {"id": f"q-{number}", "type": kind, "answer": answer, "model_failed": failed, "scores": {key: float(judge)}}


@pytest.fixture()
def saved():
    from app.evaluation.dataset import Question
    from app.evaluation.experiment import reference_hash
    from app.evaluation.labelling import answer_hash

    def question(number, kind):
        fields = dict(id=f"q-{number}", group=f"g-{number}", type=kind, question="Question?", reference_answer="Yes.")
        fields.update(expected="answer" if kind == "single_fact" else "refuse", source="test", review="drafted")
        return Question.model_construct(**fields)

    questions = {f"q-{n}": question(n, kind) for n, kind in ((1, "single_fact"), (2, "single_fact"), (3, "unanswerable"))}
    old = [record(1, "single_fact", "the same", 1), record(2, "single_fact", "old", 1), record(3, "unanswerable", "no", 0)]
    new = [record(1, "single_fact", "the same", 1), record(2, "single_fact", "new", 0), record(3, "unanswerable", "?", 0, True)]
    runs = {"dev/new": {"records": new}, "dev/old": {"records": old}}

    def label(run, position, content):
        row = runs[run]["records"][position]
        reference = reference_hash(questions[row["id"]])
        return {"run": run, "id": row["id"], "answer_hash": answer_hash(row), "reference": reference, "content": content}

    return runs, questions, label


def test_the_same_answer_of_two_versions_counts_once_and_failures_do_not_count(saved):
    runs, questions, label = saved
    found = graded_answers(runs, questions, [label("dev/old", 0, "wrong")])
    assert found == [Graded("single_fact", 1, 0), Graded("single_fact", 0), Graded("single_fact", 1), Graded("unanswerable", 0)]


def test_a_label_counts_for_every_version_that_gave_the_same_answer(saved):
    runs, questions, label = saved
    labels = [label("dev/old", 0, "correct"), label("dev/old", 2, "refused")]
    assert graded_answers({"dev/new": runs["dev/new"]}, questions, labels) == [Graded("single_fact", 1, 1), Graded("single_fact", 0)]
    assert graded_answers({"dev/old": runs["dev/old"]}, questions, labels)[2] == Graded("unanswerable", 0, 1), "refusing was right"


def test_a_label_for_a_changed_answer_or_reference_does_not_count(saved):
    runs, questions, label = saved
    changed = [{**label("dev/old", 0, "wrong"), "answer_hash": "other"}, {**label("dev/old", 0, "wrong"), "reference": "other"}]
    assert all(answer.person is None for answer in graded_answers(runs, questions, changed))


def test_the_report_says_that_the_labels_are_missing_and_that_the_rest_is_simulated(saved, monkeypatch):
    monkeypatch.setattr(few_labels, "RUNS", 20)
    runs, questions, label = saved
    text = few_labels_report(runs, questions, [])
    assert "No person has graded an answer yet" in text
    assert "simulated" in text.lower()
    labels = [label("dev/old", 0, "wrong"), label("dev/old", 2, "refused"), label("dev/old", 1, "correct")]
    text = few_labels_report(runs, questions, labels)
    assert "No person has graded" not in text
    assert "| `dev/old` | 3 | 3 | 0.67 | 0.67 (0.67 to 0.67) |" in text
    assert "Graded by a person" in text
    text = few_labels_report(runs, questions, labels, "majority of three AIs")
    assert "Graded by the majority of three AIs" in text and "Graded by a person" not in text
    assert "**No person graded these answers.**" in text
