"""N48: the check of the move with real models, see evals/reports/model-move.md. It has to notice a mix of two models."""

from app.evaluation.move_study import MIXED, Answer, could_use, made_by, move_report, row

SIMILARITIES = {"old": {"a": 0.61, "b": 0.40}, "new": {"a": 0.82, "b": 0.75}}
SWITCHES = [(10.0, 10.2, "new"), (20.0, 20.1, "old")]
ALONE = {"old": ("a", "b"), "new": ("b", "a")}


def answer(planned, scores, seconds=0.5, passages=("a", "b")):
    return Answer("question", planned, planned, planned + seconds, scores, passages)


def test_the_scores_show_which_model_made_them():
    assert made_by({"a": 0.6102, "b": 0.3999}, SIMILARITIES) == "old"
    assert made_by({"a": 0.82}, SIMILARITIES) == "new"
    assert made_by({}, SIMILARITIES) is None  # found by its words only


def test_a_mix_is_noticed():
    assert made_by({"a": 0.61, "b": 0.75}, SIMILARITIES) == MIXED  # passages of both models
    assert made_by({"a": 0.03, "b": -0.02}, SIMILARITIES) == MIXED  # a question of one, passages of the other
    assert made_by({"a": 0.61, "unknown": 0.61}, SIMILARITIES) == MIXED


def test_only_a_search_during_a_switch_may_use_either_model():
    assert could_use(1, 2, SWITCHES, "old") == {"old"}
    assert could_use(9.9, 10.1, SWITCHES, "old") == {"old", "new"}
    assert could_use(10.1, 10.6, SWITCHES, "old") == {"old", "new"}
    assert could_use(10.2, 10.6, SWITCHES, "old") == {"new"}
    assert could_use(9, 21, SWITCHES, "old") == {"old", "new"}
    assert could_use(20.3, 21, SWITCHES, "old") == {"old"}


def test_the_report_counts_mixes_wrong_models_and_missing_answers():
    answers = [
        answer(1, {"a": 0.61}),
        answer(2, {"a": 0.61, "b": 0.75}),  # mixed
        answer(3, {}, passages=("c",)),  # no similarity to look at, but this question gets other passages alone
        answer(12, {"a": 0.61}),  # the old model, long after the switch
        answer(13, {}, passages=()),
        answer(14, {"a": 0.82}, seconds=3, passages=("b", "a")),
    ]
    known = ({"question": SIMILARITIES}, {"question": ALONE}, SWITCHES, "old")
    first, then = row("Before", answers, 0, 10, *known, goal=2), row("After", answers, 10, 20, *known, goal=2)

    assert [first[name] for name in ("sent", "failed", "mixed", "wrong_model", "other_passages")] == [3, 0, 1, 0, 1]
    assert [then[name] for name in ("sent", "failed", "mixed", "wrong_model", "other_passages")] == [3, 1, 0, 1, 1]
    assert then["slowest"] == 3 and then["in_time"] == 1 / 3

    run = {
        "old": "old", "new": "new", "milvus": "9.8.7", "passages": 5167, "cores": 8, "rate": 1, "goal": 2, "questions": 20,
        "rows": [first, then], "making_s": 600.0, "begin_s": 2.0, "switches_s": [0.05, 0.2], "during_a_switch": 1,
        "same_passages": 3, "control": {"noticed": 20, "by_similarity": 14, "of": 20}, "error": "",
    }  # fmt: skip
    text = move_report(run)
    assert "| Before | 3 | 0 | 1 | 0 | 1 |" in text and "| After | 3 | 1 | 0 | 1 | 1 |" in text
    assert "20 of 20" in text and "5,167" in text and "a real Milvus 9.8.7" in text
    assert "**Not passed:** 1 without an answer, 1 mixed, 1 from the wrong model, 2 with other passages" in text
