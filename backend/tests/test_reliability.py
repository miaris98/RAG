"""N05: is the agent reliable, or was it lucky? It gets every question several times. `pass^k` is the chance that k tries
in a row are all right."""

from itertools import combinations
from statistics import mean

import pytest
from app.evaluation.dataset import Question
from app.evaluation.reliability import TYPED, WAYS, all_right, any_right, ask_again, passed, reliability_report


def question(number: int, **more) -> Question:
    return Question(**{
        "id": f"ld-{number:03}", "type": "live_data", "split": "tools", "group": f"group-{number}", "expected": "answer",
        "question": f"Which region runs the most active nodes of service number {number} at the moment?",
        "user_roles": ["public"], "reference_answer": "eu-central-1", "evidence": [], "key_facts": [["eu-central-1"]],
        "tools": ["query_inventory"], **more,
    })  # fmt: skip


def record(number: int, right: bool = True, **more) -> dict:
    scores = {"key_facts": float(right), "needed_tools": 1.0, "model_failed": 0.0}
    return {"id": f"ld-{number:03}", "tools": ["query_inventory"], "scores": scores, "tool_calls": [], **more}


@pytest.mark.parametrize("tries", [[1, 1, 0, 1, 1], [0, 0, 0, 0, 1], [1] * 5, [0] * 5])
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_the_chances_are_those_of_drawing_k_of_the_tries(tries, k):
    draws = list(combinations(tries, k))
    assert all_right(tries, k) == pytest.approx(mean(all(draw) for draw in draws))
    assert any_right(tries, k) == pytest.approx(mean(any(draw) for draw in draws))


def test_more_tries_than_were_made_cannot_be_judged():
    with pytest.raises(ValueError, match="2 tries"):
        all_right([True, True], 3)


def test_the_right_words_without_the_right_tool_were_luck():
    assert passed(record(1))
    assert not passed(record(1, right=False))
    assert not passed(record(1) | {"scores": {"key_facts": 1.0, "needed_tools": 0.0, "model_failed": 0.0}})


class Model:
    temperature = 0.0


def test_each_way_asks_all_questions_as_often_as_wanted_and_puts_the_temperature_back():
    asked, model = [], Model()

    def run(questions):
        asked.append((model.temperature, [q.question for q in questions]))
        return [record(int(q.id[-3:])) for q in questions]

    questions = [question(1), question(2)]
    results = ask_again(questions, 3, run, model, log=lambda _: None)
    assert list(results) == list(WAYS) and all(len(tries) == 3 for tries in results.values())
    original = [q.question for q in questions]
    assert asked[:3] == [(0.0, original)] * 3
    assert all(temperature > 0 and texts == original for temperature, texts in asked[3:6])
    changed = [texts for temperature, texts in asked[6:] if temperature == 0.0]
    assert len(changed) == 3 and all(text not in original for texts in changed for text in texts)
    assert len({texts[0] for texts in changed}) == 3, "the same text again would show nothing new"
    assert model.temperature == 0.0


def test_the_temperature_is_put_back_after_a_failure_too():
    model = Model()

    def run(_):
        if model.temperature:
            raise RuntimeError("the model server stopped")
        return []

    with pytest.raises(RuntimeError):
        ask_again([question(1)], 1, run, model, log=lambda _: None)
    assert model.temperature == 0.0


def results_of(*rows) -> dict:
    """The same tries for each way. A row holds the tries of one question."""
    tries = [[record(number, right) for number, right in enumerate(column, start=1)] for column in zip(*rows)]
    return {way: tries for way in WAYS}


def test_the_report_tells_hard_questions_from_bad_luck():
    """Half of the questions always work: 50 % for any k. Luck alone would give 0.5 to the power of k."""
    text = reliability_report(results_of([1] * 5, [1] * 5, [0] * 5, [0] * 5), [question(n) for n in range(1, 5)], "granite")
    row = next(line for line in text.splitlines() if line.startswith("| 4 |"))
    assert row.split("|")[2].strip().startswith("50 %") and row.split("|")[4].strip() == "6 %"
    assert "2 always, 0 sometimes, 2 never" in text


def test_the_report_names_the_questions_that_are_sometimes_right_and_never_shows_an_answer():
    results = results_of([1, 1, 0, 1, 1], [1] * 5)
    results[next(iter(WAYS))][0][0]["answer"] = "a private text"
    text = reliability_report(results, [question(1), question(2)], "granite")
    assert "`ld-001` 4 of 5" in text and "`ld-002`" not in text and "a private text" not in text


def test_the_report_counts_the_questions_with_the_same_steps_in_every_try():
    results = results_of([1] * 5, [1] * 5)
    first = next(iter(WAYS))
    call = {"tool": "query_inventory", "arguments": {"sql": "SELECT 1"}, "status": "ok", "result": ""}
    results[first] = [[dict(r) for r in tries] for tries in results[first]]
    results[first][2][1]["tool_calls"] = [call]
    text = reliability_report(results, [question(1), question(2)], "granite")
    assert "1 of 2" in next(line for line in text.splitlines() if line.startswith(f"| {first}"))


def test_the_report_names_the_questions_that_only_work_in_their_usual_words():
    """A question that falls from always right to never right is not "sometimes right", so it would stay unseen."""
    results = results_of([1] * 5, [1] * 5, [0] * 5)
    results[TYPED] = results_of([0] * 5, [1] * 5, [0] * 5)[TYPED]
    text = reliability_report(results, [question(n) for n in range(1, 4)], "granite")
    line = next(line for line in text.splitlines() if line.startswith("Of the 2 questions"))
    assert "1 fail at least once when typed differently: `ld-001` 0 of 5." in line
    assert "| one typo | 1 of 3 |" in text and "| two typos | 1 of 3 |" in text


def test_the_new_wording_is_only_compared_if_both_ways_were_asked():
    results = {TYPED: results_of([1] * 5)[TYPED]}
    assert "Of the" not in reliability_report(results, [question(1)], "granite")
