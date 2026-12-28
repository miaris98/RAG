"""N24: a small model first, a larger one only if the small one is unsure."""

import math
import random

import pytest
from app.evaluation.cascade import Row, cascade_report, cheapest_as_good, curve, gain_interval, gain_over_chance, is_right, sureness
from app.evaluation.dataset import load_questions


def row(number, sure, small, large, seconds=(1.0, 4.0)):
    return Row(f"q-{number}", f"g-{number}", sure, sure, bool(small), bool(large), *seconds)


# The small model is wrong exactly where it is unsure
USEFUL = [row(n, 0.1 * n, small=n >= 5, large=1) for n in range(10)]


def test_the_least_sure_answers_go_to_the_larger_model_first():
    points = curve(USEFUL, "words")
    assert [round(point.right, 1) for point in points] == [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


def test_an_unsure_answer_is_paid_twice_but_a_signal_of_the_search_is_free():
    assert curve(USEFUL, "words")[5].seconds == pytest.approx((10 * 1.0 + 5 * 4.0) / 10)
    assert curve(USEFUL, "search")[5].seconds == pytest.approx((5 * 1.0 + 5 * 4.0) / 10)
    assert curve(USEFUL, "words")[-1].seconds == pytest.approx(5.0), "worse than the larger model alone"


def test_the_cheapest_point_is_as_good_as_the_larger_model():
    best = cheapest_as_good(curve(USEFUL, "search"))
    assert best.share == 0.5 and best.right == 1.0


def test_a_useless_signal_gains_nothing_over_chance():
    useless = [row(n, random.Random(n).random(), small=n % 2, large=1) for n in range(200)]
    assert gain_over_chance(USEFUL, "words") > 0.1
    assert abs(gain_over_chance(useless, "words")) < 0.05
    low, high = gain_interval(USEFUL, "words", resamples=200)
    assert low < gain_over_chance(USEFUL, "words") < high + 0.2


def test_right_means_the_key_facts_or_a_refusal():
    questions = load_questions("dev")
    answer, refuse = (next(q for q in questions if q.expected == expected) for expected in ("answer", "refuse"))
    assert is_right(answer, answer.reference_answer) and not is_right(answer, "No idea.")
    assert is_right(refuse, "My internal documents do not contain relevant information for this query.")
    assert not is_right(refuse, "It takes three days.")


def test_the_sureness_is_the_mean_probability_of_the_words():
    reply = type("Reply", (), {"response_metadata": {"logprobs": {"content": [{"logprob": math.log(0.5)}, {"logprob": math.log(0.5)}]}}})()
    assert sureness(reply) == pytest.approx(0.5)
    assert sureness(type("Reply", (), {"response_metadata": {}})()) is None


def test_the_report_names_both_costs():
    text = cascade_report({"tiny": USEFUL}, "big")
    assert "| `tiny` | 5 of 10 | 1.0 |" in text and "| `big` | 10 of 10 | 4.0 |" in text
    assert "Only the small model is right in 0 cases, only the larger one in 5." in text
    assert "That costs 3.0 s instead of 4.0 s, because an unsure answer is paid twice." in text
    assert "That costs 2.5 s instead of 4.0 s." in text


def test_a_signal_that_points_the_wrong_way_is_called_worse_and_not_unclear():
    """Weak passages can mean a question to refuse, which a small model does well."""
    misleading = [row(n, 1 - 0.02 * n, small=n >= 25, large=n < 25 or n % 2) for n in range(50)]
    text = cascade_report({"tiny": misleading, "good": [row(n, 0.02 * n, small=n >= 25, large=1) for n in range(50)]}, "big")
    assert "clearly worse" in text.split("## `good` first")[0] and "clearly better" in text.split("## `good` first")[1]
