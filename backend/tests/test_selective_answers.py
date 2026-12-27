"""N02 and N03: which answers to hold back, and what can be promised about the rest."""

import random

import pytest

from app.evaluation.selective import (
    THRESHOLDS,
    Answer,
    answers_needed,
    area_under_curve,
    best_area,
    curve,
    given_answers,
    one_per_group,
    safe_threshold,
    selective_report,
    signals,
    simulate_guarantee,
    check_thresholds,
    upper_bound,
    area_with_interval,
)


def answers(*pairs):
    return [Answer(group=f"g{i}", confidence=c, wrong=w) for i, (c, w) in enumerate(pairs)]


# --- the curve -------------------------------------------------------------------------------------------------------

def test_the_curve_matches_a_hand_calculation():
    items = answers((0.9, False), (0.8, True), (0.7, False), (0.1, True))
    assert curve(items) == pytest.approx([0, 1 / 2, 1 / 3, 1 / 2])
    assert area_under_curve(items) == pytest.approx((0 + 1 / 2 + 1 / 3 + 1 / 2) / 4)
    assert best_area(items) == pytest.approx((0 + 0 + 1 / 3 + 1 / 2) / 4)


def test_the_order_of_the_input_does_not_matter():
    items = answers((0.9, False), (0.5, True), (0.5, False), (0.5, False), (0.1, True))
    shuffled = random.Random(3).sample(items, len(items))
    assert area_under_curve(items) == pytest.approx(area_under_curve(shuffled))


def test_a_signal_that_is_always_equal_is_as_good_as_random_order():
    items = answers((0.5, False), (0.5, True), (0.5, True), (0.5, False))
    assert curve(items) == pytest.approx([0.5] * 4)


def test_all_right_and_all_wrong():
    assert area_under_curve(answers((0.9, False), (0.1, False))) == 0
    assert area_under_curve(answers((0.9, True), (0.1, True))) == 1
    assert curve([]) == []
    assert area_under_curve([]) is None and best_area([]) is None


def test_a_useful_signal_has_a_clear_gain_and_a_constant_one_has_none():
    good = answers(*[(i / 100, i < 50) for i in range(100)])
    area, gain = area_with_interval(good)
    assert area.low <= area.mean <= area.high
    assert gain.low > 0
    constant = answers(*[(0.5, i < 50) for i in range(100)])
    assert area_with_interval(constant)[1].mean == pytest.approx(0)


def test_no_interval_if_no_order_can_make_a_difference():
    assert area_with_interval([]) is None
    assert area_with_interval(answers((0.9, True), (0.1, True))) is None


def test_the_interval_draws_whole_groups():
    """Ten copies of one question hold no more information than one."""
    single = answers(*[(i / 20, i % 3 == 0) for i in range(20)])
    copies = [item for item in single for _ in range(10)]
    first, second = area_with_interval(single)[0], area_with_interval(copies)[0]
    assert second.high - second.low > 0.8 * (first.high - first.low)


# --- signals and what counts as an answer ----------------------------------------------------------------------------

def record(probs, expected="answer", **scores):
    retrieved = [{"prob": p, "in_prompt": p >= 0.25} for p in probs]
    return {"id": "sf-900", "group": "g", "expected": expected, "retrieved": retrieved, "scores": scores}


def test_signals_do_not_depend_on_the_saved_order():
    values = signals(record([0.3, 0.9, 0.1]))
    assert values["best"] == 0.9
    assert values["mean"] == pytest.approx(0.6)
    assert values["gap"] == pytest.approx(0.6)


def test_signals_without_passages():
    assert signals(record([])) == {"best": 0.0, "mean": 0.0, "gap": 0.0}
    assert signals(record([0.2])) == {"best": 0.2, "mean": 0.0, "gap": 0.2}


def test_a_refusal_of_the_model_is_not_an_answer():
    records = [
        record([0.9], correct=1.0, over_refusal=0.0),
        record([0.9], correct=0.0, over_refusal=0.0),
        record([0.9], correct=0.0, over_refusal=1.0),
        record([0.9], expected="refuse", correct_refusal=1.0),
        record([0.9], expected="refuse", correct_refusal=0.0),
        record([0.9]),  # no grade
    ]
    assert [item.wrong for item in given_answers(records, "best")] == [False, True, True]


# --- the guarantee ---------------------------------------------------------------------------------------------------

def test_the_bound_matches_known_values():
    assert upper_bound(0, 10, 0.05) == pytest.approx(1 - 0.05 ** (1 / 10), abs=1e-6)
    assert upper_bound(2, 20, 0.05) == pytest.approx(0.28262, abs=1e-4)  # Clopper-Pearson, beta(3, 18) at 0.95
    assert upper_bound(5, 5, 0.05) == 1
    assert upper_bound(0, 0, 0.05) == 1


def test_a_clean_large_sample_is_safe_and_the_loosest_threshold_wins():
    only_the_strictest = answers(*[(0.95, False)] * 200, *[(0.85, True)] * 200)
    assert safe_threshold(only_the_strictest, alpha=0.1, delta=0.1) == max(THRESHOLDS)
    spread = answers(*[(i / 1000, False) for i in range(1000)])
    assert safe_threshold(spread, alpha=0.1, delta=0.1) == 0


def test_the_choice_agrees_with_the_upper_limits():
    items = answers(*[(i / 300, i < 150 and i % 4 == 0) for i in range(300)])
    safe = [row.threshold for row in check_thresholds(items, delta=0.1) if row.bound <= 0.1]
    assert safe and safe_threshold(items, alpha=0.1, delta=0.1) == min(safe)


def test_no_threshold_is_safe():
    assert safe_threshold([], alpha=0.1, delta=0.1) is None
    assert safe_threshold(answers(*[(0.95, True)] * 200), alpha=0.1, delta=0.1) is None
    assert safe_threshold(answers(*[(0.95, False)] * 5), alpha=0.1, delta=0.1) is None


def test_every_threshold_gets_an_equal_part_of_delta():
    row = check_thresholds(answers((0.95, False), (0.95, True)), delta=0.1)[-1]
    assert (row.given, row.wrong) == (2, 1)
    assert row.bound == pytest.approx(upper_bound(1, 2, 0.1 / len(THRESHOLDS)))


def test_only_one_answer_per_group_is_used():
    items = [Answer("a", 0.9, False), Answer("a", 0.8, True), Answer("b", 0.7, False)]
    chosen = one_per_group(items)
    assert sorted(item.group for item in chosen) == ["a", "b"]
    assert chosen == one_per_group(items)


def test_needed_answers():
    assert answers_needed(0.1, 0.1, 0.0) == 22  # 0.9 ** 22 < 0.1 <= 0.9 ** 21
    assert answers_needed(0.1, 0.1, 0.05) > 22
    assert answers_needed(0.1, 0.1, 0.1) is None


@pytest.mark.parametrize("world", ["errors fall with confidence", "always just above the limit"])
def test_simulated_the_guarantee_holds(world):
    """SIMULATED data: the true error rate is known, so a broken promise can be counted."""
    result = simulate_guarantee(world, alpha=0.1, delta=0.1, size=400, runs=400)
    assert result["runs"] == 400
    assert result["broken"] <= 0.1
    assert result["broken_without_correction"] > 0.1  # the simulation would notice a bad method


def test_simulated_a_safe_threshold_is_found_if_there_is_one():
    """SIMULATED data. A method that always says None would also keep its promise."""
    assert simulate_guarantee("errors fall with confidence", alpha=0.1, delta=0.1, size=1000, runs=300)["found"] > 0.5


# --- the report ------------------------------------------------------------------------------------------------------

def run_of(records):
    return {"version": {"name": "baseline"}, "split": "dev", "judge_model": "some-judge", "records": records}


def test_the_report_is_honest_and_names_no_single_question():
    records = [record([0.9 - i / 50, 0.1], correct=float(i % 2), over_refusal=0.0) for i in range(30)]
    records = [{**item, "group": f"g{i}"} for i, item in enumerate(records)]
    text = selective_report(run_of(records))
    assert "some-judge" in text and "not labelled" in text
    assert "simulated" in text.lower()
    assert "too few" in text
    assert "sf-900" not in text


def test_the_report_works_without_answers():
    assert "No graded answers" in selective_report(run_of([]))
