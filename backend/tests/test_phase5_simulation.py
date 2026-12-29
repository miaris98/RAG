"""Phase 5: simulated traffic with a known truth. It shows which estimates can be trusted."""

import pytest

from app.evaluation.dataset import EVALS_DIR
from app.evaluation.experiment import load_run
from app.experiments import paired, simulation


def test_an_aa_test_rarely_finds_a_difference():
    result = simulation.check_aa_tests(tests=300, users=600)
    assert 0.02 <= result["false_alarms"] <= 0.09, "about 5 % are expected"
    assert result["split_alarms"] <= 0.01


def test_looking_every_day_finds_effects_that_are_not_there():
    result = simulation.check_aa_tests(tests=300, users=600)
    assert result["false_alarms_with_ten_looks"] > 2 * result["false_alarms"]


def test_ten_looks_keep_the_promise_with_the_wider_interval():
    result = simulation.check_aa_tests(tests=1000, users=400)
    assert result["false_alarms_with_ten_looks"] > 0.10, "the usual interval breaks its promise"
    assert result["false_alarms_with_early_looks"] <= 0.05


def test_early_looks_end_a_test_with_a_large_effect_sooner():
    expected, larger = (simulation.check_early_looks(0.54, 0.10, true_effect=effect, tests=200) for effect in (0.10, 0.20))
    assert expected["found"] >= 0.80 and larger["found"] > 0.95
    assert larger["users"] < expected["users"] < expected["most_users"]
    assert expected["estimate"] > 0.10, "a test that stops at a good moment overstates the effect"


def test_earlier_answers_help_only_if_users_differ():
    little, much = (simulation.check_earlier_answers(spread, tests=300) for spread in (0.05, 0.30))
    assert little["width"] > 0.97 and much["width"] < 0.85
    for row in (little, much):
        assert 0.02 <= row["false_alarms"] <= 0.09, "about 5 % are expected"
        assert row["width"] == pytest.approx((1 - row["correlation"] ** 2) ** 0.5, abs=0.02)
    assert much["found"] > much["found_without"] + 0.05


def test_the_planned_size_finds_the_planned_effect():
    assert 0.74 <= simulation.check_power(0.54, 0.10, tests=300) <= 0.87


def test_the_simple_comparison_points_in_the_wrong_direction():
    """The agent helps by 10 points, but it gets the harder questions."""
    traffic = simulation.simulate_traffic(20_000, seed=1)
    naive = simulation.naive_estimate(traffic)
    assert naive.high < 0 < simulation.TRUE_EFFECT


def test_weighting_cannot_repair_what_was_not_logged():
    """Many runs, because a correct 95 % interval still misses the truth in one of twenty."""
    [_, weighted, randomised] = simulation.repeat_causal(runs=200, questions=8000, hidden_reason=True)
    assert weighted["mean"] < simulation.TRUE_EFFECT - 0.03 and weighted["holds_truth"] < 0.5
    assert randomised["holds_truth"] == pytest.approx(0.95, abs=0.05)


def test_weighting_and_randomising_find_the_true_effect():
    [naive, weighted, randomised] = simulation.repeat_causal(runs=200, questions=2000)
    assert naive["holds_truth"] < 0.05
    for row in (weighted, randomised):
        assert row["mean"] == pytest.approx(simulation.TRUE_EFFECT, abs=0.01)
    assert weighted["width"] > randomised["width"], "weighting costs precision"
    assert weighted["holds_truth"] == pytest.approx(0.95, abs=0.05)
    assert randomised["holds_truth"] == pytest.approx(0.95, abs=0.05)


def test_the_reports_say_that_the_data_is_simulated():
    for text in (simulation.causal_report(runs=20, questions=1000), simulation.ab_report(tests=20, users=100)):
        assert "simulated" in text.splitlines()[2].lower()


# --- real runs on the same questions ---


def fake_run(right):
    records = [{"id": str(n), "group": f"g{n}", "scores": {"correct": float(value)}} for n, value in enumerate(right)]
    return {"split": "dev", "version": {"name": f"{sum(right)} right"}, "records": records}


def test_pairing_sees_a_small_gain_that_two_separate_groups_would_miss():
    """Easy and hard questions differ much more than the two versions do. Pairing removes that noise."""
    before = [True] * 50 + [False] * 50
    after = [True] * 60 + [False] * 40
    result = paired.compare_paired(fake_run(before), fake_run(after))
    assert (result.only_first, result.only_second, result.questions) == (0, 10, 100)
    assert result.p_value == pytest.approx(2 / 2**10)
    assert result.paired.low > 0, "clear"
    assert result.unpaired.low < 0 < result.unpaired.high, "not clear, with the same answers"


def test_only_runs_with_the_same_questions_can_be_paired():
    with pytest.raises(ValueError, match="same questions"):
        paired.compare_paired(fake_run([True] * 5), fake_run([True] * 6))


def test_the_report_warns_if_the_code_changed_between_the_runs(monkeypatch):
    """Then a difference can come from the code, and not from the version that is compared."""
    codes = iter(["old", "new"] * len(paired.SAVED))
    monkeypatch.setattr(paired, "load_run", lambda path: {**load_run(path), "environment": {"pipeline_hash": next(codes)}})
    text = paired.paired_report()
    assert text.count("different code") == len(paired.SAVED)


def test_the_saved_runs_used_the_same_code():
    assert "different code" not in paired.paired_report()


def test_the_saved_report_matches_the_saved_runs():
    assert (EVALS_DIR / "reports" / "paired-vs-unpaired.md").read_text(encoding="utf-8") == paired.paired_report()
