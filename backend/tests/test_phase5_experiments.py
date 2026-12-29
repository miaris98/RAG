"""Phase 5: A/B tests in the pipeline. Plans, assignment, storage, the cache, and an honest analysis."""

import dataclasses
import importlib.util
import json
import random
from pathlib import Path

import pytest
from api_client import signed_client
from test_phase1_experiment import DOCUMENTS, clean_pipeline, fresh_circuit_breaker  # noqa: F401

from app.agent import graph
from app.config import settings
from app.evaluation.experiment import index_corpus
from app.experiments import analysis, plans, statistics
from app.experiments.store import ExperimentStore, experiment_store
from app.models import QueryInput
from app.resilience.progressive_delivery import FeatureFlagManager, feature_flags
from app.retrieval.semantic_cache import semantic_cache

PLAN = {
    "name": "test-threshold",
    "hypothesis": "More passages help the model, so more users are satisfied.",
    "treatment": {"relevance_threshold": 0.9},
    "treatment_percent": 50,
    "main_metric": "satisfied",
    "expected_baseline": 0.5,
    "smallest_useful_effect": 0.3,
    "users_per_variant": 50,
    "guardrails": {"refused": 0.1, "latency_ms": 2000},
}
QUESTION = "How quickly must a lost badge be reported to the front desk?"


# --- statistics ---


def test_the_sample_size_matches_the_textbook():
    """From 50 % to 60 % with 80 % power needs about 388 users for each variant."""
    assert 385 <= statistics.users_needed(0.50, 0.10) <= 390
    assert statistics.users_needed(0.54, 0.05) > 1500, "a small effect needs many more"


def test_a_skewed_split_is_noticed():
    assert statistics.sample_ratio_p_value(1000, 1000, 0.5) == 1
    assert statistics.sample_ratio_p_value(1010, 990, 0.5) > 0.5
    assert statistics.sample_ratio_p_value(1100, 900, 0.5) < 0.001
    assert statistics.sample_ratio_p_value(900, 100, 0.1) == 1


def test_the_interval_covers_the_difference():
    result = statistics.compare([0, 1] * 200, [1, 1, 1, 0] * 100)
    assert result.difference == pytest.approx(0.25)
    assert 0.18 < result.low < result.difference < result.high < 0.32
    assert statistics.compare([1.0], [0.0, 1.0]) is None, "one user has no spread"


def test_an_interval_for_many_looks_is_wider_and_narrowest_at_the_planned_size():
    """It pays for the right to look at any time. The estimate itself does not change."""
    once = statistics.compare([0, 1] * 200, [1, 1, 1, 0] * 100)
    always = statistics.compare([0, 1] * 200, [1, 1, 1, 0] * 100, planned_users=800)
    assert always.difference == once.difference
    assert (always.high - always.low) / (once.high - once.low) == pytest.approx(1.549, abs=0.001), "formula of the paper"
    too_small, too_large = (statistics.compare([0, 1] * 200, [1, 1, 1, 0] * 100, planned_users=n) for n in (80, 8000))
    assert always.high < min(too_small.high, too_large.high)


def test_the_right_to_look_early_costs_users():
    once, always = statistics.users_needed(0.54, 0.10), statistics.users_needed(0.54, 0.10, early_looks=True)
    assert 1.8 < always / once < 2.0


def test_the_command_tells_the_price_of_early_looks(capsys):
    path = Path(__file__).parents[2] / "scripts" / "experiment.py"
    spec = importlib.util.spec_from_file_location("experiment_script", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.main(["size", "--baseline", "0.54", "--effect", "0.1"]) == 0
    assert script.main(["size", "--baseline", "0.54", "--effect", "0.1", "--early-looks"]) == 0
    fixed, early = capsys.readouterr().out.splitlines()
    assert fixed.startswith("379 users") and early.startswith("at most 726 users")


def test_earlier_answers_of_a_user_remove_noise_but_do_not_move_the_result():
    """CUPED: a user who was hard to please before is still hard to please, whatever the variant does."""
    rng = random.Random(3)
    before = [[rng.gauss(0, 1) for _ in range(500)] for _ in range(2)]
    after = [[0.8 * b + rng.gauss(0, 0.6) + shift for b in group] for group, shift in zip(before, (0, 0.1))]
    plain, adjusted = statistics.compare(*after), statistics.compare(*statistics.adjust(*after, *before))
    assert (adjusted.high - adjusted.low) / (plain.high - plain.low) == pytest.approx(0.6, abs=0.04), "root of 1 - 0.8 ** 2"
    assert adjusted.low < 0.1 < adjusted.high


def test_earlier_answers_that_say_nothing_change_nothing():
    same = [1.0] * 4
    assert statistics.adjust([0, 1, 0, 1], [1, 1, 0, 1], same, same) == ([0, 1, 0, 1], [1, 1, 0, 1])
    with pytest.raises(ValueError, match="one earlier value"):
        statistics.adjust([0, 1], [1, 1], [0.5], [0.5, 0.5])


def test_answers_to_the_same_questions_need_a_paired_test():
    """Only the questions where the two versions differ say something. 10 to 2 is not chance, 6 to 6 is."""
    assert statistics.mcnemar_p_value(2, 10) == pytest.approx(0.0386, abs=0.001)
    assert statistics.mcnemar_p_value(6, 6) == 1
    assert statistics.mcnemar_p_value(0, 0) == 1


# --- plans ---


@pytest.fixture
def running(tmp_path, monkeypatch):
    """A running experiment with its own database and plan folder."""
    (tmp_path / "test-threshold.json").write_text(json.dumps(PLAN), encoding="utf-8")
    monkeypatch.setattr(plans, "PLAN_DIR", tmp_path)
    monkeypatch.setattr(settings, "experiment", "test-threshold")
    store = ExperimentStore(str(tmp_path / "experiments.sqlite"))
    for name in ("_path", "_db"):
        monkeypatch.setattr(experiment_store, name, getattr(store, name))
    monkeypatch.setattr(feature_flags, "_flags", dict(feature_flags._flags))
    semantic_cache.clear()
    yield experiment_store
    experiment_store.close()
    semantic_cache.clear()


@pytest.mark.parametrize(
    "change, problem",
    [
        ({"hypothesis": " "}, "hypothesis"),
        ({"users_per_variant": 10}, "at least"),
        ({"treatment": {"user_roles": ["admin"]}}, "user_roles"),
        ({"treatment": {"relevance_threshold": 7}}, "relevance_threshold"),
        ({"guardrails": {}}, "guardrail"),
        ({"treatment_percent": 0}, "treatment_percent"),
        ({"main_metric": "vibes"}, "vibes"),
        ({"surprise": 1}, "surprise"),
        ({"early_looks": True}, "at least 75"),
        ({"early_looks": "yes"}, "early_looks"),
    ],
)
def test_a_plan_must_be_complete_before_the_test_starts(change, problem):
    with pytest.raises(ValueError, match=problem):
        plans.check({**PLAN, **change})


def test_the_plans_in_the_repository_are_valid():
    names = plans.names()
    assert "aa-check" in names and "low-threshold" in names
    assert plans.load("aa-check").treatment == {}, "both variants of an A/A test are the same"


def test_a_plan_cannot_change_after_the_start(running):
    running.start(plans.load("test-threshold"))
    changed = dataclasses.replace(plans.load("test-threshold"), users_per_variant=60)
    with pytest.raises(ValueError, match="changed"):
        running.start(changed)


def test_a_new_kind_of_plan_leaves_running_tests_alone():
    """The fingerprint of a plan that says nothing about early looks must stay what it was before they existed."""
    assert plans.load("aa-check").fingerprint.startswith("e052fd55356b")
    assert plans.load("low-threshold").fingerprint.startswith("9684b419d6b3")
    early = plans.check({**PLAN, "users_per_variant": 100, "early_looks": True})
    assert early.fingerprint != dataclasses.replace(early, early_looks=False).fingerprint


# --- assignment ---


def ask(user, **options):
    options = {"user_roles": ["public"], "enable_web_search": False, "enable_self_rag": False, **options}
    return graph.execute_rag_pipeline(QueryInput(text=QUESTION, user_key=user, **options))


def user_in(variant):
    """Finds a user that the buckets put into this variant."""
    from app.experiments.assignment import enter

    return next(
        name for name in (f"user-{n}" for n in range(100)) if enter(QueryInput(text="x", user_key=name)).variant == variant
    )


def test_a_user_always_sees_the_same_variant(running):
    from app.experiments.assignment import enter

    first = {n: enter(QueryInput(text="x", user_key=f"u{n}")).variant for n in range(40)}
    assert set(first.values()) == {"control", "treatment"}
    feature_flags.set_flag("experiment:test-threshold", True, rollout_percentage=100)
    assert {n: enter(QueryInput(text="x", user_key=f"u{n}")).variant for n in range(40)} == first
    assert enter(QueryInput(text="x", user_key="new")).variant == "treatment"


def test_no_experiment_without_a_user_or_a_plan_or_if_it_is_switched_off(running, monkeypatch):
    from app.experiments.assignment import enter

    assert enter(QueryInput(text="x")) is None
    feature_flags.set_flag("experiment:test-threshold", False)
    assert enter(QueryInput(text="x", user_key="u1")) is None, "the switch must stop a harmful test at once"
    monkeypatch.setattr(settings, "experiment", "")
    assert enter(QueryInput(text="x", user_key="u1")) is None


def test_a_broken_experiment_never_breaks_the_answer(running, monkeypatch):
    from app.experiments.assignment import enter

    monkeypatch.setattr(settings, "experiment", "no-such-plan")
    assert enter(QueryInput(text="x", user_key="u1")) is None


# --- in the pipeline ---


@pytest.fixture
def pipeline(running, clean_pipeline, monkeypatch):  # noqa: F811
    from app.observability.metrics import llm_circuit_breaker

    index_corpus({}, DOCUMENTS)
    monkeypatch.setattr(llm_circuit_breaker, "allow_request", lambda: False)  # copied passages are enough here
    return running


def test_the_variant_changes_what_the_pipeline_does(pipeline):
    control, treatment = (ask(user_in(variant))["trace"] for variant in ("control", "treatment"))
    assert control["experiment"] == {"name": "test-threshold", "variant": "control"}
    assert control["relevant_chunks_count"] > 0
    assert treatment["experiment"]["variant"] == "treatment"
    assert treatment["relevant_chunks_count"] == 0, "no passage reaches 0.9"
    assert ask(None)["trace"]["experiment"] is None


def test_the_cache_never_mixes_variants(pipeline, working_model):
    control, treatment = user_in("control"), user_in("treatment")
    first = ask(control)
    assert ask(control)["trace"]["cache_hit"]
    other = ask(treatment)
    assert not other["trace"]["cache_hit"] and other["answer"] != first["answer"]
    assert not ask(None)["trace"]["cache_hit"], "users outside the test have their own entries"
    again = ask(treatment)["trace"]
    assert again["cache_hit"] and again["experiment"]["variant"] == "treatment"


def test_the_streaming_way_takes_part_too(pipeline):
    user = user_in("treatment")
    events = list(graph.stream_rag_pipeline_sse(QueryInput(text=QUESTION, user_key=user, user_roles=["public"], enable_web_search=False)))
    final = json.loads(events[-1].removeprefix("data: "))
    assert final["trace"]["experiment"]["variant"] == "treatment" and final["trace"]["relevant_chunks_count"] == 0
    assert pipeline.visits("test-threshold")[0]["variant"] == "treatment"


def test_visits_and_outcomes_are_stored_without_the_text_or_the_name(pipeline):
    import main

    user = user_in("control")
    trace = ask(user)["trace"]
    [visit] = pipeline.visits("test-threshold")
    assert visit["variant"] == "control" and visit["trace_id"] == trace["trace_id"]
    assert set(visit["outcomes"]) == {"latency_ms", "refused", "tokens"}

    client = signed_client(main.app)
    for rating in ("down", "up"):
        client.post("/feedback", json={"rating": rating, "query": QUESTION, "trace_id": trace["trace_id"]})
    client.post("/feedback", json={"rating": "up", "query": QUESTION, "trace_id": "unknown"})
    [visit] = pipeline.visits("test-threshold")
    assert visit["outcomes"]["satisfied"] == 1, "the last rating counts"

    everything = "\n".join(pipeline._db.iterdump())
    assert user not in everything and "badge" not in everything


def test_a_full_disk_does_not_break_the_answer(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "record_visit", lambda *a, **k: 1 / 0)
    assert ask(user_in("control"))["answer"]


# --- analysis ---


def fill(store, control=0.5, treatment=0.5, users=(60, 60), refused=(0.0, 0.0), questions=3, seed=1):
    plan = plans.load("test-threshold")
    store.start(plan)
    rng = random.Random(seed)
    for variant, rate, count, refusals in zip(("control", "treatment"), (control, treatment), users, refused):
        for user in range(count):
            for question in range(questions):
                trace = f"{variant}-{user}-{question}"
                outcomes = {"latency_ms": 1000 + rng.random(), "refused": float(rng.random() < refusals), "tokens": 900}
                store.record_visit("test-threshold", f"{variant}-{user}", variant, trace, False, outcomes)
                store.record_outcome(trace, "satisfied", float(rng.random() < rate))
    return plan


def test_a_clear_gain_is_reported(running):
    result = analysis.analyse(fill(running, 0.3, 0.8), running)
    assert result["status"] == "finished"
    assert result["main"].low > 0.3 and result["main"].n_control == 60, "users count, not questions"
    text = analysis.report(result)
    assert "treatment is better" in text and "+0." in text


def test_nobody_sees_the_effect_before_the_planned_size(running):
    """Whoever looks every day and stops at the first good day finds an effect that is not there."""
    result = analysis.analyse(fill(running, 0.1, 0.9, users=(30, 30)), running)
    assert result["status"] == "running" and result["main"] is None
    text = analysis.report(result)
    assert "30 of 50" in text and "better" not in text
    assert "refused" in text, "guardrails are visible from the start"


@pytest.fixture()
def early(running):
    """A plan that allows early looks. It is written down before the test, like everything else."""
    plan = {**PLAN, "users_per_variant": 100, "early_looks": True}
    (plans.PLAN_DIR / "test-threshold.json").write_text(json.dumps(plan), encoding="utf-8")
    return running


def test_a_plan_with_early_looks_may_stop_at_a_clear_effect(early):
    result = analysis.analyse(fill(early, 0.1, 0.9, users=(40, 40)), early)
    assert result["status"] == "decided" and result["main"].low > 0
    text = analysis.report(result)
    assert "treatment is better" in text and "40 of 100" in text and "too large" in text
    fixed = statistics.compare([0, 1] * 50, [0, 1] * 50)
    assert fixed.high < statistics.compare([0, 1] * 50, [0, 1] * 50, planned_users=200).high


def test_a_plan_with_early_looks_goes_on_while_nothing_is_clear(early):
    result = analysis.analyse(fill(early, 0.5, 0.55, users=(40, 40)), early)
    assert result["status"] == "running" and result["main"] is not None, "it may be read at any time"
    text = analysis.report(result)
    assert "Keep the test running" in text and "hidden" not in text


def test_early_looks_need_some_users_too(early):
    result = analysis.analyse(fill(early, 0.0, 1.0, users=(10, 10)), early)
    assert result["status"] == "running" and result["main"] is None


def test_a_guardrail_is_not_ok_after_two_users(running):
    """Two users without a refusal give the interval 0 to 0. That looks certain, but proves nothing."""
    text = analysis.report(analysis.analyse(fill(running, users=(2, 2)), running))
    assert "too few users" in text and "| ok |" not in text


def test_a_skewed_split_makes_the_result_invalid(running):
    result = analysis.analyse(fill(running, 0.3, 0.9, users=(120, 55)), running)
    assert result["status"] == "invalid" and result["main"] is None
    assert "120" in analysis.report(result) and "better" not in analysis.report(result)


def test_a_gain_that_breaks_a_guardrail_is_no_success(running):
    result = analysis.analyse(fill(running, 0.3, 0.9, refused=(0.0, 0.5)), running)
    assert result["guardrails"]["refused"]["verdict"] == "broken"
    assert "do not switch" in analysis.report(result).lower()


def test_no_difference_is_said_plainly(running):
    text = analysis.report(analysis.analyse(fill(running, 0.5, 0.5), running))
    assert "no clear difference" in text


def test_the_buckets_split_evenly():
    flags = FeatureFlagManager()
    flags.set_flag("x", True, 50)
    in_treatment = sum(flags.evaluate("x", f"user-{n}") for n in range(20_000))
    assert statistics.sample_ratio_p_value(20_000 - in_treatment, in_treatment, 0.5) > 0.001
