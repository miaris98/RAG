"""Phase 5: monitoring. The last test injects drift, and the condition of the real alert rule must become true."""

import json
import random
import re
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from test_phase1_experiment import clean_pipeline  # noqa: F401

from app.config import settings
from app.experiments import simulation
from app.observability import quality
from app.observability.quality import QualityMonitor, population_stability

OBSERVABILITY = Path(__file__).resolve().parents[2] / "observability"
USUAL = ["password", "login", "account", "backup", "server", "token", "access", "policy"]
UNUSUAL = ["pizza", "bread", "oven", "tomato", "cheese", "flour", "yeast", "basil"]


def asked(words, rng):
    return "How do I handle the " + " ".join(rng.choices(words, k=4)) + "?"


def output(answer="The backup runs at night [Doc 1].", score=0.8, tools=("document_retriever",), **trace):
    chunk = {"calibrated_prob": score, "is_relevant": True, "parent_content": "The backup runs at night."}
    trace = {"retrieved_chunks": [chunk], "tokens_in": 900, "tokens_out": 50, "cache_hit": False, "trace_id": "t1", **trace}
    return {"answer": answer, "tools": list(tools), "trace": trace}


@pytest.fixture
def monitor(clean_pipeline, tmp_path, monkeypatch):  # noqa: F811
    fresh = QualityMonitor(reference_file=str(tmp_path / "reference.json"))
    fresh.enabled = True
    monkeypatch.setattr(quality, "quality_monitor", fresh)
    return fresh


def feed(monitor, words, count, seed, score=(0.5, 0.9)):
    rng = random.Random(seed)
    for _ in range(count):
        monitor.observe(asked(words, rng), output(score=rng.uniform(*score)))
    monitor.wait()


def value_of(text, metric, label=""):
    found = re.search(rf"^{metric}{re.escape(label)} (\S+)$", text, re.MULTILINE)
    return float(found.group(1)) if found else None


def test_stability_is_zero_for_the_same_values_and_large_for_others():
    values = [n / 200 for n in range(200)]
    assert population_stability(values, values) == pytest.approx(0, abs=0.001)
    assert population_stability(values, [v + 0.5 for v in values]) > 0.25
    assert population_stability([0.5] * 200, [0.5] * 200) == pytest.approx(0, abs=0.001), "all values can be equal"
    assert population_stability([0.5] * 200, [0.9] * 200) > 0.25


def test_small_windows_would_raise_false_alarms():
    """This is why the monitor says nothing before it has 200 questions."""
    rng = random.Random(0)

    def false_alarms(size):
        pairs = [[[rng.random() for _ in range(size)] for _ in range(2)] for _ in range(200)]
        return sum(population_stability(*pair) > quality.ALARM for pair in pairs) / 200

    assert false_alarms(200) <= 0.01 < 0.2 < false_alarms(40)


def test_the_simulation_tells_how_much_drift_is_noticed():
    rng = np.random.default_rng(0)
    usual, other = (centre + rng.normal(0, 0.3, (60, 8)) for centre in (np.eye(8)[0], np.eye(8)[1]))
    noticed = {share: simulation.check_drift(usual, other, share, repeats=50) for share in (0, 0.02, 0.5)}
    assert noticed[0] <= 0.04 and noticed[0.02] < 0.5 and noticed[0.5] == 1


def test_the_monitor_is_silent_until_it_can_compare(monitor):
    feed(monitor, USUAL, 399, seed=1)
    assert monitor.drift() == {}
    assert "rag_drift_psi{" not in "\n".join(monitor.prometheus_lines()), "0 would look like: no drift"
    feed(monitor, USUAL, 1, seed=2)
    assert set(monitor.drift()) == {"query_embedding", "retrieval_score"}


def test_the_reference_survives_a_restart_and_holds_no_text(monitor):
    """Otherwise each restart would take the new traffic as normal, and the drift would disappear."""
    feed(monitor, USUAL, 200, seed=1)
    saved = Path(monitor.reference_file).read_text(encoding="utf-8")
    assert "password" not in saved and "backup" not in saved
    restarted = QualityMonitor(reference_file=monitor.reference_file)
    restarted.enabled = True
    feed(restarted, UNUSUAL, 200, seed=2)
    assert restarted.drift()["query_embedding"] > quality.ALARM


def test_a_reference_of_another_embedding_model_is_not_used(monitor):
    feed(monitor, USUAL, 200, seed=1)
    saved = json.loads(Path(monitor.reference_file).read_text(encoding="utf-8"))
    Path(monitor.reference_file).write_text(json.dumps({**saved, "model": "another"}), encoding="utf-8")
    restarted = QualityMonitor(reference_file=monitor.reference_file)
    restarted.enabled = True
    feed(restarted, USUAL, 200, seed=2)
    assert restarted.drift() == {}, "the vectors of two models cannot be compared"


def test_worse_passages_are_noticed_even_if_the_questions_are_the_same(monitor):
    feed(monitor, USUAL, 200, seed=1)
    feed(monitor, USUAL, 200, seed=2, score=(0.1, 0.5))
    drift = monitor.drift()
    assert drift["retrieval_score"] > quality.ALARM > drift["query_embedding"]


def test_refusals_and_tokens_are_counted(monitor):
    monitor.observe("a?", output())
    monitor.observe("b?", output(answer="The documents do not contain this information."))
    monitor.wait()
    text = "\n".join(monitor.prometheus_lines())
    assert value_of(text, "rag_refusal_rate") == 0.5
    assert value_of(text, "rag_llm_tokens_total", '{kind="input"}') == 1800
    assert value_of(text, "rag_llm_tokens_total", '{kind="output"}') == 100


def test_a_sample_of_answers_is_judged(monitor, monkeypatch):
    prompts, outcomes = [], []
    monkeypatch.setattr(settings, "judge_sample_rate", 1.0)
    monkeypatch.setattr(quality, "ask_judge", lambda prompt: prompts.append(prompt) or {"label": "unsupported", "reason": ""})
    monkeypatch.setattr(quality, "record_outcome", lambda *found: outcomes.append(found))
    monitor.observe("a?", output())
    monitor.wait()
    for skipped in (
        output(answer="The documents do not contain this information."),
        output(cache_hit=True),
        output(retrieved_chunks=[]),
        output(tools=("document_retriever", "sql_live_inventory_tool")),  # the judge would not see the rows
    ):
        monitor.observe("b?", skipped)
        monitor.wait()
    assert len(prompts) == 1 and "The backup runs at night." in prompts[0]
    assert outcomes == [("t1", "supported", 0.0)], "an A/B test can use it too"
    assert value_of("\n".join(monitor.prometheus_lines()), "rag_judge_answers_total", '{label="unsupported"}') == 1


def test_a_judge_that_fails_or_is_off_does_no_harm(monitor, monkeypatch):
    calls = []
    monkeypatch.setattr(quality, "ask_judge", lambda prompt: calls.append(prompt) or 1 / 0)
    monitor.observe("a?", output())
    monitor.wait()
    assert calls == [], "off by default, because it needs a second model"
    monkeypatch.setattr(settings, "judge_sample_rate", 1.0)
    for _ in range(2):
        monitor.observe("a?", output())
        monitor.wait()
    assert len(calls) == 2, "one failure must not block the next"


def test_nothing_is_watched_outside_the_running_api(monitor):
    """Evaluation runs use the same pipeline. They must not become the reference of the real traffic."""
    monitor.enabled = False
    feed(monitor, USUAL, 200, seed=1)
    assert not Path(monitor.reference_file).exists()


def test_the_api_turns_the_monitor_on(monitor, monkeypatch):
    import main

    monkeypatch.setattr(main, "start_background_worker", lambda: None)
    monitor.enabled = False
    with TestClient(main.app):
        assert monitor.enabled
    assert not monitor.enabled


# --- the alert ---


def alert_rule():
    [group] = yaml.safe_load((OBSERVABILITY / "alerts.yml").read_text(encoding="utf-8"))["groups"]
    [rule] = group["rules"]
    return rule


def condition_is_true(rule, exposition):
    """Evaluates the one form that our rule uses. `alerts.test.yml` checks the same rule with the real Prometheus."""
    metric, limit = re.fullmatch(r"max by \(signal\) \((\w+)\) > ([\d.]+)", rule["expr"]).groups()
    values = [float(v) for v in re.findall(rf"^{metric}{{[^}}]*}} (\S+)$", exposition, re.MULTILINE)]
    return any(value > float(limit) for value in values)


def test_injected_drift_triggers_the_alert(monitor):
    import main

    client, rule = TestClient(main.app), alert_rule()
    assert not condition_is_true(rule, client.get("/metrics/prometheus").text), "no data is no alarm"

    feed(monitor, USUAL, 400, seed=1)
    text = client.get("/metrics/prometheus").text
    assert value_of(text, "rag_drift_psi", '{signal="query_embedding"}') is not None
    assert not condition_is_true(rule, text), "normal traffic is no alarm"

    feed(monitor, UNUSUAL, 200, seed=2)
    assert condition_is_true(rule, client.get("/metrics/prometheus").text)


def test_the_rule_the_code_and_the_dashboard_use_the_same_limit():
    assert float(alert_rule()["expr"].split(">")[1]) == quality.ALARM
    assert "/etc/prometheus/alerts.yml" in (OBSERVABILITY / "prometheus.yml").read_text(encoding="utf-8")
    dashboard = json.loads((OBSERVABILITY / "grafana/dashboards/rag_observability.json").read_text(encoding="utf-8"))
    panels = json.dumps(dashboard["panels"])
    for metric in ("rag_drift_psi", "rag_refusal_rate", "rag_judge_answers_total", "rag_llm_tokens_total"):
        assert metric in panels, f"no panel shows {metric}"
    [drift] = [panel for panel in dashboard["panels"] if "rag_drift_psi" in json.dumps(panel)]
    assert quality.ALARM in [step["value"] for step in drift["fieldConfig"]["defaults"]["thresholds"]["steps"]]
    ids = [panel["id"] for panel in dashboard["panels"]]
    assert len(ids) == len(set(ids))
