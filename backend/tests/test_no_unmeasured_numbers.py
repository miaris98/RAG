"""The app shows no number that nobody measured."""

import json
from pathlib import Path

from api_client import signed_client

import main
from app.observability.feedback import FeedbackStore, feedback_store
from app.observability.metrics import metrics_collector

ROOT = Path(__file__).resolve().parents[2]


def test_without_a_rating_there_is_no_satisfaction():
    store = FeedbackStore()
    assert store.summary()["satisfaction_rate"] is None
    store.record("down", "A question")
    assert store.summary()["satisfaction_rate"] == 0.0


def test_prometheus_gets_no_satisfaction_before_the_first_rating(monkeypatch):
    monkeypatch.setattr(feedback_store, "_items", [])
    assert "\nrag_user_satisfaction_rate " not in metrics_collector.format_prometheus({}, True, {})
    feedback_store.record("up", "A question")
    assert "\nrag_user_satisfaction_rate 1.0" in metrics_collector.format_prometheus({}, True, {})


def test_the_app_does_not_claim_a_cache_of_the_model_server_that_it_never_asked():
    client = signed_client(main.app)
    shown = client.get("/metrics/prometheus").text + json.dumps(client.get("/cache/stats").json())
    shown += (ROOT / "observability/grafana/dashboards/rag_observability.json").read_text(encoding="utf-8")
    assert "amortized" not in shown and "rag_prefix_cache" not in shown


def test_a_report_made_by_fixed_rules_does_not_mention_a_language_model():
    report = signed_client(main.app).post("/evaluate", json={"top_k": 1, "enable_judge_eval": True, "use_llm_judge": False})
    assert "Rule-based check of the answers" in report.json()["markdown_report"]
    assert "LLM-as-a-Judge" not in report.json()["markdown_report"]
