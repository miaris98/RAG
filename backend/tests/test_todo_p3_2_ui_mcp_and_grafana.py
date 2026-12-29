"""TDD tests for P3.2: Grafana dashboard metrics parity, and Gradio UI handlers."""

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_grafana_dashboard_charts_feedback():
    """P3.2 Grafana parity: pre-provisioned dashboard includes panels for feedback."""
    dash_path = REPO_ROOT / "observability" / "grafana" / "dashboards" / "rag_observability.json"
    dash_data = json.loads(dash_path.read_text(encoding="utf-8"))
    raw = json.dumps(dash_data)

    for metric in (
        "rag_user_feedback_total",
        "rag_user_satisfaction_rate",
    ):
        assert metric in raw, f"Grafana dashboard missing Prometheus metric: {metric}"
