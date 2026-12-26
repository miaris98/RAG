"""Phase 4: the live view of a training run. CI also runs the rules in the real Prometheus engine."""

import json
import re
from pathlib import Path

import pytest
import yaml

from finetuning import telemetry
from finetuning.telemetry import Run, metrics_text

REPO_ROOT = Path(__file__).resolve().parents[2]
OBSERVABILITY = REPO_ROOT / "observability"
RULES = OBSERVABILITY / "finetuning_alerts.yml"
DASHBOARD = OBSERVABILITY / "grafana" / "dashboards" / "finetuning.json"


@pytest.fixture
def exported(monkeypatch, tmp_path):
    """The names of all metrics that a complete training run gives to Prometheus."""
    sample = {name: 1.0 for name in telemetry.GPU_FIELDS.values()}
    sample |= {"ram_free": 1.0, "disk_free_data": 1.0, "disk_free_system": 1.0}
    monkeypatch.setattr(telemetry, "sample_machine", lambda home: dict(sample))
    with Run("grader", "x", seed=0, config={}, home=tmp_path) as run:
        run.plan(1)
        run.step(1, **{name: 1.0 for name in telemetry.STEP_GAUGES})
        run.evaluation("dev", {"macro_f1": 0.5, "accuracy": 0.5, "loss_eval": 1.0}, [])
    return set(re.findall(r"^(finetune_\w+)\{", metrics_text(run.folder), re.M))


def test_every_alert_and_panel_uses_a_metric_that_exists(exported):
    for path in (RULES, DASHBOARD):
        used = set(re.findall(r"finetune_\w+", path.read_text(encoding="utf-8")))
        assert used and used <= exported, f"{path.name} uses unknown metrics: {used - exported}"


def test_the_alerts_cover_what_can_go_wrong():
    [group] = yaml.safe_load(RULES.read_text(encoding="utf-8"))["groups"]
    names = {rule["alert"] for rule in group["rules"]}
    assert names == {
        "FinetuneStalled", "FinetuneCrashed", "FinetuneFailed", "FinetuneBrokenLoss", "FinetuneGpuSlowedByHeat", "FinetuneDiskLow",
    }  # fmt: skip
    tested = (OBSERVABILITY / "finetuning_alerts.test.yml").read_text(encoding="utf-8")
    assert all(name in tested for name in names)


def test_prometheus_and_grafana_load_the_files():
    config = yaml.safe_load((OBSERVABILITY / "prometheus.yml").read_text(encoding="utf-8"))
    assert "/etc/prometheus/finetuning_alerts.yml" in config["rule_files"]
    [job] = [job for job in config["scrape_configs"] if job["job_name"] == "rag-finetuning"]
    port = re.search(r"MONITOR_PORT = (\d+)", (REPO_ROOT / "scripts" / "finetune.py").read_text(encoding="utf-8"))[1]
    assert job["static_configs"] == [{"targets": [f"host.docker.internal:{port}"]}]
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["prometheus"]
    assert any("finetuning_alerts.yml:/etc/prometheus/finetuning_alerts.yml" in volume for volume in compose["volumes"])
    workflow = (REPO_ROOT / ".github" / "workflows" / "edd.yml").read_text(encoding="utf-8")
    assert "finetuning_alerts.test.yml" in workflow


def test_the_dashboard_is_valid():
    dashboard = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    ids = [panel["id"] for panel in dashboard["panels"]]
    assert len(ids) == len(set(ids)) >= 10 and dashboard["uid"] == "rag-finetuning"
