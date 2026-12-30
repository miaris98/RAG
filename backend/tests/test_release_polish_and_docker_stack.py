"""TDD tests for Release Polish: Grafana Panel 8 (P4 Bulkheads), Docker Compose Hardening & CI Frontend Smoke."""

import json
import re
from pathlib import Path

import pytest

from app.config import RAGSettings

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_grafana_dashboard_includes_p4_bulkhead_saturation_and_rejection_panel():
    dash_path = REPO_ROOT / "observability" / "grafana" / "dashboards" / "rag_observability.json"
    data = json.loads(dash_path.read_text(encoding="utf-8"))
    panels = data.get("panels") or []
    assert len(panels) >= 8, f"Expected >= 8 Grafana panels (including P4 bulkheads), found {len(panels)}"

    exprs = [
        t.get("expr", "")
        for p in panels
        for t in (p.get("targets") or [])
    ]
    assert any("rag_bulkhead_saturation_ratio" in e for e in exprs), "Missing rag_bulkhead_saturation_ratio panel"
    assert any("rag_bulkhead_rejected_total" in e for e in exprs), "Missing rag_bulkhead_rejected_total panel"


def test_docker_compose_hardened_with_healthcheck_and_zero_trust_secret():
    compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    for required in (
        "ZERO_TRUST_JWT_SECRET",
        "/health/resilience",
        "milvus-standalone",
        "rabbitmq",
        "ollama",
        "prometheus",
        "grafana",
    ):
        assert required in compose_text, f"docker-compose.yml missing '{required}'"


def test_every_declared_volume_is_used():
    """Milvus had none, although one was declared. Recreating its container then lost the newest documents."""
    services, volumes = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8").split("\nvolumes:\n")
    names = [line.strip().rstrip(":") for line in volumes.splitlines() if line.startswith("  ") and line.endswith(":")]
    assert "milvus-data" in names and [name for name in names if f"- {name}:/" not in services] == []


def test_new_passages_are_searched_exactly():
    """By default, Milvus 2.3 gives new passages an index that always looks at 16 of 128 groups. It then found only a
    quarter of the best passages for a role that may read few."""
    milvus = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8").split("container_name: milvus-standalone")[1]
    assert 'QUERYNODE_SEGCORE_GROWING_ENABLEINDEX: "false"' in milvus.split("depends_on")[0]


def test_ci_workflow_validates_frontend_app_compilation():
    ci_text = (REPO_ROOT / ".github" / "workflows" / "edd.yml").read_text(encoding="utf-8")
    assert "frontend/app.py" in ci_text, ".github/workflows/edd.yml missing frontend/app.py smoke check"


def test_docker_stack_live_smoke_script_present_and_compiles():
    smoke_script = REPO_ROOT / "scripts" / "docker_stack_smoke_test.py"
    assert smoke_script.exists(), "Missing scripts/docker_stack_smoke_test.py"
    src = smoke_script.read_text(encoding="utf-8")
    compile(src, str(smoke_script), "exec")
    for required in ("/health/resilience", "/ingest-sample", "/metrics/prometheus", "15672", "9091", "3000"):
        assert required in src, f"Smoke script missing check for '{required}'"


def test_docker_compose_passes_on_every_setting_that_is_described():
    """Otherwise a setting in the file of the user has no effect in Docker, and nothing says so."""
    described = re.findall(r"(?m)^#?([A-Z][A-Z_]+)=", (REPO_ROOT / ".env.example").read_text(encoding="utf-8"))
    compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert len(described) > 20
    assert [name for name in described if not re.search(rf"\$\{{{name}\b", compose)] == []


@pytest.mark.parametrize("name", ["RERANKER", "RERANKER_WAIT_MS", "AGENT_SESSION_DAYS", "AGENT_APPROVAL_HOURS", "FEEDBACK_CANDIDATES_DB", "CACHE_MAX_AGE_HOURS", "LLM_WAIT_SECONDS", "REFUSE_WITHOUT_EVIDENCE"])
def test_an_empty_setting_means_the_default(monkeypatch, name):
    """Compose passes on an empty text if the user did not set it."""
    field = name.lower()
    monkeypatch.delenv(name, raising=False)
    usual = getattr(RAGSettings(), field)
    monkeypatch.setenv(name, "")
    assert getattr(RAGSettings(), field) == usual
