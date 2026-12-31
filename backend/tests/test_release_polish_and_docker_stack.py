"""TDD tests for Release Polish: Grafana Panel 8 (P4 Bulkheads), Docker Compose Hardening & CI Frontend Smoke."""

import json
import re
from pathlib import Path

import pytest
import yaml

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
    assert "milvus3-data" in names and [name for name in names if f"- {name}:/" not in services] == []


def test_new_passages_are_searched_exactly():
    """By default, Milvus gives new passages an index that always looks at 16 of 128 groups. Milvus 2.3 then found only a
    quarter of the best passages for a role that may read few. Milvus 3 has a new name for the setting, and it says
    nothing if it gets the old one."""
    for file, setting in (("docker-compose.yml", "INTERIMINDEX"), ("docker-compose.old-milvus.yml", "GROWING")):
        milvus = (REPO_ROOT / file).read_text(encoding="utf-8").split('"milvus", "run", "standalone"')[1]
        assert f'QUERYNODE_SEGCORE_{setting}_ENABLEINDEX: "false"' in milvus.split("depends_on")[0], file


def test_the_new_milvus_never_opens_the_files_of_the_old_one():
    """There is no way to upgrade 2.3 in place. The old volumes stay as they are, until their owner deletes them."""
    new, old = (
        yaml.safe_load((REPO_ROOT / file).read_text(encoding="utf-8"))
        for file in ("docker-compose.yml", "docker-compose.old-milvus.yml")
    )
    volumes = [{v.split(":")[0] for name in names for v in stack["services"][name]["volumes"]} for stack, names in (
        (new, ("etcd", "minio", "milvus")), (old, ("old-etcd", "old-minio", "old-milvus")),
    )]  # fmt: skip
    assert volumes == [{"etcd3-data", "minio3-data", "milvus3-data"}, {"etcd-data", "minio-data", "milvus-data"}]
    images = [new["services"][name]["image"] for name in ("etcd", "minio", "milvus", "attu")]
    assert images[2] == "milvusdb/milvus:v3.0.8" and not any(image.endswith(":latest") for image in images)
    ports = [port for stack in (new, old) for service in stack["services"].values() for port in service.get("ports", [])]
    assert len(ports) == len(set(ports)) and all(port.startswith("127.0.0.1:") for port in ports)


def test_the_admin_page_of_milvus_finds_its_server_and_has_a_login():
    """Attu 3 ignores the setting that Attu 2 used for the address, and says nothing. Its accounts are in /data."""
    attu = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["attu"]
    assert attu["image"].startswith("zilliz/attu:v3.") and attu["environment"] == {"MILVUS_ADDRESS": "milvus-standalone:19530"}
    assert attu["volumes"] == ["attu-data:/data"]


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


def test_redis_keeps_what_the_processes_share_and_nobody_outside_reaches_it():
    """It has no password, so only the containers of this network may talk to it. If its memory was limited, it would drop
    used tokens or refuse erasures. Without the file, a restart would lose the audit log."""
    stack = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    redis, api = stack["services"]["redis"], stack["services"]["fastapi-backend"]
    assert "ports" not in redis and redis["volumes"] == ["redis-data:/data"]
    assert re.fullmatch(r"redis:\d+\.\d+\.\d+", redis["image"])
    assert "--appendonly yes" in redis["command"] and "maxmemory" not in redis["command"]
    assert "REDIS_URL=${REDIS_URL-redis://redis:6379/0}" in api["environment"], "an empty value turns it off"
    assert api["depends_on"]["redis"] == {"condition": "service_healthy"}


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
