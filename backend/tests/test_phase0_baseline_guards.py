"""Phase 0 guards: tests must run on the real LangGraph and on one Python version everywhere."""

import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_missing_langgraph_stops_the_import():
    """Without langgraph the agent must not start on a substitute graph, or tests would pass against the wrong code."""
    code = "import sys; sys.modules['langgraph'] = None; import app.agent.graph"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT / "backend",
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode != 0, "app.agent.graph imported without langgraph"
    assert "langgraph" in result.stderr.strip().splitlines()[-1]


def test_ci_installs_langgraph():
    workflow = (REPO_ROOT / ".github" / "workflows" / "edd.yml").read_text(encoding="utf-8")
    installed = " ".join(re.findall(r"pip install (.+)", workflow)).split()
    assert "langgraph" in installed


def test_ci_and_docker_use_the_same_python_version():
    workflow = (REPO_ROOT / ".github" / "workflows" / "edd.yml").read_text(encoding="utf-8")
    versions = {"ci": re.search(r'python-version: "([\d.]+)"', workflow).group(1)}
    for service in ("backend", "frontend"):
        dockerfile = (REPO_ROOT / service / "Dockerfile").read_text(encoding="utf-8")
        versions[service] = re.search(r"^FROM python:([\d.]+)-slim", dockerfile, re.MULTILINE).group(1)
    assert set(versions.values()) == {"3.12"}, versions
