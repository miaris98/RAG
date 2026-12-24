"""Phase 1: evaluation runs are only comparable when they use the same package versions."""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PIN_RE = re.compile(r"^[A-Za-z0-9_.-]+==[0-9][A-Za-z0-9.]*$")


def _requirements(path: str) -> list[str]:
    lines = (REPO_ROOT / path).read_text(encoding="utf-8").splitlines()
    return [line.split("#", 1)[0].strip() for line in lines if line.split("#", 1)[0].strip()]


@pytest.mark.parametrize("path", ["backend/requirements.txt", "frontend/requirements.txt"])
def test_every_direct_dependency_has_an_exact_version(path):
    unpinned = [line for line in _requirements(path) if not PIN_RE.match(line)]
    assert unpinned == [], f"{path} has dependencies without an exact version: {unpinned}"


def test_shared_dependencies_have_the_same_version_in_both_files():
    def pins(path):
        return {n.lower().replace("_", "-"): v for n, v in (r.split("==") for r in _requirements(path) if "==" in r)}

    backend, frontend = pins("backend/requirements.txt"), pins("frontend/requirements.txt")
    different = {name for name in backend.keys() & frontend.keys() if backend[name] != frontend[name]}
    assert different == set()


def test_ci_installs_the_pinned_versions():
    workflow = (REPO_ROOT / ".github" / "workflows" / "edd.yml").read_text(encoding="utf-8")
    installs = re.findall(r"pip install (.+)", workflow)
    assert installs
    for command in installs:
        assert "-c backend/requirements.txt" in command, f"CI installs unpinned packages: {command}"
        assert "-c frontend/requirements.txt" in command, f"CI installs unpinned packages: {command}"
