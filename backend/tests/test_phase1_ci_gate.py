"""Phase 1: CI fails on a retrieval regression on the real corpus."""

import json
from pathlib import Path

import pytest

from app.evaluation.report import GATE_METRICS, gate_failures

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED = {**{key: 0.5 for key in GATE_METRICS}, "access_leak": 0.0}


@pytest.mark.parametrize(
    "change, failed",
    [
        ({}, []),
        ({"hit": 0.9}, []),
        ({"hit": 0.49}, []),
        ({"hit": 0.47}, ["hit"]),
        ({"mrr": 0.4, "ndcg": 0.4}, ["mrr", "ndcg"]),
        ({"access_leak": 0.01}, ["access_leak"]),
    ],
)
def test_gate_fails_on_a_drop_or_a_leak_but_not_on_an_improvement(change, failed):
    assert gate_failures({**EXPECTED, **change}, EXPECTED) == failed


def test_saved_expectation_covers_every_gate_metric():
    saved = json.loads((REPO_ROOT / "evals" / "ci_baseline.json").read_text(encoding="utf-8"))
    assert set(saved) == set(EXPECTED)
    assert saved["access_leak"] == 0.0
    assert all(0 < saved[key] < 1 for key in GATE_METRICS), "a gate at 0 or 1 cannot show a change in both directions"


def test_ci_runs_the_gate_and_keeps_the_old_smoke_test():
    workflow = (REPO_ROOT / ".github" / "workflows" / "edd.yml").read_text(encoding="utf-8")
    assert "python scripts/evaluate.py gate" in workflow
    assert "run_ablation_benchmark" in workflow
    assert "evaluate.py compare" not in workflow, "runs with a language model are started by hand"


def test_constitution_describes_both_gates():
    article = (REPO_ROOT / ".specify" / "memory" / "constitution.md").read_text(encoding="utf-8").split("## Article IX")[1]
    for part in ("Smoke test", "HitRate@3 >= 0.90", "scripts/evaluate.py gate", "evals/ci_baseline.json", "held-out"):
        assert part in article
