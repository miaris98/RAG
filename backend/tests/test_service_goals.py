"""N44: which requests count as good, and rules that say when the allowed share of bad ones is used up too fast."""

import json
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from test_phase2_agent import documents, model, reply, sessions, small_models  # noqa: F401

from app.agent.graph import execute_rag_pipeline
from app.models import QueryInput
from app.observability import service_goals
from app.observability.service_goals import GOALS, GoalCounter, ServiceGoals, note_fallback
from app.retrieval.semantic_cache import semantic_cache

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def served(monkeypatch):
    """A small API with the real paths, and a clock that the endpoints move by hand."""
    clock = {"now": 100.0}
    monkeypatch.setattr(service_goals, "now", lambda: clock["now"])
    counter = GoalCounter()
    app = FastAPI()

    @app.post("/retrieve")
    def retrieve(seconds: float = 0.0, status: int = 200, crash: bool = False):
        clock["now"] += seconds
        if crash:
            raise RuntimeError("broken")
        if status != 200:
            raise HTTPException(status)
        return {}

    @app.post("/query-stream")
    def stream(seconds: float = 0.0, fallback: bool = False):
        def steps():
            yield "data: started\n\n"
            clock["now"] += seconds
            if fallback:
                note_fallback()
            yield "data: done\n\n"

        return StreamingResponse(steps(), media_type="text/event-stream")

    @app.get("/health")
    def health():
        return {}

    app.add_middleware(ServiceGoals, counter=counter)
    client = TestClient(app, raise_server_exceptions=False)

    def send(path, **options):
        client.request("GET" if path == "/health" else "POST", path, params=options)
        return {goal: tuple(numbers) for goal, numbers in counter.totals().items() if numbers[0]}

    return send


def test_a_good_a_slow_and_a_broken_search(served):
    assert served("/retrieve", seconds=1.9) == {"search_works": (1, 0), "search_fast": (1, 0)}
    assert served("/retrieve", seconds=2.1) == {"search_works": (2, 0), "search_fast": (2, 1)}
    # A broken search is not fast either, but it should not use up both budgets
    assert served("/retrieve", status=503) == {"search_works": (3, 1), "search_fast": (2, 1)}
    assert served("/retrieve", crash=True) == {"search_works": (4, 2), "search_fast": (2, 1)}


def test_mistakes_of_the_caller_and_other_pages_do_not_count(served):
    for status in (401, 404, 422, 429):
        assert served("/retrieve", status=status) == {}
    assert served("/health") == {}


def test_a_streamed_answer_counts_until_its_last_part(served):
    assert served("/query-stream", seconds=29) == {"answer_works": (1, 0), "answer_fast": (1, 0)}
    assert served("/query-stream", seconds=31) == {"answer_works": (2, 0), "answer_fast": (2, 1)}


def test_an_answer_without_the_language_model_is_not_a_good_one(served):
    """The caller gets status 200 and copied passages. Without this, a broken model server would look healthy."""
    assert served("/query-stream", fallback=True) == {"answer_works": (1, 1)}


def test_the_pipeline_says_when_it_answered_without_the_model(monkeypatch, model, documents):  # noqa: F811
    model(ValueError("down"), ValueError("down"))
    semantic_cache.clear()
    with service_goals.watch() as request:
        execute_rag_pipeline(QueryInput(text="How long are wiki backups kept?", user_roles=["public"], enable_web_search=False))
    assert request["fallback"]
    note_fallback()  # outside a request, for example in a script, nothing happens


def test_every_goal_is_in_the_metrics_from_the_start():
    """A series that appears with the first mistake has no growth, so Prometheus would miss exactly this one."""
    lines = GoalCounter().prometheus_lines()
    for name, goal in GOALS.items():
        assert f'rag_goal_requests_total{{goal="{name}"}} 0' in lines
        assert f'rag_goal_missed_total{{goal="{name}"}} 0' in lines
        assert f'rag_goal_target{{goal="{name}"}} {goal.target}' in lines


def test_the_real_api_counts_and_shows_its_goals():
    import main

    client = TestClient(main.app)
    before = service_goals.goal_counter.totals()["search_works"][0]
    client.post("/retrieve", json={"query": "What is a badge?"})
    assert service_goals.goal_counter.totals()["search_works"][0] == before + 1
    assert 'rag_goal_requests_total{goal="search_works"}' in client.get("/metrics/prometheus").text


def test_prometheus_reads_the_rules_and_keeps_the_numbers_long_enough():
    observability = ROOT / "observability"
    assert "/etc/prometheus/service_goals.yml" in (observability / "prometheus.yml").read_text(encoding="utf-8")
    service = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["prometheus"]
    assert any(volume.startswith("./observability/service_goals.yml:") for volume in service["volumes"])
    assert any(volume.endswith(":/prometheus") for volume in service["volumes"]), "a new container would forget the month"
    kept = next(option for option in service["command"] if "retention.time" in option)
    assert int(kept.split("=")[1].removesuffix("d")) > 30
    workflow = (ROOT / ".github" / "workflows" / "edd.yml").read_text(encoding="utf-8")
    assert "service_goals.test.yml" in workflow, "CI must test the rules in the real engine"
    board = json.loads((observability / "grafana/dashboards/rag_observability.json").read_text(encoding="utf-8"))
    shown = {target["expr"] for panel in board["panels"] for target in panel["targets"]}
    assert "rag:goal_budget_left:30d" in shown
