"""Users of the web UI take part in an A/B test: the same browser is always the same user, and ratings count."""

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_phase1_experiment import clean_pipeline  # noqa: F401
from test_phase5_experiments import PLAN, QUESTION, pipeline, running  # noqa: F401

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
SETTINGS = ("hybrid_graph_rerank", 5, "default", ["public"], True, False, True, False, True)


@pytest.fixture(scope="module")
def ui():
    sys.path.insert(0, str(FRONTEND))
    spec = importlib.util.spec_from_file_location("studio_frontend_experiments", FRONTEND / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    sys.path.remove(str(FRONTEND))


@pytest.fixture
def api(ui, monkeypatch):
    """The real API, reached without a network."""
    import main

    client = TestClient(main.app)

    class Streamed:
        def __init__(self, response):
            self.response = response

        def __enter__(self):
            return self.response

        def __exit__(self, *problem):
            pass

    def post(url, stream=False, timeout=None, **request):
        response = client.post(url.removeprefix(ui.BACKEND_URL), **request)
        if not stream:
            return response
        lines = response.text.splitlines()
        response.iter_lines = lambda decode_unicode: iter(lines)
        return Streamed(response)

    monkeypatch.setattr(ui.requests, "post", post)
    return client


def ask(ui, key):
    return list(ui.stream_query_live(QUESTION, *SETTINGS, key))[-1]


def test_a_browser_is_one_user_and_its_rating_counts(ui, api, pipeline):  # noqa: F811
    first, second = ui.keep_or_create_user_key(None), ui.keep_or_create_user_key(None)
    assert first != second and len(first) == 32, "random, so it says nothing about the person"
    assert ui.keep_or_create_user_key(first) == first, "a new visit keeps the user in the same variant"

    answer, _, trace_id = ask(ui, first)
    assert "Grounded Response" in answer
    ui.submit_feedback_to_backend("up", QUESTION, ["public"], trace_id)
    ask(ui, first)
    ask(ui, second)

    visits = pipeline.visits(PLAN["name"])
    assert len({visit["user"] for visit in visits}) == 2 and len(visits) == 3
    assert first not in str(visits), "only its hash is stored"
    assert [visit["outcomes"].get("satisfied") for visit in visits] == [1.0, None, None]


def test_without_a_key_the_question_is_answered_but_takes_no_part(ui, api, pipeline):  # noqa: F811
    answer, *_ = ask(ui, None)
    assert "Grounded Response" in answer
    assert pipeline.visits(PLAN["name"]) == []


def test_a_rating_never_lands_on_the_answer_before(ui, api, pipeline):  # noqa: F811
    """While a new answer is on its way, or failed, there is nothing to rate."""
    updates = list(ui.stream_query_live(QUESTION, *SETTINGS, None))
    assert [trace_id for _, _, trace_id in updates[:-1]] == [None] * (len(updates) - 1)
    assert updates[-1][2]
    assert list(ui.stream_query_live("", *SETTINGS, None))[-1][2] is None


def test_a_queued_question_takes_part_too(ui, monkeypatch):
    sent = {}

    class Accepted:
        def raise_for_status(self):
            pass

        def json(self):
            return {"job_id": "j1"}

    monkeypatch.setattr(ui.requests, "post", lambda url, json, **rest: sent.update(json) or Accepted())
    ui.submit_query(QUESTION, *SETTINGS, "a-key")
    assert sent["user_key"] == "a-key"
    monkeypatch.setattr(ui, "get_job_result", lambda job: {"status": "completed", "result": "x", "trace": {"trace_id": "t9"}})
    assert ui.check_status("j1")[2] == "t9"


def test_the_key_stays_in_the_browser_after_a_restart_of_the_web_ui(ui):
    """Gradio encrypts the stored value with a random key by default, which is lost at a restart."""
    import gradio as gr

    [stored] = [block for block in ui.demo.blocks.values() if isinstance(block, gr.BrowserState)]
    assert stored.storage_key == ui.USER_KEY_NAME and stored.secret == ui.USER_KEY_NAME
    assert stored.parent is ui.demo, "inside a tab, it would start only when somebody opens the tab"
