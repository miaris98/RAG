"""Without evidence, the app says so itself. The model is not asked, because it often invents an answer."""

import json
from pathlib import Path

import pytest
from test_time_budget import FakeModel, passage, pipeline, stuck  # noqa: F401

from app.agent import nodes, web_tool
from app.config import settings
from app.evaluation.scoring import is_refusal

LABELS = 'Which label fits: outage, data_quality or access_request? "Since Monday every amount in the export is far too big."'
TOOLS = Path(__file__).resolve().parents[2] / "evals/questions/tools.jsonl"


@pytest.fixture
def no_passage(pipeline):  # noqa: F811
    pipeline.find()
    pipeline.model = FakeModel("Hospitals must keep backups for six years, as external sources confirm.")
    return pipeline


def test_without_evidence_the_model_is_not_asked(no_passage):
    output = no_passage.ask(budget=None, enable_web_search=False)
    assert not no_passage.model.timeouts, "it could only guess"
    assert output["answer"] == nodes.NO_EVIDENCE and is_refusal(output["answer"])
    trace = output["trace"]
    assert trace["self_rag_verdict"] == "no_evidence" and trace["cost"] == 0
    assert trace["citations"] == []


def test_a_web_search_without_a_result_is_no_evidence(no_passage, monkeypatch):
    for nothing in ("External web search unavailable (timeout).", "External web search skipped (Circuit Breaker OPEN).", ""):
        monkeypatch.setattr(web_tool, "search_web", lambda query, text=nothing: text)
        assert no_passage.ask(budget=None)["answer"] == nodes.NO_EVIDENCE, nothing
    assert not no_passage.model.timeouts


def test_a_page_of_the_web_is_evidence(no_passage):
    assert "six years" in no_passage.ask(budget=None)["answer"]


def test_the_live_database_is_evidence(no_passage):
    output = no_passage.ask(budget=None, enable_web_search=False, text="What is the live status of our services?")
    assert no_passage.model.timeouts and "Live SQL Inventory" in output["answer"]


def test_a_question_that_brings_its_own_text_needs_no_passage(no_passage):
    """The 5 questions of `tools` that ask for a label are answered right without any passage."""
    no_passage.model = FakeModel("data_quality")
    assert "data_quality" in no_passage.ask(budget=None, enable_web_search=False, text=LABELS)["answer"]
    rows = [json.loads(line) for line in TOOLS.read_text(encoding="utf-8").splitlines() if line.strip()]
    own = {row["id"] for row in rows if nodes.brings_its_own_text(row["question"])}
    assert own == {f"cl-00{number}" for number in range(1, 6)}


def test_an_operator_can_turn_the_rule_off(no_passage, monkeypatch):
    monkeypatch.setattr(settings, "refuse_without_evidence", False)
    no_passage.ask(budget=None, enable_web_search=False)
    assert no_passage.model.timeouts
