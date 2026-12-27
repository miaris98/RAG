"""The grade of the evidence decides if the pipeline asks the web. Before, it asked whenever the web was allowed."""

import pytest

from app.agent import web_tool
from app.agent.graph import execute_rag_pipeline
from app.agent.nodes import route_after_crag
from app.ingestion.pipeline import ingestion_pipeline
from app.models import DocumentInput, QueryInput
from app.retrieval.hybrid import retrieval_engine

WEB, ANSWER = "external_web_search", "synthesize_cited_answer"


@pytest.mark.parametrize(
    "grade, allowed, step",
    [
        ("sufficient", True, ANSWER),
        ("ambiguous_web_augmented", True, WEB),
        ("insufficient_web_fallback", True, WEB),
        ("sufficient", False, ANSWER),
        ("ambiguous_web_augmented", False, ANSWER),
        ("insufficient_web_fallback", False, WEB),  # this step then only says that the web is switched off
    ],
)
def test_the_grade_decides_the_next_step(grade, allowed, step):
    assert route_after_crag({"crag_decision": grade, "enable_web_search": allowed}) == step


@pytest.fixture
def asked(monkeypatch):
    questions = []
    monkeypatch.setattr(web_tool, "search_web", lambda query: questions.append(query) or "Kites need wind.")
    retrieval_engine.clear()
    text = "The spare key of the Lisbon office is under the blue flower pot."
    ingestion_pipeline.ingest(DocumentInput(title="Key", content=text))
    yield questions
    retrieval_engine.clear()


def ask(text, allowed=True):
    return execute_rag_pipeline(QueryInput(text=text, enable_web_search=allowed, enable_semantic_cache=False))


def test_a_question_that_the_documents_answer_does_not_leave_the_company(asked):
    result = ask("Where is the spare key of the Lisbon office?")
    assert result["trace"]["crag_decision"] == "sufficient"
    assert asked == [] and result["trace"]["web_search_triggered"] is False
    assert "internet_search" not in result["tools"]


def test_a_question_without_an_answer_in_the_documents_goes_to_the_web(asked):
    result = ask("How do I fly a kite on the beach?")
    assert len(asked) == 1 and result["trace"]["web_search_triggered"] is True


def test_without_permission_nothing_goes_to_the_web(asked):
    ask("How do I fly a kite on the beach?", allowed=False)
    assert asked == []
