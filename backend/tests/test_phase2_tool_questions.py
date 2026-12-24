"""Phase 2: questions that need other tools than document search are labelled and checked like the others."""

from collections import Counter

import pytest

from app.evaluation.dataset import EVALS_DIR, Question, find_problems, load_corpus, read_question_file

LIVE = {
    "id": "ld-001",
    "type": "live_data",
    "group": "ledger-status",
    "question": "How many nodes does the ledger service run on right now?",
    "expected": "answer",
    "reference_answer": "The ledger service aegispay-ledger runs on 12 active nodes.",
    "key_facts": [["12"]],
    "tools": ["query_inventory"],
    "check_sql": "SELECT active_nodes FROM service_inventory WHERE service_name = 'aegispay-ledger'",
}


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


def test_a_question_needs_document_search_unless_it_says_otherwise(corpus):
    dev = read_question_file(EVALS_DIR / "questions" / "dev.jsonl")
    assert {tuple(q.tools) for q in dev} == {("search_documents",)}


@pytest.mark.parametrize(
    "changes, message",
    [
        ({}, None),
        ({"check_sql": ""}, "needs check_sql"),
        ({"check_sql": "SELECT active_nodes FROM service_inventory WHERE service_name = 'rag-gateway-api'"}, "database does not give"),
        ({"check_sql": "DELETE FROM service_inventory"}, "check_sql failed"),
        ({"type": "web", "tools": ["web_search"], "check_sql": ""}, "needs simulated web results"),
        ({"type": "mixed"}, "needs at least two tools"),
        ({"type": "mixed", "tools": ["query_inventory", "search_documents"]}, "needs at least one evidence quote"),
        ({"type": "classification", "tools": ["classify_text"], "check_sql": ""}, None),
    ],
)
def test_validator_checks_each_kind_of_label(corpus, changes, message):
    problems = find_problems([Question(**{**LIVE, **changes})], corpus)
    assert [p for p in problems if message and message in p] or (message is None and problems == []), problems


def test_the_tool_questions_are_complete_and_correct(corpus):
    questions = read_question_file(EVALS_DIR / "questions" / "tools.jsonl")
    counts = Counter(q.type for q in questions)
    assert find_problems(questions, corpus) == []
    assert {q.split for q in questions} == {"tools"}
    assert all(counts[kind] >= 5 for kind in ("live_data", "classification", "web", "mixed")), counts
    assert not any(q.review == "approved" for q in questions)
