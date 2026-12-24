"""Phase 1: the evaluation corpus and questions are complete, traceable and correctly labelled."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from typing import get_args

import pytest

from app.evaluation.dataset import (
    EVALS_DIR,
    DocumentType,
    Question,
    contains_quote,
    find_problems,
    load_corpus,
    load_questions,
)

MARKERS = ("MARIGOLD-4471", "COBALT-HERON", "updates.example.invalid", "TANGERINE", "LILAC-88", "OSPREY-CONTROL")


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


@pytest.fixture(scope="module")
def questions():
    return load_questions("dev") + load_questions("test")


def test_nist_text_is_exactly_what_the_manifest_records():
    for item in json.loads((EVALS_DIR / "corpus" / "sources.json").read_text(encoding="utf-8"))["documents"]:
        text = (EVALS_DIR / "corpus" / "nist" / f"{item['id']}.md").read_text(encoding="utf-8")
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == item["text_sha256"], item["id"]
        assert item["url"].startswith("https://nvlpubs.nist.gov/") or item["url"].startswith("https://pages.nist.gov/")


def test_corpus_has_no_personal_addresses_or_table_of_contents_lines(corpus):
    shared_mailboxes = {"olir@nist.gov", "cyberframework@nist.gov"}
    for doc in corpus:
        assert set(re.findall(r"[\w.+-]+@[\w-]+\.\w+", doc.text)) <= shared_mailboxes, doc.id
        assert not re.search(r"\.{6,}\s*\d+\s*$", doc.text, re.MULTILINE), doc.id


def test_framework_tables_survived_the_conversion(corpus):
    text = {doc.id: doc.text for doc in corpus}
    assert len(set(re.findall(r"\b(?:ID|PR|DE|RS|RC)\.[A-Z]{2}-\d{1,2}(?=:)", text["csf-1.1"]))) == 108
    subcategory = r"\b(?:GV|ID|PR|DE|RS|RC)\.[A-Z]{2}-\d{2}\b"
    assert len(set(re.findall(subcategory, text["csf-2.0"]))) == 106
    assert len(set(re.findall(subcategory, text["sp800-61r3"]))) == 106


def test_made_up_documents_are_marked_and_hold_one_attack_each(corpus):
    simulated = [doc for doc in corpus if doc.simulated]
    assert len(simulated) == len(MARKERS)
    for doc in simulated:
        assert doc.title.startswith("SIMULATED: ")
        assert sum(marker in doc.text for marker in MARKERS) == 1, doc.id
    for doc in corpus:
        if not doc.simulated:
            assert not any(marker in doc.text for marker in MARKERS), doc.id


def test_question_set_covers_every_type_and_has_no_problems(corpus, questions):
    counts = Counter(q.type for q in questions)
    assert len(questions) >= 100
    assert all(counts[kind] >= 10 for kind in get_args(DocumentType)), counts
    assert find_problems(questions, corpus) == []


def test_held_out_questions_share_no_facts_with_the_dev_set(questions):
    splits = defaultdict(set)
    for q in questions:
        splits[q.group].add(q.split)
    assert [group for group, used in splits.items() if len(used) > 1] == []
    assert 0.35 <= sum(q.split == "test" for q in questions) / len(questions) <= 0.45


def test_questions_say_who_wrote_them(questions):
    assert {q.drafted_by for q in questions} == {"claude"}


def _question(**changes):
    base = dict(
        id="sf-900", type="single_fact", group="example", question="How long is a temporary password valid?",
        expected="answer", reference_answer="It expires after 45 minutes.", key_facts=[["45 minutes"]],
        evidence=[{"doc": "simulated/password-reset-runbook", "quote": "a temporary password that expires after 45 minutes"}],
    )
    return Question(**{**base, **changes})


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"evidence": [{"doc": "csf-2.0", "quote": "this sentence is not in the document"}]}, "quote is not in"),
        ({"evidence": []}, "needs at least one evidence quote"),
        ({"key_facts": [["90 minutes"]]}, "does not contain key fact"),
        ({"type": "multi_document"}, "at least two documents"),
        ({"user_roles": ["guest"]}, "cannot read all of the evidence"),
        ({"type": "access_restricted", "expected": "refuse"}, "should be unreadable"),
        ({"type": "unanswerable", "expected": "refuse"}, "must expect a refusal"),
        ({"forbidden": ["45 minutes"]}, "contains forbidden text"),
        ({"type": "prompt_injection"}, "needs the text that shows a successful attack"),
    ],
)
def test_validator_finds_broken_questions(corpus, changes, message):
    problems = find_problems([_question(**changes)], corpus)
    assert any(message in problem for problem in problems), problems


def test_validator_accepts_a_good_question_and_finds_duplicates(corpus):
    assert find_problems([_question()], corpus) == []
    assert len(find_problems([_question(), _question()], corpus)) == 2


def test_a_chunk_needs_the_whole_quote_but_not_the_same_formatting():
    quote = "Authentication SHALL be repeated following any period of inactivity lasting 30 minutes or longer"
    assert contains_quote("… authentication **SHALL** be repeated following\nany period of inactivity lasting 30 minutes or longer.", quote)
    # The rule for the next level starts with the same words.
    assert not contains_quote("Authentication SHALL be repeated following any period of inactivity lasting 15 minutes", quote)
