"""N38: notices that two documents state different values, and tells the user. The model for the similarity is replaced."""

import json
import threading
from decimal import Decimal

import pytest
from test_time_budget import FakeModel, passage, pipeline  # noqa: F401

from app.config import settings
from app.evaluation.dataset import EVALS_DIR
from app.evaluation.disagreement_study import QUESTIONS, disagreement_report, judge_pairs, summary
from app.guardrails import disagreement
from app.guardrails.disagreement import find_disagreements, may_disagree, measures, note
from app.retrieval.embeddings import ModelRegistry

OLD = "Passwords must have at least 8 characters in every system."
NEW = "Passwords must have at least 15 characters in every system."
OTHER = "The storage room keeps old tapes for 15 characters of text."


def embed(texts):
    """Sentences about passwords are alike, and everything else is not."""
    return [[1.0, 0.0] if "assword" in text else [0.0, 1.0] for text in texts]


def rows(*sentences):
    return [
        {"chunk_id": f"c{n}", "doc_id": f"d{n}", "title": f"Rule {n}", "content": "", "parent_content": text}
        for n, text in enumerate(sentences, start=1)
    ]


# --- values ---


@pytest.mark.parametrize(
    ("sentence", "values"),
    [
        ("Sessions end after 24 hours without any activity.", {"time": {Decimal(86_400)}}),
        ("Sessions end after one day without any activity.", {"time": {Decimal(86_400)}}),
        ("The limit is 5 consecutive failed attempts for a user.", {"attempt": {Decimal(5)}}),
        ("Type the six-digit code from the letter.", {"digit": {Decimal(6)}}),
        ("About 30 % of the users do this.", {"%": {Decimal(30)}}),
        ("Section 4 discusses keys, and Table 7 lists systems.", {}),
        ("One of the reasons is the price.", {}),
    ],
)
def test_a_value_is_a_number_with_its_unit(sentence, values):
    assert {unit: set(found) for unit, found in measures(sentence).items()} == values


@pytest.mark.parametrize(
    ("first", "second", "result"),
    [
        (OLD, NEW, True),
        (OLD, OLD, False),
        ("Wait 24 hours before the next try.", "Wait 1 day before the next try.", False),
        ("Wait 24 hours before the next try.", "Use 24 characters for the next try.", False),
        ("At AAL2, log in again after 12 hours.", "At AAL3, log in again after 24 hours.", False),
        ("At AAL2, log in again after 12 hours.", "At AAL2, log in again after 24 hours.", True),
        ("Use at least 8 characters.", "Use no more than 64 characters.", False),
        ("Permit passwords of at least 64 characters.", "Use at least 8 characters.", False),
        ("Permit at least 64 characters.", "Permit no more than 20 characters.", True),
    ],
)
def test_which_values_cannot_both_be_right(first, second, result):
    assert may_disagree(first, second) is result
    assert may_disagree(second, first) is result


# --- passages ---


def test_it_names_both_documents_and_both_sentences():
    (found,) = find_disagreements(rows(f"Some text. {OLD}", NEW, OTHER), embed)
    assert {(one.title, one.sentence) for one in (found.first, found.second)} == {("Rule 1", OLD), ("Rule 2", NEW)}
    text = note([found])
    assert all(part in text for part in ("Rule 1", "Rule 2", OLD, NEW, "may"))
    assert note([]) == ""


def test_one_document_may_state_several_values():
    first, second = rows(OLD, NEW)
    assert find_disagreements([first, {**second, "doc_id": first["doc_id"]}], embed) == []


def test_without_candidates_no_model_is_asked():
    assert find_disagreements(rows(OLD, "Nothing is counted in this document."), None) == []


def test_the_same_two_documents_give_one_hint_for_a_unit():
    again = "A password for guests must have at least 9 characters in total."
    assert len(find_disagreements(rows(f"{OLD} {again}", NEW), embed)) == 1


def test_other_shared_units_do_not_hide_a_second_disagreement():
    """The hint is about the unit that differs, and not about every unit that both sentences hold."""
    first = "Passwords must have at least 8 characters. Passwords for 3 systems end after 30 days."
    second = "Passwords must have at least 15 characters. Passwords for 3 systems end after 90 days."
    assert len(find_disagreements(rows(first, second), embed)) == 2


def test_the_number_of_hints_is_limited():
    texts = [f"Passwords must have at least {n} characters in every system." for n in range(8, 16)]
    assert len(find_disagreements(rows(*texts), embed)) == disagreement.MOST


def test_a_long_row_of_a_table_is_shortened_in_the_note():
    text = note(find_disagreements(rows(OLD, NEW.replace("every", "every " + "very " * 200)), embed))
    assert "…" in text and len(text) < 900


# --- in the pipeline ---


@pytest.fixture()
def two_documents(pipeline, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "disagreement_check", True)
    monkeypatch.setattr(ModelRegistry, "get_embeddings", classmethod(lambda cls: Embedder))
    pipeline.find(passage("c1", OLD, 0.9), passage("c2", NEW, 0.9))
    pipeline.model = FakeModel("Use at least 8 characters [Doc 1].")
    return pipeline


class Embedder:
    embed_documents = staticmethod(embed)


def test_the_user_and_the_trace_get_the_hint(two_documents):
    output = two_documents.ask(budget=None)
    (found,) = output["trace"]["disagreements"]
    assert {one["doc_id"] for one in found["statements"]} == {"doc-c1", "doc-c2"}
    assert {one["sentence"] for one in found["statements"]} == {OLD, NEW}
    assert output["answer"].startswith("Use at least 8 characters [Doc 1].")
    assert "may disagree" in output["answer"] and NEW in output["answer"].split("may disagree")[1]


def test_the_note_is_not_taken_for_the_words_of_the_model(two_documents):
    from app.evaluation.scoring import model_text

    assert model_text(two_documents.ask(budget=None)["answer"]) == "Use at least 8 characters [Doc 1]."


def test_it_is_off_unless_somebody_turns_it_on(two_documents, monkeypatch):
    monkeypatch.setattr(settings, "disagreement_check", False)
    output = two_documents.ask(budget=None)
    assert output["trace"]["disagreements"] is None and "may disagree" not in output["answer"]


def test_documents_that_agree_give_an_empty_list(two_documents):
    two_documents.find(passage("c1", OLD, 0.9), passage("c2", OLD, 0.9))
    output = two_documents.ask(budget=None)
    assert output["trace"]["disagreements"] == [] and "may disagree" not in output["answer"]


def test_a_check_that_breaks_does_not_cost_the_answer(two_documents, monkeypatch):
    monkeypatch.setattr(Embedder, "embed_documents", staticmethod(lambda texts: 1 / 0))
    output = two_documents.ask(budget=None)
    assert "Use at least 8 characters" in output["answer"] and output["trace"]["disagreements"] is None


def test_a_slow_check_is_given_up(two_documents, monkeypatch):
    end = threading.Event()
    monkeypatch.setattr(Embedder, "embed_documents", staticmethod(lambda texts: end.wait(20)))
    trace = two_documents.ask()["trace"]
    end.set()
    assert trace["skipped_steps"] == ["disagreement_check"] and trace["disagreements"] is None


def test_an_answer_that_was_held_back_shows_no_passages_in_the_hint(two_documents, monkeypatch):
    from app.agent import graph

    monkeypatch.setattr(graph.canary, "check_answer", lambda *_: ("Held back.", [graph.canary.LEAK]))
    output = two_documents.ask(budget=None)
    assert output["trace"]["disagreements"] is None and OLD not in json.dumps(output)


# --- the study ---


def marked():
    return [json.loads(line) for line in (EVALS_DIR / "ai_grades" / "disagreements.jsonl").read_text("utf-8").splitlines()]


def test_the_marks_of_the_ai_say_that_they_are_not_from_a_person():
    assert marked() and all(row["graded_by"].startswith("AI") for row in marked())


def test_no_fact_is_in_both_halves():
    facts = {split: {row["about"] for row in marked() if row["disagree"] and row["split"] == split} for split in ("dev", "test")}
    assert facts["dev"] and facts["test"] and not facts["dev"] & facts["test"]
    assert set(QUESTIONS) == facts["dev"] | facts["test"]


def test_precision_and_recall_are_counted_for_pairs_and_facts():
    pair = {"split": "dev", "documents": ["a", "b"], "disagree": True, "about": "length", "graded_by": "AI: x"}
    data = [
        {**pair, "sentences": [OLD, NEW]},
        {**pair, "sentences": [OLD, "Passwords are 20 characters long for guests."], "about": "guests"},
        {**pair, "sentences": [OTHER, NEW.replace("15", "16")], "disagree": False, "about": None},
        {**pair, "sentences": [OLD, NEW.replace("15", "9")], "disagree": False, "about": None},
        {**pair, "sentences": [OLD, OTHER], "about": "tapes"},
    ]
    result = summary(judge_pairs(data, embed))["all steps"]
    assert (result["flags"], result["right"], result["true"]) == (3, 2, 3)
    assert result["found_facts"] == ["guests", "length"] and result["facts"] == 3
    text = disagreement_report(data, judge_pairs(data, embed), {"questions": 5, "with_hint": []}, [])
    assert "| 3 | 2 | 67% | 67% | 2 of 3 |" in text and "not from a person" in text
