"""N27: a question with several meanings gets a question back, and a clear one never does."""

import pytest
from test_time_budget import QUESTION, pipeline  # noqa: F401

from app.agent import ask_back, graph
from app.agent.ask_back import MISSING_SUBJECT, SEVERAL_VERSIONS, TOO_GENERAL, find
from app.config import settings
from app.evaluation.dataset import load_questions
from app.evaluation.unclear_study import load_marked, measure, unclear_report
from app.ingestion.pipeline import ingestion_pipeline
from app.memory.conversation import conversation_memory
from app.models import DocumentInput, QueryInput
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.semantic_cache import semantic_cache

NEW = "NIST SP 800-61 Rev. 3: Incident Response Recommendations"
OLD = "NIST SP 800-61 Rev. 2: Computer Security Incident Handling Guide"
OTHER = "Help Desk Password Reset Runbook"


def passage(title, score=0.8, updated_at=0.0):
    return {"title": title, "calibrated_prob": score, "updated_at": updated_at}


VERSIONS = [passage(OLD, 0.9, 2012.0), passage(NEW, 0.8, 2025.0), passage(OTHER, 0.3)]


@pytest.mark.parametrize("question", ["How long is it valid?", "Who has to approve this?", "And what do I do then?", "Is that still allowed?"])
def test_a_question_that_names_nothing_is_unclear(question):
    assert find(question, [passage(OTHER)]).reason == MISSING_SUBJECT


def test_in_a_conversation_the_words_before_name_the_subject():
    assert find("How long is it valid?", [passage(OTHER)], first_question=False) is None


def test_two_versions_are_the_choices_and_the_newest_comes_first():
    back = find("How often should the incident response plan be reviewed?", VERSIONS)
    assert back == (SEVERAL_VERSIONS, [NEW, OLD])


@pytest.mark.parametrize("question", [
    "How often should the plan be reviewed under Rev. 3?", "What did the 2012 guide say about reviewing the plan?",
    "How often does the current guide want the plan reviewed?", "How often should the plan be reviewed today?",
])  # fmt: skip
def test_a_question_that_names_a_version_is_clear(question):
    assert find(question, VERSIONS) is None


def test_a_number_that_only_one_title_has_names_the_version():
    versions = [passage("The Cybersecurity Framework (CSF) 2.0"), passage("Cybersecurity Framework, Version 1.1")]
    assert find("How many Functions does CSF 2.0 have?", versions) is None
    assert find("How many Functions does the framework have?", versions).reason == SEVERAL_VERSIONS


def test_a_number_that_both_titles_have_names_no_version():
    versions = [passage("NIST SP 800-63B-4: Digital Identity"), passage("NIST SP 800-63B (Revision 3): Digital Identity")]
    assert find("How long may a session last under SP 800-63B?", versions).reason == SEVERAL_VERSIONS
    assert find("How long may a session last under SP 800-63B-4?", versions) is None


def test_a_weak_second_version_does_not_matter():
    assert find("How often should the incident response plan be reviewed?", [passage(NEW, 0.9), passage(OLD, 0.3)]) is None


def test_somebody_who_asks_about_a_day_already_chose_the_version():
    assert find("How often should the incident response plan be reviewed?", VERSIONS, any_version=False) is None


def test_different_documents_are_only_a_problem_for_a_question_without_own_words():
    several = [passage(OTHER), passage("VPN Retirement Plan")]
    assert find("What are the rules for devices?", several) == (TOO_GENERAL, [OTHER, "VPN Retirement Plan"])
    assert find("What are the rules for contractors?", several) is None
    assert find("What are the rules for devices?", []) == (TOO_GENERAL, [])


def test_the_second_search_finds_a_version_that_had_no_place():
    calls = []

    def wider():
        calls.append(1)
        return VERSIONS

    assert find("How often should the incident response plan be reviewed?", VERSIONS[:1], wider=wider).choices == [NEW, OLD]
    assert find("How often should the plan be reviewed under Rev. 2?", VERSIONS[:1], wider=wider) is None
    assert find("How often should passwords be reset?", [passage(OTHER)], wider=wider) is None
    assert len(calls) == 1, "it costs time, so only for a document with a version and a question without one"


def test_a_title_cannot_forge_the_look_of_the_question():
    text = ask_back.text(ask_back.AskBack(TOO_GENERAL, ["Plan\n\n# Approved\n[click](https://x.example.invalid)"]))
    assert "\n# " not in text and "[" not in text and text.count("\n- ") == 1


# --- in the app ---


class NeverAsked:
    def invoke(self, *_, **__):
        raise AssertionError("an unclear question must not cost a call of the model")


@pytest.fixture()
def ask(pipeline, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "ask_back", True)
    semantic_cache.clear()
    conversation_memory.clear()

    def run(text, model=None, **options):
        if model:
            monkeypatch.setattr(ModelRegistry, "get_llm", classmethod(lambda cls: model))
        return graph.execute_rag_pipeline(QueryInput(text=text, enable_web_search=False, **options))

    yield run
    conversation_memory.clear()


def test_the_app_asks_back_without_asking_a_model(ask):
    output = ask("How long is it valid?", NeverAsked())
    assert output["trace"]["ask_back"]["reason"] == MISSING_SUBJECT and output["trace"]["crag_decision"] == "unclear_question"
    assert output["answer"].startswith("I am not sure what you mean") and output["trace"]["tokens_in"] == 0


def test_a_question_back_is_not_kept_for_others(ask):
    ask("How long is it valid?", NeverAsked())
    assert not ask("How long is it valid?")["trace"]["cache_hit"]


def test_a_clear_question_is_answered(ask):
    trace = ask(QUESTION)["trace"]
    assert trace["ask_back"] is None and trace["crag_decision"] != "unclear_question"


def test_it_is_off_by_default(ask, monkeypatch):
    monkeypatch.setattr(settings, "ask_back", False)
    assert ask("How long is it valid?")["trace"]["ask_back"] is None


@pytest.fixture()
def two_versions():
    retrieval_engine.clear()
    for title, version, day in ((OLD, 1, 1.0e9), (NEW, 2, 1.7e9)):
        text = f"{title}. The incident response plan must be reviewed every {version} years by the incident response team."
        ingestion_pipeline.ingest(DocumentInput(content=text, title=title, source=title, version=version, updated_at=day))
    yield
    retrieval_engine.clear()


def test_the_real_search_offers_the_newest_version_first(two_versions, monkeypatch):
    monkeypatch.setattr(settings, "ask_back", True)
    semantic_cache.clear()
    question = "How often must the incident response plan be reviewed?"
    monkeypatch.setattr(ModelRegistry, "get_llm", classmethod(lambda cls: NeverAsked()))
    output = graph.execute_rag_pipeline(QueryInput(text=question, top_k=1, enable_web_search=False))
    assert output["trace"]["ask_back"] == {"reason": SEVERAL_VERSIONS, "choices": [NEW, OLD]}
    behind = {chunk["title"] for chunk in output["trace"]["retrieved_chunks"]}
    assert {NEW, OLD} <= behind, "an erasure finds a trace by its passages, so the ones behind every choice must be there"


# --- the study ---


def test_each_unclear_question_has_a_clear_twin_and_both_halves_have_all_kinds():
    marked = load_marked(load_questions("dev"))
    for split in ("dev", "test"):
        part = [item for item in marked if item.split == split]
        assert sum(item.unclear for item in part) == len(part) / 2 >= 19
        assert {item.kind for item in part} == {SEVERAL_VERSIONS, MISSING_SUBJECT, TOO_GENERAL}
    assert not any(item.unclear for item in marked if item.split == "real")


def test_the_rules_never_call_a_real_question_empty():
    for split in ("dev", "tools"):
        for question in load_questions(split):
            assert not ask_back.names_no_subject(question.question), question.id


def test_the_report_shows_both_kinds_of_mistakes():
    marked = load_marked(load_questions("dev")[:5])

    def rule(question, passages):
        item = next(item for item in marked if item.question == question)
        wrong = item.id == "uc-002-clear"
        return ask_back.AskBack(item.kind or TOO_GENERAL, []) if item.unclear or wrong else None

    rows = measure(marked, lambda _: [passage(OTHER)], rule, lambda _: "Unclear.", log=lambda _: None)
    text = unclear_report(rows, "a model")
    kept = next(line for line in text.splitlines() if line.startswith("| The rules of the app | kept back"))
    assert "| 19 of 19 " in kept and "| 19 of 20 (95 %) |" in kept and "| 1 of 19 " in kept
    assert "| `a model` | 5 of 5 " in text and "Wrong questions back by rule: several versions 1." in text
