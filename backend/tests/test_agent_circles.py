"""Specification 002, N23: an agent that goes in circles is stopped, and must answer from what it has."""

import pytest

from app.agent import tool_agent
from app.agent.tool_agent import run_agent
from test_phase2_agent import (  # noqa: F401
    READER,
    call,
    documents,
    model,
    reply,
    sessions,
    small_models,
)

QUESTION = "How long are backups of the wiki kept?"


def search(query):
    return reply("", call("search_documents", query=query))


def test_an_agent_that_repeats_itself_is_stopped_after_the_second_time(model, documents):  # noqa: F811
    llm = model(*[search("wiki backups")] * 3, reply("They are kept for 35 days [Doc 1]."), reply("never asked"))
    result = run_agent(QUESTION, READER)
    assert ["tools" in options for options in llm.options] == [True, True, True, False]
    assert result["agent"]["stop_reason"] == "going_in_circles"
    assert "35 days" in result["answer"], "what it found before is not lost"


def test_two_searches_that_find_only_known_passages_are_a_circle_too(model, documents):  # noqa: F811
    llm = model(*[search(f"backups of the wiki {word}") for word in ("now", "today", "soon")], reply("35 days [Doc 1]."))
    result = run_agent(QUESTION, READER)
    assert len(llm.prompts) == 4 and result["agent"]["stop_reason"] == "going_in_circles"


def test_two_calls_that_change_places_are_a_circle_too(model, documents):  # noqa: F811
    first, second = "backups of the wiki", "monthly test by the platform team"
    llm = model(*[search(query) for query in (first, second, first)], reply("35 days [Doc 1]."))
    result = run_agent(QUESTION, READER)
    assert len(llm.prompts) == 4 and result["agent"]["stop_reason"] == "going_in_circles"


def test_a_call_that_brings_something_new_starts_the_count_again(model, documents):  # noqa: F811
    """In the saved runs, searching again brought the first evidence for 6 of 48 questions."""
    llm = model(
        search("quarterly parking rules"),
        reply("", call("classify_text", text="wiki backup rule", labels=["storage", "network"])),
        search("office plants"),
        search("wiki backups"),
        reply("They are kept for 35 days [Doc 1]."),
    )
    result = run_agent(QUESTION, READER)
    assert len(llm.prompts) == 5 and result["agent"]["stop_reason"] == "answered"


def test_calls_that_always_fail_are_a_circle(model, documents):  # noqa: F811
    llm = model(*[reply("", call("make_coffee", cups=n)) for n in range(2)], reply("I cannot find it."), reply("never asked"))
    result = run_agent(QUESTION, READER)
    assert len(llm.prompts) == 3 and result["agent"]["stop_reason"] == "no_evidence"


def test_database_queries_without_rows_are_a_circle(model, documents):  # noqa: F811
    query = "SELECT * FROM service_inventory WHERE service_name = 'none{}'"
    llm = model(*[reply("", call("query_inventory", sql=query.format(n))) for n in range(2)], reply("There is no such service."))
    result = run_agent("Which region runs the service none?", READER)
    assert len(llm.prompts) == 3 and result["agent"]["stop_reason"] == "going_in_circles"


def test_without_an_answer_the_user_reads_why(model, documents):  # noqa: F811
    model(*[search("wiki backups")] * 3, reply(""))
    result = run_agent(QUESTION, READER)
    assert tool_agent.STOPPED["going_in_circles"] in result["answer"]


def test_each_question_of_a_session_starts_the_count_again(model, documents):  # noqa: F811
    model(*[search("wiki backups")] * 3, reply("They are kept for 35 days [Doc 1]."))
    session = run_agent(QUESTION, READER)["session_id"]
    llm = model(search("wiki backups test"), reply("Every month [Doc 1]."))
    result = run_agent("How often are they tested?", READER, session_id=session)
    assert len(llm.prompts) == 2 and result["agent"]["stop_reason"] == "answered"
