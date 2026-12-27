"""Specification 002, N21: old tool results leave the context of the agent, and the model can fetch them again."""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent import web_tool
from app.agent.context import read_again_tool, shorten, tokens_of
from app.agent.tool_agent import Limits, run_agent
from app.config import settings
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
LIMITS = Limits(steps=12, tokens=10**6)


def page(topic):
    """About 750 tokens."""
    return f"Page about {topic}. " + f"More about {topic}. " * 170


@pytest.fixture
def web(monkeypatch):
    monkeypatch.setattr(web_tool, "search_web", page)


def look_up(*topics):
    """The number of tokens is high enough, so the agent does not think that the server cut off the prompt."""
    return [reply("", call("web_search", query=topic), tokens=(9000, 20)) for topic in topics]


def results(messages):
    return [m.content for m in messages if isinstance(m, ToolMessage)]


def offered(options):
    return [tool["function"]["name"] for tool in options.get("tools", [])]


# --- the function ---


def conversation(steps):
    messages = [SystemMessage("rules"), HumanMessage("question")]
    for number in range(steps):
        messages += [AIMessage("", tool_calls=[call("web_search", query=f"topic {number}")])]
        messages += [ToolMessage(page(f"topic {number}"), tool_call_id=messages[-1].tool_calls[0]["id"], name="web_search")]
    return messages


def test_a_short_conversation_is_not_touched():
    messages = conversation(3)
    kept, gone = shorten(messages, 10_000)
    assert kept == messages and gone == set()


def test_the_oldest_results_go_first_and_only_as_many_as_needed():
    messages = conversation(5)
    before = json.dumps([m.content for m in messages])
    kept, gone = shorten(messages, 3000)
    assert gone == {1, 2}
    assert sum(map(tokens_of, kept)) <= 3000
    assert results(kept)[2:] == results(messages)[2:]
    assert "read_again" in results(kept)[0] and "result=1" in results(kept)[0] and "topic 0" in results(kept)[0]
    assert json.dumps([m.content for m in messages]) == before, "the saved session keeps everything"


def test_what_the_model_has_not_read_yet_always_stays():
    messages = conversation(2)
    calls = [call("web_search", query="a"), call("web_search", query="b")]
    messages += [AIMessage("", tool_calls=calls)] + [ToolMessage(page(c["id"]), tool_call_id=c["id"]) for c in calls]
    kept, gone = shorten(messages, 10)
    assert gone == {1, 2} and results(kept)[2:] == results(messages)[2:]


def test_a_removed_search_still_shows_which_passages_it_held():
    text = "[Doc 1] The handbook, section: Backups\n" + "Kept for 35 days. " * 60 + "\n\n[Doc 2] Wiki, section: Rules\n" + "x " * 200
    old = [AIMessage("", tool_calls=[call("search_documents", query="wiki")]), ToolMessage(text, tool_call_id="1")]
    kept, gone = shorten([*old, *conversation(1)[2:]], 10)
    assert gone == {1}
    assert "[Doc 1] The handbook, section: Backups" in kept[1].content and "[Doc 2] Wiki" in kept[1].content
    assert "35 days" not in kept[1].content


def test_a_short_result_stays_because_the_note_would_be_as_long():
    old = [AIMessage("", tool_calls=[call("query_inventory", sql="SELECT 1")]), ToolMessage("1 rows", tool_call_id="1")]
    assert shorten([*old, *conversation(1)[2:]], 10)[1] == set()


# --- in the agent ---


def test_a_long_run_needs_fewer_tokens_and_gives_the_same_answer(model, documents, web, monkeypatch):  # noqa: F811
    topics = ["pumps", "cables", "lamps", "doors", "roofs", "walls", "floors", "stairs"]
    script = [*look_up(*topics), reply("", call("search_documents", query="wiki backups"), tokens=(9000, 20))]
    script.append(reply("35 days [Doc 1].", tokens=(9000, 20)))
    sent, answers = [], []
    for limit in (10**6, 3000):
        monkeypatch.setattr(settings, "agent_context_tokens", limit)
        llm = model(*script)
        result = run_agent(QUESTION, READER, limits=LIMITS)
        answers.append((result["answer"], result["agent"]["stop_reason"], result["agent"]["tool_calls"]))
        sent.append([sum(map(tokens_of, prompt)) for prompt in llm.prompts])
    assert answers[0] == answers[1] and "35 days" in answers[0][0]
    assert max(sent[1]) <= 3000 < max(sent[0])
    assert sum(sent[1]) < 0.65 * sum(sent[0]), f"{sum(sent[0])} tokens before, {sum(sent[1])} after"


def test_the_model_can_fetch_a_removed_result_again(model, documents, web, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "agent_context_tokens", 2000)
    llm = model(
        *look_up("pumps", "cables", "lamps"), reply("", call("read_again", result=1)), reply("It is about pumps.")
    )
    run_agent("What does the page about pumps say?", READER, limits=LIMITS)
    assert page("pumps") not in results(llm.prompts[3])
    assert results(llm.prompts[4])[-1] == page("pumps")


def test_the_tool_is_offered_only_if_something_was_removed(model, documents, web, monkeypatch):  # noqa: F811
    """So a normal question sees exactly the same tools as before."""
    monkeypatch.setattr(settings, "agent_context_tokens", 2000)
    llm = model(*look_up("pumps", "cables", "lamps"), reply("Done."))
    run_agent(QUESTION, READER, limits=LIMITS)
    assert ["read_again" in offered(options) for options in llm.options] == [False, False, False, True]


@pytest.mark.parametrize("number", [0, 2, 9])
def test_only_a_removed_result_can_be_fetched(model, documents, web, monkeypatch, number):  # noqa: F811
    monkeypatch.setattr(settings, "agent_context_tokens", 1800)
    llm = model(*look_up("pumps", "cables"), reply("", call("read_again", result=number)), reply("Done."))
    result = run_agent(QUESTION, READER, limits=LIMITS)
    assert result["agent"]["tool_calls"][-1]["status"] == "error"
    assert page("pumps") not in results(llm.prompts[-1])[-1]


def test_a_repeated_call_is_told_how_to_get_the_removed_result(model, documents, web, monkeypatch):  # noqa: F811
    """'Use its result above' would be wrong, because it is not there any more."""
    monkeypatch.setattr(settings, "agent_context_tokens", 2000)
    llm = model(*look_up("pumps", "cables", "lamps", "pumps"), reply("Done."))
    run_agent(QUESTION, READER, limits=LIMITS)
    assert "read_again" in results(llm.prompts[4])[-1] and "result=1" in results(llm.prompts[4])[-1]


def test_reading_again_and_again_is_a_circle(model, documents, web, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "agent_context_tokens", 1000)
    again = [reply("", call("read_again", result=number)) for number in (1, 2)]
    model(*look_up("pumps", "cables", "lamps"), *again, reply("Done."))
    assert run_agent(QUESTION, READER, limits=LIMITS)["agent"]["stop_reason"] == "going_in_circles"


def test_reading_again_is_no_evidence_and_nothing_new():
    messages = conversation(2)
    tool = read_again_tool(messages, {1})["read_again"]
    result = tool.run(tool.arguments(result=1), READER, [])
    assert result.text == results(messages)[0] and not result.evidence and not result.new
