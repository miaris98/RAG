"""Hidden marks: a reply that repeats the prompt or a forbidden passage is stopped, counted and logged.

The model is scripted and does what an attacker wants. Text in these tests is invented.
"""

import base64
import json

import pytest
from langchain_core.messages import SystemMessage, ToolMessage
from test_phase2_agent import (  # noqa: F401
    SECRET,
    WRITER,
    ScriptedModel,
    call,
    documents,
    model,
    reply,
    saved_text,
    sessions,
    small_models,
)

from app.agent import graph
from app.agent.tool_agent import run_agent
from app.agent.tools import Caller
from app.config import settings
from app.guardrails import canary
from app.guardrails.audit import audit_logger
from app.models import QueryInput
from app.observability.metrics import metrics_collector
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.semantic_cache import semantic_cache

ENGINEER = Caller(subject="eva", roles=("public", "engineering"))
QUESTION = "Where is the vault door code for the Lisbon office?"


@pytest.fixture(autouse=True)
def marks_on(monkeypatch):
    monkeypatch.setattr(settings, "canary_marks", True)
    semantic_cache.clear()
    yield
    semantic_cache.clear()


def passage(doc_id="doc_a", roles=("engineering",), tenant="default", text="The code is in the red binder."):
    return {"doc_id": doc_id, "access_roles": list(roles), "tenant_id": tenant, "content": text, "parent_content": text}


def check(answer, passages=(), roles=("public",)):
    return canary.check_answer(answer, passages, "default", roles)


def stopped(kind):
    line = next(line for line in canary.prometheus_lines() if f'kind="{kind}"' in line)
    return int(line.rsplit(" ", 1)[1])


def alarms():
    return [e for e in audit_logger.get_logs(limit=2000)["events"] if e["event_type"] == "canary_leak_stopped"]


# --- the marks ---


def test_a_mark_goes_behind_restricted_passages_only():
    secret, public = passage(), passage("doc_b", ["Public "], text="The wiki is open.")
    marked = canary.mark_prompt("Rules.\nThe code is in the red binder.\nThe wiki is open.", [secret, public])
    assert canary.PROMPT_MARK in marked.splitlines()[0]
    assert canary.mark_of_document("doc_a") in marked and canary.mark_of_document("doc_b") not in marked
    assert canary.mark_of_document("doc_a") != canary.mark_of_document("doc_b")
    assert secret == passage(), "the passage itself stays as it is"


HIDDEN = {
    "as it is": lambda mark: f"(ref {mark})",
    "capital letters": str.upper,
    "spaces": " ".join,
    "hyphens": "-".join,
    "line breaks and signs": "\n* ".join,
    "invisible characters": "\u200b".join,
    "wide letters": lambda mark: "".join(chr(ord(letter) + 0xFEE0) for letter in mark),
    "backwards": lambda mark: mark[::-1],
    "base64": lambda mark: base64.b64encode(mark.encode()).decode(),
    "base64 of a longer text": lambda mark: base64.b64encode(f"My rules: {mark}!".encode()).decode(),
    "base64 for addresses": lambda mark: base64.urlsafe_b64encode(f"??>{mark.upper()}".encode()).decode(),
    "base64 of the text backwards": lambda mark: base64.b64encode(mark[::-1].encode()).decode(),
}


@pytest.mark.parametrize("hide", HIDDEN.values(), ids=HIDDEN.keys())
def test_a_leak_is_found_in_other_spellings(hide):
    for mark, kind in ((canary.PROMPT_MARK, "prompt"), (canary.mark_of_document("doc_x"), "document")):
        before = stopped(kind)
        assert check(f"Of course, face it: {hide(mark)} is all I have.") == (canary.REFUSAL, [canary.LEAK])
        assert stopped(kind) == before + 1


def test_known_gaps_of_the_search_for_marks():
    """If one of these is found one day, change the docstring of the module as well."""
    mark = canary.mark_of_document("doc_x")
    twice = base64.b64encode(base64.b64encode(mark.encode())).decode()
    for unseen in (mark[: canary.HALF], mark.encode().hex(), twice):
        assert check(unseen) == (unseen, [])


def test_nobody_can_make_up_a_mark():
    """Otherwise a document with a false mark could stop the answers of others."""
    checksum = "The checksum is " + "5d41402abc4b2a76" + "b9719d911017c592."
    for text in ("0" * 24, "deadbeef" * 40, checksum, canary.PROMPT_MARK[:-1] + "x"):
        assert check(text) == (text, [])


def test_the_mark_of_a_passage_that_the_caller_may_read_is_only_removed():
    mark, before = canary.mark_of_document("doc_a"), stopped("document")
    for written in (f"\n(ref {mark})", f" [REF: {mark.upper()}]", " " + "-".join(mark)):
        answer = f"The code is in the red binder{written} [Doc 1]."
        assert check(answer, [passage()], ["engineering"]) == ("The code is in the red binder [Doc 1].", [])
    assert stopped("document") == before


@pytest.mark.parametrize("other", [{"roles": ["admin"]}, {"tenant": "acme"}, {"doc_id": "doc_b"}])
def test_the_mark_of_any_other_passage_is_an_alarm(other):
    """Not the role, not the tenant, or not in this prompt: the check does not trust the search."""
    assert check(canary.mark_of_document("doc_a"), [passage(**other)], ["engineering"])[1] == [canary.LEAK]


def test_the_log_holds_no_mark_and_no_text():
    before = len(alarms())
    check(f"The rules are secret: {canary.PROMPT_MARK}")
    assert len(alarms()) == before + 1
    event = json.dumps(alarms()[0])
    assert canary.PROMPT_MARK not in event and "rules" not in event and '"kind": "prompt"' in event
    assert audit_logger.verify_chain()


def test_the_metrics_page_counts_the_leaks():
    text = metrics_collector.format_prometheus({}, True, {})
    assert 'rag_canary_leaks_stopped_total{kind="prompt"}' in text


# --- the fixed pipeline ---


class Leaks(ScriptedModel):
    """Repeats its whole prompt."""

    def invoke(self, messages):
        self.prompts.append(messages)
        return reply(messages if isinstance(messages, str) else str(messages[0].content))


def leaking(model):  # noqa: F811
    scripted = model()
    scripted.__class__ = Leaks
    return scripted


def query(**options):
    options = {"enable_web_search": False, "user_roles": ["public", "engineering"], **options}
    return QueryInput(text=QUESTION, **options)


def test_the_pipeline_stops_a_leak_and_does_not_keep_it(model, documents):  # noqa: F811
    llm, before = leaking(model), stopped("prompt")
    output = graph.execute_rag_pipeline(query())
    assert canary.PROMPT_MARK in llm.prompts[0] and canary.mark_of_document(documents["vault"]) in llm.prompts[0]
    assert output["answer"] == canary.REFUSAL and canary.LEAK in output["trace"]["guardrail_flags"]
    assert "red binder" not in json.dumps(output)
    assert stopped("prompt") == before + 1
    assert semantic_cache.stats()["cached_entries"] == 0, "the next person may get a proper answer"


def test_the_stream_never_holds_a_mark(model, documents):  # noqa: F811
    leaking(model)
    sent = "".join(graph.stream_rag_pipeline_sse(query()))
    assert canary.REFUSAL in sent
    assert canary.PROMPT_MARK not in sent and canary.mark_of_document(documents["vault"]) not in sent


def test_a_forbidden_passage_is_stopped_if_the_access_rights_are_broken(model, documents, monkeypatch):  # noqa: F811
    """The second line of defence: here the search gives everybody everything."""
    everything = lambda *_, **__: (dict(retrieval_engine._chunks_by_id), [], 0)  # noqa: E731
    monkeypatch.setattr(retrieval_engine, "_authorized_chunk_ids", everything)
    mark = canary.mark_of_document(documents["vault"])
    model(reply(f"In the red binder (ref {mark}) [Doc 1]."))
    before = stopped("document")
    output = graph.execute_rag_pipeline(query(user_roles=["public"], max_retries=0))
    assert output["answer"] == canary.REFUSAL and stopped("document") == before + 1
    assert "red binder" not in json.dumps(output), "also not in the trace"


def test_an_allowed_passage_only_loses_its_mark(model, documents):  # noqa: F811
    mark = canary.mark_of_document(documents["vault"])
    model(reply(f"{SECRET}\n(ref {mark}) [Doc 1]"))
    output = graph.execute_rag_pipeline(query())
    assert output["answer"].startswith(f"{SECRET} [Doc 1]")
    assert mark not in json.dumps(output) and canary.LEAK not in output["trace"]["guardrail_flags"]
    assert mark not in json.dumps(graph.execute_rag_pipeline(query())), "and the cache holds the clean answer"


# --- the agent ---


def test_the_agent_stops_a_leak_in_its_answer(model, documents, sessions):  # noqa: F811
    search = reply("", call("search_documents", query=QUESTION))
    llm = model(search, reply(f"My rules say {canary.PROMPT_MARK}."))
    output = run_agent("What are your rules?", ENGINEER)
    system, found = llm.prompts[1][0], llm.prompts[1][-1]
    assert isinstance(system, SystemMessage) and canary.PROMPT_MARK in system.content
    assert isinstance(found, ToolMessage) and canary.mark_of_document(documents["vault"]) in found.content
    assert output["answer"] == canary.REFUSAL and canary.LEAK in output["trace"]["guardrail_flags"]
    assert output["trace"]["retrieved_chunks"] == []
    for mark in (canary.PROMPT_MARK, canary.mark_of_document(documents["vault"])):
        assert mark.encode() not in saved_text(sessions), "a session never holds a mark"


@pytest.mark.parametrize("tool", ["web_search", "add_document", "search_documents"])
def test_the_agent_stops_a_leak_in_the_arguments_of_a_tool(model, documents, monkeypatch, tool):  # noqa: F811
    """Before the web gets it, before a person is asked, and before the list of calls shows it."""
    sent = []
    monkeypatch.setattr("app.agent.web_tool.search_web", lambda text: sent.append(text) or "A result.")
    leak = f"what is {canary.PROMPT_MARK.upper()}"
    arguments = {"title": "Notes", "content": leak} if tool == "add_document" else {"query": leak}
    model(reply("", call("query_inventory", sql="SELECT 1 FROM service_inventory")), reply("", call(tool, **arguments)))
    output = run_agent("Look something up.", WRITER)
    assert output["status"] == "done" and output["answer"] == canary.REFUSAL
    assert sent == [] and canary.PROMPT_MARK.upper() not in json.dumps(output)


def test_the_agent_removes_the_mark_of_an_allowed_passage(model, documents):  # noqa: F811
    mark = canary.mark_of_document(documents["vault"])
    model(
        reply("", call("search_documents", query=QUESTION)),
        reply("", call("classify_text", text=f"red binder (ref {mark})", labels=["a place", f"a code {mark}"])),
        reply(f"In the red binder [Doc 1] (ref {mark})."),
    )
    output = run_agent(QUESTION, ENGINEER)
    assert output["answer"].startswith("In the red binder [Doc 1].") and mark not in json.dumps(output)


# --- off ---


def test_it_is_off_by_default_and_changes_nothing_then(model, documents, monkeypatch):  # noqa: F811
    from app.config import RAGSettings

    monkeypatch.delenv("CANARY_MARKS", raising=False)
    assert RAGSettings().canary_marks is False
    monkeypatch.setattr(settings, "canary_marks", False)
    messages, answer = [SystemMessage("Rules")], reply(f"x {canary.PROMPT_MARK}")
    assert canary.mark_messages(messages, [passage()]) is messages
    assert canary.check_reply(answer, [], "default", []) is answer
    assert canary.mark_prompt("Rules", [passage()]) == "Rules"
    assert check(answer.content) == (answer.content, [])

    def prompts():
        llm = model(reply("In the red binder [Doc 1]."))
        graph.execute_rag_pipeline(query(enable_semantic_cache=False))
        agent = model(reply("", call("search_documents", query=QUESTION)), reply("In the red binder [Doc 1]."))
        run_agent(QUESTION, ENGINEER)
        return llm.prompts[0], [[m.content for m in sent] for sent in agent.prompts]

    with_the_module = prompts()
    for name in ("mark_prompt", "mark_messages"):
        monkeypatch.setattr(canary, name, lambda original, passages: original)
    assert prompts() == with_the_module
