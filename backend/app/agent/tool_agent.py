"""An agent in which the language model chooses the tools. The fixed pipeline in graph.py stays the default.

    call_model -> use_tools -> call_model ... -> finish
         |            ^
         +-> ask_person (pauses until a person approves or declines a change)

The caller's tenant and roles travel next to the graph as run-time context. They are in no prompt and in no
tool argument, and LangGraph does not save them, so they are checked again whenever a session continues.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Annotated, Any, Dict, List, Optional, Set, Tuple, TypedDict
from weakref import WeakValueDictionary

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from app.agent import user_memory
from app.agent.context import read_again_tool, shorten
from app.agent.graph import _record_observability_and_audit, remove_unknown_links
from app.agent.nodes import (
    _build_extractive_fallback_answer,
    _format_citations_bibliography,
    own_words,
    verify_faithfulness_self_rag,
)
from app.agent.sessions import Change, agent_sessions, person_key
from app.agent.tools import WRITING_TOOLS, Caller, Tool, ToolError, any_restricted, available_tools, shown
from app.config import settings
from app.data.erasure import erase_document
from app.guardrails import canary, spotlight
from app.guardrails.audit import audit_logger
from app.guardrails.security import guardrails
from app.models import PipelineTrace, QueryInput
from app.observability import otel
from app.observability.cost import cost_for_trace
from app.observability.metrics import llm_circuit_breaker
from app.prompts import in_use, prompt
from app.resilience import BulkheadRejectedError, bulkhead_registry, chaos_controller, retry_with_backoff
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.hybrid import retrieval_engine

AGENT_NAME = "tool_agent"  # in the traces
MAX_REPLY_TOKENS = 700
MAX_CALLS_PER_REPLY = 4
EARLIER_MESSAGES = 6
# In the saved runs, one step without anything new was often followed by a useful one, but two in a row never were.
MAX_IDLE_STEPS = 2
WRITES = {tool.name for tool in WRITING_TOOLS}
now = time.perf_counter

NO_EVIDENCE = "The documents do not contain verified information that answers this question."
STOPPED = {
    "step_limit": "I stopped at the step limit before I had an answer.",
    "model_busy": "The language model is busy right now. Please ask again in a moment.",
    "going_in_circles": "I stopped because my last steps brought nothing new.",
    "time_limit": "I stopped at the time limit before I had an answer.",
    "token_limit": "I stopped at the token limit before I had an answer.",
    "context_too_small": (
        "The model server cut off the start of my instructions, so I cannot give a reliable answer. "
        "Start it with a larger context, for example OLLAMA_CONTEXT_LENGTH=8192."
    ),
}


class SessionNotFound(LookupError):
    """There is no such session for this caller. It does not say if somebody else has one."""


class DocumentErased(RuntimeError):
    """A document that the session had read was erased by somebody else while the agent was working."""


class ForeignAction(ToolError):
    """Text from the internet could have chosen this action."""


class ApprovalExpired(RuntimeError):
    """The session does not wait for this approval (any more)."""


@dataclass(frozen=True)
class Limits:
    """For one question. The time that a person needs for an approval does not count."""

    steps: int = field(default_factory=lambda: settings.agent_max_steps)
    seconds: float = field(default_factory=lambda: settings.agent_max_seconds)
    tokens: int = field(default_factory=lambda: settings.agent_max_tokens)


@dataclass(frozen=True)
class RunContext:
    caller: Caller
    limits: Limits
    allow_web: bool
    thread_id: str

    @property
    def tools(self) -> Dict[str, Tool]:
        return available_tools(self.caller, self.allow_web)


class AgentState(TypedDict, total=False):
    messages: Annotated[List[AnyMessage], add_messages]
    roles: List[str]  # the roles that the session has used so far
    allow_web: bool
    read_restricted: bool  # stays true, because later questions see the earlier answers
    read_web: bool  # the same for text from the internet
    # The rest starts again with each question.
    question: str
    question_id: str
    known_facts: List[Dict[str, Any]]  # about the user, from earlier sessions
    passages: List[Dict[str, Any]]
    tool_calls: List[Dict[str, Any]]
    approvals: Dict[str, str]  # the text that a person approved, by the id of the call
    reminded: bool
    steps: int
    idle_steps: int  # in a row, without anything that the model did not know before
    tokens_in: int
    tokens_out: int
    uncounted_calls: int  # replies without token numbers, and calls that broke off
    model_seconds: float
    tool_seconds: float
    flags: List[str]
    stop_reason: str
    erased: bool
    output: Dict[str, Any]


# --- nodes ---


def _this_question(state: AgentState) -> int:
    return next(i for i, message in enumerate(state["messages"]) if message.id == state["question_id"])


def _prompt(state: AgentState) -> Tuple[List[AnyMessage], Set[int]]:
    """The rules, the earlier questions and answers without their passages, and this question with its tool results.

    If that is too long, the oldest results are left out. Their numbers come second.
    """
    messages, start = state["messages"], _this_question(state)
    earlier: List[AnyMessage] = []
    for message in messages[:start]:
        if isinstance(message, HumanMessage) or (isinstance(message, AIMessage) and message.content and not message.tool_calls):
            # [Doc 1] of an earlier answer is not [Doc 1] of this one.
            earlier.append(type(message)(content=re.sub(r"\s*\[Doc[^\]]*\]", "", str(message.content))))
    rules = prompt("agent_rules").text
    if state.get("known_facts"):
        rules += "\n\n" + prompt("agent_memory").fill(facts=user_memory.as_text(state["known_facts"]))
    sent = [SystemMessage(rules), *earlier[-EARLIER_MESSAGES:], *messages[start:]]
    if state["reminded"] and not state["tool_calls"]:
        sent.append(HumanMessage(prompt("agent_reminder").text))
    return shorten(sent, settings.agent_context_tokens)


def _tools(state: AgentState, context: RunContext, gone: Set[int]) -> Dict[str, Tool]:
    return {
        **context.tools,
        **user_memory.remember_tool(agent_sessions, context.caller, state["question"], context.thread_id),
        **read_again_tool(state["messages"][_this_question(state):], gone),
    }


def _ask_model(messages: List[AnyMessage], tools: List[Dict[str, Any]], seconds: float, conversation: str) -> AIMessage:
    started = now()

    def attempt() -> AIMessage:
        left = seconds - (now() - started)
        if left <= 0:
            raise TimeoutError("no time left for another attempt")
        with bulkhead_registry.get("ollama_llm").slot(min(settings.llm_wait_seconds, left)):
            left = seconds - (now() - started)
            chaos_controller.maybe_inject("ollama")
            options: Dict[str, Any] = {
                "timeout": left,
                # Not as a normal option: LangChain would rename it, and Ollama ignores the new name without an error.
                "extra_body": {"max_tokens": MAX_REPLY_TOKENS},
            }
            if tools:
                options["tools"] = tools
            return ModelRegistry.get_llm().bind(**options).invoke(messages)

    with otel.chat(prompt("agent_rules"), conversation):
        reply = retry_with_backoff(
            attempt, max_attempts=2, base_delay_sec=0.01, jitter_ratio=0.1, circuit_breaker=llm_circuit_breaker
        )
        otel.note_reply(reply)
        return reply


def call_model(state: AgentState, runtime: Runtime[RunContext]) -> Dict[str, Any]:
    limits = runtime.context.limits
    remaining = limits.seconds - state["model_seconds"] - state["tool_seconds"]
    if remaining <= 0:
        return {"stop_reason": "time_limit"}
    if state["tokens_in"] + state["tokens_out"] >= limits.tokens:
        return {"stop_reason": "token_limit"}

    started = now()
    # After a deletion the model can only report it: every further step would save the deleted text again.
    circles = state.get("idle_steps", 0) >= MAX_IDLE_STEPS
    last_step = state["erased"] or circles or state["steps"] + 1 >= limits.steps
    messages, gone = _prompt(state)
    if last_step:
        messages.append(HumanMessage(prompt("agent_last_step").text))
    tools = [] if last_step else [tool.schema() for tool in _tools(state, runtime.context, gone).values()]
    try:
        passages, caller = shown(state["passages"]), runtime.context.caller
        marked = spotlight.mark_messages(canary.mark_messages(messages, passages))
        reply = spotlight.clean_message(_ask_model(marked, tools, remaining, runtime.context.thread_id))
        reply = canary.check_reply(reply, passages, caller.tenant_id, caller.roles)
    except Exception as error:  # any other problem with the server ends in the same way for the user
        busy = isinstance(error, BulkheadRejectedError)
        print(f"[tool_agent] the language model {'is busy' if busy else f'failed: {error}'}")
        return {
            "stop_reason": "model_busy" if busy else "model_failed",
            "model_seconds": state["model_seconds"] + now() - started,
            "uncounted_calls": state.get("uncounted_calls", 0) + (not busy),
        }

    characters = sum(len(str(m.content)) + len(str(getattr(m, "tool_calls", ""))) for m in messages) + len(json.dumps(tools))
    usage = reply.usage_metadata or {}
    tokens_in = usage.get("input_tokens") or characters // 4
    update: Dict[str, Any] = {
        "steps": state["steps"] + 1,
        "tokens_in": state["tokens_in"] + tokens_in,
        "tokens_out": state["tokens_out"] + (usage.get("output_tokens") or len(str(reply.content)) // 4),
        "model_seconds": state["model_seconds"] + now() - started,
    }
    if not usage.get("input_tokens") or usage.get("output_tokens") is None:
        update["uncounted_calls"] = state.get("uncounted_calls", 0) + 1
    if (reply.response_metadata or {}).get("finish_reason") == "length":
        update["flags"] = [*state["flags"], "reply_was_cut"]
    if tokens_in < characters / 12:  # English has about 4 characters per token, so most of the prompt is missing
        return {**update, "stop_reason": "context_too_small"}
    if last_step:
        reason = "answered" if state["erased"] else "going_in_circles" if circles else "step_limit"
        return {**update, "messages": [AIMessage(content=reply.content)], "stop_reason": reason}
    if not (reply.tool_calls or reply.invalid_tool_calls or state["tool_calls"] or state["reminded"]):
        return {**update, "reminded": True}
    # The model also sends ids. An approval belongs to an id, so a repeated one could use an old approval again.
    calls = [{**c, "id": f"call_{uuid.uuid4().hex}"} for c in reply.tool_calls]
    broken = [
        {"name": c.get("name") or "unknown", "args": {}, "id": f"call_{uuid.uuid4().hex}"} for c in reply.invalid_tool_calls
    ]
    return {**update, "messages": [AIMessage(content=reply.content, tool_calls=calls + broken)]}


def after_model(state: AgentState, runtime: Runtime[RunContext]) -> str:
    if state["stop_reason"]:
        return "finish"
    reply = state["messages"][-1]
    if not isinstance(reply, AIMessage):
        return "call_model"  # the model answered from memory and gets one reminder
    if _change(reply, runtime.context) is not None:
        return "ask_person"
    return "use_tools" if reply.tool_calls else "finish"


def _change(reply: AIMessage, context: RunContext) -> Optional[Dict[str, Any]]:
    """The first call that would change something. A person approves one action at a time."""
    tools = context.tools
    return next((c for c in reply.tool_calls if c["name"] in tools and tools[c["name"]].writes), None)


def _action(tool: Tool, arguments: Any, state: AgentState, context: RunContext) -> str:
    """What the person has to approve. An action that a web page could have chosen is an error, and nobody is asked."""
    if state.get("read_web"):
        reason = tool.foreign(arguments, state["passages"], [str(m.content) for m in state["messages"] if isinstance(m, HumanMessage)])
        if reason:
            raise ForeignAction(reason)
    return tool.preview(arguments, context.caller, state["passages"])


def ask_person(state: AgentState, runtime: Runtime[RunContext]) -> Dict[str, Any]:
    """Runs again from its first line after the pause, so nothing before `interrupt` may change anything."""
    context = runtime.context
    call = _change(state["messages"][-1], context)
    if call is None:
        return {}
    tool = context.tools[call["name"]]
    try:
        action = _action(tool, tool.arguments(**call["args"]), state, context)
    except ValueError:
        return {}  # nothing to approve; use_tools tells the model what is wrong
    # After the pause, `action` is written anew. What counts is the text that the person saw.
    seen = interrupt({"id": call["id"], "tool": tool.name, "action": action})["approved_text"]
    approved = bool(seen)
    # Nothing can be erased from the audit log, so it gets only the first line, without the text of a new document
    what = (seen or action).splitlines()[0]
    audit_logger.log_event(
        event_type="agent_approval",
        actor_tenant=context.caller.tenant_id,
        actor_roles=list(context.caller.roles),
        summary=f"{context.caller.subject} {'approved' if approved else 'declined'}: {what[:200]}",
        metadata={"tool": tool.name, "approved": approved},
    )
    return {"approvals": {**state["approvals"], call["id"]: seen}}


def _explain(error: ValueError) -> str:
    if isinstance(error, ValidationError):
        return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in error.errors())
    return str(error)


def _remember_documents(thread_id: str, passages: List[Dict[str, Any]]) -> None:
    """Notes what the session has read, so that erasing one of these documents deletes the session."""
    doc_ids = {p["doc_id"] for p in passages}
    agent_sessions.remember_documents(thread_id, doc_ids)
    if not doc_ids <= {document["doc_id"] for document in retrieval_engine.list_documents()}:
        agent_sessions.delete(thread_id)  # one was erased between the search and this note


def use_tools(state: AgentState, runtime: Runtime[RunContext]) -> Dict[str, Any]:
    started = now()
    context = runtime.context
    reply = state["messages"][-1]
    _, gone = _prompt({**state, "messages": state["messages"][:-1]})  # what the model did not see when it wrote the reply
    tools = _tools(state, context, gone)
    change = _change(reply, context)
    passages, log, answers = state["passages"], list(state["tool_calls"]), []
    erased, restricted = state["erased"], state.get("read_restricted", False)
    anything_new, read_web, flags = False, state.get("read_web", False), list(state["flags"])

    for number, call in enumerate(reply.tool_calls):
        entry = {"tool": call["name"], "arguments": call["args"], "status": "error", "evidence": False}
        same = [n for n, e in enumerate(log, start=1) if (e["tool"], e["arguments"]) == (call["name"], call["args"])]
        try:
            if call["name"] not in tools:
                raise ToolError(f"There is no tool '{call['name']}'. You can use: {', '.join(tools)}.")
            if number >= MAX_CALLS_PER_REPLY:
                raise ToolError(f"Only {MAX_CALLS_PER_REPLY} tool calls at a time.")
            if same and same[0] in gone:
                raise ToolError(f"You already made this call. Call read_again with result={same[0]} to see its result.")
            if same and call["name"] != "read_again":
                raise ToolError("You already made this call. Use its result above, or try something else.")
            tool = tools[call["name"]]
            arguments = tool.arguments(**call["args"])
            if tool.sends_out and restricted:
                raise ToolError(
                    "You have read a document that is not public, so nothing may be sent to the internet any more. "
                    "Answer from what you have."
                )
            if tool.writes:
                if call is not change:
                    raise ToolError("Only one change at a time. Ask for this one again later.")
                action = _action(tool, arguments, {**state, "passages": passages}, context)  # says why nobody was asked
                approved = state["approvals"].get(call["id"])
                if approved == "":
                    entry.update(status="declined", evidence=True)
                    raise ToolError("The person declined this action. Do not try it again.")
                if approved != action:
                    raise ToolError("Nobody approved exactly this action. Ask for it again, alone.")
            begun = [partial(agent_sessions.note_change, call["id"], context.thread_id, tool.name)] if tool.writes else []
            with otel.span(
                "execute_tool",
                tool.name,
                gen_ai__tool__name=tool.name,
                gen_ai__tool__type="function",
                gen_ai__agent__name=AGENT_NAME,
                gen_ai__conversation__id=context.thread_id,
            ):
                result = tool.run(arguments, context.caller, passages, *begun)
            if tool.writes:
                agent_sessions.change_is_done(call["id"])
            text, anything_new = result.text, anything_new or result.new
            read_web = read_web or (tool.sends_out and result.evidence)  # counts from the next step on: this one was written before
            entry.update(status="ok", evidence=result.evidence, result=result.summary or text)
            if result.passages is not None:
                passages = result.passages
                restricted = restricted or any_restricted(passages)
                _remember_documents(context.thread_id, passages)
            erased = erased or bool(result.erased_document)
            if result.added_document:  # the session holds its text, because the model wrote it
                agent_sessions.remember_documents(context.thread_id, [result.added_document])
        except ValueError as error:
            text = entry["result"] = _explain(error)
            if isinstance(error, ForeignAction):
                flags.append("action_from_the_web_refused")
        except Exception as error:
            print(f"[tool_agent] {call['name']} failed: {error}")
            text = entry["result"] = "The tool failed. Try something else."
        log.append(entry)
        answers.append(ToolMessage(content=text, tool_call_id=call["id"], name=call["name"]))

    return {
        "messages": answers,
        "passages": passages,
        "tool_calls": log,
        "erased": erased,
        "read_restricted": restricted,
        "read_web": read_web,
        "flags": flags,
        "idle_steps": 0 if anything_new else state.get("idle_steps", 0) + 1,
        "tool_seconds": state["tool_seconds"] + now() - started,
    }


def _keep_real_citations(text: str, count: int) -> str:
    def check(match: re.Match) -> str:
        numbers = [n for n in map(int, re.findall(r"\d+", match.group())) if 1 <= n <= count]
        return "".join(f"[Doc {n}]" for n in numbers)

    return re.sub(r"\[Docs?\s*\d+(?:\s*(?:,|and)\s*(?:Docs?\s*)?\d+)*\]", check, text)


def _tools_id(tools: Dict[str, Tool]) -> str:
    """The model reads the descriptions of the tools as well, and they depend on the roles of the caller."""
    return hashlib.sha256(json.dumps([tool.schema() for tool in tools.values()]).encode("utf-8")).hexdigest()[:8]


def finish(state: AgentState, runtime: Runtime[RunContext]) -> Dict[str, Any]:
    """Checks the answer and puts it into the same form as the output of the fixed pipeline."""
    stop_reason, flags = state["stop_reason"], list(state["flags"])
    passages, last = state["passages"], state["messages"][-1]
    passages, flags = canary.after_reply(last, passages, flags)
    text = own_words(str(last.content)).strip() if isinstance(last, AIMessage) and not last.tool_calls else ""
    changed = [e["result"] for e in state["tool_calls"] if e["tool"] in WRITES and e["status"] == "ok"]
    if changed and not text:  # the person must know it, or they would approve the same change again
        text = " ".join(changed)
    elif stop_reason == "model_failed":
        if not passages:
            search = runtime.context.tools["search_documents"]
            passages = search.run(search.arguments(query=state["question"][:300]), runtime.context.caller, []).passages
            _remember_documents(runtime.context.thread_id, passages)
        text = _build_extractive_fallback_answer(state["question"], shown(passages), "")
    elif stop_reason in STOPPED and not text:
        text = STOPPED[stop_reason]
    elif not any(entry["evidence"] for entry in state["tool_calls"]):
        text, stop_reason = NO_EVIDENCE, "no_evidence"
        if remembered := [e["result"] for e in state["tool_calls"] if (e["tool"], e["status"]) == ("remember", "ok")]:
            text, stop_reason = " ".join(remembered), "answered"  # there was no other question, or nothing backs its answer
    if state["erased"] and not text:
        text = str(last.content) if isinstance(last, ToolMessage) else "The document was deleted."
    checked = _keep_real_citations(text, len(shown(passages)))
    if checked != text and len(re.findall(r"\[Doc", checked)) < len(re.findall(r"\[Doc", text)):
        flags.append("unknown_citation")
    caller = runtime.context.caller
    web_texts = [str(m.content) for m in state["messages"] if isinstance(m, ToolMessage) and m.name == "web_search"]
    sources = (shown(passages), web_texts, caller.tenant_id, caller.roles)
    checked, link_flags = remove_unknown_links(checked, *sources)

    verified = verify_faithfulness_self_rag(
        {"query": state["question"], "draft_answer": checked, "relevant_chunks": shown(passages), "max_retries": 0}
    )
    # The pipeline lists every passage as a source if the answer cites none. That would back up an invented answer.
    citations = [c for c in verified["citations"] if c["ref_id"] in checked]
    if shown(passages) and not citations and "do not contain" not in checked:
        flags.append("no_citation")
    bibliography, quote_flags = remove_unknown_links(_format_citations_bibliography(citations), *sources)
    flags += link_flags + quote_flags
    tools_used = list(dict.fromkeys(entry["tool"] for entry in state["tool_calls"] if entry["status"] == "ok"))
    known = state.get("known_facts") or []
    used = ("agent_rules", "agent_reminder", "agent_last_step", *(["agent_memory"] if known else []))
    trace = PipelineTrace(
        original_query=state["question"],
        query_route="tool_agent",
        prompts={**in_use(*used), "tools": _tools_id(runtime.context.tools)},
        tenant_id=runtime.context.caller.tenant_id,
        user_roles=list(runtime.context.caller.roles),
        guardrail_flags=flags,
        candidates_retrieved_count=len(passages),
        relevant_chunks_count=len(shown(passages)),
        crag_decision="agent",
        self_rag_verdict=verified["self_rag_verdict"],
        faithfulness_score=verified["faithfulness_score"],
        citation_count=len(citations),
        citations=citations,
        retrieved_chunks=passages,
        web_search_triggered="web_search" in tools_used,
        stage_latencies_ms={
            "agent_model_ms": round(state["model_seconds"] * 1000, 2),
            "agent_tools_ms": round(state["tool_seconds"] * 1000, 2),
        },
        total_latency_ms=round((state["model_seconds"] + state["tool_seconds"]) * 1000, 2),
        tokens_in=state["tokens_in"],
        tokens_out=state["tokens_out"],
        **cost_for_trace(state["tokens_in"], state["tokens_out"], state.get("uncounted_calls", 0)),
    )
    return {
        "messages": [AIMessage(content=checked, id=last.id if text and isinstance(last, AIMessage) else None)],
        "read_restricted": state.get("read_restricted", False) or any_restricted(passages),
        "output": {
            "answer": checked + bibliography,
            "tools": tools_used,
            "trace": trace.model_dump(),
            "agent": {
                "steps": state["steps"],
                "tokens": state["tokens_in"] + state["tokens_out"],
                "tokens_in": state["tokens_in"],
                "tokens_out": state["tokens_out"],
                "stop_reason": stop_reason or "answered",
                "tool_calls": state["tool_calls"],
                "known_facts": {fact["kind"]: fact["value"] for fact in known},
            },
        },
    }


def build_agent_graph() -> StateGraph:
    graph = StateGraph(AgentState, context_schema=RunContext)
    for node in (call_model, ask_person, use_tools, finish):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "call_model")
    graph.add_conditional_edges("call_model", after_model, ["call_model", "ask_person", "use_tools", "finish"])
    graph.add_edge("ask_person", "use_tools")
    graph.add_edge("use_tools", "call_model")
    graph.add_edge("finish", END)
    return graph


_builder = build_agent_graph()
_locks: "WeakValueDictionary[str, threading.Lock]" = WeakValueDictionary()  # one for each session, as long as it is used
_look_at_locks = threading.Lock()


def _one_approval_at_a_time(thread_id: str) -> threading.Lock:
    """So that two quick clicks do not run an action twice. Other sessions do not wait."""
    with _look_at_locks:
        return _locks.setdefault(thread_id, threading.Lock())


# --- entry points ---


def thread_id_of(caller: Caller, session_id: str) -> str:
    """Tenant and user are part of the key, so nobody reaches the session of another user by its id."""
    return hashlib.sha256(json.dumps([caller.tenant_id, caller.subject, session_id]).encode("utf-8")).hexdigest()


def _open_session(caller: Caller, session_id: str):
    thread_id = thread_id_of(caller, session_id)
    graph = _builder.compile(checkpointer=agent_sessions.saver)
    if not agent_sessions.exists(thread_id):
        raise SessionNotFound("There is no such session.")
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    if not set(snapshot.values.get("roles", [])) <= set(caller.roles):
        raise SessionNotFound("There is no such session.")  # it may quote documents of a role that the user lost
    return snapshot


def _run(graph_input: Any, context: RunContext, session_id: str) -> Dict[str, Any]:
    with otel.span(
        "invoke_agent",
        AGENT_NAME,
        gen_ai__agent__name=AGENT_NAME,
        gen_ai__agent__invocation__root=True,
        gen_ai__conversation__id=context.thread_id,
    ):
        output = _run_graph(graph_input, context, session_id)
        otel.note(rag__status=output["status"])
        otel.note_output(output)
        return output


def _run_graph(graph_input: Any, context: RunContext, session_id: str) -> Dict[str, Any]:
    graph = _builder.compile(checkpointer=agent_sessions.saver)
    config = {"configurable": {"thread_id": context.thread_id}, "recursion_limit": 4 * context.limits.steps + 5}
    snapshot = None
    try:
        graph.invoke(graph_input, config, context=context, durability="sync")
        snapshot = graph.get_state(config)
    finally:
        # Erasing a document deletes the sessions that read it, but this run has saved its text again since then.
        erased = not agent_sessions.exists(context.thread_id)
        if erased:
            agent_sessions.delete(context.thread_id)
    if erased and not snapshot.values["erased"]:
        raise DocumentErased("This session was erased in the meantime, with a document that it had read or with its user. Please ask again.")
    if snapshot.interrupts:
        return {"status": "needs_approval", "session_id": session_id, "approval": snapshot.interrupts[0].value}

    state = snapshot.values
    output = {"status": "done", "session_id": None if erased else session_id, **state["output"]}
    caller = context.caller
    _record_observability_and_audit(
        QueryInput(text=state["question"], tenant_id=caller.tenant_id, user_roles=list(caller.roles)), output
    )
    return output


def run_agent(
    question: str,
    caller: Caller,
    session_id: Optional[str] = None,
    allow_web: bool = True,
    limits: Optional[Limits] = None,
) -> Dict[str, Any]:
    """Answers a question, or returns "needs_approval" with an action that a person has to decide on."""
    agent_sessions.delete_expired()
    if session_id is None:
        session_id = uuid.uuid4().hex
    else:
        _open_session(caller, session_id)
    context = RunContext(caller, limits or Limits(), allow_web, thread_id_of(caller, session_id))
    agent_sessions.touch(context.thread_id, person_key(caller.tenant_id, caller.subject))
    clean, flags = guardrails.sanitize_text(question.strip())
    message = HumanMessage(clean, id=uuid.uuid4().hex)
    return _run(
        {
            "messages": [message],
            "roles": list(caller.roles),
            "allow_web": allow_web,
            "question": clean,
            "question_id": message.id,
            "known_facts": user_memory.for_a_run(agent_sessions, caller),
            "passages": [],
            "tool_calls": [],
            "approvals": {},
            "reminded": False,
            "steps": 0,
            "idle_steps": 0,
            "tokens_in": 0,
            "tokens_out": 0,
            "uncounted_calls": 0,
            "model_seconds": 0.0,
            "tool_seconds": 0.0,
            "flags": flags,
            "stop_reason": "",
            "erased": False,
            "output": {},
        },
        context,
        session_id,
    )


def _finish_deletion(change: Change, caller: Caller) -> Dict[str, Any]:
    """The person approved it and it has begun. The session cannot go on, because it is deleted with the document."""
    if not change.done:
        erase_document(change.doc_id, caller.tenant_id, list(caller.roles), requested_by=f"agent for {caller.subject}")
    return {"status": "done", "session_id": None, "answer": "The document was deleted.", "tools": [change.tool]}


def answer_approval(session_id: str, approval_id: str, approved: bool, caller: Caller) -> Dict[str, Any]:
    """Continues a waiting session. Only `True` for exactly the action that was shown lets it happen.

    The same decision can be sent again, for example if no answer came because the program stopped. It then continues
    where it was, or returns the result that is already there. The action never happens twice.
    """
    agent_sessions.delete_expired()
    thread_id = thread_id_of(caller, session_id)
    with _one_approval_at_a_time(thread_id):
        change = agent_sessions.begun_change(approval_id, thread_id) if approved is True else None
        if change and change.tool == "delete_document" and caller.may_write:
            return _finish_deletion(change, caller)
        try:
            snapshot = _open_session(caller, session_id)
        except SessionNotFound:
            if change and caller.may_write:
                raise DocumentErased("The document was added, and erased by somebody else afterwards.") from None
            raise
        waiting = snapshot.interrupts[0].value if snapshot.interrupts else {}
        again = False
        if waiting.get("id") != approval_id:
            answered = snapshot.values.get("approvals", {}).get(approval_id)
            if waiting or answered is None or bool(answered) != (approved is True):
                raise ApprovalExpired("This session does not wait for this approval.")
            # `next` is also empty if the program stopped after a step was saved and before the next one was planned
            if not snapshot.tasks:
                return {"status": "done", "session_id": session_id, **snapshot.values["output"]}
            again = True
        hours = settings.agent_approval_hours
        # An action that has begun must be finished, also much later. To decline an old one does no harm.
        if approved is True and not change and not again and time.time() - agent_sessions.used_at(thread_id) > hours * 3_600:
            raise ApprovalExpired(f"This approval was only valid for {hours:g} hours. Please ask again.")
        agent_sessions.used_again(thread_id)
        # With the roles of the session, not the new ones: more roles would change the action that was shown.
        caller = replace(caller, roles=tuple(snapshot.values["roles"]))
        context = RunContext(caller, Limits(), snapshot.values["allow_web"], thread_id_of(caller, session_id))
        decision = Command(resume={"approved_text": waiting["action"] if approved is True else ""}) if not again else None
        return _run(decision, context, session_id)
