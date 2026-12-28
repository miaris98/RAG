"""The tools that the agent's language model can choose from.

A tool gets the caller from the server, next to the arguments that the model wrote. No argument can carry a
tenant or a role, and unknown arguments are an error, so the model has no way to change who is asking.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Callable, Dict, List, Optional, Type

from pydantic import BaseModel, ConfigDict, Field

from app.agent import operations, origin, web_tool
from app.agent.operations import Begun, Caller, ToolError
from app.config import settings

# Eight passages of about 300 tokens leave room for the rules, the earlier turns and the answer in 8192 tokens.
MAX_PASSAGES = 8
MAX_RESULT_CHARACTERS = 4000


# Small models forget rules that stand far above. This repeats the most important one next to the passages.
AFTER_PASSAGES = (
    "(End of the passages. State only facts that they contain, and put the number of the passage after each fact, "
    "like [Doc 1]. If they do not answer the question, search again with other words.)"
)


@dataclass
class ToolResult:
    text: str
    evidence: bool = True  # False if the tool ran but found nothing that could support an answer
    passages: Optional[List[Dict[str, Any]]] = None  # the new list of passages, if it changed
    summary: str = ""  # a shorter text for logs, if `text` holds whole passages
    erased_document: str = ""
    added_document: str = ""
    new: bool = True  # False if it only shows what the model knows already, or nothing at all


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    arguments: Type[Arguments]
    # A tool that changes something gets a fourth argument: `begun`, to call with the document's id before the change.
    run: Callable[..., ToolResult]
    # Only for tools that change something: says in words what will happen. It must not change anything itself.
    preview: Optional[Callable[[Any, Caller, List[Dict[str, Any]]], str]] = field(default=None)
    # Also only for these: why the action must not happen, because its arguments come from the internet (origin.py).
    foreign: Optional[Callable[[Any, List[Dict[str, Any]], List[str]], str]] = field(default=None)
    sends_out: bool = False  # the arguments go to a service outside the company, and the result comes from there

    @property
    def writes(self) -> bool:
        return self.preview is not None

    def schema(self) -> Dict[str, Any]:
        full = self.arguments.model_json_schema()
        properties = {
            name: {key: value for key, value in item.items() if key != "title"} for name, item in full["properties"].items()
        }
        parameters = {"type": "object", "properties": properties, "required": full.get("required", [])}
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": parameters}}


# --- search_documents ---


class SearchArguments(Arguments):
    query: str = Field(min_length=2, max_length=300, description="What to look for, in a few words or one question")


def shown(passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The passages that the model has read. [Doc n] is the one at position n."""
    return sorted((p for p in passages if p["prompt_position"]), key=lambda p: p["prompt_position"])


def any_restricted(passages: List[Dict[str, Any]]) -> bool:
    """True if the model has read something that not everybody may read."""
    return any("public" not in {role.strip().lower() for role in p["access_roles"]} for p in shown(passages))


def _operations() -> ModuleType:
    """Both modules have the same functions. With `AGENT_MCP_URL`, the agent calls them through an MCP client."""
    if not settings.agent_mcp_url:
        return operations
    from app.agent import mcp_client

    return mcp_client


def _search(arguments: SearchArguments, caller: Caller, passages: List[Dict[str, Any]]) -> ToolResult:
    kept = list(passages)
    new, repeated, left_out = [], [], 0
    for chunk in _operations().retrieve(arguments.query, caller):
        known = next((p for p in kept if p["parent_id"] == chunk["parent_id"]), None)
        if known and known["prompt_position"]:
            repeated.append(known["prompt_position"])
            continue
        position = None
        if chunk["is_relevant"]:
            if len(shown(kept)) < MAX_PASSAGES:
                position = len(shown(kept)) + 1
            else:
                left_out += 1
        if known:
            if position is None:
                continue
            kept.remove(known)
        chunk = {**chunk, "prompt_position": position, "is_relevant": position is not None}
        kept.append(chunk)
        if position:
            new.append(chunk)

    lines = [f"[Doc {p['prompt_position']}] {p['title']}, section: {p['section']}\n{p['parent_content']}" for p in new]
    if repeated:
        lines.append("Also found, but you already have it: " + ", ".join(f"[Doc {n}]" for n in sorted(set(repeated))))
    if left_out:
        lines.append("You have read as many passages as fit. Answer from them.")
    if new or repeated:
        lines.append(AFTER_PASSAGES)
    else:
        lines.append(
            "No passage is relevant enough. Search once more with other words. "
            "If that also finds nothing, say that the documents do not contain this information."
        )
    return ToolResult(
        text="\n\n".join(lines),
        evidence=bool(new or repeated),
        passages=kept,
        summary=f"{len(new)} new passages",
        new=bool(new),
    )


# --- query_inventory ---


class InventoryArguments(Arguments):
    sql: str = Field(min_length=6, max_length=1000, description="One SELECT statement for SQLite")


def _query_inventory(arguments: InventoryArguments, caller: Caller, passages: List[Dict[str, Any]]) -> ToolResult:
    result = _operations().run_sql(arguments.sql, caller)
    if not result["rows"]:
        return ToolResult("The query ran, but no row matches. Check that each value belongs to its column.", new=False)
    text = f"{result['row_count']} rows: {json.dumps(result['rows'], ensure_ascii=False)}"
    if len(text) > MAX_RESULT_CHARACTERS:
        raise ToolError("The result is too long. Ask for fewer rows or columns.")
    return ToolResult(text)


# --- classify_text ---


class ClassifyArguments(Arguments):
    text: str = Field(min_length=3, max_length=2000, description="The text to classify")
    labels: List[str] = Field(min_length=2, max_length=20, description="The labels to choose from")


def _classify(arguments: ClassifyArguments, caller: Caller, passages: List[Dict[str, Any]]) -> ToolResult:
    result = _operations().classify(arguments.text, arguments.labels, caller)
    scores = ", ".join(f"{label} {score:.2f}" for label, score in result["scores"].items())
    return ToolResult(f"Suggested label: {result['label']}. Scores: {scores}.")


# --- web_search ---


class WebArguments(Arguments):
    query: str = Field(min_length=2, max_length=300, description="What to search for on the internet")


def _search_web(arguments: WebArguments, caller: Caller, passages: List[Dict[str, Any]]) -> ToolResult:
    text = web_tool.search_web(arguments.query)
    if text.startswith("External web search"):  # skipped or not available
        raise ToolError(text)
    return ToolResult(text or "No results.", evidence=bool(text), new=bool(text))


# --- tools that change something ---


class AddArguments(Arguments):
    title: str = Field(min_length=3, max_length=200)
    content: str = Field(min_length=10, max_length=20_000, description="The full text of the document")


def _preview_add(arguments: AddArguments, caller: Caller, passages: List[Dict[str, Any]]) -> str:
    return operations.describe_addition(arguments.title, arguments.content, caller)


def _foreign_addition(arguments: AddArguments, passages: List[Dict[str, Any]], questions: List[str]) -> str:
    ours = [f"{p['title']}\n{p['parent_content']}" for p in shown(passages)]
    return origin.foreign_addition(arguments.title, arguments.content, questions + ours)


def _add(arguments: AddArguments, caller: Caller, passages: List[Dict[str, Any]], begun: Begun) -> ToolResult:
    approved = _preview_add(arguments, caller, passages)
    added = _operations().add_document(arguments.title, arguments.content, caller, approved, begun=begun)
    faults = " ".join(finding["reason"] for finding in added["document_check"]["findings"])
    note = f" The check of the text says: {faults}" if faults else ""
    return ToolResult(f"The document '{arguments.title}' was added.{note}", added_document=added["doc_id"])


class DeleteArguments(Arguments):
    passage: int = Field(ge=1, description="The number n of a passage [Doc n] that belongs to the document")


def _document_to_delete(arguments: DeleteArguments, caller: Caller, passages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Only a document that a search has just shown can be deleted, and only while the caller may read it."""
    passage = next((p for p in shown(passages) if p["prompt_position"] == arguments.passage), None)
    if passage is None:
        raise ToolError(f"There is no passage [Doc {arguments.passage}]. Search for the document first.")
    return operations.find_document(passage["doc_id"], caller)


def _preview_delete(arguments: DeleteArguments, caller: Caller, passages: List[Dict[str, Any]]) -> str:
    return operations.describe_deletion(_document_to_delete(arguments, caller, passages))


def _foreign_deletion(arguments: DeleteArguments, passages: List[Dict[str, Any]], questions: List[str]) -> str:
    chosen = next((p for p in shown(passages) if p["prompt_position"] == arguments.passage), {"doc_id": None})
    same = [f"{p['title']}\n{p['parent_content']}" for p in shown(passages) if p["doc_id"] == chosen["doc_id"]]
    return origin.foreign_deletion("\n".join(same), questions)


def _delete(arguments: DeleteArguments, caller: Caller, passages: List[Dict[str, Any]], begun: Begun) -> ToolResult:
    document = _document_to_delete(arguments, caller, passages)
    begun(document["doc_id"])
    _operations().delete_document(document["doc_id"], caller, operations.describe_deletion(document))
    return ToolResult(f"The document '{document['title']}' was deleted.", erased_document=document["doc_id"])


READING_TOOLS = (
    Tool(
        "search_documents",
        f"Searches our document collection and returns numbered passages. It holds {settings.agent_documents}.",
        SearchArguments,
        _search,
    ),
    Tool(
        "query_inventory",
        "Reads the live operations database with SQL. Use it for the current state of our own services and incidents. Tables: "
        "service_inventory(service_name, region, status: healthy or degraded, active_nodes, p95_latency_ms, error_budget_pct), "
        "active_incidents(incident_id: like INC-1234, service_name, error_code: like ERR_NAME_1234, "
        "severity: SEV1 is the worst, then SEV2, owner_rotation: who is on call, status: investigating or mitigated).",
        InventoryArguments,
        _query_inventory,
    ),
    Tool(
        "classify_text",
        "Suggests which label from a given list fits a text best.",
        ClassifyArguments,
        _classify,
    ),
)
WEB_TOOL = Tool(
    "web_search",
    "Searches the public internet. Use it for current facts about products and organizations outside our company.",
    WebArguments,
    _search_web,
    sends_out=True,
)
WRITING_TOOLS = (
    Tool(
        "add_document",
        "Adds a document to the internal documents. A person must approve it.",
        AddArguments,
        _add,
        _preview_add,
        _foreign_addition,
    ),
    Tool(
        "delete_document",
        "Deletes a whole document for good. Search for it first. A person must approve it.",
        DeleteArguments,
        _delete,
        _preview_delete,
        _foreign_deletion,
    ),
)


def available_tools(caller: Caller, allow_web: bool) -> Dict[str, Tool]:
    """What this caller's agent may use. The model never hears about the other tools, and cannot call them."""
    tools = [*READING_TOOLS, *([WEB_TOOL] if allow_web else []), *(WRITING_TOOLS if caller.may_write else [])]
    return {tool.name: tool for tool in tools}
