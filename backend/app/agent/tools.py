"""The tools that the agent's language model can choose from.

A tool gets the caller from the server, next to the arguments that the model wrote. No argument can carry a
tenant or a role, and unknown arguments are an error, so the model has no way to change who is asking.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel, ConfigDict, Field

from app.agent import web_tool
from app.agent.sql_tool import sql_inventory_tool
from app.agent.structured import execute_structured_taxonomy_query
from app.config import settings
from app.ingestion.pipeline import ingestion_pipeline
from app.models import DocumentInput, QueryInput, StructuredQueryRequest
from app.retrieval.hybrid import retrieval_engine

# Eight passages of about 300 tokens leave room for the rules, the earlier turns and the answer in 8192 tokens.
MAX_PASSAGES = 8
MAX_RESULT_CHARACTERS = 4000


@dataclass(frozen=True)
class Caller:
    """Who is asking. The server fills this in from the verified connection."""

    subject: str = "anonymous"
    tenant_id: str = "default"
    roles: Tuple[str, ...] = ("public",)

    @property
    def may_write(self) -> bool:
        return bool(set(self.roles) & settings.agent_write_roles)


# Small models forget rules that stand far above. This repeats the most important one next to the passages.
AFTER_PASSAGES = (
    "(End of the passages. State only facts that they contain, and put the number of the passage after each fact, "
    "like [Doc 1]. If they do not answer the question, search again with other words.)"
)


class ToolError(ValueError):
    """A problem that the model should read, so that it can try something else."""


@dataclass
class ToolResult:
    text: str
    evidence: bool = True  # False if the tool ran but found nothing that could support an answer
    passages: Optional[List[Dict[str, Any]]] = None  # the new list of passages, if it changed
    summary: str = ""  # a shorter text for logs, if `text` holds whole passages
    erased_document: str = ""


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    arguments: Type[Arguments]
    run: Callable[[Any, Caller, List[Dict[str, Any]]], ToolResult]
    # Only for tools that change something: says in words what will happen. It must not change anything itself.
    preview: Optional[Callable[[Any, Caller, List[Dict[str, Any]]], str]] = field(default=None)
    sends_out: bool = False  # the arguments go to a service outside the company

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


def _retrieve(query: str, caller: Caller) -> List[Dict[str, Any]]:
    """The same retrieval as in the fixed pipeline, so that a comparison only shows the effect of the agent."""
    from app.agent.graph import _build_initial_state
    from app.agent.nodes import analyze_and_expand_query, retrieve_and_rerank

    state = _build_initial_state(QueryInput(text=query, tenant_id=caller.tenant_id, user_roles=list(caller.roles)))
    state.update(analyze_and_expand_query(state))
    return retrieve_and_rerank(state)["retrieved_chunks"]


def _search(arguments: SearchArguments, caller: Caller, passages: List[Dict[str, Any]]) -> ToolResult:
    kept = list(passages)
    new, repeated, left_out = [], [], 0
    for chunk in _retrieve(arguments.query, caller):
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
        text="\n\n".join(lines), evidence=bool(new or repeated), passages=kept, summary=f"{len(new)} new passages"
    )


# --- query_inventory ---


class InventoryArguments(Arguments):
    sql: str = Field(min_length=6, max_length=1000, description="One SELECT statement for SQLite")


def _query_inventory(arguments: InventoryArguments, caller: Caller, passages: List[Dict[str, Any]]) -> ToolResult:
    # Models like to add a line break or a closing semicolon. Both are harmless, but the SQL tool rejects them.
    result = sql_inventory_tool.execute_readonly_sql(re.sub(r"\s+", " ", arguments.sql).strip().removesuffix(";"))
    if not result["rows"]:
        return ToolResult("The query ran, but no row matches. Check that each value belongs to its column.")
    text = f"{result['row_count']} rows: {json.dumps(result['rows'], ensure_ascii=False)}"
    if len(text) > MAX_RESULT_CHARACTERS:
        raise ToolError("The result is too long. Ask for fewer rows or columns.")
    return ToolResult(text)


# --- classify_text ---


class ClassifyArguments(Arguments):
    text: str = Field(min_length=3, max_length=2000, description="The text to classify")
    labels: List[str] = Field(min_length=2, max_length=20, description="The labels to choose from")


def _classify(arguments: ClassifyArguments, caller: Caller, passages: List[Dict[str, Any]]) -> ToolResult:
    # Only public documents may influence the scores. They would otherwise tell the model which words are in a
    # restricted document, without any passage that closes the web.
    result = execute_structured_taxonomy_query(
        StructuredQueryRequest(
            text=arguments.text, allowed_labels=arguments.labels, tenant_id=caller.tenant_id, user_roles=["public"]
        )
    )
    scores = ", ".join(f"{label} {score:.2f}" for label, score in result.candidate_label_scores.items())
    return ToolResult(f"Suggested label: {result.classification_label}. Scores: {scores}.")


# --- web_search ---


class WebArguments(Arguments):
    query: str = Field(min_length=2, max_length=300, description="What to search for on the internet")


def _search_web(arguments: WebArguments, caller: Caller, passages: List[Dict[str, Any]]) -> ToolResult:
    text = web_tool.search_web(arguments.query)
    if text.startswith("External web search"):  # skipped or not available
        raise ToolError(text)
    return ToolResult(text or "No results.", evidence=bool(text))


# --- tools that change something ---


class AddArguments(Arguments):
    title: str = Field(min_length=3, max_length=200)
    content: str = Field(min_length=10, max_length=20_000, description="The full text of the document")


def _readers(caller: Caller) -> List[str]:
    """A new document is not public unless its author has no other role."""
    return sorted(set(caller.roles) - {"public"}) or ["public"]


def _preview_add(arguments: AddArguments, caller: Caller, passages: List[Dict[str, Any]]) -> str:
    return f"Add the document '{arguments.title}', readable for: {', '.join(_readers(caller))}. Text:\n{arguments.content}"


def _add(arguments: AddArguments, caller: Caller, passages: List[Dict[str, Any]]) -> ToolResult:
    ingestion_pipeline.ingest(
        DocumentInput(
            title=arguments.title,
            content=arguments.content,
            source=f"agent://{caller.subject}",
            tenant_id=caller.tenant_id,
            access_roles=_readers(caller),
        )
    )
    return ToolResult(f"The document '{arguments.title}' was added.")


class DeleteArguments(Arguments):
    passage: int = Field(ge=1, description="The number n of a passage [Doc n] that belongs to the document")


def _document_to_delete(arguments: DeleteArguments, caller: Caller, passages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Only a document that a search has just shown can be deleted, and only while the caller may read it."""
    passage = next((p for p in shown(passages) if p["prompt_position"] == arguments.passage), None)
    if passage is None:
        raise ToolError(f"There is no passage [Doc {arguments.passage}]. Search for the document first.")
    for document in retrieval_engine.list_documents():
        if (
            document["doc_id"] == passage["doc_id"]
            and document["tenant_id"] == caller.tenant_id
            and set(document["access_roles"]) & set(caller.roles)
        ):
            return document
    raise ToolError("This document no longer exists.")


def _preview_delete(arguments: DeleteArguments, caller: Caller, passages: List[Dict[str, Any]]) -> str:
    document = _document_to_delete(arguments, caller, passages)
    return f"Delete the whole document '{document['title']}' ({document['source']}). This cannot be undone."


def _delete(arguments: DeleteArguments, caller: Caller, passages: List[Dict[str, Any]]) -> ToolResult:
    from app.data.erasure import erase_document

    document = _document_to_delete(arguments, caller, passages)
    erase_document(document["doc_id"], caller.tenant_id, list(caller.roles), requested_by=f"agent for {caller.subject}")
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
    ),
    Tool(
        "delete_document",
        "Deletes a whole document for good. Search for it first. A person must approve it.",
        DeleteArguments,
        _delete,
        _preview_delete,
    ),
)


def available_tools(caller: Caller, allow_web: bool) -> Dict[str, Tool]:
    """What this caller's agent may use. The model never hears about the other tools, and cannot call them."""
    tools = [*READING_TOOLS, *([WEB_TOOL] if allow_web else []), *(WRITING_TOOLS if caller.may_write else [])]
    return {tool.name: tool for tool in tools}
