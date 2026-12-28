"""What the tools do. The agent and the MCP server share these functions, so both follow the same rules.

Every function gets the caller from the server. mcp_client.py offers the same functions, but over MCP.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.agent.sql_tool import sql_inventory_tool
from app.agent.structured import execute_structured_taxonomy_query
from app.config import settings
from app.ingestion.pipeline import ingestion_pipeline
from app.models import DocumentInput, QueryInput, StructuredQueryRequest
from app.retrieval.hybrid import retrieval_engine

Begun = Callable[[str], None]  # gets the id of a document right before it is changed


@dataclass(frozen=True)
class Caller:
    """Who is asking. The server fills this in from the verified connection."""

    subject: str = "anonymous"
    tenant_id: str = "default"
    roles: Tuple[str, ...] = ("public",)

    @property
    def may_write(self) -> bool:
        return bool(set(self.roles) & settings.agent_write_roles)


class ToolError(ValueError):
    """A problem that the model should read, so that it can try something else."""


def retrieve(query: str, caller: Caller) -> List[Dict[str, Any]]:
    """The same retrieval as in the fixed pipeline, so that a comparison only shows the effect of the agent."""
    from app.agent.graph import _build_initial_state
    from app.agent.nodes import analyze_and_expand_query, retrieve_and_rerank

    state = _build_initial_state(QueryInput(text=query, tenant_id=caller.tenant_id, user_roles=list(caller.roles)))
    state.update(analyze_and_expand_query(state))
    return retrieve_and_rerank(state)["retrieved_chunks"]


def run_sql(sql: str, caller: Caller) -> Dict[str, Any]:
    # Models like to add a line break or a closing semicolon. Both are harmless, but the SQL tool rejects them.
    return sql_inventory_tool.execute_readonly_sql(re.sub(r"\s+", " ", sql).strip().removesuffix(";"))


def classify(text: str, labels: List[str], caller: Caller) -> Dict[str, Any]:
    # Only public documents may influence the scores. They would otherwise tell the model which words are in a
    # restricted document, without any passage that closes the web.
    result = execute_structured_taxonomy_query(
        StructuredQueryRequest(text=text, allowed_labels=labels, tenant_id=caller.tenant_id, user_roles=["public"])
    )
    return {"label": result.classification_label, "scores": result.candidate_label_scores}


# --- changes: a person approves the text of a `describe_` function, and only that action happens ---


def _readers(caller: Caller) -> List[str]:
    """A new document is not public unless its author has no other role."""
    return sorted(set(caller.roles) - {"public"}) or ["public"]


def _visible(text: str, keep: str = "") -> str:
    """Line breaks, invisible letters and signs that turn the direction of writing, as codes such as \\u202e.

    A title with line breaks could otherwise imitate the rest of the question, and hide the real text far below.
    """
    return "".join(
        letter if letter in keep or unicodedata.category(letter)[0] != "C" and letter not in "\u2028\u2029"
        else f"\\u{ord(letter):04x}"
        for letter in text
    )  # fmt: skip


def describe_addition(title: str, content: str, caller: Caller) -> str:
    text = _visible(content.replace("\r\n", "\n"), keep="\n\t")
    return f"Add the document '{_visible(title)}', readable for: {', '.join(_readers(caller))}. Text:\n{text}"


def find_document(doc_id: str, caller: Caller) -> Dict[str, Any]:
    """The caller must be able to read a document to delete it. The error does not tell if it exists."""
    for document in retrieval_engine.list_documents():
        if (
            document["doc_id"] == doc_id
            and document["tenant_id"] == caller.tenant_id
            and set(document["access_roles"]) & set(caller.roles)
        ):
            return document
    raise ToolError("This document does not exist.")


def describe_deletion(document: Dict[str, Any]) -> str:
    title, source = _visible(document["title"]), _visible(document["source"])
    return f"Delete the whole document '{title}' ({source}). This cannot be undone."


def _check(caller: Caller, approved_text: str, action: str) -> None:
    if not caller.may_write:
        raise ToolError("You are not allowed to change documents.")
    if approved_text != action:
        raise ToolError("Nobody approved exactly this action.")


def add_document(
    title: str, content: str, caller: Caller, approved_text: str, via: str = "agent", begun: Optional[Begun] = None
) -> Dict[str, Any]:
    _check(caller, approved_text, describe_addition(title, content, caller))
    result = ingestion_pipeline.ingest(
        DocumentInput(
            title=title,
            content=content,
            source=f"{via}://{caller.subject}",
            tenant_id=caller.tenant_id,
            access_roles=_readers(caller),
        ),
        begun,
        added_by=caller.roles,
    )
    return {
        "doc_id": result["doc_id"],
        "title": title,
        "readable_for": _readers(caller),
        "document_check": result["document_check"],
    }


def delete_document(doc_id: str, caller: Caller, approved_text: str, via: str = "agent") -> Dict[str, Any]:
    from app.data.erasure import erase_document

    document = find_document(doc_id, caller)
    _check(caller, approved_text, describe_deletion(document))
    erase_document(doc_id, caller.tenant_id, list(caller.roles), requested_by=f"{via} for {caller.subject}")
    return {"doc_id": doc_id, "title": document["title"]}
