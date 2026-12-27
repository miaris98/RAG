"""The functions of operations.py, called through the MCP server of this API. `AGENT_MCP_URL` turns this on.

The agent signs in for its user: it makes a new short-lived token with the user's roles, and never passes on
the token that the user sent.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, ElicitResult

from app.agent.operations import Begun, Caller, ToolError
from app.config import settings
from app.security.zero_trust import MCP_AUDIENCE, zero_trust_auth

TIMEOUT_S = 60


def call(caller: Caller, name: str, approved_text: str = "", **arguments: Any) -> Dict[str, Any]:
    async def answer_for_the_person(context, params) -> ElicitResult:
        """The person has already decided in the agent's dialog. The yes only counts for the text they saw."""
        if approved_text and params.message == approved_text:
            return ElicitResult(action="accept", content={"confirm": True})
        return ElicitResult(action="decline")

    async def connect_and_call() -> CallToolResult:
        token = zero_trust_auth.issue_token(
            caller.subject, MCP_AUDIENCE, list(caller.roles), ttl_sec=2 * TIMEOUT_S, tenant_id=caller.tenant_id
        )
        async with httpx2.AsyncClient(headers={"Authorization": f"Bearer {token}"}, timeout=TIMEOUT_S) as http:
            transport = streamable_http_client(settings.agent_mcp_url, http_client=http)
            async with Client(
                transport,
                elicitation_callback=answer_for_the_person,
                read_timeout_seconds=TIMEOUT_S,
                validate_tool_results=False,  # it would list the tools again before every call
            ) as client:
                return await client.call_tool(name, arguments)

    result = asyncio.run(connect_and_call())
    if result.is_error:
        message = "\n".join(part.text for part in result.content if part.type == "text")
        raise ToolError(message.removeprefix(f"Error executing tool {name}: "))  # added by the SDK
    return result.structured_content


def retrieve(query: str, caller: Caller) -> List[Dict[str, Any]]:
    return call(caller, "retrieve_hybrid", query=query)["chunks"]


def run_sql(sql: str, caller: Caller) -> Dict[str, Any]:
    return call(caller, "query_live_sql_inventory", sql=sql)


def classify(text: str, labels: List[str], caller: Caller) -> Dict[str, Any]:
    return call(caller, "classify_structured_taxonomy", text=text, labels=labels)


def add_document(
    title: str, content: str, caller: Caller, approved_text: str, begun: Optional[Begun] = None
) -> Dict[str, Any]:
    """The server does not tell the id in advance, so `begun` is never called. After a crash, a document that somebody
    else has erased in the meantime could then be added a second time."""
    return call(caller, "ingest_document", approved_text, title=title, content=content)


def delete_document(doc_id: str, caller: Caller, approved_text: str) -> Dict[str, Any]:
    return call(caller, "gdpr_erase_document", approved_text, doc_id=doc_id)
