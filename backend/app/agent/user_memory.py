"""Facts about a user that the agent keeps for later sessions. `AGENT_MEMORY=true` turns it on, it is off by default.

Nothing is kept unless a rule below allows it. A fact has a kind from a short list and a value from a short list, so
there is no place for a health problem, a password or an order to the model. It also needs a sentence of the user, in
this very question, that names the value and says that it is meant for later. So neither the model nor a document or a
web page can decide what is remembered.

Every fact has a source (the session in which it was said) and an end. Facts lie in the file of the agent sessions,
under a hash of tenant and name. Users see and delete theirs with /agent/memory. The sessions themselves still hold
what was said in them until they end. DELETE /people/{subject} removes the facts and the sessions. A person without a
signed token has no memory.
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, FrozenSet, List, Literal, Optional, Tuple

from pydantic import Field

from app.agent.operations import Caller, ToolError
from app.agent.sessions import AgentSessions, person_key
from app.agent.sql_tool import sql_inventory_tool
from app.agent.tools import Arguments, Tool, ToolResult
from app.config import settings

now = time.time
FOR_LATER = re.compile(r"\b(remember|from now on|always|in (the )?future|every time|i prefer|my service|i am responsible)\b", re.I)
REFUSAL = re.compile(r"\b(not|never|no|without)\b|n't\b", re.I)
DAYS = {"answer_language": 365, "answer_style": 365, "service": 90}
WORDS = {  # each allowed value, and the words of the user that mean it
    "answer_language": {name: (name,) for name in ("English", "French", "German", "Greek", "Italian", "Spanish")},
    "answer_style": {
        "short": ("short", "shorter", "brief", "concise"),
        "detailed": ("detailed", "long", "longer", "in detail"),
        "bullet points": ("bullet points", "bullets", "as a list"),
    },
}


@dataclass(frozen=True)
class Fact:
    kind: str
    value: str
    source: str  # the session in which the user said it
    said_at: float
    expires_at: float


def services() -> FrozenSet[str]:
    rows = sql_inventory_tool.execute_readonly_sql("SELECT service_name FROM service_inventory")["rows"]
    return frozenset(row["service_name"] for row in rows)


def _allowed(kind: str) -> Dict[str, Tuple[str, ...]]:
    return WORDS[kind] if kind in WORDS else {name: (name,) for name in services()}


def check(kind: str, value: str, question: str) -> str:
    """The value as it is kept. Everything that no rule allows is an error."""
    allowed = _allowed(kind)
    known = next((name for name in allowed if name.lower() == value.strip().lower()), None)
    if known is None:
        raise ToolError(f"Only these values can be remembered as {kind}: {', '.join(sorted(allowed))}.")
    says_it = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, allowed[known])) + r")(?![\w-])", re.I)
    for sentence in re.split(r"(?<=[.!?;])\s|\n", question):
        if says_it.search(sentence) and FOR_LATER.search(sentence) and not REFUSAL.search(sentence):
            return known
    raise ToolError("The user did not say in this question that this should be remembered.")


def facts(store: AgentSessions, who: Caller) -> List[Fact]:
    if who == Caller():
        return []
    store.execute("DELETE FROM user_facts WHERE expires_at <= ?", now())
    rows = store.execute(
        "SELECT kind, value, source, said_at, expires_at FROM user_facts WHERE person = ? ORDER BY kind",
        person_key(who.tenant_id, who.subject),
    )
    return [Fact(*row) for row in rows]


def forget(store: AgentSessions, tenant_id: str, subject: str) -> int:
    person = person_key(tenant_id, subject)
    [(count,)] = store.execute("SELECT COUNT(*) FROM user_facts WHERE person = ?", person)
    store.execute("DELETE FROM user_facts WHERE person = ?", person)
    store.empty_the_log()
    return count


def as_text(known: List[Dict[str, Any]]) -> str:
    return "\n".join(f"- {fact['kind']}: {fact['value']}" for fact in known)


def for_a_run(store: AgentSessions, who: Caller) -> List[Dict[str, Any]]:
    return [asdict(fact) for fact in facts(store, who)] if settings.agent_memory else []


class RememberArguments(Arguments):
    kind: Literal["answer_language", "answer_style", "service"]
    value: str = Field(min_length=2, max_length=60, description="One word or name, as the user said it")


def remember_tool(store: AgentSessions, who: Caller, question: str, session: Optional[str]) -> Dict[str, Tool]:
    if not settings.agent_memory or who == Caller():
        return {}

    def run(arguments: RememberArguments, caller: Caller, passages: List[Dict[str, Any]]) -> ToolResult:
        value = check(arguments.kind, arguments.value, question)
        said, person = now(), person_key(caller.tenant_id, caller.subject)
        # Not if the session is gone: then somebody erased this person while the agent was at work.
        store.execute(
            "INSERT OR REPLACE INTO user_facts SELECT ?, ?, ?, thread_id, ?, ? FROM sessions WHERE thread_id = ?",
            person, arguments.kind, value, said, said + DAYS[arguments.kind] * 86_400, session,
        )  # fmt: skip
        # No evidence: a fact about the user must not back up an answer about anything else.
        return ToolResult(f"I will remember {arguments.kind}: {value}.", evidence=False)

    description = (
        "Keeps a wish of the user for later sessions: the language or the style of the answers, or the service that they "
        "are responsible for. Only if the user says that it should be remembered."
    )
    return {"remember": Tool("remember", description, RememberArguments, run)}
