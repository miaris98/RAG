"""Keeps the context of the agent small: old tool results leave it, and the model can fetch them again.

Every step sends the whole conversation, so an old result is paid for again and again. And if the model server has less
room than the conversation needs, it silently cuts off the start, which holds the rules. So once the messages are longer
than `AGENT_CONTEXT_TOKENS`, the oldest results are replaced by a short note until the rest fits. Three things stay:

- Results of the newest step, because the model has not read them yet.
- The notes say what each result held. The model gets the tool `read_again` as long as there is such a note.
- The saved session keeps every message. Only what is sent gets shorter.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Sequence, Set, Tuple

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from pydantic import Field

from app.agent.operations import Caller, ToolError
from app.agent.tools import Arguments, Tool, ToolResult

SHORTEST = 400  # characters. The note for a shorter result would save almost nothing


def tokens_of(message: AnyMessage) -> int:
    """A rough count, because each model counts in another way. English has about 4 characters per token."""
    calls = json.dumps([call["args"] for call in getattr(message, "tool_calls", [])])
    return (len(str(message.content)) + len(calls)) // 4 + 1


def _note(number: int, message: ToolMessage) -> str:
    text = str(message.content)
    held = "; ".join(re.findall(r"^\[Doc \d+\] .*$", text, re.MULTILINE)) or text[:100] + "..."
    return f"(Result {number} was removed to save space. Call read_again with result={number} to see it again. It held: {held})"


def shorten(messages: Sequence[AnyMessage], budget: int) -> Tuple[List[AnyMessage], Set[int]]:
    """The messages to send, and the numbers of the removed results. The first result has number 1."""
    kept, gone = list(messages), set()
    total = sum(map(tokens_of, kept))
    newest = max((place for place, message in enumerate(kept) if isinstance(message, AIMessage)), default=0)
    results = [place for place, message in enumerate(kept) if isinstance(message, ToolMessage)]
    for number, place in enumerate(results, start=1):
        if total <= budget or place > newest:
            break
        message = kept[place]
        if len(str(message.content)) >= SHORTEST:
            kept[place] = message.model_copy(update={"content": _note(number, message)})
            total += tokens_of(kept[place]) - tokens_of(message)
            gone.add(number)
    return kept, gone


class ReadAgainArguments(Arguments):
    result: int = Field(ge=1, description="The number of the removed result")


def read_again_tool(messages: Sequence[AnyMessage], gone: Set[int]) -> Dict[str, Tool]:
    """The tool for these messages, or nothing if no result was removed."""

    def run(arguments: ReadAgainArguments, caller: Caller, passages: List[Dict[str, Any]]) -> ToolResult:
        if arguments.result not in gone:
            raise ToolError(f"Result {arguments.result} was not removed. These were: {', '.join(map(str, sorted(gone)))}.")
        found = [message for message in messages if isinstance(message, ToolMessage)][arguments.result - 1]
        # It counts as nothing new, so reading again and again ends like every other circle.
        return ToolResult(str(found.content), evidence=False, summary=f"result {arguments.result} again", new=False)

    description = "Shows an earlier result again that was removed from this conversation to save space."
    return {"read_again": Tool("read_again", description, ReadAgainArguments, run)} if gone else {}
