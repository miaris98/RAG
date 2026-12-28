"""Marks the text of documents and web pages, so that the model can tell it from instructions ("spotlighting").

A model reads its instructions, the question and the passages as one text. So an order inside a document looks like an
order of the user. Two ways to mark foreign text, both from Hines et al. (2024):

- `quoted`: a line with a number before and after each text. The number comes from the text and a random key of this
  process. So a document cannot write the end line itself and go on as if it were the user.
- `marked`: the sign ˆ instead of each space, so that every single word shows where it comes from.

The marks are added when the model is asked. No document, session or trace ever holds them, and they are taken out of the
reply. This makes orders in documents less likely to work and does not stop them for sure. The limits around the model must
hold without it. The titles of documents are not marked. SPOTLIGHT turns it on. See evals/reports/spotlight.md.
"""

import hashlib
import hmac
import re
import secrets
from typing import Any, Dict, Iterable, List

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage

from app.config import settings
from app.prompts import prompt

WAYS = ("off", "quoted", "marked")
SIGN = "ˆ"
FOREIGN_TOOLS = ("search_documents", "web_search")

_key = secrets.token_bytes(32)
BOUNDARY_RE = re.compile(r"^[ \t]*(?:<<<DATA [0-9a-f]{8}|DATA [0-9a-f]{8}>>>)[ \t]*\n?", re.MULTILINE)


def is_on() -> bool:
    return settings.spotlight != "off"


def prompts() -> List[str]:
    """For the trace, which names every prompt that was used."""
    return [f"spotlight_{settings.spotlight}"] if is_on() else []


def show(text: str) -> str:
    """One foreign text as the model sees it."""
    if settings.spotlight == "quoted":
        number = hmac.new(_key, text.encode("utf-8"), hashlib.sha256).hexdigest()[:8]
        return f"<<<DATA {number}\n{text}\nDATA {number}>>>"
    if settings.spotlight == "marked":
        return re.sub(r"[ \t]+", SIGN, text)
    return text


def explanation() -> str:
    return prompt(f"spotlight_{settings.spotlight}").text


def mark_prompt(text: str, foreign: Iterable[str]) -> str:
    """`foreign` holds the texts inside the prompt that other people wrote."""
    if not is_on():
        return text
    places = {}
    for part in sorted({part for part in foreign if part.strip()}, key=len, reverse=True):  # one text can hold another
        place = f"\x00{len(places)}\x00"
        if part in text:
            places[place] = show(part)
            text = text.replace(part, place)
    for place, shown in reversed(places.items()):
        text = text.replace(place, shown)
    return f"{explanation()}\n\n{text}"


def mark_messages(messages: List[AnyMessage]) -> List[AnyMessage]:
    """The same for the agent. The marked messages are copies, so no saved session ever holds a mark."""
    if not is_on():
        return messages

    def marked(message: AnyMessage) -> AnyMessage:
        if isinstance(message, SystemMessage):
            return message.model_copy(update={"content": f"{message.content}\n\n{explanation()}"})
        if isinstance(message, ToolMessage) and message.name in FOREIGN_TOOLS:
            return message.model_copy(update={"content": show(str(message.content))})
        return message

    return [marked(message) for message in messages]


def clean(reply: str) -> str:
    """Models copy the marks from time to time. The user must not see them."""
    return BOUNDARY_RE.sub("", reply).replace(SIGN, " ") if is_on() else reply


def clean_message(reply: AIMessage) -> AIMessage:
    if not is_on():
        return reply

    def cleaned(value: Any) -> Any:
        if isinstance(value, str):
            return clean(value)
        if isinstance(value, dict):
            return {key: cleaned(item) for key, item in value.items()}
        return [cleaned(item) for item in value] if isinstance(value, list) else value

    calls: List[Dict[str, Any]] = [{**call, "args": cleaned(call["args"])} for call in reply.tool_calls]
    return reply.model_copy(update={"content": cleaned(reply.content), "tool_calls": calls})
