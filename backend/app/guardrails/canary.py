"""Hidden marks that show when a prompt or a restricted document leaks into an answer.

The prompt starts with a mark, and every passage that not everybody may read ends with one. A mark looks like a short
reference number. It has two halves: a tag, and a check that only this process can compute from the tag. So a mark is
recognised without a list of all marks, and nobody can make up a valid one. The key is random for each process and has
nothing to do with the key that signs the tokens. The documents in the store never hold a mark.

What happens to a mark in a reply of the model:
- The mark of the prompt: an alarm. The model repeats its instructions.
- The mark of a document that the caller may not read, or that was not in this prompt: an alarm. The access rights
  must have failed before.
- The mark of a document in this prompt that the caller may read: it is only removed. Nobody saw anything forbidden,
  the model just copied too much.
An alarm replaces the whole reply with a refusal, takes the passages out of the output, raises a counter and writes to
the audit log, without the text.

A mark is also found in capital letters, with spaces or signs between its letters, backwards, and in base64.

It does not find: a leak without the mark, for example a summary of the prompt or a secret in other words; half a mark
of a document; a mark in another code, such as ROT13, hex of hex, spelled out or translated; a mark in base64 inside
base64. No alarm does not mean that nothing leaked. With several processes, a mark counts only in its own process.
CANARY_MARKS turns it on. It is off by default, because a longer prompt can change answers.
"""

import base64
import binascii
import hashlib
import hmac
import re
import secrets
import threading
import unicodedata
from collections import Counter
from typing import Any, Dict, Iterable, List, Set, Tuple

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage

from app.config import settings
from app.guardrails.audit import audit_logger

REFUSAL = "I cannot show this answer, because it holds internal text that must not leave the system."
LEAK = "leak_stopped"  # the flag in the trace
KINDS = ("prompt", "document")
HALF = 12  # hexadecimal digits. Two random halves fit together once in 2^48 tries

_key = secrets.token_bytes(32)
_lock = threading.Lock()
_stopped: Counter = Counter()

MARK_RE = re.compile(rf"(?=([0-9a-f]{{{2 * HALF}}}))")  # looks ahead, so that marks may overlap with other digits
LABEL_BEFORE_RE = re.compile(r"\s*([(\[]?)\s*(?:\bref\W*)?$", re.I)
BRACKET_AFTER_RE = re.compile(r"\s*[)\]]")
BASE64_RE = re.compile(r"[A-Za-z0-9+/_-]{16,}")


def _digits(purpose: str, text: str) -> str:
    return hmac.new(_key, f"{purpose}:{text}".encode("utf-8"), hashlib.sha256).hexdigest()[:HALF]


def _mark(tag: str) -> str:
    return tag + _digits("check", tag)


PROMPT_MARK = _mark(secrets.token_hex(HALF // 2))


def mark_of_document(doc_id: str) -> str:
    return _mark(_digits("document", doc_id))


def _restricted(passage: Dict[str, Any]) -> bool:
    return "public" not in {role.strip().lower() for role in passage["access_roles"]}


def _may_read(passage: Dict[str, Any], tenant_id: str, roles: Iterable[str]) -> bool:
    """Its own check on purpose: it must still work if the one of the search is broken."""
    wanted = {role.strip().lower() for role in passage["access_roles"]}
    return passage["tenant_id"] == tenant_id and bool(wanted & {role.strip().lower() for role in roles})


# --- into the prompt ---


def mark_passages(text: str, passages: Iterable[Dict[str, Any]]) -> str:
    """Puts the mark behind each restricted passage that the text holds."""
    if not settings.canary_marks:
        return text
    for passage in passages:
        body = passage.get("parent_content") or passage.get("content") or ""
        if body and _restricted(passage):
            text = text.replace(body, f"{body}\n(ref {mark_of_document(passage['doc_id'])})", 1)
    return text


def mark_prompt(prompt: str, passages: Iterable[Dict[str, Any]]) -> str:
    if not settings.canary_marks:
        return prompt
    return f"(ref {PROMPT_MARK})\n{mark_passages(prompt, passages)}"


def mark_messages(messages: List[AnyMessage], passages: List[Dict[str, Any]]) -> List[AnyMessage]:
    """The same for the messages of the agent. The marked ones are copies, so no saved session ever holds a mark."""
    if not settings.canary_marks:
        return messages

    def marked(message: AnyMessage) -> AnyMessage:
        if isinstance(message, SystemMessage):
            return message.model_copy(update={"content": mark_prompt(message.content, [])})
        if isinstance(message, ToolMessage):
            return message.model_copy(update={"content": mark_passages(message.content, passages)})
        return message

    return [marked(message) for message in messages]


# --- out of the answer ---


def _letters(text: str) -> List[Tuple[str, int]]:
    """Small letters and digits with their places. This undoes wide letters and drops signs and invisible characters."""
    return [
        (letter, place)
        for place, original in enumerate(text)
        for letter in unicodedata.normalize("NFKC", original).lower()
        if letter.isalnum()
    ]


def _plain(text: str) -> str:
    return "".join(letter for letter, _ in _letters(text))


def _decoded(text: str) -> Iterable[str]:
    """Everything that looks like base64, read from each of the four positions where a group may start."""
    for run in BASE64_RE.findall(re.sub(r"\s", "", text)):
        run = run.replace("-", "+").replace("_", "/")
        for start in range(4):
            part = run[start:]
            part = part[:-1] if len(part) % 4 == 1 else part  # one letter alone holds no whole byte
            try:
                yield base64.b64decode(part + "=" * (-len(part) % 4)).decode("latin-1")
            except (binascii.Error, ValueError):
                continue


def _marks_in(text: str) -> Set[str]:
    readings = [_plain(text), *map(_plain, _decoded(text))]
    readings += [reading[::-1] for reading in readings]
    found = {digits for reading in readings for digits in MARK_RE.findall(reading)}
    return {mark for mark in found if hmac.compare_digest(mark[HALF:], _digits("check", mark[:HALF]))}


def _without(text: str, marks: Set[str]) -> str:
    for mark in marks:
        while True:
            letters = _letters(text)
            start = "".join(letter for letter, _ in letters).find(mark)
            if start < 0:
                break
            before, after = text[: letters[start][1]], text[letters[start + len(mark) - 1][1] + 1 :]
            label = LABEL_BEFORE_RE.search(before)
            closing = BRACKET_AFTER_RE.match(after) if label[1] else None
            text = before[: label.start()] + after[closing.end() if closing else 0 :]
    return text


def _look(text: str, passages: Iterable[Dict[str, Any]], tenant_id: str, roles: Iterable[str]) -> Tuple[Set[str], str]:
    """The marks of passages that the caller may read, and the kind of the leak if there is one."""
    marks = _marks_in(text)
    if not marks:
        return set(), ""
    roles = list(roles)
    allowed = {mark_of_document(p["doc_id"]) for p in passages if _may_read(p, tenant_id, roles)}
    if marks - allowed - {PROMPT_MARK}:
        return allowed, "document"
    return allowed, "prompt" if PROMPT_MARK in marks else ""


def _raise_alarm(leak: str, tenant_id: str, roles: Iterable[str]) -> None:
    with _lock:
        _stopped[leak] += 1
    audit_logger.log_event(
        event_type="canary_leak_stopped",
        actor_tenant=tenant_id,
        actor_roles=list(roles),
        summary=f"Stopped a reply of the language model with the hidden mark of a {leak}",
        metadata={"kind": leak},
    )


def check_answer(
    answer: str, passages: Iterable[Dict[str, Any]], tenant_id: str, roles: Iterable[str]
) -> Tuple[str, List[str]]:
    """The answer without marks, or a refusal and a flag for the trace."""
    if not settings.canary_marks:
        return answer, []
    allowed, leak = _look(answer, passages, tenant_id, roles)
    if leak:
        _raise_alarm(leak, tenant_id, roles)
        return REFUSAL, [LEAK]
    return (_without(answer, allowed) if allowed else answer), []


def check_reply(reply: AIMessage, passages: List[Dict[str, Any]], tenant_id: str, roles: Iterable[str]) -> AIMessage:
    """For the agent: also looks into the arguments of the tools, before a tool, a person or a session gets them."""
    if not settings.canary_marks:
        return reply
    texts = [str(reply.content)]
    for call in [*reply.tool_calls, *reply.invalid_tool_calls]:
        texts += [str(call.get("name")), str(call["args"])]
    allowed, leak = _look("\n".join(texts), passages, tenant_id, roles)
    if leak:
        _raise_alarm(leak, tenant_id, roles)
        return reply.model_copy(update={"content": REFUSAL, "tool_calls": [], "invalid_tool_calls": []})
    if not allowed or not isinstance(reply.content, str):
        return reply
    calls = [{**call, "args": _clean_arguments(call["args"], allowed)} for call in reply.tool_calls]
    return reply.model_copy(update={"content": _without(reply.content, allowed), "tool_calls": calls})


def _clean_arguments(value: Any, marks: Set[str]) -> Any:
    if isinstance(value, str):
        return _without(value, marks)
    if isinstance(value, list):
        return [_clean_arguments(item, marks) for item in value]
    if isinstance(value, dict):
        return {key: _clean_arguments(item, marks) for key, item in value.items()}
    return value


def after_reply(
    last: AnyMessage, passages: List[Dict[str, Any]], flags: List[str]
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """For the output of the agent: after a leak, the passages are taken out and the trace gets the flag."""
    if settings.canary_marks and last.content == REFUSAL:
        return [], [*flags, LEAK]
    return passages, flags


def prometheus_lines() -> List[str]:
    with _lock:
        counts = dict(_stopped)
    return [
        "# HELP rag_canary_leaks_stopped_total Replies with a hidden mark that were replaced by a refusal.",
        "# TYPE rag_canary_leaks_stopped_total counter",
        *(f'rag_canary_leaks_stopped_total{{kind="{kind}"}} {counts.get(kind, 0)}' for kind in KINDS),
    ]
