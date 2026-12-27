"""Larger models that are only prompted, through a local Ollama server. They get the same prompt as the tuned grader."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional, Sequence

import requests

from finetuning.grading import LABELS, make_prompt, parse_label

CONTEXT = 4096
REPLY_TOKENS = 200
GRADE = {"type": "string", "enum": list(LABELS)}  # the reply can only be one of the labels
FORMATS: Dict[str, Dict[str, Any]] = {
    "word": GRADE,
    "object": {"type": "object", "properties": {"grade": GRADE}, "required": ["grade"]},
    "reason": {
        "type": "object",
        "properties": {"reason": {"type": "string"}, "grade": GRADE},
        "required": ["reason", "grade"],
    },
}
LAST_LINE = {
    "object": 'Reply with JSON: {"grade": "sufficient", "partial" or "insufficient"}',
    "reason": 'Reply with JSON: {"reason": "one short sentence", "grade": "sufficient", "partial" or "insufficient"}',
}


def ask(question: str, passages: Sequence[str], style: str) -> str:
    """The prompt of the tuned grader. Only its last line changes with the format of the reply."""
    prompt = make_prompt(question, passages)
    return prompt if style == "word" else prompt.rsplit("\n", 1)[0] + "\n" + LAST_LINE[style]


def read_reply(text: str, style: str) -> Optional[str]:
    if style == "word":
        return parse_label(text)
    try:
        return parse_label(json.loads(text)["grade"])
    except (ValueError, KeyError, TypeError, AttributeError):
        return None  # cut off before the grade


def grade(examples: Sequence[Mapping[str, Any]], model: str, base_url: str, style: str = "word") -> List[Dict[str, Any]]:
    rows = []
    for example in examples:
        response = requests.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": ask(example["question"], example["passages"], style)}],
                "format": FORMATS[style],
                "think": False,
                "stream": False,
                "options": {"temperature": 0, "seed": 0, "num_ctx": CONTEXT, "num_predict": REPLY_TOKENS},
            },
            timeout=300,
        )
        response.raise_for_status()
        reply = response.json()
        tokens = reply.get("prompt_eval_count", 0)
        if tokens >= CONTEXT - REPLY_TOKENS:
            raise SystemExit(f"{example['id']}: the prompt fills the context of {CONTEXT} tokens and was probably cut.")
        rows.append(
            {
                "id": example["id"],
                "group": example.get("group", example["id"]),
                "type": example.get("type"),
                "label": example["label"],
                "predicted": read_reply(reply["message"]["content"], style),
                "tokens": tokens,
                "ms": round((reply["total_duration"] - reply.get("load_duration", 0)) / 1e6, 1),
            }
        )
    return rows


def memory_mib(model: str, base_url: str) -> Dict[str, int]:
    """Memory that the loaded model uses, on the GPU and in total."""
    response = requests.get(f"{base_url.rstrip('/')}/api/ps", timeout=30)
    response.raise_for_status()
    for item in response.json()["models"]:
        if item["name"] == model:
            return {"gpu_mib": round(item["size_vram"] / 2**20), "total_mib": round(item["size"] / 2**20)}
    return {}
