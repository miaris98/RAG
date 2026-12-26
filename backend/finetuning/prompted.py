"""Larger models that are only prompted, through a local Ollama server. They get the same prompt as the tuned grader."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

import requests

from finetuning.grading import LABELS, make_prompt, parse_label

CONTEXT = 4096


def grade(examples: Sequence[Mapping[str, Any]], model: str, base_url: str) -> List[Dict[str, Any]]:
    rows = []
    for example in examples:
        response = requests.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": make_prompt(example["question"], example["passages"])}],
                "format": {"type": "string", "enum": list(LABELS)},  # the reply can only be one of the labels
                "think": False,
                "stream": False,
                "options": {"temperature": 0, "seed": 0, "num_ctx": CONTEXT, "num_predict": 10},
            },
            timeout=300,
        )
        response.raise_for_status()
        reply = response.json()
        tokens = reply.get("prompt_eval_count", 0)
        if tokens >= CONTEXT - 10:
            raise SystemExit(f"{example['id']}: the prompt fills the context of {CONTEXT} tokens and was probably cut.")
        rows.append(
            {
                "id": example["id"],
                "group": example.get("group", example["id"]),
                "type": example.get("type"),
                "label": example["label"],
                "predicted": parse_label(reply["message"]["content"]),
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
