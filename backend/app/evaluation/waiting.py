"""Where the time of an answer goes: before the model, until its first word, while it writes, and in the checks after."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from app.evaluation.load import percentile


def record_of(trace: Dict[str, Any]) -> Dict[str, Any]:
    names = ("first_token_ms", "model_wait_ms", "tokens_per_second", "tokens_in", "tokens_out", "retry_count")
    speed, tokens = trace["tokens_per_second"], trace["tokens_out"]
    return {
        **{name: trace[name] for name in names},
        "total_ms": trace["total_latency_ms"],
        "writing_ms": 1000 * (tokens - 1) / speed if speed else 0.0,
    }


def waiting_report(records: Sequence[Dict[str, Any]], model: str) -> str:
    """Only answers that the model wrote in one round. A second round would count as waiting for the first word."""
    rows = [row for row in records if row["first_token_ms"] is not None and not row.get("retry_count")]
    seconds: Dict[str, List[float]] = {
        "Before the model is asked": [row["first_token_ms"] - row["model_wait_ms"] for row in rows],
        "Until its first word": [row["model_wait_ms"] for row in rows],
        "Until its last word": [row["writing_ms"] for row in rows],
        "Checks after it": [row["total_ms"] - row["first_token_ms"] - row["writing_ms"] for row in rows],
        "**The whole answer**": [row["total_ms"] for row in rows],
    }
    slope, start = np.polyfit([row["tokens_in"] for row in rows], [row["model_wait_ms"] / 1000 for row in rows], 1)
    shown = [f"{percentile([row[name] for row in rows], 0.5) / 1000:.1f} s" for name in ("first_token_ms", "total_ms")]
    speed = percentile([row["tokens_per_second"] for row in rows if row["tokens_per_second"]], 0.5)
    lines = [
        "# Why Does an Answer Feel Slow?",
        "",
        f"Measured with `scripts/evaluate.py waiting`: the `dev` questions, one after the other, with the real search and "
        f"`{model}` on the graphics card of a laptop. It covers {len(rows)} of {len(records)} questions. The others got "
        "an answer without the model or needed a second round.",
        "",
        "| Part | Median | 95 % within |",
        "| :-- | --: | --: |",
    ]
    for name, values in seconds.items():
        lines.append(f"| {name} | {percentile(values, 0.5) / 1000:.1f} s | {percentile(values, 0.95) / 1000:.1f} s |")
    lines += [
        "",
        "The medians of the parts do not add up to the median of the whole.",
        "",
        "## What this means",
        "",
        f"- **Reading the prompt** takes {1000 * slope:.1f} s for each 1,000 tokens"
        f"{f', and {start:.1f} s in any case' if start >= 0.05 else ''}. The median prompt has {percentile([row['tokens_in'] for row in rows], 0.5):,} tokens. So fewer or shorter passages "
        "make the first word come earlier.",
        f"- **Writing** goes at {speed:.0f} tokens per second in the middle. So a shorter answer ends earlier.",
        f"- **The user sees nothing before the end.** If the app showed each word at once, the first one would come after "
        f"{shown[0]} instead of {shown[1]} in the middle.",
        "",
        "The app still waits, on purpose. After the last word, it checks the sources, removes unknown links and looks for "
        "hidden marks. A word that somebody has read cannot be taken back. Meanwhile, `/query-stream` tells the user "
        "which step is running.",
    ]  # fmt: skip
    return "\n".join(lines) + "\n"
