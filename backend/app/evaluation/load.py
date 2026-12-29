"""How much traffic the search can take. The requests start at planned times, no matter if the API keeps up.

Clients that wait for an answer before they send the next question slow down together with the API and hide the problem.
Real users do not wait for each other.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Reply:
    planned: float
    sent: float
    finished: float
    ok: bool

    @property
    def seconds(self) -> float:
        """From the planned start, so that a delayed sending counts as waiting."""
        return self.finished - self.planned


def arrivals(rate: float, seconds: float, seed: int = 0) -> List[float]:
    """Start times of independent requests (a Poisson process) with `rate` requests per second on average."""
    rng, now, times = random.Random(seed), 0.0, []
    while (now := now + rng.expovariate(rate)) < seconds:
        times.append(now)
    return times


def percentile(values: Sequence[float], share: float) -> Optional[float]:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))] if ordered else None


def summarize(replies: Sequence[Reply], seconds: float, goal: float) -> Dict[str, Any]:
    """`good_per_second` (goodput) counts only the answers that came within `goal` seconds."""
    times = [reply.seconds for reply in replies if reply.ok]
    good = sum(time <= goal for time in times)
    return {
        "sent": len(replies),
        "failed": len(replies) - len(times),
        "in_time": good / len(replies) if replies else None,
        "good_per_second": good / seconds,
        "p50": percentile(times, 0.5),
        "p95": percentile(times, 0.95),
    }


def breaking_point(table: Sequence[Dict[str, Any]], share: float = 0.95) -> Optional[float]:
    """The highest rate at which this share of the answers came in time, at this rate and at all lower ones."""
    held = None
    for row in sorted(table, key=lambda row: row["rate"]):
        if row["in_time"] is None or row["in_time"] < share:
            break
        held = row["rate"]
    return held


PARTS = {
    "cross_encoder_ms": "Reranker", "dense_search_ms": "Search by meaning, with the vector of the question",
    "bm25_search_ms": "Search for words", "entity_graph_ms": "Search for names (entity graph)",
    "rrf_and_parent_promotion_ms": "Joining the three searches", "rbac_prefilter_ms": "Checking the rights",
    "spelling_ms": "Typo correction", "other": "Everything else, also the network",
}  # fmt: skip


def parts_of_a_search(searches: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    """The mean milliseconds of each part, the largest one first. `total_ms` is measured by the client."""
    names = {name for search in searches for name in search if name != "total_ms"}
    parts = {name: sum(search.get(name, 0.0) for search in searches) / len(searches) for name in names}
    parts["other"] = sum(search["total_ms"] for search in searches) / len(searches) - sum(parts.values())
    return dict(sorted(parts.items(), key=lambda part: -part[1]))


def memory_steps(seen: Sequence[Tuple[str, float]]) -> Dict[str, float]:
    """`seen` holds the memory of the process after each step. The result says what each step added."""
    before = [0.0, *(megabytes for _, megabytes in seen)]
    return {name: megabytes - earlier for (name, megabytes), earlier in zip(seen, before)}


def _parts_report(runs: Mapping[str, Mapping[str, Any]]) -> List[str]:
    lines: List[str] = []
    for name, run in runs.items():
        if "parts" in run:
            total = sum(run["parts"].values())
            lines += [
                "", f"## Where the time goes ({name})", "", f"The mean of {run.get('alone', 'some')} searches, one after the other.",
                "", "| Part of a search | Time | Share |", "| :-- | --: | --: |",
            ]  # fmt: skip
            lines += [f"| {PARTS.get(part, part)} | {ms:.0f} ms | {ms / total:.0%} |" for part, ms in run["parts"].items()]
        if "memory" in run:
            lines += [
                "", f"## The memory of one API process ({name})", "",
                "What each step of the start adds to the memory that only this process uses. The privacy filter is off.",
                "", "| Step | Adds |", "| :-- | --: |",
            ]  # fmt: skip
            lines += [f"| {step} | {megabytes:,.0f} MB |" for step, megabytes in run["memory"].items()]
            lines.append(f"| Together | {sum(run['memory'].values()):,.0f} MB |")
    return lines


def budget_row(budget: Optional[float], answers: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """`answers` hold the seconds and the skipped steps of each question."""
    times = [answer["seconds"] for answer in answers]
    skipped = [step for answer in answers for step in answer["skipped"]]
    return {
        "budget": budget,
        "questions": len(answers),
        "p50": percentile(times, 0.5),
        "p95": percentile(times, 0.95),
        "slowest": max(times),
        "in_time": sum(budget is None or time <= budget for time in times) / len(times),
        "from_the_model": 1 - sum("model_answer" in answer["skipped"] for answer in answers) / len(answers),
        "skipped": {step: skipped.count(step) for step in sorted(set(skipped))},
    }


def budget_report(rows: Sequence[Dict[str, Any]], passages: int) -> str:
    lines = [
        "# What a Time Budget Does",
        "",
        f"Measured with `scripts/load_test.py budget` on {rows[0]['questions']} dev questions and {passages:,} passages, "
        "one question at a time. Search and reranker are real. **The language model is simulated:** it waits as long as "
        "the local model needed for the same question in the saved baseline run and then repeats that answer. The row "
        "without a budget holds the times of that saved run.",
        "",
        "| Budget | Median | 95 % within | Slowest | Within the budget | Written by the model | Steps given up |",
        "| :-- | --: | --: | --: | --: | --: | :-- |",
    ]
    for row in rows:
        steps = ", ".join(f"{step} {number}" for step, number in row["skipped"].items()) or "none"
        lines.append(
            f"| {'none' if row['budget'] is None else format(row['budget'], 'g') + ' s'} | {row['p50']:.2f} s | "
            f"{row['p95']:.2f} s | {row['slowest']:.2f} s | {'-' if row['budget'] is None else format(row['in_time'], '.0%')} | "
            f"{row['from_the_model']:.0%} | {steps} |"
        )
    lines += [
        "",
        "An answer that the model did not write consists of copied passages with their sources. This table says nothing "
        "about how good the answers are.",
    ]
    return "\n".join(lines) + "\n"


VERSIONS = {
    "before": "one lock for the whole search",
    "after": "every search reads a snapshot of the index",
    "now": "the same way, measured again before specification 003",
    "onnx": "the reranker in the ONNX format, with four questions at a time (specification 003, step 2)",
}


def load_report(runs: Dict[str, Dict[str, Any]]) -> str:
    first = next(iter(runs.values()))
    lines = [
        "# How Much Traffic the Search Can Take",
        "",
        f"Measured with `scripts/load_test.py` on a laptop with {first['cores']} processor threads and "
        f"{first['passages']:,} passages, through the real HTTP API, without a language model. The requests arrive "
        f"independently of each other. An answer is in time if it comes within {first['goal']:g} seconds after the "
        "planned start. It counts as failed if it holds other passages than without load. After the first rate at "
        "which fewer than half of the answers are in time, the test stops. The numbers of one short run vary, so only "
        "large differences mean something.",
        "",
        "| Version | Requests per second | Sent | Failed | In time | Good answers per second | Median | 95 % within |",
        "| :-- | --: | --: | --: | --: | --: | --: | --: |",
    ]
    for name, run in runs.items():
        for row in run["rates"]:
            times = " | ".join("-" if row[key] is None else f"{row[key]:.2f} s" for key in ("p50", "p95"))
            lines.append(
                f"| {name} | {row['rate']:g} | {row['sent']} | {row['failed']} | {row['in_time']:.0%} | "
                f"{row['good_per_second']:.1f} | {times} |"
            )
    lines += ["", "The names of the versions:", "", *(f"- {name}: {VERSIONS.get(name, 'not described')}" for name in runs)]
    lines += ["", "The highest rate at which 95 % of the answers came in time:", ""]
    for name, run in runs.items():
        point = breaking_point(run["rates"])
        lines.append(f"- {name}: " + (f"{point:g} per second" if point else "none of the tested rates"))
    lines += [
        "",
        "## While a long document is added",
        "",
        "One search per second, and one new document with several hundred passages.",
        "",
        "| Version | Adding took | Searches in time | Search, 95 % within | Slowest search | Slowest health check |",
        "| :-- | --: | --: | --: | --: | --: |",
    ]
    for name, run in runs.items():
        adding = run["adding"]
        lines.append(
            f"| {name} | {adding['seconds']:.1f} s | {adding['in_time']:.0%} | {adding['search_p95']:.2f} s | "
            f"{adding['search_max']:.2f} s | {adding['health_max']:.2f} s |"
        )
    return "\n".join(lines + _parts_report(runs)) + "\n"
