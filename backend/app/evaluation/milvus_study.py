"""Counts what a Milvus version finds, and writes the report. scripts/milvus_check.py asks the real Milvus."""

from __future__ import annotations

import random
from itertools import combinations
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

BEST = 10
TENANTS, ROLES = ("north", "south", "west"), ("board", "care", "finance", "lab", "law", "staff")
# How many passages one of these roles opens. "board" is rare, as in a real company
OPENS = {"board": 0.01, "care": 0.05, "finance": 0.1, "lab": 0.2, "law": 0.05, "staff": 0.6}
CALLERS = [(tenant, roles) for tenant in TENANTS for size in (1, 2) for roles in combinations(ROLES, size)]
MOMENTS = {"new": "right after storing", "settled": "with the finished index", "restarted": "after a restart"}

Rights = Tuple[str, Tuple[str, ...]]


def random_rights(count: int, seed: int) -> List[Rights]:
    """A tenant and the roles for each passage. Simulated, because the real corpus has only a few different rights."""
    dice = random.Random(seed)
    result = []
    for _ in range(count):
        roles = tuple(role for role in ROLES if dice.random() < OPENS[role])
        result.append((dice.choice(TENANTS), roles or ("staff",)))
    return result


def readable(rights: Sequence[Rights], tenant: str, roles: Sequence[str]) -> List[int]:
    return [row for row, (owner, needed) in enumerate(rights) if owner == tenant and set(roles) & set(needed)]


def similarities(question: Sequence[float], vectors: np.ndarray, names: Sequence[str], rows: Sequence[int]) -> Dict[str, float]:
    """The exact answer, calculated with every vector."""
    asked = np.asarray(question, dtype=np.float32)
    some = vectors[list(rows)]
    scores = some @ (asked / np.linalg.norm(asked)) / np.linalg.norm(some, axis=1) if len(rows) else []
    return {names[row]: float(score) for row, score in zip(rows, scores)}


def share_found(found: Sequence[str], similar: Dict[str, float], best: int = BEST) -> float:
    """The share of the best passages that came back. A passage with the same similarity is as good."""
    wanted = min(best, len(similar))
    if not wanted:
        return 1.0
    limit = sorted(similar.values(), reverse=True)[wanted - 1] - 1e-5
    return sum(similar.get(name, -2.0) >= limit for name in set(found[:best])) / wanted


def _problems(name: str, row: Dict[str, Any]) -> List[str]:
    forbidden = sum(look["forbidden"] for look in row["looks"].values())
    lost, worse = row["passages"] - row["came_back"], row["questions"] - row["as_good"]
    return [
        text
        for wrong, text in (
            (forbidden, f"{name} returned {forbidden} forbidden passages."),
            (lost, f"{name} lost {lost} passages in the restart."),
            (worse, f"{name} found worse passages than the search in memory for {worse} questions."),
            (not row["vectors_right"], f"{name} returned other vectors after the restart."),
            (not row["new_found"], f"{name} did not find a new passage at once."),
            (not row["erased_gone"], f"{name} still returned an erased document."),
        )
        if wrong
    ]


def milvus_report(rows: Dict[str, Dict[str, Any]], computer: str) -> str:
    problems = [text for name, row in rows.items() for text in _problems(name, row)]
    first = next(iter(rows.values()))
    lines = [
        "# Two versions of Milvus",
        "",
        f"Measured with `scripts/milvus_check.py` on {computer}, with the {first['passages']:,} real passages and the "
        f"{first['questions']} `dev` questions. For the second table, the rights of the passages are **simulated**: "
        f"{len(TENANTS)} companies and {len(ROLES)} roles, chosen at random, and {len(CALLERS)} kinds of callers. "
        "Some of them may read only a handful of passages. The right answer is calculated without Milvus.",
        "",
        "## In short",
        "",
        *([f"- {text}" for text in problems] or ["- No version returned a forbidden passage, lost one in a restart or missed a new one."]),
        "",
        "## The same search",
        "",
        "The search in memory compares the question with every passage, so it is exact. Some passages have the same similarity, and "
        "their order is chance. So a question can end with other passages although the list from Milvus is as good.",
        "",
        "| Version | Same passages in the end | List as good as in memory | Time to store all passages | Time to load them after a restart |",
        "|---|---:|---:|---:|---:|",
        *(
            f"| {name} | {row['same']} of {row['questions']} | {row['as_good']} of {row['questions']} | {row['stored_s']:.1f} s | {row['loaded_s']:.1f} s |"
            for name, row in rows.items()
        ),
        "",
        "## Callers with few rights",
        "",
        f"The share of the best {BEST} allowed passages that Milvus finds at the first try. If too few come back, the app asks again.",
        "",
        "| Version | Moment | All callers | Callers with less than 100 passages | Worst caller | Forbidden | Median time |",
        "|---|---|---:|---:|---:|---:|---:|",
        *(
            f"| {name} | {MOMENTS[when]} | {look['all']:.3f} | {look['few']:.3f} | {look['worst']:.3f} | {look['forbidden']} | {look['ms']:.1f} ms |"
            for name, row in rows.items()
            for when, look in row["looks"].items()
        ),
        "",
        "Right after storing, the same callers on a server **without our setting** for new passages (`enableIndex: false`):",
        "",
        "| Version | All callers | Callers with less than 100 passages | Worst caller |",
        "|---|---:|---:|---:|",
        *(
            f"| {name} | {look['all']:.3f} | {look['few']:.3f} | {look['worst']:.3f} |"
            for name, look in ((name, row["without_our_setting"]) for name, row in rows.items())
        ),
        "",
        "## Memory",
        "",
        "| Version | Moment | Milvus | All three containers |",
        "|---|---|---:|---:|",
        *(
            f"| {name} | {MOMENTS.get(when, when)} | {used['milvus']:,.0f} MB | {sum(used.values()):,.0f} MB |"
            for name, row in rows.items()
            for when, used in row["memory_mb"].items()
        ),
        "",
        "## Are the ways around the faults of 2.3 still needed?",
        "",
        "| Version | Found with the index that Milvus chooses itself | Returns the vectors with the metric COSINE | Deletes with a filter |",
        "|---|---:|---|---|",
    ]
    for name, row in rows.items():
        old = row["old_faults"]
        yes = {True: "yes", False: "no"}
        lines.append(f"| {name} | {old['the usual index']:.3f} | {yes[old['vectors with COSINE']]} | {yes[old['delete by filter']]} |")
    return "\n".join(lines) + "\n"
