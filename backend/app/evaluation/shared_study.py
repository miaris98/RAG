"""Compares the search in the memory of one process with the one that asks only Milvus, and writes the report.

scripts/shared_study.py asks the real Milvus. The rules were fixed before the first run:
- SC-5 of specification 003: on the `dev` questions, the new search must not lose more than 0.05 of the evidence. The 95 %
  interval of the difference has to exclude such a loss.
- The entity graph moves into Milvus only if the search with it is clearly better on the `dev` questions: the 95 %
  interval of the gain is above 0 for the evidence in the result, or for the evidence in the passages for the reranker.

The last score and the number of passages that the graph reads were added when the first result was known. They decide
nothing.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from app.evaluation.scoring import Estimate

TODAY, NO_GRAPH, SHARED = "In memory, with the graph (before)", "In memory, without the graph", "Only in Milvus"
WAYS = (TODAY, NO_GRAPH, SHARED)
SCORES = ("Evidence in the 5 results", "MRR", "Evidence in the passages for the reranker", "Evidence that reaches the model")
MOST_LOST = 0.05


INACCURACY = 1e-4  # Milvus calculates with fewer digits


def lists_alike(mine: Mapping[str, float], found: Mapping[str, float], limit: int) -> bool:
    """True if `found` holds the best ones of `mine`. Passages with the same score may change places."""
    best = sorted(mine.values(), reverse=True)[:limit]
    if len(found) != len(best):
        return False
    return not best or min(mine.get(name, 0.0) for name in found) >= best[-1] * (1 - INACCURACY)


def difference(rows: Mapping[str, Sequence[Sequence[float]]], a: str, b: str, score: int, groups: Dict[str, str]) -> Optional[Estimate]:
    """b - a, question by question. None if it is the same for every question."""
    from app.evaluation.fusion_weights import _gain  # it reads the settings of the app, and the script has to set them first

    return _gain(np.array(rows[a])[:, score], np.array(rows[b])[:, score], groups)


def loses_too_much(gain: Optional[Estimate]) -> bool:
    return gain is not None and gain.low < -MOST_LOST


def _shown(gain: Optional[Estimate]) -> str:
    return "the same for every question" if gain is None else f"{gain.mean:+.3f} ({gain.low:+.3f} to {gain.high:+.3f})"


def shared_report(run: Dict[str, Any], computer: str) -> str:
    sets, words, rights, facts, times, memory = (run[key] for key in ("sets", "words", "rights", "facts", "times", "memory"))
    dev = sets["dev"]
    lost = difference(dev["scores"], TODAY, SHARED, 0, dev["groups"])
    gains = [difference(dev["scores"], NO_GRAPH, TODAY, score, dev["groups"]) for score in (0, 2)]
    graph_is_better = any(gain is not None and gain.low > 0 for gain in gains)
    only_milvus = difference(dev["scores"], NO_GRAPH, SHARED, 0, dev["groups"])
    before, after = memory["memory"], memory["milvus"]
    lines = [
        "# The search without a memory",
        "",
        f"With `PASSAGES_IN=milvus`, an API process keeps no passages, words or vectors. Measured with `scripts/shared_study.py` on "
        f"{computer}, with Milvus {run['version']}, the {run['passages']:,} real passages and the real models.",
        "",
        "## In short",
        "",
        f"- **SC-5 is {'missed' if loses_too_much(lost) else 'met'}.** Evidence in the 5 results on the `dev` questions, against the "
        f"search before: {_shown(lost)}. The interval has to exclude a loss of more than {MOST_LOST}.",
        f"- **Milvus alone, against the same search in memory without the graph:** {_shown(only_milvus)}.",
        f"- **The entity graph {'moves into Milvus' if graph_is_better else 'does not move into Milvus'}.** It is "
        f"{'' if graph_is_better else 'not '}clearly better on the `dev` questions. For half of the questions it reads "
        f"{run['graph_reads']['median']:,.0f} or more of the {run['passages']:,} passages. In the memory that is possible, but as a question "
        "to a database it would not work for a large corpus.",
        f"- **Forbidden passages returned by the keyword search:** {rights['forbidden']}, for {rights['callers']} random callers.",
        f"- **Memory of one API process:** the passages take {before['passages']:,.0f} MB in the process and {after['passages']:,.0f} MB "
        "without them.",
        "",
        "Rules, written down before the first run: on the `dev` questions, the 95 % interval must exclude a loss of more than "
        f"{MOST_LOST}. The graph moves into Milvus only if its gain is clearly above 0 there, in the results or in the passages for the "
        "reranker.",
        "",
        "The model reads only passages with enough relevance. The last score counts these. It was added when the first result was known, "
        "so it decides nothing.",
        "",
        "## The whole search",
        "",
    ]
    for name, one in sets.items():
        count = len(one["groups"])
        lines += [
            f"### {one['title']}",
            "",
            f"{count} questions." + ("" if name == "dev" else " They do not decide anything here."),
            "",
            "| Way | " + " | ".join(f"{score} | Against the first line" for score in SCORES) + " |",
            "|---|" + "---:|---|" * len(SCORES),
        ]
        for way in WAYS:
            cells = [way]
            for score in range(len(SCORES)):
                cells.append(f"{np.array(one['scores'][way])[:, score].mean():.3f}")
                cells.append("" if way == TODAY else _shown(difference(one["scores"], TODAY, way, score, one["groups"])))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "## Only the keyword search",
        "",
        f"The first {words['limit']} passages for {words['questions']} questions, from our own BM25 in memory and from the one of Milvus.",
        "",
        "| | |",
        "|---|---:|",
        f"| The same passages | {words['same']} of {words['questions']} |",
        f"| As good: only passages with the same score changed places | {words['as_good']} of {words['questions']} |",
        f"| Largest difference of one score | {words['largest']:.4%} |",
        "",
        "In a first try, the scores differed by up to 0.6 %. The reason was a fault of our own index: it counted a passage twice if a "
        "document repeats it. That is repaired, and now both give the same scores.",
        "",
        "### Who counts for how rare a word is?",
        "",
        "Milvus describes neither of these, so they were tested.",
        "",
        "| Question | Answer |",
        "|---|---|",
        f"| Do passages count that the caller may not read? | {'Yes, as before' if facts['forbidden_count'] else 'No'} |",
        f"| Do erased passages still count? | {'Yes, until Milvus cleans up. They are not returned' if facts['erased_count'] else 'No'} |",
        "",
        "### Callers with few rights",
        "",
        f"The rights are **simulated**: 3 companies and 6 roles, chosen at random. The right answer is calculated without Milvus. The share "
        f"of the best 10 allowed passages that came back: {rights['share']:.3f} on average, {rights['worst']:.3f} for the worst caller.",
        "",
        "## Time",
        "",
        "The median time of the first searches, for all versions of a question together and without the search model and the reranker.",
        "",
        "| Way | Search by meaning | Keywords | Graph | Rights and last look | Together |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for way in WAYS:
        one = times[way]
        parts = [one[key] for key in ("dense", "words", "graph", "rest")]
        lines.append(f"| {way} | " + " | ".join(f"{part:.1f} ms" for part in [*parts, sum(parts)]) + " |")
    lines += [
        "",
        "While another program stores documents, a search takes longer. How much depends on how fresh the answer has to be:",
        "",
        "| Kind of read | Median | What it sees |",
        "|---|---:|---|",
        f"| `Session` (before) | {run['while_writing']['Session']:.0f} ms | What this program wrote |",
        f"| `Strong` (now) | {run['while_writing']['Strong']:.0f} ms | What any program wrote |",
        "",
        "## Memory of one API process",
        "",
        "Only the memory that the process does not share. Both load the same models and the client of Milvus.",
        "",
        "| | Passages in memory | Passages in Milvus |",
        "|---|---:|---:|",
        f"| After the start with all models | {before['start']:,.0f} MB | {after['start']:,.0f} MB |",
        f"| For the passages | {before['passages']:,.0f} MB | {after['passages']:,.0f} MB |",
        f"| For the first {memory['searches']} searches | {before['searches']:,.0f} MB | {after['searches']:,.0f} MB |",
        f"| Together | {before['together']:,.0f} MB | {after['together']:,.0f} MB |",
        "",
        "## How far to trust this",
        "",
        "- An AI wrote and checked the questions, and no person did.",
        "- With this many questions, only large differences can be seen.",
        "- Everything ran on one laptop, and Milvus was on the same computer. Over a network each question takes longer.",
        "",
    ]
    return "\n".join(lines)
