"""Checks the answers that the search gave while the app moved to another embedding model (N48).

A passage carries its similarity to the question. Both models are known afterwards, so this number can be calculated
again for each of them. If it fits neither the one nor the other for all passages of an answer, two models were mixed.

Some answers hold no passage of the vector search. So a second check compares the passages with those that the same
question gets from each model when nothing else happens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from app.evaluation.load import Reply, percentile, summarize

MIXED = "mixed"
TOLERANCE = 0.002  # the app rounds to four digits, and Milvus calculates with 32 bits
Switch = Tuple[float, float, str]  # began, ended, the model after it


@dataclass(frozen=True)
class Answer:
    question: str
    planned: float
    started: float
    finished: float
    scores: Dict[str, float]  # passage -> similarity, only passages that the vector search found
    passages: Tuple[str, ...]  # all, in their order. Empty if there was no answer


def made_by(scores: Dict[str, float], similarities: Dict[str, Dict[str, float]]) -> Optional[str]:
    """The model whose similarities these are. None if the vector search found none of the passages."""
    if not scores:
        return None
    for model, expected in similarities.items():
        if all(abs(score - expected.get(passage, 9.0)) <= TOLERANCE for passage, score in scores.items()):
            return model
    return MIXED


def could_use(started: float, finished: float, switches: Sequence[Switch], first: str) -> Set[str]:
    """The models that were in use at some moment of this search."""
    models = {first}
    for began, ended, model in switches:
        if ended <= started:
            models = {model}
        elif began < finished:
            models.add(model)
    return models


def row(
    name: str,
    answers: Sequence[Answer],
    begin: float,
    end: float,
    similarities: Dict[str, Dict[str, Dict[str, float]]],
    alone: Dict[str, Dict[str, Tuple[str, ...]]],
    switches: Sequence[Switch],
    first: str,
    goal: float,
) -> Dict[str, Any]:
    """`similarities`: question -> model -> passage -> similarity. `alone`: question -> model -> passages."""
    part = [answer for answer in answers if begin <= answer.planned < end]
    made = [
        (one, made_by(one.scores, similarities[one.question]), could_use(one.started, one.finished, switches, first))
        for one in part
        if one.passages
    ]
    replies = [Reply(one.planned, one.started, one.finished, bool(one.passages)) for one in part]
    return {
        "name": name,
        **summarize(replies, end - begin, goal),
        "slowest": percentile([reply.seconds for reply in replies if reply.ok], 1.0),
        "mixed": sum(model == MIXED for _, model, _ in made),
        "wrong_model": sum(model not in (None, MIXED) and model not in possible for _, model, possible in made),
        "other_passages": sum(
            one.passages not in {alone[one.question][model] for model in possible} for one, _, possible in made
        ),
        "without_vectors": sum(model is None for _, model, _ in made),
    }


def move_report(run: Dict[str, Any]) -> str:
    rows: List[Dict[str, Any]] = run["rows"]
    bad = ("failed", "mixed", "wrong_model", "other_passages")
    total = {key: sum(row[key] for row in rows) for key in ("sent", "without_vectors", *bad)}
    passed = not any(total[key] for key in bad)
    times = sorted(run["switches_s"])
    lines = [
        "# Moving to Another Embedding Model Without a Pause",
        "",
        f"Measured with `scripts/load_test.py move` on a laptop with {run['cores']} processor threads, "
        f"{run['passages']:,} passages, a real Milvus {run['milvus']} in Docker and the real HTTP API. All the time, "
        f"{run['rate']:g} search per second arrives on average, taken from {run['questions']} dev questions. The search "
        "and the reranker are real, no language model runs. The move goes "
        f"from `{run['old']}` to `{run['new']}`.",
        "",
        ("**Passed:** " if passed else "**Not passed:** ")
        + f"{total['failed']} without an answer, {total['mixed']} mixed, {total['wrong_model']} from the wrong model, "
        f"{total['other_passages']} with other passages than without a move, out of {total['sent']} searches.",
        "",
        f"| Phase | Searches | Without an answer | Mixed | Wrong model | Other passages | Within {run['goal']:g} s | Median | 95 % within | Slowest |",
        "| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |",
    ]
    for row in rows:
        seconds = " | ".join("-" if row[key] is None else f"{row[key]:.2f} s" for key in ("p50", "p95", "slowest"))
        share = "-" if row["in_time"] is None else f"{row['in_time']:.0%}"
        lines.append(
            f"| {row['name']} | {row['sent']} | {row['failed']} | {row['mixed']} | {row['wrong_model']} | "
            f"{row['other_passages']} | {share} | {seconds} |"
        )
    lines += [
        "",
        f"**The price:** while the new vectors were made, a search took {rows[1]['p50']:.2f} s in the middle instead of "
        f"{rows[0]['p50']:.2f} s, because the new model uses the same processor. Questions go first, but one that comes "
        "while the model reads some passages has to wait for it.",
        "",
        "The searches start at random moments, as with real users. So one phase can be slower than another by chance.",
        "",
        "## How long the steps take",
        "",
        f"- `begin` answers after {run['begin_s']:.1f} s, because it loads the model.",
        f"- The new vectors were ready after {run['making_s'] / 60:.1f} minutes, on the processor and next to the searches.",
        f"- {len(times)} switches there and back took {times[len(times) // 2]:.2f} s in the middle and {times[-1]:.2f} s at "
        f"most. {run['during_a_switch']} searches were running during one of them.",
        "",
        "## How a wrong answer is noticed",
        "",
        "Each passage of an answer carries its similarity to the question. Afterwards this number is calculated again "
        "with both models. If the numbers of an answer fit neither the old nor the new model, the answer is mixed. If "
        "they fit a model that was not in use during the search, it is the wrong model. "
        f"{total['without_vectors']} answers hold no passage that the vector search found, so this says nothing about them.",
        "",
        "The second check covers these too. Each question was asked again with each model while nothing else happened. "
        "During the move, it must get the same passages in the same order from one of the models in use at that time.",
        "",
        f"The checks were checked with a mix on purpose, the questions read by the new model and the passages by the old "
        f"one. They noticed {run['control']['noticed']} of {run['control']['of']} answers, the first check alone "
        f"{run['control']['by_similarity']}.",
        "",
        "## What this does not show",
        "",
        f"- If the new model is better. {run['same_passages']} of the {run['questions']} questions get the same passages "
        "from both. `scripts/search_study.py` compares models on questions with known answers.",
        "- Models that want certain words before a question, such as e5. The app gives every model the plain text.",
        "- Several copies of the app on one Milvus. They would switch at different moments.",
        "- A larger corpus. The time for the new vectors grows with the number of passages, the switch copies all vectors "
        "in the memory once.",
    ]
    if run["error"]:
        lines += ["", f"The thread that makes the vectors reported: {run['error']}"]
    return "\n".join(lines) + "\n"
