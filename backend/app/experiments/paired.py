"""Compares two saved evaluation runs that answered the same questions.

In an A/B test, each user sees one variant. Offline, both versions answer every question, so each question can be
compared with itself. That removes the large difference between easy and hard questions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from app.evaluation.dataset import EVALS_DIR
from app.evaluation.experiment import load_run
from app.evaluation.scoring import Estimate, bootstrap_difference
from app.experiments.statistics import Comparison, compare, mcnemar_p_value

SAVED = (("dev", "agent"), ("dev", "low-threshold"), ("tools", "agent"))  # each compared with the baseline


@dataclass(frozen=True)
class PairedResult:
    questions: int
    only_first: int
    only_second: int
    p_value: float
    paired: Estimate
    unpaired: Comparison


def _right(run: Dict[str, Any]) -> Dict[str, float]:
    """1 for a correct answer, or for a refusal where one was expected."""
    scores = {r["id"]: r["scores"].get("correct", r["scores"].get("correct_refusal")) for r in run["records"]}
    return {question: score for question, score in scores.items() if score is not None}


def compare_paired(first: Dict[str, Any], second: Dict[str, Any]) -> PairedResult:
    if {r["id"] for r in first["records"]} != {r["id"] for r in second["records"]}:
        raise ValueError("Only two runs with the same questions can be compared in pairs.")
    a, b = _right(first), _right(second)
    ids = [question for question in a if question in b]
    only_first = sum(a[i] > b[i] for i in ids)
    only_second = sum(b[i] > a[i] for i in ids)
    return PairedResult(
        questions=len(ids),
        only_first=only_first,
        only_second=only_second,
        p_value=mcnemar_p_value(only_first, only_second),
        paired=bootstrap_difference(a, b, {r["id"]: r["group"] for r in first["records"]}),
        unpaired=compare([a[i] for i in ids], [b[i] for i in ids]),
    )


def paired_report() -> str:
    lines = [
        "# Paired and unpaired comparison of the same answers",
        "",
        "Real answers from the saved runs, graded by the LLM judge. No person has checked these grades yet. Each version "
        "is compared with `baseline`. A question counts as right if the answer is correct, or if the system refuses where "
        "it should.",
        "",
        "| Questions | Version | Number | Only baseline right | Only this version right | Difference, paired | "
        "Difference, unpaired | McNemar p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    ratios, warnings = [], []
    for split, name in SAVED:
        baseline, other = (load_run(EVALS_DIR / "runs" / split / f"{v}.json") for v in ("baseline", name))
        if baseline["environment"]["pipeline_hash"] != other["environment"]["pipeline_hash"]:
            warnings += [
                "",
                f"**Warning: `{name}` on `{split}` ran with different code than the baseline,** so the difference can "
                "come from both.",
            ]
        r = compare_paired(baseline, other)
        ratios.append(((r.unpaired.high - r.unpaired.low) / (r.paired.high - r.paired.low)) ** 2)
        paired = f"{r.paired.mean:+.2f} ({r.paired.low:+.2f} to {r.paired.high:+.2f})"
        unpaired = f"{r.unpaired.difference:+.2f} ({r.unpaired.low:+.2f} to {r.unpaired.high:+.2f})"
        lines.append(
            f"| `{split}` | `{name}` | {r.questions} | {r.only_first} | {r.only_second} | {paired} | {unpaired} "
            f"| {r.p_value:.3f} |"
        )
    lines += [
        *warnings,
        "",
        f"The answers are the same in both columns, and only the method differs. Without pairs, the same precision would "
        f"need about {min(ratios):.1f} to {max(ratios):.1f} times as many questions.",
        "",
        "The paired interval draws groups of questions about the same facts together. McNemar's test treats every "
        "question as independent, so the interval decides if the two disagree.",
        "",
    ]
    return "\n".join(lines)
