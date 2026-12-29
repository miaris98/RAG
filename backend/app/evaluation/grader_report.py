"""Compares the LLM judge with other graders who read the same saved answers, and repeats the comparisons with their grades.

A judge can be wrong in a way that favours one version. Then every average looks exact and the winner is still wrong. So
the question is not only how often two graders agree, but if a comparison ends in the same way with both.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

from app.evaluation.dataset import Question
from app.evaluation.experiment import reference_hash
from app.evaluation.labelling import answer_hash, measure_agreement
from app.evaluation.report import _by_type, _cell, _overall, _signed, verdict
from app.evaluation.scoring import bootstrap_difference, bootstrap_mean, judged_scores


def with_grades(run: Mapping[str, Any], questions: Mapping[str, Question], labels: Sequence[Mapping]) -> Dict[str, Any]:
    """A copy of the run in which the grades of others replace those of the judge. ValueError if one is missing."""
    grades = {(label["id"], label["answer_hash"], label["reference"]): label for label in labels}
    records, missing = [], 0
    for record in run["records"]:
        question = questions[record["id"]]
        label = grades.get((record["id"], answer_hash(record), reference_hash(question)))
        if label:
            records.append({**record, "scores": judged_scores(question, label["content"], label["support"])})
        missing += label is None
    if missing:
        raise ValueError(f"{missing} answer{'s' * (missing > 1)} of {run['version']['name']} has no grade")
    return {**run, "records": records}


def _right(run: Mapping[str, Any]) -> Dict[str, float]:
    return {record["id"]: _overall(record) for record in run["records"]}


def _groups(run: Mapping[str, Any]) -> Dict[str, str]:
    return {record["id"]: record["group"] for record in run["records"]}


def grader_report(
    runs: Mapping[str, Mapping[str, Any]],
    questions: Mapping[str, Question],
    labels: Sequence[Mapping],
    comparisons: Sequence[Tuple[str, str]],
    grader: str = "AI graders",
) -> str:
    """`comparisons` holds pairs of names from `runs`: the old version and the new one."""
    others = {name: with_grades(run, questions, labels) for name, run in runs.items()}
    agreement = measure_agreement(list(labels), dict(runs), grader)
    both = {
        (record["id"], answer_hash(record)): (_overall(record), _overall(other))
        for name, run in runs.items()
        for record, other in zip(run["records"], others[name]["records"])
    }
    kind, harsh = sum(judge > other for judge, other in both.values()), sum(judge < other for judge, other in both.values())
    lines = [
        "# Does the Judge Agree With Other Graders?",
        "",
        f"The judge (`qwen3:4b`) and the {grader} (Claude Opus 5.6) graded the same saved answers with the same rules. The "
        f"{grader} did not see the grades of the judge or the name of the version. **No person graded these answers.** The "
        f"owner of the project accepted the {grader} as the truth.",
        "",
        "## The same grade?",
        "",
        "| Grade | The same | Cohen's kappa |",
        "| :-- | :-- | --: |",
    ]
    for part in agreement["parts"]:
        kappa = "not defined" if part["kappa"] is None else f"{part['kappa']:.2f}"
        lines.append(f"| {part['name']} | {part['agree']} of {part['n']} ({part['agree'] / part['n']:.0%}) |".replace("%", " %") + f" {kappa} |")
    lines += [
        "",
        f"In {kind} of {len(both)} different answers, only the judge says that the system did the right thing. In {harsh}, only "
        f"the {grader} say so. (A refusal can be right too, so this counts less than the table.)",
        "",
        "## The share of right behaviour",
        "",
        "A correct answer, or a refusal where one was expected, with a 95 % interval for other questions of the same kind.",
        "",
        f"| Saved run | Answers | The judge | The {grader} |",
        "| :-- | --: | :-- | :-- |",
    ]
    for name, run in runs.items():
        first, second = (bootstrap_mean(_right(r), _groups(run)) for r in (run, others[name]))
        lines.append(f"| `{name}` | {len(run['records'])} | {_cell(first)} | {_cell(second)} |")
    lines += [
        "",
        "## Do the comparisons end in the same way?",
        "",
        f"| Comparison | Difference, the judge | Difference, the {grader} | The judge says | The {grader} say |",
        "| :-- | :-- | :-- | :-- | :-- |",
    ]
    for old, new in comparisons:
        differences = [bootstrap_difference(_right(r[old]), _right(r[new]), _groups(runs[old])) for r in (runs, others)]
        cells = [*map(_signed, differences), *(verdict(difference, True) for difference in differences)]
        lines.append(f"| `{new}` against `{old}` | {' | '.join(cells)} |")
    lines += ["", f"## By question type, with the grades of the {grader}", "", "These groups are small, so read them as hints."]
    for old, new in comparisons:
        lines += ["", f"### `{new}` (B) against `{old}` (A)"]
        lines += _by_type(others[old]["records"], others[new]["records"], _overall, _groups(runs[old]))
    lines += [
        "",
        "## How far to trust this",
        "",
        f"- The {grader} are one model, and it also wrote the questions and reference answers. Its own mistakes are in every "
        "number above.",
        "- 50 of the answers were graded three times, and the majority counts. The others were graded once.",
        "- An answer that two versions share was graded once and counts for both.",
        "",
    ]
    return "\n".join(lines)
