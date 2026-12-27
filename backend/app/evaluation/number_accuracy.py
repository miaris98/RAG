"""Measures how well the number check predicts the grades of a saved run."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Sequence

from app.evaluation.failures import grades_note, is_right
from app.evaluation.scoring import bootstrap_mean, model_text
from app.guardrails.number_check import find_values, unsupported_values


def flag_quality(flagged: Sequence[bool], bad: Sequence[bool]) -> Dict[str, Any]:
    """Precision: how many flagged answers are bad. Recall: how many bad answers are flagged. None without any case."""
    both = sum(f and b for f, b in zip(flagged, bad))
    return {
        "n": len(flagged),
        "flagged": sum(flagged),
        "bad": sum(bad),
        "both": both,
        "precision": both / sum(flagged) if any(flagged) else None,
        "recall": both / sum(bad) if any(bad) else None,
    }


def sources_of(record: Dict[str, Any], passages: Dict[str, Any], question: str, titles: Dict[str, str]) -> List[str]:
    """What the model could read: the question and each passage with the header that the pipeline puts above it."""
    read = [item for item in record["retrieved"] if item["in_prompt"]]
    return [question] + [
        f"Title: {titles.get(item['doc'], '')} | ChunkID: {item['chunk']} | CalibratedRelevance: "
        f"{item['prob']:.3f}\n{passages[item['chunk']]['text']}"
        for item in read
    ]


def _share(value: Any) -> str:
    return "–" if value is None else f"{value:.2f}"


def number_report(run: Dict[str, Any], questions: Dict[str, str], titles: Dict[str, str]) -> str:
    """`questions` maps ids to question texts, `titles` maps documents to their titles."""
    records = run["records"]
    found, missing, flagged = Counter(), Counter(), {}
    for record in records:
        text = model_text(record["answer"])
        unsupported = unsupported_values(text, sources_of(record, run["passages"], questions[record["id"]], titles))
        found.update(kind for kind, _ in {(value.kind, value.keys) for value in find_values(text)})
        missing.update(value.kind for value in unsupported)
        flagged[record["id"]] = bool(unsupported)

    lines = [
        f"# Numbers without a source in the answers of {run['version']['name']}",
        "",
        f"{len(records)} answers to questions of the `{run['split']}` set. The check looks for numbers, dates, "
        "percentages and identifiers (such as SP 800-61) in the text that the model wrote. It reports a value if it "
        "stands neither in the passages of the prompt nor in the question. It uses no model.",
        "",
        grades_note(run),
        "",
        "## What was found",
        "",
        "Each value counts once per answer.",
        "",
        "| Kind | Values in the answers | Without a source |",
        "|---|---:|---:|",
        *(f"| {kind} | {found[kind]} | {missing[kind]} |" for kind in ("number", "date", "percentage", "identifier")),
        "",
        f"{sum(flagged.values())} of {len(records)} answers hold at least one value without a source. They are "
        "\"flagged\".",
        "",
        "## Does a flag predict a bad grade?",
        "",
        "Precision is the share of flagged answers that are bad. Recall is the share of bad answers that are flagged. "
        "A flag is only useful if its precision is clearly higher than the share of bad answers among all answers. "
        "The brackets hold the 95 % interval of the precision, which draws whole groups of questions on the same "
        "facts.",
        "",
        "| Bad means | Answers | Graded | Bad | Flagged | Flagged and bad | Bad among all | Precision | Recall |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    results = []
    with_passages = [record for record in records if any(item["in_prompt"] for item in record["retrieved"])]
    for label, is_bad in (
        ("Not supported by the passages", lambda r: not r["scores"]["faithful"] if "faithful" in r["scores"] else None),
        ("Not right", lambda r: None if is_right(r) is None else not is_right(r)),
    ):
        for name, some in (("all", records), ("with a passage in the prompt", with_passages)):
            graded = [record for record in some if is_bad(record) is not None]
            quality = flag_quality([flagged[r["id"]] for r in graded], [is_bad(r) for r in graded])
            interval = bootstrap_mean(
                {r["id"]: float(is_bad(r)) for r in graded if flagged[r["id"]]}, {r["id"]: r["group"] for r in graded}
            )
            limits = f" ({interval.low:.2f} to {interval.high:.2f})" if interval else ""
            everywhere = quality["bad"] / quality["n"] if quality["n"] else None
            if some is with_passages and quality["n"]:
                clear = interval is not None and interval.low > everywhere
                results.append(
                    f"- {label}, with a passage in the prompt: the check flagged {quality['flagged']} of "
                    f"{quality['n']} answers. "
                    + ("A flag clearly predicts a bad grade." if clear else "It does not show a clear use.")
                )
            lines.append(
                f"| {label} | {name} | {quality['n']} | {quality['bad']} | {quality['flagged']} | {quality['both']} | "
                f"{_share(everywhere)} | {_share(quality['precision'])}{limits} | {_share(quality['recall'])} |"
            )
    lines += [
        "",
        *results,
        "",
        "Without any passage in the prompt, every value that is not in the question is flagged. The rows \"with a "
        "passage in the prompt\" show what the check adds beyond noticing an empty prompt.",
        "",
        "## How far to trust this",
        "",
        "- A flag means that the value is not in the prompt. It does not mean that the value is false: the model may "
        "know it.",
        "- The check compares values, not meaning. A wrong number passes if it stands in the prompt for another "
        "reason, and small numbers nearly always do.",
        "- Most bad answers can be bad without a wrong number, so a low recall is expected.",
        "- The judge read the passages too, but it can overlook a number. The labels of the owner will show how often.",
        "- The rules were tried on the same answers while they were written, so the result may be a little too good.",
        "- The check is not connected to the app. It changes no answer.",
    ]
    return "\n".join(lines) + "\n"
