"""Puts the grades of all graders on the dev questions into one table."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from finetuning.grading import compare, interval, macro_f1, scores
from finetuning.telemetry import read_lines, summary


def dev_grades(home: Path, dev_hash: str) -> Dict[str, List[Dict[str, Any]]]:
    """The newest finished run of each grader that used exactly this dev data."""
    manifests = [(json.loads(file.read_text(encoding="utf-8")), file.parent) for file in (home / "runs").glob("*/manifest.json")]
    found: Dict[str, List[Dict[str, Any]]] = {}
    for manifest, folder in sorted(manifests, key=lambda item: item[0]["started"]):
        if manifest["status"] != "finished" or manifest.get("inputs", {}).get("dev") != dev_hash:
            continue
        rows, name = read_lines(folder / "predictions.jsonl"), manifest["name"]
        if manifest["kind"] in ("grader", "regrade") and "best_epoch" in manifest["outputs"]:
            best = manifest["outputs"]["best_epoch"]
            found["untuned"] = [row for row in rows if row["set"] == "dev" and row["epoch"] == 0] or found.get("untuned", [])
            if best:
                tuned = [row for row in rows if row["set"] == "dev" and row["epoch"] == best]
                found[f"tuned {name}, seed {manifest['seed']}"] = tuned
        elif manifest["kind"] == "eval" and name == "rule":
            found["current rule"] = [row for row in rows if row["set"] == "dev current"]
            fitted = [row for row in rows if row["set"] == "dev fitted"]
            found["fitted rule"] = max(found.get("fitted rule", fitted), fitted, key=macro_f1)  # the strongest opponent
        elif manifest["kind"] == "eval" and name.startswith("prompted-"):
            found[name.replace("prompted-", "prompted ", 1)] = [row for row in rows if row["set"] == "dev"]
    order = ("current", "fitted", "prompted", "untuned", "tuned")
    return dict(sorted(found.items(), key=lambda item: (order.index(item[0].split()[0]), item[0])))


def table(grades: Mapping[str, Sequence[Dict[str, Any]]], *against: str) -> List[Dict[str, Any]]:
    result = []
    for name, rows in grades.items():
        row = {"grader": name, **scores(rows), "interval": interval([rows], lambda systems: macro_f1(systems[0]))}
        for opponent in against:
            if opponent in grades and opponent != name:
                row[f"minus_{opponent}"] = compare(grades[opponent], rows)
        times = sorted(item["ms"] for item in rows if "ms" in item)
        if times:
            row["median_ms"] = times[len(times) // 2]
        result.append(row)
    return result


def seed_means(grades: Mapping[str, Sequence[Dict[str, Any]]], *against: str) -> List[Dict[str, Any]]:
    """The mean over all seeds of a training. The best seed alone would only show who was lucky on these questions."""
    trainings: Dict[str, List[Sequence[Dict[str, Any]]]] = defaultdict(list)
    for name, rows in grades.items():
        if name.startswith("tuned "):
            trainings[name.rsplit(", seed ", 1)[0]].append(rows)
    result = []
    for name, runs in trainings.items():
        if len(runs) < 2:
            continue
        values = [scores(rows)["macro_f1"] for rows in runs]
        row = {
            "grader": name,
            "seeds": len(runs),
            "macro_f1": round(sum(map(macro_f1, runs)) / len(runs), 4),
            "accuracy": round(sum(scores(rows)["accuracy"] for rows in runs) / len(runs), 4),
            "lowest": min(values),
            "highest": max(values),
        }
        for opponent in against:
            if opponent in grades:
                row[f"minus_{opponent}"] = compare(grades[opponent], *runs)
        result.append(row)
    return result


def opponents(grades: Mapping[str, Any]) -> List[str]:
    """Everything that costs no training of a language model: both rules, the untuned model and the prompted models."""
    return [name for name in grades if not name.startswith("tuned ")]


def public_record(home: Path, dev_hash: str) -> Dict[str, Any]:
    """What goes into the repository: each finished training and evaluation, every grade on the dev questions and the table."""
    folders = sorted((home / "runs").glob("*/manifest.json"))
    runs = [summary(file.parent) for file in folders if json.loads(file.read_text(encoding="utf-8"))["kind"] in ("grader", "regrade", "reranker", "eval")]
    grades = dev_grades(home, dev_hash)
    return {
        "runs": sorted(
            (run for run in runs if run["status"] == "finished"), key=lambda run: (run["kind"], run["name"], run["seed"], run["started"])
        ),
        "labels": {row["id"]: row["label"] for row in next(iter(grades.values()), [])},
        "grades": {name: {row["id"]: row["predicted"] for row in rows} for name, rows in grades.items()},
        "table": table(grades, *opponents(grades)),
        "means": seed_means(grades, *opponents(grades)),
    }
