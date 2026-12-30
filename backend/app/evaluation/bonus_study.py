"""Do the bonus for new documents and the one for high version numbers find more evidence?

The app multiplied the joined score of a passage by both. Nobody had measured either of them alone. The formulas are
kept here, so that the study can be repeated without the app.

The three rankings of a question never change, so they are taken once from the real search. `fusion_weights.fuse`
repeats the fusion, with both rules, one of them, or none.

Rules, fixed before the first run:
- The version bonus goes unless evidence recall in the 15 passages for the reranker is clearly better with it than with
  no bonus on the `dev` questions.
- The age bonus goes unless it is clearly better with it than with no bonus on the 20 questions about the newest edition.
- "Clearly" means that the whole 95 % interval of the difference is above 0.

The age bonus no longer changes after a year, and all documents of the corpus are older than that. So the study asks at
two dates: today, and when the newest edition was two weeks old. The second one is the best case for the rule, and it
decides.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from app.evaluation.fusion_weights import Case, _gain, _verdict, score

WAYS: Dict[str, Tuple[bool, bool]] = {  # (age, version)
    "Both rules": (True, True),
    "Only the age": (True, False),
    "Only the version": (False, True),
    "No bonus": (False, False),
}
BEST_CASE = datetime(2025, 8, 14, tzinfo=timezone.utc)  # SP 800-63B-4 is from 2025-07-31


def age_bonus(updated_at: float, now: float) -> float:
    """1.0 for a new document, and 0.885 after a year."""
    days = max(0.0, (now - updated_at) / 86400.0)
    return round(0.85 + 0.15 * math.exp(-0.004 * min(days, 365.0)), 4)


def version_bonus(version: int) -> float:
    """1.0 for version 1, and at most 1.4 from version 11 on."""
    return round(1.0 + 0.04 * min(max(1, version) - 1, 10), 4)


@dataclass(frozen=True)
class About:
    """What the two rules look at."""

    updated_at: float
    version: int


def with_bonus(case: Case, about: Mapping[str, About], way: str, now: float) -> Case:
    """`about` holds the document of each passage. A document that is newer than `now` counts as new."""
    age, version = WAYS[way]

    def bonus(passage: str) -> Tuple[float, float]:
        document = about[passage]
        return (
            age_bonus(document.updated_at, now) if age else 1.0,
            version_bonus(document.version) if version else 1.0,
        )

    return replace(case, candidates=[replace(one, boosts=bonus(one.id)) for one in case.candidates])


def compare(cases: Sequence[Case], about: Mapping[str, About], now: float, k: int = 60) -> Dict[str, np.ndarray]:
    """For each way evidence recall and MRR, one row for each question."""
    return {
        way: np.array([score(with_bonus(case, about, way, now), case.app_weights, k) for case in cases]) for way in WAYS
    }


def bonus_report(sets: Sequence[Tuple[str, Sequence[Case], str, Dict[str, np.ndarray]]]) -> str:
    """Each set has a name, its cases, the date at which it was asked, and the result of `compare`."""
    lines = [
        "# The bonus for new documents and for high version numbers",
        "",
        "## What was measured",
        "",
        "The app multiplied the joined score of each passage by up to 1.40 for the version number of its document, and by "
        "0.885 to 1.0 for its age. Both rules sounded good, and nobody had tested them alone.",
        "",
        "- The rankings come from the real search with the real embedding model. Only the fusion was computed again.",
        "- **Main score:** the share of the evidence in the 15 passages that the reranker gets. **MRR** looks at the exact "
        "place of the first passage with evidence in this list.",
        "- **The questions about the newest edition** contain words such as \"current\" or \"latest\", and the corpus holds an "
        "old edition of the same rules. An AI wrote and checked them, and no person did.",
        "- **The date matters:** the age bonus no longer changes after a year, and all documents are older than that today. "
        "So the questions were also asked as if it were 14 August 2025, two weeks after the newest document. This is the "
        "best case for the rule.",
        "",
        "Rules, written down before the first run: the version bonus goes unless it is clearly better than no bonus on the "
        "`dev` questions. The age bonus goes unless it is clearly better than no bonus on the questions about the newest "
        "edition, in its best case. \"Clearly\" means that the whole 95 % interval is above 0.",
        "",
    ]
    for name, cases, date, result in sets:
        groups = {case.id: case.group for case in cases}
        none = result["No bonus"]
        lines += [
            f"## {name}, asked on {date}",
            "",
            f"{len(cases)} questions.",
            "",
            "| Way | Evidence in the 15 passages | Against no bonus | Clear? | MRR | Against no bonus | Clear? |",
            "|---|---:|---|---|---:|---|---|",
        ]
        for way, values in result.items():
            cells = [way]
            for column in (0, 1):
                cells.append(f"{values[:, column].mean():.3f}")
                gain = _gain(none[:, column], values[:, column], groups)
                if way == "No bonus":
                    cells += ["", ""]
                elif gain is None:
                    cells += ["the same for every question", "no"]
                else:
                    cells += [f"{gain.mean:+.3f} ({gain.low:+.3f} to {gain.high:+.3f})", _verdict(gain)]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def changed_questions(cases: Sequence[Case], result: Dict[str, np.ndarray], way: str) -> List[str]:
    """The questions whose evidence differs from the one without a bonus."""
    return [case.id for case, a, b in zip(cases, result["No bonus"], result[way]) if a[0] != b[0]]
