"""What changes if other graders take the place of the LLM judge?"""

import re

import pytest

from test_phase1_experiment import QUESTIONS, judged_run

from app.evaluation import few_labels
from app.evaluation.few_labels import few_labels_report
from app.evaluation.grader_report import grader_report, with_grades
from app.evaluation.labelling import answer_hash

RIGHT, WRONG, REFUSED = "20 minutes", "one hour", "The documents do not contain this."


def grades(run, contents):
    """One grade from another grader for each answer of the run."""
    return [
        {"run": f"dev/{run['version']['name']}", "id": r["id"], "answer_hash": answer_hash(r), "reference": r["judge"]["reference"],
         "content": content, "support": None if content == "refused" else "supported"}
        for r, content in zip(run["records"], contents)
    ]


def test_the_grades_of_others_replace_those_of_the_judge():
    run = judged_run("a", [RIGHT, WRONG, REFUSED])
    other = with_grades(run, QUESTIONS, grades(run, ["wrong", "correct", "refused"]))
    assert [r["scores"]["correct"] for r in other["records"]] == [0.0, 1.0, 0.0]
    assert [r["scores"]["correct"] for r in run["records"]] == [1.0, 0.0, 0.0], "the saved run must stay as it is"


@pytest.mark.parametrize("change", [{"answer_hash": "another answer"}, {"reference": "another reference"}, {"id": "sf-0"}])
def test_an_answer_without_a_valid_grade_stops_the_report(change):
    run = judged_run("a", [RIGHT, WRONG])
    [first, second] = grades(run, ["correct", "wrong"])
    with pytest.raises(ValueError, match="1 answer of a has no grade"):
        with_grades(run, QUESTIONS, [first, {**second, **change}])


def test_the_report_shows_a_lead_that_only_the_judge_sees():
    base, agent = judged_run("baseline", [WRONG] * 12), judged_run("agent", [RIGHT] * 12)
    runs = {"dev/baseline": base, "dev/agent": agent}
    labels = grades(base, ["wrong"] * 12) + grades(agent, ["correct"] + ["wrong"] * 11)
    text = grader_report(runs, QUESTIONS, labels, [("dev/baseline", "dev/agent")])
    assert "| Correct, wrong or refused | 13 of 24 (54 %) |" in text
    assert "In 11 of 24 different answers, only the judge says that the system did the right thing. In 0, only the AI graders" in text
    assert re.search(r"\| `dev/agent` \| 12 \| 1\.00 \([^|]+\| 0\.08 \(", text)
    [row] = [line for line in text.splitlines() if line.startswith("| `dev/agent` against `dev/baseline`")]
    assert "+1.00" in row and "+0.08" in row and row.endswith("| **better** | no clear difference |")
    assert "No person" in text


def test_an_answer_that_two_versions_share_counts_once():
    runs = {f"dev/{name}": judged_run(name, [RIGHT, WRONG]) for name in ("baseline", "agent")}
    labels = grades(runs["dev/baseline"], ["wrong", "correct"])
    text = grader_report(runs, QUESTIONS, labels, [("dev/baseline", "dev/agent")])
    assert "In 1 of 2 different answers, only the judge says that the system did the right thing. In 1, only the AI graders" in text


def test_the_estimate_from_few_labels_is_compared_with_all_grades(monkeypatch):
    monkeypatch.setattr(few_labels, "RUNS", 20)
    run = judged_run("a", [RIGHT] * 6 + [WRONG] * 6)
    everything = grades(run, ["correct"] * 5 + ["wrong"] * 7)
    text = few_labels_report({"dev/a": run}, QUESTIONS, everything[::2], "majority of three AIs", everything)
    [row] = [line for line in text.splitlines() if line.startswith("| `dev/a`")]
    assert row.endswith("| 0.42 |") and "| 12 | 6 | 0.50 |" in row
    assert "in 2 of 2 rows" in text
    assert "All answers graded" not in few_labels_report({"dev/a": run}, QUESTIONS, everything[::2])
