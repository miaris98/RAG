"""Phase 4: the opponents of the tuned grader. A tuned model that only beats a weak opponent has not earned its place."""

import json

import pytest

from finetuning import prompted
from finetuning.grading import LABELS, fit_rule, make_prompt, rule_with_limits


def row(number, label, best):
    return {"id": str(number), "group": str(number), "label": label, "probs": [best, 0.01]}


ROWS = (
    [row(n, "sufficient", 0.90 + n / 1000) for n in range(10)]
    + [row(20 + n, "partial", 0.60 + n / 1000) for n in range(10)]
    + [row(40 + n, "insufficient", 0.10 + n / 1000) for n in range(10)]
)


def test_the_rule_gets_limits_that_fit_the_training_data():
    limits = fit_rule(ROWS)
    assert 0.11 < limits["partial_from"] <= 0.60 and 0.61 < limits["sufficient_from"] <= 0.90
    assert [rule_with_limits(limits, r["probs"]) for r in ROWS] == [r["label"] for r in ROWS]


def test_the_rule_may_leave_out_a_label_that_the_scores_cannot_tell_apart():
    rows = [row(1, "sufficient", 0.9), row(2, "partial", 0.9), row(3, "insufficient", 0.9)]
    limits = fit_rule(rows)
    assert limits["partial_from"] <= limits["sufficient_from"]
    assert rule_with_limits(limits, []) == "insufficient", "no passage at all"


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


@pytest.fixture
def server(monkeypatch):
    asked, replies = [], iter(['"partial"', "no idea"])

    def post(url, json, timeout):
        asked.append((url, json))
        times = {"total_duration": 1_500_000_000, "load_duration": 500_000_000}
        return FakeResponse({"message": {"content": next(replies)}, "prompt_eval_count": 7, **times})

    monkeypatch.setattr(prompted.requests, "post", post)
    return asked


def test_a_prompted_model_gets_the_same_prompt_as_the_tuned_one(server):
    examples = [{"id": "a", "group": "g", "type": "single_fact", "question": "Q?", "passages": ["P"], "label": "partial"}]
    rows = prompted.grade(examples, "some-model", "http://server/")
    url, body = server[0]
    assert url == "http://server/api/chat"
    assert body["messages"] == [{"role": "user", "content": make_prompt("Q?", ["P"])}]
    assert body["format"]["enum"] == list(LABELS), "an untuned model must not lose because of its spelling"
    assert body["options"]["temperature"] == 0 and body["think"] is False
    assert rows[0]["predicted"] == "partial" and rows[0]["label"] == "partial" and rows[0]["group"] == "g"
    assert rows[0]["ms"] == 1000.0, "loading the model does not count"
    json.dumps(rows)


def test_a_reply_without_a_label_counts_as_wrong(server):
    rows = prompted.grade([{"id": "a", "question": "Q?", "passages": [], "label": "partial"}] * 2, "m", "http://server")
    assert [r["predicted"] for r in rows] == ["partial", None]


def test_a_prompt_that_the_server_would_cut_stops_the_comparison(server, monkeypatch):
    monkeypatch.setattr(prompted, "CONTEXT", prompted.REPLY_TOKENS + 7)
    with pytest.raises(SystemExit, match="cut"):
        prompted.grade([{"id": "a", "question": "Q?", "passages": [], "label": "partial"}], "m", "http://server")


def graded(predictions):
    labels = ["sufficient", "partial", "insufficient"] * 4
    return [{"id": str(n), "group": str(n // 2), "label": t, "predicted": p} for n, (t, p) in enumerate(zip(labels, predictions))]


def save_run(home, name, kind, seed, dev_hash, sets, outputs=None, status="finished", started="1", **result):
    folder = home / "runs" / f"{kind}-{name}-{seed}-{started}"
    folder.mkdir(parents=True)
    manifest = {"kind": kind, "name": name, "seed": seed, "status": status, "started": started, "inputs": {"dev": dev_hash}}
    manifest |= {"outputs": outputs or {}, "result": result}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    lines = [json.dumps({"set": s, "epoch": e, **row}) for (s, e), rows in sets.items() for row in rows]
    (folder / "predictions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_the_table_holds_every_grader_and_only_runs_on_the_same_questions(tmp_path):
    from finetuning.results import dev_grades, table

    right, wrong = graded(["sufficient", "partial", "insufficient"] * 4), graded(["sufficient"] * 12)
    save_run(tmp_path, "rule", "eval", 0, "h", {("dev current", None): wrong, ("dev fitted", None): right[:6] + wrong[6:]})
    save_run(tmp_path, "prompted-qwen", "eval", 0, "h", {("dev", None): wrong})
    epochs = {("dev", 0): wrong, ("dev", 1): right, ("dev", 2): wrong, ("validation", 1): wrong}
    save_run(tmp_path, "trial", "grader", 0, "h", epochs, {"best_epoch": 1})
    save_run(tmp_path, "trial", "grader", 1, "h", epochs, {"best_epoch": 1}, status="failed")
    save_run(tmp_path, "trial", "grader", 2, "old data", epochs, {"best_epoch": 1})
    found = dev_grades(tmp_path, "h")
    assert list(found) == ["current rule", "fitted rule", "prompted qwen", "untuned", "tuned trial, seed 0"]
    rows = {row["grader"]: row for row in table(found, "fitted rule")}
    assert rows["tuned trial, seed 0"]["macro_f1"] == 1.0
    assert rows["tuned trial, seed 0"]["minus_fitted rule"]["low"] >= 0
    assert "minus_fitted rule" not in rows["fitted rule"]
    assert rows["untuned"]["macro_f1"] == rows["current rule"]["macro_f1"] < 0.4


def test_the_newest_run_replaces_an_older_one_with_the_same_name(tmp_path):
    from finetuning.results import dev_grades

    save_run(tmp_path, "prompted-qwen", "eval", 0, "h", {("dev", None): graded(["partial"] * 12)}, started="1")
    save_run(tmp_path, "prompted-qwen", "eval", 0, "h", {("dev", None): graded(["sufficient"] * 12)}, started="2")
    assert {row["predicted"] for row in dev_grades(tmp_path, "h")["prompted qwen"]} == {"sufficient"}


def test_the_public_record_holds_every_run_and_every_grade_but_no_paths(tmp_path):
    from finetuning.results import public_record

    right, wrong = graded(["sufficient", "partial", "insufficient"] * 4), graded(["sufficient"] * 12)
    epochs = {("dev", 0): wrong, ("dev", 1): right}
    for seed in (0, 1):
        save_run(tmp_path, "trial", "grader", seed, "h", epochs, {"best_epoch": 1}, adapter=str(tmp_path / "adapter"))
    save_run(tmp_path, "trial", "grader", 2, "h", epochs, status="running")
    save_run(tmp_path, "rule", "eval", 0, "h", {("dev current", None): wrong, ("dev fitted", None): wrong})
    save_run(tmp_path, "lora", "reranker", 0, "x", {}, validation_mrr=[0.8, 0.7])
    record = public_record(tmp_path, "h")
    assert [(run["kind"], run["name"], run["seed"]) for run in record["runs"]] == [
        ("eval", "rule", 0), ("grader", "trial", 0), ("grader", "trial", 1), ("reranker", "lora", 0),
    ]  # fmt: skip
    assert record["grades"]["tuned trial, seed 1"] == {row["id"]: row["predicted"] for row in right}
    assert record["labels"] == {row["id"]: row["label"] for row in right}
    assert {row["grader"] for row in record["table"]} == set(record["grades"])
    text = json.dumps(record)
    assert str(tmp_path) not in text and tmp_path.name not in text, "no folder of this computer"


def test_the_strongest_fit_of_the_rule_stays_the_opponent(tmp_path):
    """Fitted to the second dataset, the rule got worse. The tuned model must still beat the better one."""
    from finetuning.results import dev_grades

    right, wrong = graded(["sufficient", "partial", "insufficient"] * 4), graded(["sufficient"] * 12)
    save_run(tmp_path, "rule", "eval", 0, "h", {("dev current", None): wrong, ("dev fitted", None): right}, started="1")
    save_run(tmp_path, "rule", "eval", 0, "h", {("dev current", None): wrong, ("dev fitted", None): wrong}, started="2")
    assert [row["predicted"] for row in dev_grades(tmp_path, "h")["fitted rule"]] == [row["predicted"] for row in right]


def test_the_runs_are_judged_by_their_mean_and_not_by_the_best_one(tmp_path):
    """One lucky seed must not decide. All runs of a training count, and the opponent stays the same."""
    from finetuning.results import public_record

    right, wrong = graded(["sufficient", "partial", "insufficient"] * 4), graded(["sufficient"] * 12)
    for seed, tuned in enumerate((right, wrong, wrong)):
        save_run(tmp_path, "trial", "grader", seed, "h", {("dev", 0): wrong, ("dev", 1): tuned}, {"best_epoch": 1})
    save_run(tmp_path, "once", "grader", 0, "h", {("dev", 0): wrong, ("dev", 1): right}, {"best_epoch": 1})
    save_run(tmp_path, "rule", "eval", 0, "h", {("dev current", None): wrong, ("dev fitted", None): wrong})
    [mean] = public_record(tmp_path, "h")["means"]
    low = 0.5 / 3  # F1 of `sufficient` is 0.5, the other two labels are never right
    assert mean["grader"] == "tuned trial" and mean["seeds"] == 3, "a single run has no mean"
    assert mean["macro_f1"] == pytest.approx((1 + 2 * low) / 3, abs=1e-4)
    assert (mean["lowest"], mean["highest"]) == (round(low, 4), 1.0)
    assert mean["minus_fitted rule"]["difference"] == pytest.approx((1 - low) / 3, abs=1e-4)


@pytest.mark.parametrize("style", ["object", "reason"])
def test_a_prompted_model_may_also_reply_with_json(monkeypatch, style):
    """With one bare word as the reply, qwen3:4b never said `sufficient`. A fair opponent gets the format that suits it."""
    replies, asked = iter(['{"reason": "Nothing is insufficient here.", "grade": "sufficient"}', '{"reason": "The partial']), []

    def post(url, json, timeout):
        asked.append(json)
        return FakeResponse({"message": {"content": next(replies)}, "total_duration": 1, "prompt_eval_count": 7})

    monkeypatch.setattr(prompted.requests, "post", post)
    rows = prompted.grade([{"id": "a", "question": "Q?", "passages": ["P"], "label": "partial"}] * 2, "m", "http://server", style)
    assert [r["predicted"] for r in rows] == ["sufficient", None], "a label inside the reason is not the grade"
    fields = asked[0]["format"]["properties"]
    assert list(fields) == (["reason", "grade"] if style == "reason" else ["grade"]), "the reason comes before the grade"
    prompt = asked[0]["messages"][0]["content"]
    assert prompt.startswith(make_prompt("Q?", ["P"]).rsplit("\n\n", 1)[0]) and "JSON" in prompt


def test_grades_of_the_saved_model_replace_the_ones_from_the_training(tmp_path):
    """The app could only use the saved model, so its grades count. It may also be another epoch."""
    from finetuning.results import dev_grades

    right, wrong = graded(["sufficient", "partial", "insufficient"] * 4), graded(["sufficient"] * 12)
    epochs = {("dev", 0): wrong, ("dev", 1): wrong, ("dev", 2): right, ("validation", 1): wrong}
    save_run(tmp_path, "trial", "grader", 0, "h", epochs, {"best_epoch": 1}, started="1")
    save_run(tmp_path, "trial", "regrade", 0, "h", {("dev", 1): wrong, ("dev", 2): right}, {"best_epoch": 2}, started="2")
    found = dev_grades(tmp_path, "h")
    assert found["tuned trial, seed 0"][0]["epoch"] == 2
    assert len(found["untuned"]) == 12, "a second look without the untuned model must not remove it"
