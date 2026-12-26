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
    monkeypatch.setattr(prompted, "CONTEXT", 8)
    with pytest.raises(SystemExit, match="cut"):
        prompted.grade([{"id": "a", "question": "Q?", "passages": [], "label": "partial"}], "m", "http://server")
