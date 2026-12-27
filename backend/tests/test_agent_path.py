"""N06: every tool call of a saved run gets exactly one grade, without a language model."""

import pytest

from app.evaluation.agent_path import (
    EMPTY, FAILED, NO_EVIDENCE, NOT_NEEDED, REPEATED, USEFUL, grade_calls, missing_tools, path_report, reach_by_call,
    stopping_after,
)


def search(query, new=0, status="ok"):
    result = f"{new} new passages" if status == "ok" else "The tool failed."
    return {"tool": "search_documents", "arguments": {"query": query}, "status": status, "evidence": new > 0, "result": result}


def use(tool, status="ok", **arguments):
    return {"tool": tool, "arguments": arguments, "status": status, "evidence": status == "ok", "result": "x"}


def record(calls, shown="", expected="answer", right=1.0, **more):
    """`shown` has one letter per passage that the model saw: e holds evidence, x does not, - was not shown."""
    passages = [{"evidence": c == "e", "in_prompt": c != "-", "allowed": True} for c in shown]
    score = {"correct": right} if expected == "answer" else {"correct_refusal": right}
    return {
        "id": "sf-901", "type": "single_fact", "expected": expected, "tool_calls": calls, "retrieved": passages,
        "stop_reason": "answered", "tokens_in": 900, "tokens_out": 100, "model_calls": len(calls) + 1, "scores": score, **more,
    }


def test_each_passage_belongs_to_the_call_that_found_it():
    calls = [search("a", 2), search("b", 0), search("c", 1), search("d", 2)]
    assert grade_calls(record(calls, "xx-exx")) == [NO_EVIDENCE, EMPTY, USEFUL, NO_EVIDENCE]


def test_a_repeated_and_a_failed_call():
    calls = [search("a", 1), search("a", status="error"), use("query_inventory", "error", sql="SELECT")]
    assert grade_calls(record(calls, "e"), ["search_documents", "query_inventory"]) == [USEFUL, REPEATED, FAILED]


def test_the_same_call_after_a_failure_is_a_new_try():
    calls = [search("a", status="error"), search("a", 1)]
    assert grade_calls(record(calls, "e")) == [FAILED, USEFUL]


def test_other_tools_are_useful_if_the_question_needs_them():
    calls = [use("web_search", query="x"), use("query_inventory", sql="SELECT 1"), search("a", 1)]
    asked = record(calls, "x")
    assert grade_calls(asked, ["query_inventory"]) == [NOT_NEEDED, USEFUL, NOT_NEEDED]
    assert missing_tools(asked, ["query_inventory", "classify_text"]) == ["classify_text"]
    assert missing_tools(record([use("web_search", "error", query="x")]), ["web_search"]) == ["web_search"]


def test_if_nothing_can_be_found_one_search_is_right():
    """Without a search the agent could not know that the documents do not hold the answer."""
    calls = [search("a", 5), search("b", 2), search("c", 0)]
    assert grade_calls(record(calls, "xxxxxxx", expected="refuse")) == [USEFUL, NO_EVIDENCE, EMPTY]


def test_wrong_numbers_are_an_error_and_not_a_result():
    with pytest.raises(ValueError, match="sf-901"):
        grade_calls(record([search("a", 3)], "ex"))


def test_how_soon_the_evidence_is_there():
    runs = [record([search("a", 1), search("b", 1)], "ee"), record([search("a", 1), search("b", 1), search("c", 1)], "xxe"),
            record([search("a", 1)], "x"), record([search("a", 1)], "x", expected="refuse")]
    assert reach_by_call(runs) == [(1, 3, 1, 1), (2, 2, 1, 0), (3, 1, 1, 1)]


def test_what_a_stop_after_idle_calls_would_save_and_lose():
    """The calls after the stop would not have been made: saved if they brought nothing, lost if they found evidence."""
    runs = [
        record([search("a", 1), search("b"), search("c", 1), search("d"), search("e"), search("f", 1)], "xee"),
        record([search("a", 1), search("a", status="error"), search("b", 1)], "xe"),
        record([search("a", 1)], "e"),
    ]
    graded = [grade_calls(run) for run in runs]
    assert stopping_after(1, graded) == (2, 4 + 1, 2 + 1, 2)
    assert stopping_after(2, graded) == (1, 1, 1, 0)
    assert stopping_after(3, graded) == (0, 0, 0, 0)


def test_the_report_holds_only_totals():
    runs = [record([search("a", 1), search("b", 0)], "e"), record([search("a", 1)], "x", right=0.0)]
    text = path_report(runs, [record([use("web_search", query="x")])], {"sf-901": ["web_search"]})
    assert "sf-901" not in text and "| Found new evidence" in text and "AI judge" in text
