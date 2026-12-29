"""Phase 3: the comparison of direct tool calls with calls over MCP, and grades from other AIs."""

import json
import threading

import pytest

from test_phase1_experiment import DOCUMENTS, clean_pipeline, fresh_circuit_breaker, judged_run, question  # noqa: F401
from test_phase2_agent_evals import COUNT, LIVE, reply, use_model

from app.agent import mcp_client
from app.config import settings
from app.evaluation import experiment
from app.evaluation.dataset import EVALS_DIR
from app.evaluation.labelling import accepted_labels, answer_hash, majority_labels, measure_agreement, read_labels
from app.evaluation.report import compare_runs, mcp_report
from app.retrieval.embeddings import DeterministicFallbackEmbeddings


def test_direct_calls_and_mcp_give_the_same_results(clean_pipeline, monkeypatch):  # noqa: F811
    used = []
    original = mcp_client.call
    monkeypatch.setattr(mcp_client, "call", lambda *a, **k: used.append(a[1]) or original(*a, **k))
    first = [reply("", COUNT), reply("30.")]  # with a cold prompt cache, a model can use other words
    use_model(clean_pipeline, monkeypatch, *first, *[reply("", COUNT), reply("There are 30 nodes.")] * 3)
    result = experiment.measure_mcp([question(901), question(903)], [LIVE], DOCUMENTS, log=lambda _: None)
    assert [row["same"] for row in result["searches"]] == [True, True]
    row = result["answers"][0]
    assert row["same_calls"] and row["same_results"] and row["same_answer"] and row["same_answer_without_mcp"]
    assert used == ["retrieve_hybrid", "retrieve_hybrid", "query_live_sql_inventory"]
    assert settings.agent_mcp_url == "", "the setting must not stay on"


def test_the_saved_vectors_work_in_every_thread(tmp_path):
    """The MCP server runs its tools in worker threads. SQLite refuses that by default, and classification failed."""
    model = experiment.CachedEmbeddings(DeterministicFallbackEmbeddings(dim=8), "small", tmp_path / "vectors.sqlite")
    here, there = model.embed_documents(["old"]), []
    thread = threading.Thread(target=lambda: there.extend(model.embed_documents(["old", "new"])))
    thread.start()
    thread.join()
    assert len(there) == 2 and there[0] == here[0]


def test_the_report_shows_every_difference():
    searches = [{"id": f"sf-{n:03}", "same": n != 3, "direct": 0.05, "mcp": 0.07} for n in range(5)]
    same = {"same_calls": True, "same_results": True, "same_answer_without_mcp": False}
    answers = [{"id": "ld-001", **same, "same_answer": False, "direct": 5.0, "mcp": 5.5}]
    text = mcp_report({"searches": searches, "answers": answers}, "granite4.1:3b")
    assert "4 of 5" in text and "0 of 1" in text and "+20 ms" in text
    assert "same text from the tools in 1 of 1 tasks" in text
    assert "asked twice without MCP, it gave the same answer in 0 of 1 tasks" in text
    assert "Different searches: sf-003. Different tool calls or texts: none. Different answers: ld-001." in text


def votes(*grades):
    return {"run": "dev/a", "id": "q", "answer_hash": "h", "reference": "r", "votes": [{"content": c, "support": s} for c, s in grades]}


@pytest.mark.parametrize(
    "grades, content, support",
    [
        ((("correct", "supported"), ("correct", "supported"), ("wrong", "unsupported")), "correct", "supported"),
        ((("wrong", "supported"), ("correct", "unsupported"), ("wrong", "unsupported")), "wrong", "unsupported"),
        ((("refused", None), ("refused", None), ("wrong", "supported")), "refused", None),
        # Only two of three judged the support, and they do not agree. Nobody wins, so there is no grade.
        ((("refused", None), ("correct", "supported"), ("correct", "unsupported")), "correct", None),
    ],
)
def test_the_majority_of_three_graders_counts(grades, content, support):
    [label], undecided = majority_labels([votes(*grades)])
    assert (label["content"], label["support"], undecided) == (content, support, 0)


def test_three_different_grades_give_no_result():
    assert majority_labels([votes(("correct", "supported"), ("wrong", "supported"), ("refused", None))]) == ([], 1)


def test_every_saved_answer_has_a_grade_of_an_ai_and_fifty_have_three():
    rows = read_labels(EVALS_DIR / "ai_grades" / "votes.jsonl")
    single = read_labels(EVALS_DIR / "ai_grades" / "answers.jsonl")
    three, one = ([r for r in rows if len(r["votes"]) == count] for count in (3, 1))
    assert {(r["run"], r["id"], r["answer_hash"]) for r in three} == {(r["run"], r["id"], r["answer_hash"]) for r in single}
    assert all(r["graded_by"].startswith("AI: three") for r in three) and all(r["graded_by"].startswith("AI: one") for r in one)
    runs = [experiment.load_run(p) for p in (EVALS_DIR / "runs").glob("*/*.json") if ".retrieval" not in p.name]
    answers = {(r["id"], answer_hash(r)) for run in runs for r in run.get("records", []) if not r["model_failed"]}
    assert len(rows) == len(three) + len(one) and {(r["id"], r["answer_hash"]) for r in rows} == answers
    for vote in (v for r in rows for v in r["votes"]):
        assert vote["content"] in ("correct", "wrong", "refused")
        assert (vote["support"] is None) == (vote["content"] == "refused")


def test_the_votes_count_until_a_person_has_labelled_answers(tmp_path):
    person, ais = tmp_path / "labels.jsonl", tmp_path / "votes.jsonl"
    assert accepted_labels(person, ais) == ([], "person")
    ais.write_text(json.dumps(votes(("wrong", "supported"), ("wrong", "supported"), ("correct", "supported"))) + "\n", "utf-8")
    labels, grader = accepted_labels(person, ais)
    assert (labels[0]["content"], labels[0]["graders"], grader) == ("wrong", 3, "AI graders")
    person.write_text(json.dumps({"id": "q", "content": "correct"}) + "\n", "utf-8")
    assert accepted_labels(person, ais) == ([{"id": "q", "content": "correct"}], "person")


def test_a_comparison_says_who_checked_the_judge():
    first, second = judged_run("a", ["20 minutes", "one hour"]), judged_run("b", ["20 minutes", "one hour"])
    record = first["records"][0]
    label = {"run": "dev/a", "id": record["id"], "answer_hash": answer_hash(record), "reference": record["judge"]["reference"]}
    labels = [{**label, "content": "correct", "support": None}]
    text = compare_runs(first, second, measure_agreement(labels, {"dev/a": first}, "majority of three AIs"))
    assert "the same label as the majority of three AIs for 1 of 1" in text
    assert "No person has checked the LLM judge yet" in text
    text = compare_runs(first, second, measure_agreement(labels, {"dev/a": first}))
    assert "the same label as the person for 1 of 1" in text and "No person has checked" not in text


def test_grades_of_an_ai_are_never_called_a_person():
    run = judged_run("a", ["20 minutes", "one hour"])
    record = run["records"][0]
    reference = record["judge"]["reference"]
    grade = {"run": "dev/a", "id": record["id"], "answer_hash": answer_hash(record), "reference": reference}
    result = measure_agreement([{**grade, "content": "refused", "support": None}], {"dev/a": run}, grader="second AI")
    assert "second AI refused" in json.dumps(result) and "person" not in json.dumps(result)
