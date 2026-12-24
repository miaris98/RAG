"""Phase 3: the comparison of direct tool calls with calls over MCP, and grades from a second AI."""

import json
import threading

from test_phase1_experiment import DOCUMENTS, clean_pipeline, fresh_circuit_breaker, judged_run, question  # noqa: F401
from test_phase2_agent_evals import COUNT, LIVE, reply, use_model

from app.agent import mcp_client
from app.config import settings
from app.evaluation import experiment
from app.evaluation.labelling import answer_hash, measure_agreement
from app.evaluation.report import mcp_report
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


def test_grades_of_an_ai_are_never_called_a_person():
    run = judged_run("a", ["20 minutes", "one hour"])
    record = run["records"][0]
    reference = record["judge"]["reference"]
    grade = {"run": "dev/a", "id": record["id"], "answer_hash": answer_hash(record), "reference": reference}
    result = measure_agreement([{**grade, "content": "refused", "support": None}], {"dev/a": run}, grader="second AI")
    assert "second AI refused" in json.dumps(result) and "person" not in json.dumps(result)
