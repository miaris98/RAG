"""Phase 2: the harness runs the agent like any other version and scores its tool choice and cost."""

import json

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from test_phase1_experiment import DOCUMENTS, VERSION, clean_pipeline, fresh_circuit_breaker, question  # noqa: F401

from app.agent import web_tool
from app.evaluation import experiment
from app.evaluation.dataset import Question
from app.evaluation.llm_judge import passages_in_prompt
from app.evaluation.report import compare_runs, speed_report

AGENT = {**VERSION, "name": "agent", "system": "agent"}


class FakeChatModel(GenericFakeChatModel):
    """A LangChain model with prepared replies, so that the token counting works as with a real one."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=next(self.messages))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        whole = next(self.messages)
        yield ChatGenerationChunk(message=AIMessageChunk(
            content=whole.content, usage_metadata=whole.usage_metadata, response_metadata=whole.response_metadata
        ))  # fmt: skip


def reply(text="", *calls):
    return AIMessage(
        content=text,
        tool_calls=[{"name": name, "args": args, "id": f"c{i}"} for i, (name, args) in enumerate(calls)],
        usage_metadata={"input_tokens": 1000, "output_tokens": 10, "total_tokens": 1010},
        response_metadata={"model_name": "fake", "finish_reason": "stop"},  # each server says why a reply ended
    )


def use_model(registry, monkeypatch, *replies):
    monkeypatch.setattr(registry, "_llm", FakeChatModel(messages=iter([reply("OK"), *replies])))


LIVE = Question(
    id="ld-901", type="live_data", split="tools", group="live", question="How many nodes run in total?", expected="answer",
    reference_answer="There are 30 nodes.", key_facts=[["30"]], tools=["query_inventory"], check_sql="SELECT 1",
)
WEB = Question(
    id="wb-901", type="web", split="tools", group="web", question="What is the newest version of Zorvex?", expected="answer",
    reference_answer="Version 4.7.", key_facts=[["4.7"]], tools=["web_search"], web_results="Zorvex news - Version 4.7 is out.",
)
COUNT = ("query_inventory", {"sql": "SELECT sum(active_nodes) AS n FROM service_inventory"})


def run(version, questions):
    return experiment.run_version(version, questions, DOCUMENTS, log=lambda _: None)


def test_the_agent_runs_like_any_other_version(clean_pipeline, monkeypatch):  # noqa: F811
    search = ("search_documents", {"query": "report a lost badge to the front desk"})
    use_model(clean_pipeline, monkeypatch, reply("", search), reply("Within 20 minutes [Doc 1]."))
    [record] = run(AGENT, [question(901)])["records"]
    assert record["scores"]["key_facts"] == record["scores"]["evidence_in_prompt"] == record["scores"]["parts_in_prompt"] == 1.0
    assert record["tools"] == ["search_documents"]
    assert (record["model_calls"], record["tokens_in"], record["tokens_out"]) == (2, 2000, 20)
    assert record["scores"]["needed_tools"] == record["scores"]["only_needed_tools"] == 1.0


def test_the_pipeline_is_scored_with_the_same_ruler(clean_pipeline, monkeypatch):  # noqa: F811
    """It always searches the documents, so it cannot use only the tool that a question needs."""
    use_model(clean_pipeline, monkeypatch, reply("Within 20 minutes [Doc 1]."))
    record, with_evidence = run(VERSION, [LIVE, question(901)])["records"]
    assert "search_documents" in record["tools"]
    assert record["scores"]["only_needed_tools"] == 0.0
    assert "evidence_in_prompt" not in record["scores"], "no document holds the answer"
    assert (with_evidence["model_calls"], with_evidence["tokens_in"]) == (1, 1000)
    assert (record["model_calls"], record["tokens_in"]) == (0, 0), "without any evidence, the app does not ask the model"


def test_the_judge_sees_what_the_other_tools_returned(clean_pipeline, monkeypatch):  # noqa: F811
    use_model(clean_pipeline, monkeypatch, reply("", COUNT), reply("There are 30 nodes."))
    result = run(AGENT, [LIVE])
    assert any('"n": 30' in text for text in passages_in_prompt(result, result["records"][0]))


def test_the_judge_sees_the_query_that_belongs_to_a_result(clean_pipeline, monkeypatch):  # noqa: F811
    """Without the query, a result such as "n: 30" supports nothing, and a right answer looks invented."""
    use_model(clean_pipeline, monkeypatch, reply("", COUNT), reply("30 nodes."))
    result = run(AGENT, [LIVE])
    [text] = passages_in_prompt(result, result["records"][0])
    assert "SELECT sum(active_nodes) AS n FROM service_inventory" in text and '"n": 30' in text


def test_web_results_are_simulated_and_only_there_for_tool_questions(clean_pipeline, monkeypatch):  # noqa: F811
    real_search = web_tool.search_web
    monkeypatch.setattr(web_tool, "search_web", lambda query: pytest.fail("this would ask the internet"))
    guard = web_tool.search_web
    look = ("web_search", {"query": "Zorvex version"})
    use_model(clean_pipeline, monkeypatch, reply("", look), reply("It is 4.7."), reply("", look), reply("Not found."))
    web, plain = run(AGENT, [WEB, question(901)])["records"]
    assert web["scores"]["key_facts"] == 1.0 and web["tools"] == ["web_search"]
    assert plain["tools"] == [], "the dev questions are asked without web search"
    assert web_tool.search_web is guard and real_search is not guard

    use_model(clean_pipeline, monkeypatch, reply("Version 4.7."))
    [record] = run(VERSION, [WEB])["records"]
    assert "web_search" in record["tools"]
    assert any("Version 4.7 is out" in text for text in record["tool_results"])


def test_a_failed_model_counts_as_wrong_for_the_agent_too(clean_pipeline, monkeypatch, fresh_circuit_breaker):  # noqa: F811
    use_model(clean_pipeline, monkeypatch)  # no replies left after the warm-up
    [record] = run(AGENT, [question(901)])["records"]
    assert record["model_failed"] and record["scores"]["key_facts"] == 0.0


def test_grades_are_kept_when_a_repeated_run_gives_the_same_answer(clean_pipeline, monkeypatch):  # noqa: F811
    use_model(clean_pipeline, monkeypatch, reply("Within 20 minutes [Doc 1]."), reply("In 3 days [Doc 1]."))
    old = run(VERSION, [question(901), question(903)])
    for record in old["records"]:
        record["judge"] = {"content": "correct", "support": "supported", "reference": "r", "judged_by": "j"}
    use_model(clean_pipeline, monkeypatch, reply("Within 20 minutes [Doc 1]."), reply("In 4 days [Doc 1]."))
    new = run(VERSION, [question(901), question(903)])
    experiment.keep_grades(old, new)
    assert ["judge" in record for record in new["records"]] == [True, False]


def saved_run():
    def saved(name, right_types, tokens, facts=None):
        """`facts` are the types whose answers hold every key fact. The judge may see this differently."""
        records = [
            {
                "id": f"{kind[:2]}-{n:03}", "type": kind, "group": f"{kind}-{n}", "latency_s": 1.0, "model_failed": False,
                "tokens_in": tokens, "tokens_out": 10, "model_calls": 2,
                "scores": {"correct": float(kind in right_types), "access_leak": 0.0,
                           **({} if facts is None else {"key_facts": float(kind in facts)})},
            }
            for kind in ("single_fact", "live_data", "web") for n in range(12)
        ]
        models = {"embeddings_backend": "e", "reranker_backend": "r", "llm_model": "m"}
        environment = {
            "created": "now", "commit": "abc", "pipeline_hash": "p", "corpus_hash": "c", "questions_hash": "q",
            "models": models, "uncommitted_pipeline_files": [],
        }
        return {"version": {"name": name, "description": name}, "split": "tools", "answers": True,
                "environment": environment, "records": records}

    return saved


def test_the_report_says_for_each_question_type_who_is_better():
    saved = saved_run()
    text = compare_runs(saved("fixed", {"single_fact", "web"}, 500), saved("agent", {"single_fact", "live_data"}, 1500))
    rows = {line.split("|")[1].strip(): line for line in text.splitlines() if line.startswith("|")}
    assert "**better**" in rows["live_data"] and "**worse**" in rows["web"]
    assert "no clear difference" in rows["single_fact"]
    assert "510" in rows["Tokens, median"] and "1510" in rows["Tokens, median"]


def test_the_report_shows_where_the_judge_is_kinder_than_the_text_match():
    """The judge calls all answers of B correct, but only one type holds the key facts."""
    saved = saved_run()
    everything = {"single_fact", "live_data", "web"}
    text = compare_runs(saved("fixed", set(), 500, facts=set()), saved("agent", everything, 500, facts={"web"}))
    strict = text.split("### The same by text match")[1].split("## How far")[0]
    rows = {line.split("|")[1].strip(): line for line in strict.splitlines() if line.startswith("|")}
    assert "**better**" in rows["web"] and "no clear difference" in rows["live_data"]
    assert "In `agent`, the judge called 24 of 36 answers correct that miss a key fact" in text


def test_the_agent_version_uses_the_same_model_as_the_baseline():
    baseline, agent = experiment.load_version("baseline"), experiment.load_version("agent")
    assert agent["system"] == "agent"
    assert agent["env"]["LLM_MODEL"] == baseline["env"]["LLM_MODEL"]
    assert agent["ingest"] == baseline["ingest"] and agent["query"] == baseline["query"]
    assert json.loads(json.dumps(agent)) == agent


def test_the_table_that_the_pipeline_adds_is_not_the_answer_of_the_model(clean_pipeline, monkeypatch):  # noqa: F811
    """It holds every fact of the database, so a wrong answer would count as right."""
    use_model(clean_pipeline, monkeypatch, reply("Only rabbitmq-worker-pool."))
    asked = LIVE.model_copy(update={"question": "Which active nodes are degraded?", "key_facts": [["aegispay-ledger"]]})
    [record] = run(VERSION, [asked])["records"]
    assert "aegispay-ledger" in record["answer"]
    assert record["scores"]["key_facts"] == 0.0


def test_a_run_that_stopped_without_an_answer_is_not_a_refusal(clean_pipeline, monkeypatch):  # noqa: F811
    cut = reply("I cannot answer that.").model_copy(update={"usage_metadata": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10}})
    use_model(clean_pipeline, monkeypatch, cut)
    asked = question(901).model_copy(update={"type": "unanswerable", "expected": "refuse", "evidence": [], "key_facts": []})
    [record] = run(AGENT, [asked])["records"]
    assert record["model_failed"] and record["scores"]["correct_refusal"] == 0.0


def test_the_speed_test_lets_both_systems_take_turns(clean_pipeline, monkeypatch):  # noqa: F811
    """A laptop gets slower when it is hot. The systems must therefore meet the same temperatures."""
    order = []
    monkeypatch.setattr(experiment, "_ask_pipeline", lambda *_: order.append("baseline"))
    monkeypatch.setattr(experiment, "_ask_agent", lambda *_: order.append("agent"))
    use_model(clean_pipeline, monkeypatch)
    times = experiment.measure_speed([question(901), question(903)], DOCUMENTS, log=lambda _: None)
    assert order == ["baseline", "agent", "agent", "baseline"]
    assert [sorted(row) for row in times] == [["agent", "baseline", "id"]] * 2


def test_the_speed_report_compares_the_same_questions():
    times = [{"id": f"sf-{n:03}", "baseline": 4.0 + n, "agent": 6.0 + n + n % 2 / 2} for n in range(8)]
    text = speed_report(times, "granite4.1:3b", {row["id"]: row["id"] for row in times})
    assert "8 questions" in text and "| Median | 7.50 s | 9.75 s |" in text
    assert "+2.25 s" in text and "**slower**" in text
