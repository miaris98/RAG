"""N47: a question can have a time budget. A step that takes too long is given up, and the trace names it."""

import contextvars
import threading
import time

import pytest
from pydantic import ValidationError

from app.agent import graph, nodes, web_tool
from app.config import settings
from app.ingestion.pipeline import ingestion_pipeline
from app.models import DocumentInput, QueryInput, RetrievedChunk
from app.observability.metrics import CircuitBreaker, metrics_collector
from app.resilience import time_budget
from app.resilience.time_budget import OutOfTime, TimeBudget, within
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.semantic_cache import semantic_cache

BUDGET_MS = 800
QUESTION = "When does the backup run?"


@pytest.fixture()
def stuck():
    """A call that never comes back while the test runs."""
    end = threading.Event()
    yield lambda *args, **options: end.wait(20)
    end.set()


# --- the budget itself ---


def test_a_step_in_time_gives_its_result_and_its_own_errors():
    budget = TimeBudget(BUDGET_MS)
    assert budget.run("search", lambda: 7) == 7
    with pytest.raises(ZeroDivisionError):
        budget.run("search", lambda: 1 / 0)
    assert budget.skipped == []


def test_a_slow_step_is_given_up_after_its_share_of_the_time(stuck):
    budget, begin = TimeBudget(1000), time.perf_counter()
    with pytest.raises(OutOfTime):
        budget.run("web_search", stuck, share=0.5)
    assert 0.35 < time.perf_counter() - begin < 0.8, "half of the time that was left"
    assert budget.skipped == ["web_search"] and budget.left() > 0.1, "the rest is for the steps after it"


def test_with_no_time_left_a_step_does_not_even_begin():
    budget, begun = TimeBudget(200), []
    time.sleep(0.2)
    with pytest.raises(OutOfTime):
        budget.run("model_answer", lambda: begun.append(1))
    assert not begun and budget.skipped == ["model_answer"]


def test_a_step_that_was_given_up_twice_is_named_once(stuck):
    budget = TimeBudget(300)
    for _ in range(2):
        with pytest.raises(OutOfTime):
            budget.run("search", stuck)
    assert budget.skipped == ["search"]


def test_a_step_still_knows_what_it_belongs_to():
    """Traces and service goals find their request in a context variable, and a new thread starts without any."""
    request = contextvars.ContextVar("request")
    request.set("mine")
    assert TimeBudget(BUDGET_MS).run("search", request.get) == "mine"


def test_without_a_budget_the_step_runs_where_it_always_did(monkeypatch):
    monkeypatch.setattr(threading, "Thread", None)
    assert within(None, "search", threading.get_ident) == threading.get_ident()


def test_steps_that_nobody_waits_for_cannot_pile_up(stuck, monkeypatch):
    """The caller leaves early, so without a limit every question would add one more waiting thread."""
    monkeypatch.setattr(time_budget, "_running", threading.BoundedSemaphore(2))
    for _ in range(2):
        with pytest.raises(OutOfTime):
            TimeBudget(200).run("web_search", stuck)
    budget, begin = TimeBudget(5000), time.perf_counter()
    with pytest.raises(OutOfTime):
        budget.run("web_search", lambda: "never asked")
    assert time.perf_counter() - begin < 1 and budget.skipped == ["web_search"]


# --- in the pipeline ---


def passage(chunk_id, text, relevance):
    return RetrievedChunk(
        chunk_id=chunk_id, doc_id=f"doc-{chunk_id}", parent_id=chunk_id, title="Backup", source="test", content=text,
        parent_content=text, calibrated_prob=relevance, is_relevant=relevance >= 0.25,
    )  # fmt: skip


class FakeModel:
    def __init__(self, answer="The backup runs at night [Doc 1].", call=None):
        self.answer, self.call, self.timeouts = answer, call, []

    def invoke(self, prompt, **options):
        self.timeouts.append(options.get("timeout"))
        if self.call:
            self.call(options.get("timeout"))
        return type("Reply", (), {"content": self.answer, "usage_metadata": {"input_tokens": 9, "output_tokens": 3}})()


@pytest.fixture()
def pipeline(monkeypatch):
    """The real graph. Search, web and model are replaced, and each test makes one of them slow."""
    from app.evaluation import experiment

    for name in ("_embeddings", "_embeddings_backend", "_reranker", "_reranker_backend", "_llm"):
        monkeypatch.setattr(ModelRegistry, name, getattr(ModelRegistry, name))
    experiment.use_ci_substitutes()
    found = [passage("c1", "The backup runs at night.", 0.9)]

    class Parts:
        model = FakeModel()

        def ask(self, budget=BUDGET_MS, **options):
            begin = time.perf_counter()
            options = {"text": QUESTION, "enable_semantic_cache": False, **options}
            output = graph.execute_rag_pipeline(QueryInput(time_budget_ms=budget, **options))
            self.seconds = time.perf_counter() - begin
            return output

        def find(self, *passages):
            found[:] = passages

    parts = Parts()
    monkeypatch.setattr(ModelRegistry, "get_llm", classmethod(lambda cls: parts.model))
    monkeypatch.setattr(nodes.retrieval_engine, "retrieve", lambda **options: [one.model_copy() for one in found])
    monkeypatch.setattr(nodes.retrieval_engine, "missing", lambda chunk_ids, *_: [])  # the passages are invented
    monkeypatch.setattr(web_tool, "search_web", lambda query: "A page about backups.")
    monkeypatch.setattr(nodes, "llm_circuit_breaker", CircuitBreaker("test", failure_threshold=2))
    return parts


def in_time(parts, budget=BUDGET_MS):
    return parts.seconds < budget / 1000 + 0.3  # the tests may share the computer with other work


def test_a_question_in_time_skips_nothing(pipeline):
    trace = pipeline.ask(budget=20_000)["trace"]
    assert trace["time_budget_ms"] == 20_000 and trace["skipped_steps"] == []


def test_a_slow_web_search_is_given_up_and_the_model_still_answers(pipeline, stuck, monkeypatch):
    pipeline.find(passage("c1", "The backup runs at night.", 0.3))  # not sure enough, so the web is asked too
    monkeypatch.setattr(web_tool, "search_web", stuck)
    output = pipeline.ask()
    assert in_time(pipeline) and output["trace"]["skipped_steps"] == ["web_search"]
    assert "The backup runs at night" in output["answer"] and pipeline.model.timeouts, "time was left for the model"
    assert "internet_search" not in output["tools"] and output["trace"]["web_search_triggered"] is False


def test_a_slow_model_gives_way_to_the_passages(pipeline, stuck):
    pipeline.model = FakeModel(call=stuck)
    output = pipeline.ask()
    assert in_time(pipeline) and output["trace"]["skipped_steps"] == ["model_answer"]
    assert "According to internal documents" in output["answer"] and "at night" in output["answer"]
    assert output["trace"]["citations"], "copied passages need sources too"
    assert output["trace"]["cost"] is None, "the call that was given up may cost money"


def test_the_model_is_told_when_to_stop(pipeline):
    pipeline.ask()
    (timeout,) = pipeline.model.timeouts
    assert 0 < timeout <= BUDGET_MS / 1000, "otherwise it goes on writing for nobody"
    pipeline.ask(budget=None)
    assert pipeline.model.timeouts[1:] == [None]


def test_a_slow_search_does_not_become_a_claim_about_the_documents(pipeline, stuck, monkeypatch):
    monkeypatch.setattr(nodes.retrieval_engine, "retrieve", stuck)
    output = pipeline.ask()
    assert in_time(pipeline) and output["trace"]["skipped_steps"][0] == "search"
    assert "did not finish in time" in output["answer"]
    assert "do not contain" not in output["answer"] and "0 chunks" not in output["answer"]
    assert not pipeline.model.timeouts, "a model without passages could only guess"


def test_a_second_round_needs_as_much_time_as_the_first(pipeline):
    """The answer has nothing to do with the passage, so the check asks for another round."""
    wrong = "Quarterly revenue numbers improved considerably throughout Scandinavian subsidiaries."
    pipeline.model = FakeModel(wrong, call=lambda timeout: time.sleep(0.5))
    output = pipeline.ask()
    assert len(pipeline.model.timeouts) == 1 and in_time(pipeline)
    assert output["trace"]["skipped_steps"] == ["second_round"] and output["trace"]["retry_count"] == 0
    pipeline.model = FakeModel(wrong)
    assert pipeline.ask(budget=None)["trace"]["retry_count"] == 1 and len(pipeline.model.timeouts) == 2


def test_a_second_round_that_is_too_slow_keeps_the_passages_of_the_first(pipeline, stuck, monkeypatch):
    rounds = []

    def retrieve(**options):
        rounds.append(1)
        return [passage("c1", "The backup runs at night.", 0.9)] if len(rounds) == 1 else stuck()

    monkeypatch.setattr(nodes.retrieval_engine, "retrieve", retrieve)
    pipeline.model = FakeModel("Quarterly revenue numbers improved considerably throughout Scandinavia.")
    output = pipeline.ask()
    assert len(rounds) == 2 and in_time(pipeline)
    assert output["trace"]["relevant_chunks_count"] == 1 and "at night" in output["answer"]


def late(timeout):
    time.sleep(timeout or 0)
    raise TimeoutError("the server took too long")


def test_a_short_budget_of_one_caller_does_not_switch_the_model_off_for_all(pipeline):
    pipeline.model = FakeModel(call=late)
    for _ in range(3):
        assert pipeline.ask(budget=300)["trace"]["skipped_steps"] == ["model_answer"]
    time.sleep(0.2)
    assert nodes.llm_circuit_breaker.status()["failure_count"] == 0


def test_a_model_that_misses_the_budget_of_the_operator_is_left_alone_for_a_while(pipeline, monkeypatch):
    """Otherwise every question waits for a server that hangs, until its budget is used up."""
    monkeypatch.setattr(settings, "time_budget_ms", 300)
    pipeline.model = FakeModel(call=late)
    for _ in range(2):
        assert pipeline.ask(budget=None)["trace"]["time_budget_ms"] == 300
    time.sleep(0.2)
    assert nodes.llm_circuit_breaker.status()["state"] == "OPEN"
    assert len(pipeline.model.timeouts) == 2, "no second attempt after the end"


def test_an_error_of_the_model_counts_as_before(pipeline):
    pipeline.model = FakeModel(call=lambda timeout: 1 / 0)
    output = pipeline.ask(budget=20_000)
    assert output["trace"]["skipped_steps"] == [] and len(pipeline.model.timeouts) == 2, "one retry, as without a budget"
    assert nodes.llm_circuit_breaker.status()["state"] == "OPEN"


def test_a_shortened_answer_is_not_kept_for_the_next_person(pipeline, stuck):
    semantic_cache.clear()
    try:
        pipeline.model = FakeModel(call=stuck)
        assert pipeline.ask(enable_semantic_cache=True)["trace"]["skipped_steps"]
        pipeline.model = FakeModel()
        full = pipeline.ask(budget=None, enable_semantic_cache=True)
        assert full["trace"]["cache_hit"] is False and full["trace"]["skipped_steps"] == []
        assert pipeline.ask(enable_semantic_cache=True)["trace"]["cache_hit"] is True, "a full answer helps everybody"
    finally:
        semantic_cache.clear()


def test_the_streamed_answer_keeps_the_budget_too(pipeline, stuck):
    pipeline.model, begin = FakeModel(call=stuck), time.perf_counter()
    question = QueryInput(text=QUESTION, time_budget_ms=BUDGET_MS, enable_semantic_cache=False)
    *_, last = graph.stream_rag_pipeline_sse(question)
    assert '"skipped_steps": ["model_answer"]' in last and time.perf_counter() - begin < BUDGET_MS / 1000 + 0.3


def test_the_metrics_count_the_steps_that_were_skipped(pipeline, stuck):
    before = metrics_collector.snapshot()["steps_out_of_time"].get("model_answer", 0)
    pipeline.model = FakeModel(call=stuck)
    pipeline.ask()
    assert metrics_collector.snapshot()["steps_out_of_time"]["model_answer"] == before + 1
    text = metrics_collector.format_prometheus({}, True, {})
    assert f'rag_steps_out_of_time_total{{step="model_answer"}} {before + 1}' in text


@pytest.mark.parametrize("budget", [0, -5, 50, 10**9])
def test_a_budget_nobody_can_keep_is_refused(budget):
    with pytest.raises(ValidationError):
        QueryInput(text=QUESTION, time_budget_ms=budget)


# --- inside the search ---


@pytest.fixture()
def documents(monkeypatch):
    from app.evaluation import experiment

    for name in ("_embeddings", "_embeddings_backend", "_reranker", "_reranker_backend"):
        monkeypatch.setattr(ModelRegistry, name, getattr(ModelRegistry, name))
    experiment.use_ci_substitutes()
    added = [
        ingestion_pipeline.ingest(DocumentInput(title=f"Backup {n}", content=text, tenant_id="budget-test"))["doc_id"]
        for n, text in enumerate(["The backup of the database runs at night.", "A backup needs a password of its own."])
    ]
    yield {"queries": ["When does the backup of the database run?"], "tenant_id": "budget-test"}
    for doc_id in added:
        retrieval_engine.erase_document(doc_id)


def test_a_slow_reranker_leaves_the_order_of_the_first_search(documents, stuck, monkeypatch):
    expected = [c.chunk_id for c in retrieval_engine.retrieve(mode="hybrid_rrf", **documents)]
    monkeypatch.setattr(retrieval_engine._reranker, "rerank", stuck)
    budget, begin = TimeBudget(BUDGET_MS), time.perf_counter()
    found = retrieval_engine.retrieve(mode="hybrid_rerank", budget=budget, **documents)
    assert [c.chunk_id for c in found] == expected and time.perf_counter() - begin < BUDGET_MS / 1000 + 0.3
    assert budget.skipped == ["reranker"] and all(c.rerank_logit is None for c in found)


def test_a_reranker_that_ends_too_late_changes_nothing_any_more(documents, monkeypatch):
    """It writes its marks into the passages, and by then they are part of an answer."""
    go_on, finished = threading.Event(), threading.Event()
    rerank = retrieval_engine._reranker.rerank

    def slow(*args, **options):
        go_on.wait(20)
        rerank(*args, **options)
        finished.set()

    monkeypatch.setattr(retrieval_engine._reranker, "rerank", slow)
    found = retrieval_engine.retrieve(mode="hybrid_rerank", budget=TimeBudget(300), **documents)
    before = [c.model_dump() for c in found]
    go_on.set()
    assert finished.wait(20) and [c.model_dump() for c in found] == before


def test_the_trace_does_not_claim_a_reranker_that_was_skipped(documents, stuck, monkeypatch):
    monkeypatch.setattr(retrieval_engine._reranker, "rerank", stuck)
    state = {"query": "backup of the database", "retrieval_mode": "hybrid_rerank", "tenant_id": "budget-test"}
    assert "cross_encoder_reranker" not in nodes.retrieve_and_rerank(
        {**state, "time_budget": TimeBudget(BUDGET_MS)}
    )["tools_used"]


# --- the measurement ---


def test_the_report_says_what_is_simulated_and_what_was_given_up():
    from app.evaluation.load import budget_report, budget_row

    answers = [{"seconds": 1.0, "skipped": []}, {"seconds": 2.1, "skipped": ["reranker", "model_answer"]}]
    row = budget_row(2, answers)
    assert (row["in_time"], row["from_the_model"], row["slowest"]) == (0.5, 0.5, 2.1)
    text = budget_report([budget_row(None, answers[:1]), row], passages=10)
    assert "language model is simulated" in text
    assert "| 2 s | 2.10 s | 2.10 s | 2.10 s | 50% | 50% | model_answer 1, reranker 1 |" in text
