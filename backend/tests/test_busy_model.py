"""A busy model is not a broken one: surplus questions wait for a while, and nobody else loses the model."""

import threading
import time

import pytest
from api_client import signed_client
from test_agent_crash import NOTE
from test_phase2_agent import WRITER, call, documents, model, reply, sessions, small_models, stored  # noqa: F401
from test_time_budget import FakeModel, pipeline, stuck  # noqa: F401

import main
from app.agent import nodes, tool_agent
from app.agent.tool_agent import answer_approval, run_agent
from app.config import settings
from app.observability.metrics import CircuitBreaker, llm_circuit_breaker
from app.resilience import patterns
from app.resilience.patterns import BulkheadPool, BulkheadRejectedError, retry_with_backoff
from app.resilience.time_budget import OutOfTime


def at_once(count, work):
    """The results of `work`, called by several threads at the same moment."""
    ready, results = threading.Barrier(count), []

    def one():
        ready.wait(10)
        results.append(work())

    threads = [threading.Thread(target=one) for _ in range(count)]
    [thread.start() for thread in threads]
    [thread.join(30) for thread in threads]
    return results


@pytest.fixture
def two_places(monkeypatch):
    pool = BulkheadPool("ollama_llm", max_concurrent=2, max_waiting=2)
    monkeypatch.setitem(patterns.bulkhead_registry._pools, "ollama_llm", pool)
    return pool


def test_a_surplus_question_waits_and_the_model_stays_on(pipeline, two_places):  # noqa: F811
    pipeline.model = FakeModel(call=lambda timeout: time.sleep(0.4))
    outputs = at_once(4, lambda: pipeline.ask(budget=None))
    assert ["at night [Doc 1]" in output["answer"] for output in outputs] == [True] * 4
    assert nodes.llm_circuit_breaker.status() == {"state": "CLOSED", "failure_count": 0, "failure_threshold": 2}
    assert two_places.status()["total_rejected"] == 0


def test_eight_questions_at_once_all_get_an_answer(pipeline):  # noqa: F811
    """With the real limits of the app: four at once, and eight may wait. The model is simulated."""
    pipeline.model = FakeModel(call=lambda timeout: time.sleep(1.0))
    seconds = []

    def ask():
        begin = time.perf_counter()
        output = pipeline.ask(budget=None)
        seconds.append(time.perf_counter() - begin)
        return output["answer"]

    answers = at_once(8, ask)
    real = sum("at night [Doc 1]" in answer for answer in answers)
    print(f"{real} of 8 answers come from the model, the slowest after {max(seconds):.1f} s")
    assert real == 8 and nodes.llm_circuit_breaker.status()["state"] == "CLOSED"
    assert max(seconds) < settings.llm_wait_seconds


def test_waiting_calls_are_a_metric(two_places):
    from app.observability.metrics import metrics_collector

    assert '\nrag_bulkhead_waiting{pool="ollama_llm"} 0' in metrics_collector.format_prometheus({}, True, {})


def test_if_the_waiting_line_is_full_the_answer_says_busy(pipeline, two_places):  # noqa: F811
    pipeline.model = FakeModel(call=lambda timeout: time.sleep(1.0))
    outputs = at_once(6, lambda: pipeline.ask(budget=None))
    busy = [output for output in outputs if output["trace"]["degraded"] == ["model_busy"]]
    assert len(busy) == 2 and all("busy" in output["answer"] for output in busy)
    assert nodes.llm_circuit_breaker.status()["failure_count"] == 0, "it says nothing about the health of the model"


def test_nobody_waits_longer_than_the_limit(two_places, monkeypatch):
    monkeypatch.setattr(settings, "llm_wait_seconds", 0.3)
    release = threading.Event()

    def hold():
        with two_places.slot():
            release.wait(10)

    holders = [threading.Thread(target=hold) for _ in range(2)]
    [thread.start() for thread in holders]
    time.sleep(0.1)
    begin = time.perf_counter()
    with pytest.raises(BulkheadRejectedError):
        with two_places.slot(settings.llm_wait_seconds):
            pass
    assert 0.2 < time.perf_counter() - begin < 1
    release.set()


def test_a_rejected_call_is_neither_repeated_nor_counted():
    breaker, tries = CircuitBreaker("test", failure_threshold=2), []

    def full():
        tries.append(1)
        raise BulkheadRejectedError("full")

    with pytest.raises(BulkheadRejectedError):
        retry_with_backoff(full, max_attempts=3, circuit_breaker=breaker, sleep_fn=lambda seconds: None)
    assert len(tries) == 1 and breaker.status()["failure_count"] == 0


@pytest.fixture
def paused():
    """The pause after two failures is over."""
    breaker = CircuitBreaker("test", failure_threshold=2, recovery_timeout_sec=0.2)
    breaker.record_failure(), breaker.record_failure()
    time.sleep(0.25)
    return breaker


def test_after_the_pause_exactly_one_question_tries_the_model(paused):
    assert sorted(at_once(10, paused.allow_request)) == [False] * 9 + [True]
    paused.record_success()
    assert paused.allow_request() and paused.allow_request()


def test_a_try_without_a_result_gives_its_place_to_the_next_one(paused):
    """Otherwise the model would stay off for ever, for example if the question ran out of time."""

    def out_of_time():
        raise OutOfTime("model_answer")

    with pytest.raises(OutOfTime):
        retry_with_backoff(out_of_time, circuit_breaker=paused, give_up_on=(OutOfTime,))
    assert retry_with_backoff(lambda: "fine", circuit_breaker=paused) == "fine"
    assert paused.status()["state"] == "CLOSED"


def test_the_pipeline_uses_the_one_try(pipeline, monkeypatch, paused):  # noqa: F811
    """It looks at the breaker before the call. That look must not use the try up."""
    monkeypatch.setattr(nodes, "llm_circuit_breaker", paused)
    assert "at night [Doc 1]" in pipeline.ask(budget=None)["answer"] and pipeline.model.timeouts


def test_the_agent_says_when_to_come_back(monkeypatch, two_places, sessions):  # noqa: F811
    llm_circuit_breaker.record_success()

    def full(*args, **options):
        raise BulkheadRejectedError("full")

    monkeypatch.setattr(two_places, "slot", full)
    reply = signed_client(main.app).post("/agent/query", json={"text": "How long are backups kept?"})
    assert reply.status_code == 503 and int(reply.headers["Retry-After"]) > 0
    assert llm_circuit_breaker.status()["failure_count"] == 0


@pytest.mark.parametrize("trouble, breaks", [("busy", BulkheadRejectedError), ("down", ConnectionError)])
@pytest.mark.parametrize("tool", ["add_document", "delete_document"])
def test_the_person_learns_that_the_approved_change_was_made(monkeypatch, model, documents, sessions, tool, trouble, breaks):  # noqa: F811
    """Otherwise they would try again, and add the document twice."""
    before = [] if tool == "add_document" else [reply("", call("search_documents", query="wiki backups"))]
    model(*before, reply("", call(tool, **(NOTE if tool == "add_document" else {"passage": 1}))))
    waiting = run_agent("Please store a note about lunch, and delete the handbook.", WRITER)

    def no_answer(*args, **options):
        raise breaks(trouble)

    monkeypatch.setattr(tool_agent, "_ask_model", no_answer)
    done = answer_approval(waiting["session_id"], waiting["approval"]["id"], True, WRITER)
    assert ("was added" if tool == "add_document" else "was deleted") in done["answer"]
    assert ("handbook" in stored()) == (tool == "add_document")
