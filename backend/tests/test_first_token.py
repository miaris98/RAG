"""N43: why does an answer feel slow? The trace and the metrics say when the model wrote its first word and how fast it
went on. The user still gets the whole answer at the end, after the checks."""

import json
import time
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from test_time_budget import QUESTION, pipeline  # noqa: F401

from app.agent import graph
from app.evaluation.waiting import waiting_report
from app.models import QueryInput
from app.observability import otel
from app.observability.metrics import MetricsCollector, metrics_collector
from app.observability.writing import ask
from app.retrieval.semantic_cache import semantic_cache

ANSWER = "The backup runs at night [Doc 1]."
USAGE = {"input_tokens": 90, "output_tokens": 11, "total_tokens": 101}


class SlowWriter(GenericFakeChatModel):
    """Thinks first and then writes word by word, as a real model does. The numbers of tokens come at the end."""

    messages: object = iter(())
    before: float = 0.2
    between: float = 0.02
    seen: list = []
    ended: list = []

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(kwargs)
        try:
            yield ChatGenerationChunk(message=AIMessageChunk(content=""))  # servers send an empty piece at once
            time.sleep(self.before)
            for word in ANSWER.split(" "):
                yield ChatGenerationChunk(message=AIMessageChunk(content=word + " "))
                time.sleep(self.between)
            yield ChatGenerationChunk(message=AIMessageChunk(content="", usage_metadata=USAGE))
        finally:
            self.ended.append(time.perf_counter())


class OldModel:
    """Any object with `invoke`. It cannot say when it wrote the first word."""

    def invoke(self, prompt, **options):
        return type("Reply", (), {"content": ANSWER, "usage_metadata": USAGE})()


@pytest.fixture()
def writer():
    return SlowWriter(seen=[], ended=[])


# --- one call ---


def test_the_reply_is_the_same_and_the_times_are_known(writer):
    reply, writing = ask(writer, "When?", timeout=5)
    assert reply.content.strip() == ANSWER and reply.usage_metadata["output_tokens"] == 11
    assert 0.19 < writing.wait < 0.4, "the empty first piece does not count"
    assert writer.seen[0]["timeout"] == 5 and writer.seen[0]["stream_usage"] is True
    # Seven words with 0.02 s between them. The server says that these were 11 tokens
    assert 10 / 0.25 < writing.tokens_per_second(11) < 10 / 0.11
    assert writing.tokens_per_second(1) is None, "one token has no speed"


def test_a_model_that_cannot_stream_still_answers():
    reply, writing = ask(OldModel(), "When?")
    assert reply.content == ANSWER and writing.wait is None and writing.tokens_per_second(11) is None


def test_the_time_limit_covers_the_whole_reply(writer):
    """The limit of the connection starts again with each word. So a model that writes slowly would never be stopped."""
    writer.before, writer.between = 0.05, 0.1
    begin = time.perf_counter()
    with pytest.raises(TimeoutError):
        ask(writer, "When?", timeout=0.3)
    assert time.perf_counter() - begin < 0.5
    assert writer.ended, "the connection is closed, else the model goes on writing for nobody"


@pytest.mark.parametrize("where", ["bound", "attribute"])
def test_the_usual_limit_of_the_model_counts_too(writer, where):
    writer.before, writer.between = 0.05, 0.1
    model = writer.bind(timeout=0.3) if where == "bound" else writer
    if where == "attribute":
        object.__setattr__(writer, "request_timeout", 0.3)
    with pytest.raises(TimeoutError):
        ask(model, "When?")


# --- in the pipeline ---


def test_the_trace_says_where_the_waiting_comes_from(pipeline, writer, monkeypatch):  # noqa: F811
    noted = {}
    monkeypatch.setattr(otel, "note", lambda **values: noted.update(values))
    pipeline.model = writer
    trace = pipeline.ask(budget=None)["trace"]
    assert 190 < trace["model_wait_ms"] < 400
    assert trace["model_wait_ms"] <= trace["first_token_ms"] < trace["total_latency_ms"] - 100, "six more words follow"
    assert 30 < trace["tokens_per_second"] < 100
    assert noted["gen_ai__response__time_to_first_chunk"] == pytest.approx(trace["model_wait_ms"] / 1000, abs=0.001)


def test_no_numbers_from_a_model_that_cannot_stream(pipeline):  # noqa: F811
    pipeline.model = OldModel()
    trace = pipeline.ask(budget=None)["trace"]
    assert trace["first_token_ms"] is trace["model_wait_ms"] is trace["tokens_per_second"] is None


def test_a_cached_answer_has_no_first_word(pipeline, writer):  # noqa: F811
    pipeline.model = writer
    semantic_cache.clear()
    first, again = (pipeline.ask(budget=None, enable_semantic_cache=True)["trace"] for _ in range(2))
    assert first["first_token_ms"] and again["cache_hit"] and again["first_token_ms"] is None
    streamed = "".join(graph.stream_rag_pipeline_sse(QueryInput(text=QUESTION)))
    assert '"cache_hit": true' in streamed and '"first_token_ms": null' in streamed
    semantic_cache.clear()


# --- the metrics ---


def test_the_metrics_show_both_and_stay_silent_without_a_measurement():
    collector = MetricsCollector()
    collector.record_query(latency_ms=9)
    show = lambda: collector.format_prometheus({}, True, {})  # noqa: E731
    assert "\nrag_first_token_ms_p50" not in show(), "0 ms would look like a very fast model"
    for wait, speed in ((400, 20), (500, 30), (3000, 40)):
        collector.record_query(latency_ms=9000, first_token_ms=wait, tokens_per_second=speed)
    assert "\nrag_first_token_ms_p50 500.0\n" in show() and "\nrag_first_token_ms_p95 3000.0\n" in show()
    assert "\nrag_tokens_per_second_p50 30.0\n" in show()


def test_a_question_reaches_the_metrics(pipeline, writer):  # noqa: F811
    pipeline.model = writer
    before = metrics_collector.snapshot()["first_token_ms"]["sample_count"]
    pipeline.ask(budget=None)
    assert metrics_collector.snapshot()["first_token_ms"]["sample_count"] == before + 1


def test_the_dashboard_shows_both():
    board = (Path(__file__).parents[2] / "observability/grafana/dashboards/rag_observability.json").read_text("utf-8")
    ids = [panel["id"] for panel in json.loads(board)["panels"]]
    assert len(ids) == len(set(ids)) and all(f'"{name}"' in board for name in ("rag_first_token_ms_p50", "rag_tokens_per_second_p50"))


# --- the study with the real model ---


def test_the_report_splits_the_waiting_into_its_parts():
    def record(tokens_in, wait, writing, total=10_000.0):
        return {"total_ms": total, "first_token_ms": 1000.0 + wait, "model_wait_ms": wait, "tokens_in": tokens_in,
                "tokens_out": 100, "writing_ms": writing, "tokens_per_second": 20.0}  # fmt: skip

    rows = [record(1000, 600.0, 5000.0), record(2000, 1100.0, 6000.0), record(3000, 1600.0, 7000.0)]
    text = waiting_report([*rows, {"total_ms": 40.0, "first_token_ms": None}], "a-model")
    assert "3 of 4 questions" in text, "an answer without the model has no first word"
    assert "| Before the model is asked | 1.0 s | 1.0 s |" in text
    assert "| Until its first word | 1.1 s | 1.6 s |" in text
    assert "| Until its last word | 6.0 s | 7.0 s |" in text
    assert "| Checks after it | 1.9 s | 3.4 s |" in text
    assert "0.5 s for each 1,000 tokens" in text and "20 tokens per second" in text
    assert "after 2.1 s instead of 10.0 s" in text
