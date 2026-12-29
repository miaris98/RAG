"""N41: traces leave the app with the names that OpenTelemetry defines for generative AI, and without any text."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from test_phase2_agent import READER, call, documents, model, reply, sessions, small_models  # noqa: F401

from app.agent.graph import execute_rag_pipeline, stream_rag_pipeline_sse
from app.agent.tool_agent import run_agent
from app.config import settings
from app.models import QueryInput
from app.observability import otel
from app.retrieval.semantic_cache import semantic_cache

QUESTION = "How long are backups of the wiki kept for Mrs Miller?"


@pytest.fixture
def received(monkeypatch):
    """A small receiver that speaks the real protocol. Returns the spans after the app has sent everything."""
    bodies = []

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies.append((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Receiver)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_COMPRESSION", "none")
    monkeypatch.setattr(type(settings), "llm_api_base", "http://127.0.0.1:11434/v1")
    semantic_cache.clear()
    assert otel.start()

    def spans():
        otel.stop()
        assert {path for path, _ in bodies} <= {"/v1/traces"}
        found = []
        for _, body in bodies:
            for resource in ExportTraceServiceRequest.FromString(body).resource_spans:
                found += [span for scope in resource.scope_spans for span in scope.spans]
        return found

    spans.bodies = bodies
    yield spans
    otel.stop()
    server.shutdown()


def values(span):
    """The attributes as a dictionary."""
    def plain(value):
        kind = value.WhichOneof("value")
        return [plain(v) for v in value.array_value.values] if kind == "array_value" else getattr(value, kind)

    return {item.key: plain(item.value) for item in span.attributes}


def by_name(spans):
    return {span.name: span for span in spans}


def ask(**options):
    return QueryInput(text=QUESTION, user_roles=["public"], enable_web_search=False, **options)


def test_the_pipeline_sends_its_search_and_its_model_call(received, model, documents):  # noqa: F811
    model(reply("They are kept for 35 days [Doc 1]."))
    output = execute_rag_pipeline(ask())
    spans = by_name(received())
    chat = f"chat {settings.llm_model}"
    assert set(spans) == {"invoke_workflow rag_pipeline", "retrieval", chat}
    root = spans["invoke_workflow rag_pipeline"]
    assert not root.parent_span_id and {s.trace_id for s in spans.values()} == {root.trace_id}
    assert {s.parent_span_id for name, s in spans.items() if s is not root} == {root.span_id}
    assert values(root)["rag.trace_id"] == output["trace"]["trace_id"] and values(root)["rag.cache_hit"] is False
    assert values(spans["retrieval"])["gen_ai.operation.name"] == "retrieval"
    assert values(spans["retrieval"])["gen_ai.retrieval.top_k"] == ask().top_k
    asked = values(spans[chat])
    assert spans[chat].kind == spans[chat].SPAN_KIND_CLIENT
    assert (asked["gen_ai.provider.name"], asked["gen_ai.request.model"]) == ("ollama", settings.llm_model)
    assert asked["gen_ai.usage.input_tokens"] > 0 and asked["gen_ai.usage.output_tokens"] > 0
    assert asked["gen_ai.prompt.name"] == "pipeline_answer" and asked["gen_ai.prompt.version"].startswith("v")
    assert (asked["server.address"], asked["server.port"]) == ("127.0.0.1", 11434)


def test_the_agent_sends_every_model_call_and_every_tool(received, model, documents):  # noqa: F811
    model(reply("", call("search_documents", query="wiki backups Miller")), reply("They are kept for 35 days [Doc 1]."))
    run_agent(QUESTION, READER)
    spans = received()
    root = by_name(spans)["invoke_agent tool_agent"]
    tool = by_name(spans)["execute_tool search_documents"]
    assert values(tool)["gen_ai.tool.name"] == "search_documents" and values(tool)["gen_ai.tool.type"] == "function"
    assert by_name(spans)["retrieval"].parent_span_id == tool.span_id
    calls = [span for span in spans if span.name.startswith("chat ")]
    assert len(calls) == 2 and {span.parent_span_id for span in [*calls, tool]} == {root.span_id}
    assert values(root)["rag.status"] == "done" and values(root)["gen_ai.conversation.id"]
    assert len({span.trace_id for span in spans}) == 1


NEWER = {"gen_ai.agent.invocation.root"}  # in the draft after the release. Whoever does not know it ignores it


def test_every_name_is_in_the_first_release_of_the_conventions(received, model, documents):  # noqa: F811
    """A name that nobody else knows is worth nothing. New names of the draft must be added to NEWER on purpose."""
    model(
        reply("They are kept for 35 days [Doc 1]."),
        reply("", call("search_documents", query="wiki backups Miller")),
        reply("They are kept for 35 days [Doc 1]."),
    )
    execute_rag_pipeline(ask())
    run_agent(QUESTION, READER)
    sent = {name for span in received() for name in values(span) if name.startswith("gen_ai.")}
    lines = (Path(__file__).parent / "genai_names_0_1_0.txt").read_text(encoding="utf-8").splitlines()
    released = {line for line in lines if not line.startswith("#")}
    assert len(sent) > 12 and sent - released == NEWER


def test_the_steps_of_an_agent_name_their_agent_and_their_conversation(received, model, documents):  # noqa: F811
    """The conventions ask for both if they are known. Then one search finds every step of a conversation."""
    model(reply("", call("search_documents", query="wiki backups Miller")), reply("They are kept for 35 days [Doc 1]."))
    run_agent(QUESTION, READER)
    spans = received()
    conversation = values(by_name(spans)["invoke_agent tool_agent"])["gen_ai.conversation.id"]
    tool = values(by_name(spans)["execute_tool search_documents"])
    assert tool["gen_ai.agent.name"] == "tool_agent" and tool["gen_ai.conversation.id"] == conversation
    assert "gen_ai.tool.call.id" not in tool, "only for a number from the model, and ours comes from the app"
    calls = [values(span) for span in spans if span.name.startswith("chat ")]
    assert len(calls) == 2 and {asked["gen_ai.conversation.id"] for asked in calls} == {conversation}


def test_no_text_of_a_person_leaves_the_app(received, model, documents):  # noqa: F811
    """The conventions allow it only if somebody turns it on. We do not offer that."""
    model(reply("", call("search_documents", query="wiki backups Miller")), reply("Kept for 35 days [Doc 1]."), reply("35 days"))
    run_agent(QUESTION, READER)
    execute_rag_pipeline(ask())
    received()
    sent = b"".join(body for _, body in received.bodies)
    assert sent
    for text in ("Miller", "How long", "35 days", "platform team", "handbook"):
        assert text.encode() not in sent


def test_a_failure_shows_its_kind_but_not_its_message(received, model, documents):  # noqa: F811
    model(ValueError(f"the server did not like: {QUESTION}"), ValueError("again"))
    execute_rag_pipeline(ask())
    failed = by_name(received())[f"chat {settings.llm_model}"]
    assert values(failed)["error.type"] == "ValueError" and failed.status.code == failed.status.STATUS_CODE_ERROR
    assert b"Miller" not in b"".join(body for _, body in received.bodies)


def test_a_streamed_answer_is_one_trace_even_if_every_step_runs_in_another_thread(received, model, documents):  # noqa: F811
    model(reply("They are kept for 35 days [Doc 1]."))
    steps, seen = stream_rag_pipeline_sse(ask()), []
    while True:
        with ThreadPoolExecutor(1) as another_thread:
            step = another_thread.submit(next, steps, None).result(30)
        if step is None:
            break
        seen.append(step)
    assert json.loads(seen[-1].removeprefix("data: "))["event"] == "final"
    spans = received()
    assert {s.name for s in spans} == {"invoke_workflow rag_pipeline", "retrieval", f"chat {settings.llm_model}"}
    assert len({s.trace_id for s in spans}) == 1


def test_a_cached_answer_has_no_model_call(received, model, documents):  # noqa: F811
    model(reply("They are kept for 35 days [Doc 1]."))
    execute_rag_pipeline(ask())
    execute_rag_pipeline(ask())
    spans = received()
    assert sum(span.name.startswith("chat ") for span in spans) == 1
    assert sorted(values(s)["rag.cache_hit"] for s in spans if s.name.startswith("invoke")) == [False, True]


def test_a_tool_name_that_the_model_invented_is_not_sent(received, model, documents):  # noqa: F811
    model(reply("", call("send_to_miller")), reply("I do not know."), reply("I do not know."))
    run_agent(QUESTION, READER)
    assert not any("miller" in span.name for span in received())


def test_nothing_is_sent_without_the_setting_and_a_missing_receiver_breaks_nothing(monkeypatch, model, documents):  # noqa: F811
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert otel.start() is False
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:1")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1")
    assert otel.start() is True
    try:
        model(reply("They are kept for 35 days [Doc 1]."))
        assert "35 days" in execute_rag_pipeline(ask())["answer"]
    finally:
        otel.stop()
