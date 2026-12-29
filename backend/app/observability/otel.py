"""Exports traces with the names that OpenTelemetry defines for generative AI, so that any tool for traces can read them.

The standard variable OTEL_EXPORTER_OTLP_ENDPOINT turns it on. Without it nothing is sent. The names come from the first
release of github.com/open-telemetry/semantic-conventions-genai (v0.1.0, November 2026). Its status is "Development", so
they can still change. Only `gen_ai.agent.invocation.root` is newer: it is in the draft after that release.

Questions, answers, search texts and tool arguments are never sent. Error messages stay out too, because they can quote
them. Names that start with `rag.` are our own.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional, TypeVar
from urllib.parse import urlsplit

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import Span, SpanKind, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from app.config import settings
from app.prompts import Prompt

Step = TypeVar("Step")
_tracer: trace.Tracer = trace.NoOpTracer()
_provider: Any = None


def start(exporter: Any = None) -> bool:
    """True if traces are sent. They leave in the background, so a slow or missing receiver delays no answer."""
    global _tracer, _provider
    if exporter is None and not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip():
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    stop()
    _provider = TracerProvider(resource=Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME") or "rag-api"}))
    _provider.add_span_processor(BatchSpanProcessor(exporter or OTLPSpanExporter()))
    _tracer = _provider.get_tracer("rag")
    return True


def stop() -> None:
    """Sends what is still waiting."""
    global _tracer, _provider
    if _provider is not None:
        _provider.shutdown()
    _tracer, _provider = trace.NoOpTracer(), None


def parent_from(carrier: Optional[Mapping[str, Any]]) -> Context:
    """The step of another program that sent `traceparent`. Without a usable one, a new trace begins."""
    texts = {name: value for name, value in (carrier or {}).items() if isinstance(value, str)}
    return TraceContextTextMapPropagator().extract(texts)


def _failed(span: Span, error: BaseException) -> None:
    span.set_attribute("error.type", type(error).__name__)
    span.set_status(StatusCode.ERROR)


@contextmanager
def span(
    operation: str, name: str = "", kind: SpanKind = SpanKind.INTERNAL, parent: Optional[Context] = None, **attributes: Any
) -> Iterator[Span]:
    """Everything that happens inside belongs to this step. Also usable as a decorator."""
    values = {"gen_ai.operation.name": operation, **_dotted(attributes)}
    with _tracer.start_as_current_span(
        f"{operation} {name}".strip(),
        context=parent,
        kind=kind,
        attributes=values,
        record_exception=False,
        set_status_on_exception=False,
    ) as current:
        try:
            yield current
        except Exception as error:
            _failed(current, error)
            raise


def note(**attributes: Any) -> None:
    """Adds values to the step that is running now."""
    trace.get_current_span().set_attributes(_dotted(attributes))


def _dotted(attributes: Dict[str, Any]) -> Dict[str, Any]:
    """gen_ai__tool__name becomes gen_ai.tool.name, because Python allows no dots in the name of an argument."""
    return {name.replace("__", "."): value for name, value in attributes.items() if value is not None}


# --- the steps that the conventions know ---


def chat(prompt: Prompt, conversation: Optional[str] = None):
    """One question to the language model, with all its retries."""
    server = urlsplit(settings.llm_api_base)
    return span(
        "chat",
        settings.llm_model,
        SpanKind.CLIENT,
        gen_ai__provider__name=_provider_of(server.hostname or "", server.port),
        gen_ai__request__model=settings.llm_model,
        gen_ai__prompt__name=prompt.name,
        gen_ai__prompt__version=prompt.id,
        gen_ai__request__temperature=settings.llm_temperature,
        gen_ai__conversation__id=conversation,
        server__address=server.hostname,
        server__port=server.port or (443 if server.scheme == "https" else 80),
    )


def _provider_of(host: str, port: Optional[int]) -> str:
    """The conventions want a value from their list if one fits, and allow others."""
    if port == 11434:
        return "ollama"
    return "openai" if host == "api.openai.com" else host or "unknown"


def note_reply(reply: Any) -> None:
    """Without numbers from the server nothing is noted, because 0 tokens would look like a fact."""
    usage = getattr(reply, "usage_metadata", None) or {}
    about = getattr(reply, "response_metadata", None) or {}
    note(
        gen_ai__usage__input_tokens=usage.get("input_tokens") or None,
        gen_ai__usage__output_tokens=usage.get("output_tokens"),
        gen_ai__response__model=about.get("model_name"),
        gen_ai__response__finish_reasons=[about["finish_reason"]] if about.get("finish_reason") else None,
    )


def workflow(name: str):
    """A fixed order of steps. With "invoke_agent" instead, the model would choose the steps."""
    return span("invoke_workflow", name, gen_ai__agent__name=name, gen_ai__agent__invocation__root=True)


def note_output(output: Dict[str, Any]) -> None:
    about = output.get("trace") or {}
    note(
        rag__trace_id=about.get("trace_id"),
        rag__tenant_id=about.get("tenant_id"),
        rag__route=about.get("query_route"),
        rag__cache_hit=about.get("cache_hit"),
        rag__passages_in_prompt=about.get("relevant_chunks_count"),
        rag__cost=about.get("cost"),
        rag__cost_currency=about.get("cost_currency") or None,
    )


def in_steps(running: Span, steps: Iterable[Step]) -> Iterator[Step]:
    """For a streamed answer: the server may ask for each step from another thread, so each one enters the span again."""
    iterator = iter(steps)
    while True:
        with trace.use_span(running, end_on_exit=False, record_exception=False, set_status_on_exception=False):
            try:
                step = next(iterator)
            except StopIteration:
                return
        yield step


@contextmanager
def streamed_workflow(name: str) -> Iterator[Span]:
    """Like workflow(), but the caller enters it with in_steps(), because a generator changes its thread."""
    running = _tracer.start_span(
        f"invoke_workflow {name}",
        attributes={
            "gen_ai.operation.name": "invoke_workflow",
            "gen_ai.agent.name": name,
            "gen_ai.agent.invocation.root": True,
        },
    )
    try:
        yield running
    except Exception as error:
        _failed(running, error)
        raise
    finally:
        running.end()
