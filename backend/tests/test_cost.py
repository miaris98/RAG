"""N42: what one question costs. An unknown cost must never look like zero."""

import json
import re

import pytest
from test_web_ui_experiments import ui  # noqa: F401

from app.agent import graph, nodes
from app.config import settings
from app.models import QueryInput, RetrievedChunk
from app.observability import cost
from app.observability.cost import CostCounter, cost_of, load_prices
from app.observability.metrics import llm_circuit_breaker, metrics_collector
from app.observability.tracing import trace_collector
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.semantic_cache import semantic_cache

LOCAL, HOSTED = "http://127.0.0.1:11434/v1", "https://models.example/v1"


def price(tokens_in=2.0, tokens_out=10.0, **changes):
    entry = {"input_per_million": tokens_in, "output_per_million": tokens_out, "currency": "EUR", "date": "2026-12-01",
             "source": "invented for this test"}
    return {**entry, **changes}


@pytest.fixture()
def own_prices(tmp_path, monkeypatch):
    def write(models):
        path = tmp_path / f"prices-{len(list(tmp_path.iterdir()))}.json"
        path.write_text(models if isinstance(models, str) else json.dumps({"models": models}), encoding="utf-8")
        monkeypatch.setattr(settings, "model_prices_file", str(path))
        return str(path)

    return write


def test_the_cost_is_tokens_times_price(own_prices):
    prices = load_prices(own_prices({"test-model": price()}))
    assert cost_of("test-model", 1_000_000, 100_000, prices, HOSTED) == (3.0, "EUR")
    assert cost_of("test-model:latest", 500, 0, prices, HOSTED) == (0.001, "EUR")


def test_an_unknown_model_has_an_unknown_cost_and_not_zero():
    assert cost_of("never-heard-of-it", 100, 10, load_prices(""), LOCAL) == (None, "")
    assert cost_of("llama3.1:70b", 100, 10, load_prices(""), LOCAL) == (None, ""), "another size is another model"


def test_a_local_model_costs_no_api_money_but_only_on_an_own_server(own_prices):
    prices = load_prices("")
    for host in ("127.0.0.1", "ollama", "host.docker.internal", "192.168.1.5", "[::1]"):
        assert cost_of("llama3.1", 100, 10, prices, f"http://{host}:11434/v1")[0] == 0.0
    assert cost_of("llama3.1", 100, 10, prices, HOSTED)[0] is None, "the same model at a provider is not free"
    own = load_prices(own_prices({"llama3.1": price()}))
    assert cost_of("llama3.1", 1_000_000, 0, own, HOSTED)[0] == cost_of("llama3.1", 1_000_000, 0, own, LOCAL)[0] == 2.0


def test_the_built_in_list_names_a_source_and_holds_no_commercial_price():
    models = json.loads(cost.BUILT_IN_PRICES.read_text(encoding="utf-8"))["models"]
    assert settings.llm_model in models or "llama3.1" in models
    for entry in models.values():
        assert entry["input_per_million"] == entry["output_per_million"] == 0 and entry["local_only"] is True
        assert entry["source"] and re.fullmatch(r"\d{4}-\d\d-\d\d", entry["date"])


@pytest.mark.parametrize("models", [
    "not json", {"m": price(-1)}, {"m": price(float("nan"))}, {"m": price(True)}, {"m": price("2")}, {"m": {}},
    {"m": price(currency="")}, {"m": price(source="")}, {"m": price(date="")}, "[]",
])
def test_a_wrong_price_list_makes_the_cost_unknown_and_breaks_nothing(models, own_prices, capsys):
    prices = load_prices(own_prices(models))
    assert cost_of("m", 100, 10, prices, HOSTED)[0] is None
    assert "MODEL_PRICES_FILE" in capsys.readouterr().out


# --- in the pipeline ---


class FakeModel:
    def __init__(self, *usages):
        self.usages = list(usages)

    def invoke(self, prompt):
        usage = self.usages.pop(0)
        if isinstance(usage, Exception):
            raise usage
        usage = usage and {"input_tokens": usage[0], "output_tokens": usage[1]}
        return type("Reply", (), {"content": "The backup runs at night [Doc 1].", "usage_metadata": usage})()


@pytest.fixture()
def ask(monkeypatch, own_prices):
    """The real graph with one passage. Returns the output for a question."""
    from app.evaluation import experiment

    for name in ("_embeddings", "_embeddings_backend", "_reranker", "_reranker_backend", "_llm"):
        monkeypatch.setattr(ModelRegistry, name, getattr(ModelRegistry, name))
    experiment.use_ci_substitutes()
    text = "The backup runs at night."
    passage = RetrievedChunk(
        chunk_id="c1", doc_id="d1", parent_id="p1", title="Backup", source="test", content=text, parent_content=text,
        calibrated_prob=0.9,
    )
    monkeypatch.setattr(nodes.retrieval_engine, "retrieve", lambda **options: [passage.model_copy()])
    monkeypatch.setattr(nodes.retrieval_engine, "missing", lambda chunk_ids, *_: [])  # the passage is invented
    monkeypatch.setattr(settings, "llm_model", "test-model")
    monkeypatch.setattr(cost, "cost_counter", CostCounter())
    own_prices({"test-model": price()})
    llm_circuit_breaker.record_success()
    semantic_cache.clear()

    def run(*usages, **options):
        ModelRegistry._llm = FakeModel(*usages)
        return graph.execute_rag_pipeline(
            QueryInput(**{"text": "When does the backup run?", "enable_web_search": False, **options})
        )

    yield run
    semantic_cache.clear()
    llm_circuit_breaker.record_success()


def test_the_trace_holds_model_tokens_and_cost(ask):
    trace = ask((1000, 100))["trace"]
    assert (trace["llm_model"], trace["tokens_in"], trace["tokens_out"]) == ("test-model", 1000, 100)
    assert (trace["cost"], trace["cost_currency"]) == (pytest.approx(0.003), "EUR")
    stored = trace_collector.get_trace(trace["trace_id"])
    assert (stored["cost"], stored["tokens_in"], stored["llm_model"]) == (trace["cost"], 1000, "test-model")


def test_a_cached_answer_costs_nothing(ask):
    ask((1000, 100))
    cached = ask()["trace"]
    assert cached["cache_hit"] and (cached["cost"], cached["tokens_in"]) == (0.0, 0)
    assert value(cost.cost_counter, "rag_llm_cost_total") == pytest.approx(0.003)


def test_the_stream_reports_the_same_cost(ask, monkeypatch):
    ModelRegistry._llm = FakeModel((1000, 100))
    query = QueryInput(text="When does the backup run?", enable_web_search=False)
    ends = [list(graph.stream_rag_pipeline_sse(query))[-1].removeprefix("data: ") for _ in range(2)]
    assert [json.loads(end)["trace"]["cost"] for end in ends] == [pytest.approx(0.003), 0.0]


def test_a_repeated_round_adds_up(ask, monkeypatch):
    monkeypatch.setattr(nodes, "tokenize_content_words", lambda text: ["unsupported"] if "[Doc" in text else ["source"])
    trace = ask((1000, 100), (2000, 200))["trace"]
    assert trace["retry_count"] == 1
    assert (trace["tokens_in"], trace["cost"]) == (3000, pytest.approx(0.009))


@pytest.mark.parametrize("usages", [[None], [(0, 0)], [ConnectionError("lost"), (1000, 100)]])
def test_without_token_numbers_the_cost_is_unknown(ask, usages):
    """A call that broke off may have been charged, but nobody told us how much."""
    assert ask(*usages)["trace"]["cost"] is None
    assert value(cost.cost_counter, "rag_llm_cost_unknown_total") == 1
    assert value(cost.cost_counter, "rag_llm_cost_total") is None


def test_no_call_costs_nothing(ask, monkeypatch):
    monkeypatch.setattr(llm_circuit_breaker, "allow_request", lambda: False)
    assert ask()["trace"]["cost"] == 0.0


def test_the_agent_reports_its_cost(own_prices, monkeypatch):
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage

    from app.agent import tool_agent
    from app.agent.tools import Caller

    own_prices({"test-model": price()})
    monkeypatch.setattr(settings, "llm_model", "test-model")
    context = SimpleNamespace(caller=Caller(subject="t", tenant_id="default", roles=("public",)), tools={})
    state = {
        "messages": [AIMessage(content="At night.")], "question": "When?", "passages": [], "tool_calls": [],
        "stop_reason": "", "flags": [], "steps": 1, "tokens_in": 1000, "tokens_out": 100, "model_seconds": 0.0,
        "tool_seconds": 0.0, "erased": False,
    }
    runtime = SimpleNamespace(context=context)
    assert tool_agent.finish(state, runtime)["output"]["trace"]["cost"] == pytest.approx(0.003)
    guessed = tool_agent.finish({**state, "uncounted_calls": 1}, runtime)["output"]["trace"]
    assert guessed["cost"] is None, "the agent guesses missing token numbers, and a guess is no price"


# --- metrics and UI ---


def value(counter, metric, **labels):
    for line in counter.prometheus_lines():
        if line.startswith(f"{metric}{{") and all(f'{k}="{v}"' in line for k, v in labels.items()):
            return float(line.rsplit(" ", 1)[1])
    return None


def trace(**changes):
    fields = {"llm_model": "m", "tokens_in": 10, "tokens_out": 5, "cost": 0.5, "cost_currency": "EUR"}
    return {**fields, "cache_hit": False, **changes}


def test_the_counter_adds_up_by_model_and_tenant():
    counter = CostCounter()
    for tenant in ("a", "a", "b"):
        counter.record(tenant, trace())
    counter.record("b", trace(cost=None))
    counter.record("a", trace(cost=0.0, cache_hit=True))
    assert value(counter, "rag_llm_cost_total", tenant="a", model="m", currency="EUR") == 1.0
    assert value(counter, "rag_llm_cost_total", tenant="b") == 0.5
    assert value(counter, "rag_llm_cost_unknown_total", tenant="b") == 1
    assert value(counter, "rag_llm_tokens_by_tenant_total", tenant="a", kind="input") == 20


def test_many_tenants_do_not_make_endless_series():
    counter = CostCounter()
    for number in range(500):
        counter.record(f"tenant-{number}", trace())
    lines = [line for line in counter.prometheus_lines() if line.startswith("rag_llm_cost_total{")]
    assert len(lines) == cost.MAX_TENANTS + 1
    others = 0.5 * (500 - cost.MAX_TENANTS)
    assert value(counter, "rag_llm_cost_total", tenant=cost.OTHER_TENANTS) == pytest.approx(others)
    assert sum(float(line.rsplit(" ", 1)[1]) for line in lines) == pytest.approx(250)


def test_a_tenant_name_cannot_write_metrics():
    counter = CostCounter()
    counter.record('x"} 1\nrag_queries_total 999\\', trace())
    assert not any(line.startswith("rag_queries_total") for line in "\n".join(counter.prometheus_lines()).split("\n"))


def test_the_metrics_page_holds_the_cost(ask):
    ask((1000, 100))
    text = metrics_collector.format_prometheus({}, True, {})
    assert 'rag_llm_cost_total{model="test-model",tenant="default",currency="EUR"} 0.003' in text


def test_the_ui_shows_the_cost_or_says_that_it_is_unknown(ui):  # noqa: F811
    def shown(**changes):
        return ui.format_pipeline_trace_markdown(trace(**changes), [])

    assert "`10` in, `5` out" in shown() and "`0.003 EUR`" in shown(cost=0.003)
    assert "**Model Cost:** `unknown`" in shown(cost=None) and "**Model Cost:** `unknown`" in ui.format_cost({})
    assert "`0.00000012 EUR`" in shown(cost=0.00000012), "a small cost is not zero"
    assert "`0 EUR`" in shown(cost=0.0)
