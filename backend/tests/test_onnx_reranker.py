"""The reranker in the ONNX format (specification 003, S06), and what happens if too many questions wait for it."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.agent import nodes
from app.config import settings
from app.models import ChunkRecord, RetrievedChunk
from app.resilience.time_budget import OutOfTime
from app.retrieval import onnx_reranker
from app.retrieval.embeddings import ModelGate, ModelRegistry
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.reranker import CrossEncoderReranker


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(ModelRegistry, "_reranker", None)
    monkeypatch.setattr(ModelRegistry, "_reranker_backend", "uninitialized")
    monkeypatch.setattr(ModelRegistry, "reranker_gate", ModelGate())
    return ModelRegistry


class Loaded:
    def __init__(self, name, file=None):
        self.name, self.file = name, file or "chosen by the processor"

    def predict(self, pairs):
        return [float(len(text)) for _, text in pairs]


# --- which model is loaded ---


def test_the_app_uses_the_onnx_model(registry, monkeypatch):
    monkeypatch.setattr(onnx_reranker, "OnnxReranker", Loaded)
    assert settings.reranker == "onnx" and isinstance(registry.get_reranker(), Loaded)
    assert registry._reranker_backend.startswith("ONNX(")
    assert registry.reranker_gate.places == onnx_reranker.AT_ONCE > 1


def test_without_onnx_the_app_takes_pytorch_and_one_question_at_a_time(registry, monkeypatch):
    """A model that somebody chose in the settings may have no ONNX file."""
    import sys
    import types

    def missing(*_):
        raise ImportError("No module named 'onnxruntime'")

    monkeypatch.setattr(onnx_reranker, "OnnxReranker", missing)
    fake = types.SimpleNamespace(CrossEncoder=lambda name, revision=None: Loaded(name))
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    assert isinstance(registry.get_reranker(), Loaded)
    assert registry._reranker_backend.startswith("CrossEncoder(") and registry.reranker_gate.places == 1


@pytest.mark.parametrize(
    "abilities, file",
    [({"AVX512VNNI": True}, onnx_reranker.SMALL), ({"AVX2": True, "AVX512VNNI": False}, onnx_reranker.EXACT), ({}, onnx_reranker.EXACT)],
)
def test_the_small_model_only_runs_on_the_processors_it_was_made_for(monkeypatch, abilities, file):
    """It was measured with these instructions. Without them, 8 bit numbers can overflow and change the scores."""
    monkeypatch.setattr(onnx_reranker, "_abilities", lambda: abilities)
    assert onnx_reranker.file_for_this_processor() == file


def test_both_files_are_in_the_list_of_models_with_their_hash():
    from app import supply_chain

    files = supply_chain.models()["cross-encoder/ms-marco-MiniLM-L-6-v2"]["files"]
    assert {onnx_reranker.SMALL, onnx_reranker.EXACT} <= set(files)


# --- several questions at once ---


def test_the_gate_lets_as_many_in_as_it_has_places():
    gate, inside, most, lock = ModelGate(places=3), 0, 0, threading.Lock()

    def use(_):
        nonlocal inside, most
        with gate.use():
            with lock:
                inside += 1
                most = max(most, inside)
            time.sleep(0.02)
            with lock:
                inside -= 1

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(use, range(24)))
    assert most == 3


def test_who_waited_too_long_leaves_and_does_not_block_the_others():
    gate, came = ModelGate(), []

    def ask(name, at_most):
        with gate.use(at_most=at_most):
            came.append(name)

    with ThreadPoolExecutor(2) as pool:
        with gate.use():
            impatient = pool.submit(ask, "impatient", 0.05)
            time.sleep(0.02)
            patient = pool.submit(ask, "patient", 10)
            with pytest.raises(OutOfTime):
                impatient.result(5)
            assert not patient.done()
        patient.result(5)
    assert came == ["patient"]


# --- the way out ---


@pytest.fixture
def passages(registry, monkeypatch):
    from app.evaluation.experiment import use_ci_substitutes

    for name in ("_embeddings", "_embeddings_backend"):
        monkeypatch.setattr(ModelRegistry, name, getattr(ModelRegistry, name))
    use_ci_substitutes()
    registry._reranker, registry._reranker_backend = Loaded("model"), "ONNX(model)"
    retrieval_engine.clear()
    texts = [f"The canteen on floor {n} opens at {n} and serves soup number {n}." for n in range(1, 7)]
    retrieval_engine.add_chunks([
        ChunkRecord(chunk_id=f"c{n}", doc_id=f"d{n}", parent_id=f"p{n}", title=f"t{n}", source="s", section="", content=text, parent_content=text)
        for n, text in enumerate(texts)
    ])  # fmt: skip
    yield
    retrieval_engine.clear()


STATE = {"query": "When does the canteen open?", "expanded_queries": ["When does the canteen open?"], "retrieval_mode": "hybrid_graph_rerank", "top_k": 3, "tenant_id": "default", "user_roles": ["public"]}  # fmt: skip


def test_a_full_reranker_is_given_up_and_the_answer_says_so(passages, monkeypatch):
    monkeypatch.setattr(settings, "reranker_wait_ms", 30)
    with ModelRegistry.reranker_gate.use():
        found = nodes.retrieve_and_rerank(dict(STATE))
        assert retrieval_engine.get_last_funnel()["reranker_given_up"] is True
    assert len(found["retrieved_chunks"]) == 3 and all(one["rerank_logit"] is None for one in found["retrieved_chunks"])
    assert "cross_encoder_reranker" not in found["tools_used"] and found["skipped_without_budget"] == ["reranker"]
    free = nodes.retrieve_and_rerank(dict(STATE))
    assert retrieval_engine.get_last_funnel()["reranker_given_up"] is False
    assert "cross_encoder_reranker" in free["tools_used"] and free["skipped_without_budget"] == []


def test_an_answer_without_the_reranker_is_not_kept_for_the_next_person(passages, monkeypatch):
    from app.agent.graph import execute_rag_pipeline
    from app.models import QueryInput
    from app.retrieval.semantic_cache import semantic_cache

    monkeypatch.setattr(settings, "reranker_wait_ms", 30)
    monkeypatch.setattr(ModelRegistry, "_llm", type("Model", (), {"invoke": lambda *_, **__: type("Reply", (), {"content": "At 1. [1]", "usage_metadata": None})()})())
    semantic_cache.clear()
    question = QueryInput(text="When does the canteen open?", enable_web_search=False)
    with ModelRegistry.reranker_gate.use():
        assert execute_rag_pipeline(question)["trace"]["skipped_steps"] == ["reranker"]
    second = execute_rag_pipeline(question)["trace"]
    assert not second["cache_hit"] and second["skipped_steps"] == []


def test_no_limit_means_that_a_question_waits(passages, monkeypatch):
    monkeypatch.setattr(settings, "reranker_wait_ms", 0)
    one = RetrievedChunk(chunk_id="a", doc_id="a", parent_id="a", title="a", source="s", section="", content="x", parent_content="x")
    with ThreadPoolExecutor(1) as pool:
        with ModelRegistry.reranker_gate.use():
            waiting = pool.submit(CrossEncoderReranker().rerank, "question", [one])
            time.sleep(0.2)
            assert not waiting.done()
        assert waiting.result(5)[0].rerank_logit == 1.0
