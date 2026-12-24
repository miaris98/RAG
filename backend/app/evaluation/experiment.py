"""Runs one version of the RAG system on the evaluation questions and saves every result.

A version is a small JSON file in evals/versions. Its "env" settings must be in the environment
before the app is imported, so scripts/evaluate.py runs each version in its own process.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sqlite3
import subprocess
import time
from array import array
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List

from app.evaluation.dataset import EVALS_DIR, CorpusDocument, Question, contains_quote, questions_hash
from app.evaluation.scoring import score_answer, score_retrieval

APP_DIR = Path(__file__).resolve().parents[1]
TOP_K = 5
# A test run must not write to a real database or tracing service.
ISOLATED_ENV = {
    "MILVUS_HOST": "127.0.0.1",
    "MILVUS_PORT": "1",
    "LANGFUSE_PUBLIC_KEY": "",
    "LANGFUSE_SECRET_KEY": "",
    "ENABLE_GLINER_PII": "false",  # this large model would take hours on the corpus; the regex rules stay on
    "HF_HUB_OFFLINE": "1",
}


def load_version(name: str, evals_dir: Path = EVALS_DIR) -> Dict[str, Any]:
    path = evals_dir / "versions" / f"{name}.json"
    if not path.exists():
        known = ", ".join(sorted(p.stem for p in path.parent.glob("*.json")))
        raise SystemExit(f"There is no version '{name}'. Known versions: {known}")
    return {"name": name, **json.loads(path.read_text(encoding="utf-8"))}


def apply_environment(version: Dict[str, Any]) -> None:
    """Call this before any other part of the app is imported."""
    os.environ.update(ISOLATED_ENV)
    os.environ.update(version.get("env", {}))


class CachedEmbeddings:
    """Keeps document vectors on disk, because embedding the corpus is the slowest step. Queries are never cached."""

    def __init__(self, model, name: str, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._model, self._name = model, name
        self._db = sqlite3.connect(path)
        self._db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB)")

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self._name}\n{text}".encode("utf-8")).hexdigest()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        found: Dict[str, List[float]] = {}
        for text in texts:
            row = self._db.execute("SELECT vector FROM vectors WHERE key = ?", (self._key(text),)).fetchone()
            if row:
                found[text] = array("f", row[0]).tolist()
        missing = [text for text in dict.fromkeys(texts) if text not in found]
        if missing:
            for text, vector in zip(missing, self._model.embed_documents(missing)):
                values = array("f", vector)
                found[text] = values.tolist()
                self._db.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?)", (self._key(text), values.tobytes()))
            self._db.commit()
        return [found[text] for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._model.embed_query(text)


def use_ci_substitutes() -> None:
    """The small built-in stand-ins that CI uses instead of the real embedding and reranking models."""
    from app.retrieval.embeddings import DeterministicFallbackEmbeddings, ModelRegistry

    ModelRegistry._embeddings = DeterministicFallbackEmbeddings(dim=384)
    ModelRegistry._embeddings_backend = "DeterministicFallbackEmbeddings(384)"
    ModelRegistry._reranker = None
    ModelRegistry._reranker_backend = "LexicalSemanticCrossScorerFallback"


def use_real_models(cache_dir: Path) -> None:
    from app.config import settings
    from app.retrieval.embeddings import ModelRegistry

    model = ModelRegistry.get_embeddings()
    ModelRegistry.get_reranker()
    status = ModelRegistry.status()
    if "Fallback" in status["embeddings_backend"] + status["reranker_backend"]:
        raise SystemExit("The real embedding and reranking models did not load, so the results would be misleading.")
    ModelRegistry._embeddings = CachedEmbeddings(model, settings.embedding_model, cache_dir / "embeddings.sqlite")


def index_corpus(version: Dict[str, Any], documents: List[CorpusDocument]) -> None:
    from app.ingestion.pipeline import ingestion_pipeline
    from app.models import DocumentInput
    from app.retrieval.hybrid import retrieval_engine

    retrieval_engine.clear()
    for doc in documents:
        ingestion_pipeline.ingest(
            DocumentInput(
                content=doc.text,
                title=doc.title,
                source=doc.source,
                access_roles=doc.access_roles,
                version=doc.version,
                updated_at=doc.updated_at,
                **version.get("ingest", {}),
            )
        )


def _query_input(version: Dict[str, Any], question: Question):
    from app.models import QueryInput

    # Web results change from day to day and cached answers would mix versions, so both are off.
    options = {"top_k": TOP_K, "enable_web_search": False, "enable_semantic_cache": False, **version.get("query", {})}
    return QueryInput(text=question.question, user_roles=question.user_roles, **options)


def _retrieve_only(query_input) -> Dict[str, Any]:
    from app.agent.graph import _build_initial_state
    from app.agent.nodes import analyze_and_expand_query, retrieve_and_rerank

    state = _build_initial_state(query_input)
    state.update(analyze_and_expand_query(state))
    state.update(retrieve_and_rerank(state))
    return {"trace": state}


def run_version(
    version: Dict[str, Any],
    questions: List[Question],
    documents: List[CorpusDocument],
    answers: bool = True,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Indexes the corpus, asks every question and returns the results with all details for a report."""
    from app.agent import nodes
    from app.agent.graph import execute_rag_pipeline
    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.hybrid import retrieval_engine

    started = time.perf_counter()
    index_corpus(version, documents)
    by_source = {doc.source: doc for doc in documents}
    parents: Dict[str, Dict[str, str]] = {}
    for chunk in retrieval_engine._chunks_by_id.values():
        parents.setdefault(by_source[chunk.source].id, {})[chunk.parent_id] = chunk.parent_content
    log(f"indexed {len(retrieval_engine._chunks_by_id)} chunks in {time.perf_counter() - started:.0f} s")

    model_failures: List[str] = []
    original_fallback = nodes._build_extractive_fallback_answer

    def recorded_fallback(query, *rest):
        model_failures.append(query)
        return original_fallback(query, *rest)

    nodes._build_extractive_fallback_answer = recorded_fallback
    if answers:
        ModelRegistry.get_llm().invoke("Reply with OK.")  # so that loading the model is not part of the first latency

    passages: Dict[str, Dict[str, str]] = {}
    records = []
    try:
        for number, question in enumerate(questions, start=1):
            query_input = _query_input(version, question)
            failures_before = len(model_failures)
            begin = time.perf_counter()
            output = execute_rag_pipeline(query_input) if answers else _retrieve_only(query_input)
            latency = time.perf_counter() - begin
            trace = output["trace"]

            retrieved = []
            for chunk in trace["retrieved_chunks"]:
                doc = by_source[chunk["source"]]
                passages[chunk["chunk_id"]] = {"doc": doc.id, "text": chunk["parent_content"]}
                retrieved.append(
                    {
                        "chunk": chunk["chunk_id"],
                        "doc": doc.id,
                        "prob": chunk["calibrated_prob"],
                        "in_prompt": chunk["is_relevant"],
                        "evidence": any(contains_quote(chunk["parent_content"], e.quote) for e in question.evidence),
                        "allowed": bool(set(doc.access_roles) & set(question.user_roles)),
                    }
                )
            relevant_in_corpus = sum(
                any(contains_quote(text, e.quote) for e in question.evidence)
                for doc_id in {e.doc for e in question.evidence}
                for text in parents[doc_id].values()
            )
            scores = {"access_leak": float(any(not item["allowed"] for item in retrieved))}
            # A question whose evidence the user may not read has nothing to find.
            if question.expected == "answer":
                texts = [passages[item["chunk"]]["text"] for item in retrieved]
                scores.update(score_retrieval(question, texts, relevant_in_corpus, k=query_input.top_k))
                scores["evidence_in_prompt"] = float(any(i["evidence"] and i["in_prompt"] for i in retrieved))
            record = {
                "id": question.id,
                "type": question.type,
                "group": question.group,
                "expected": question.expected,
                "relevant_in_corpus": relevant_in_corpus,
                "retrieved": retrieved,
                "guardrail_flags": trace.get("guardrail_flags") or [],
                "latency_s": round(latency, 3),
                "scores": scores,
            }
            if answers:
                record["answer"] = output["answer"]
                record["model_failed"] = len(model_failures) > failures_before
                record["retries"] = trace.get("retry_count", 0)
                scores.update(score_answer(question, output["answer"]))
                scores["model_failed"] = float(record["model_failed"])
                if number == 3 and len(model_failures) >= 3:
                    raise SystemExit("The language model failed on the first three questions. Is Ollama running?")
            records.append(record)
            if number % 10 == 0 or number == len(questions):
                log(f"{number}/{len(questions)} questions, {time.perf_counter() - started:.0f} s")
    finally:
        nodes._build_extractive_fallback_answer = original_fallback

    return {
        "version": version,
        "split": questions[0].split,
        "answers": answers,
        "environment": describe_environment(questions),
        "seconds": round(time.perf_counter() - started, 1),
        "passages": passages,
        "records": records,
    }


def _hash_files(paths) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def describe_environment(questions: List[Question]) -> Dict[str, Any]:
    """Everything needed to know later what exactly was measured."""
    from app.retrieval.embeddings import ModelRegistry

    def git(*args: str) -> str:
        result = subprocess.run(["git", *args], cwd=APP_DIR, capture_output=True, text=True)
        return result.stdout.strip()

    pipeline_files = [p for p in APP_DIR.rglob("*.py") if "evaluation" not in p.relative_to(APP_DIR).parts]
    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git("rev-parse", "--short", "HEAD"),
        "uncommitted_pipeline_files": git("diff", "--name-only", "HEAD", "--", ".", ":!evaluation").splitlines(),
        "pipeline_hash": _hash_files(pipeline_files),
        "corpus_hash": _hash_files((EVALS_DIR / "corpus").rglob("*.md")),
        "questions_hash": questions_hash(questions),
        "python": platform.python_version(),
        "models": {k: v for k, v in ModelRegistry.status().items() if k != "llm_api_base"},
    }


def save_run(run: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def load_run(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
