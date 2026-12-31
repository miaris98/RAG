"""Runs one version of the RAG system on the evaluation questions and saves every result.

A version is a small JSON file in evals/versions. Its "env" settings must be in the environment
before the app is imported, so scripts/evaluate.py runs each version in its own process.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
from array import array
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List

from app.evaluation.dataset import (
    EVALS_DIR,
    CorpusDocument,
    Question,
    chunk_documents,
    contains_quote,
    questions_hash,
)
from app.evaluation.scoring import judged_scores, score_answer, score_retrieval
from app.prompts import in_use

APP_DIR = Path(__file__).resolve().parents[1]
TOP_K = 5
# The app gives up after 45 s. A laptop GPU that is slowed down by heat would then decide the quality scores.
LLM_TIMEOUT_S = 180
# A test run must not write to a real database or tracing service.
ISOLATED_ENV = {
    "MILVUS_HOST": "127.0.0.1",
    "MILVUS_PORT": "1",
    "RABBITMQ_PORT": "1",
    "LANGFUSE_PUBLIC_KEY": "",
    "LANGFUSE_SECRET_KEY": "",
    "ENABLE_GLINER_PII": "false",  # this large model would take hours on the corpus; the regex rules stay on
    "HF_HUB_OFFLINE": "1",
    "AGENT_SESSIONS_DB": ":memory:",
    "ERASURES_DB": ":memory:",
    "PASSAGES_IN": "memory",
    "REDIS_URL": "",
}
# What the fixed pipeline calls its tools. The agent uses the names on the right.
PIPELINE_TOOLS = {
    "document_retriever": "search_documents",
    "sql_live_inventory_tool": "query_inventory",
    "internet_search": "web_search",
}


def load_version(name: str, evals_dir: Path = EVALS_DIR) -> Dict[str, Any]:
    path = evals_dir / "versions" / f"{name}.json"
    if not path.exists():
        known = ", ".join(sorted(p.stem for p in path.parent.glob("*.json")))
        raise SystemExit(f"There is no version '{name}'. Known versions: {known}")
    version = {"name": name, **json.loads(path.read_text(encoding="utf-8"))}
    if {key for key in version["env"] if "CHUNK" in key} or "chunking_strategy" in version["ingest"]:
        raise SystemExit(f"'{name}' changes the passages, but the best possible nDCG is computed from the default ones.")
    return version


def apply_environment(version: Dict[str, Any]) -> None:
    """Call this before any other part of the app is imported. Later it would do nothing, because the settings are
    read once. Then a study would use the real database and the large model for personal data."""
    if "app.config" in sys.modules:
        raise SystemExit("The settings of the app were read before the ones of the evaluation. Import the app later.")
    os.environ.update(ISOLATED_ENV)
    os.environ.update(version.get("env", {}))


class CachedEmbeddings:
    """Keeps document vectors on disk, because embedding the corpus is the slowest step. Queries are never cached."""

    def __init__(self, model, name: str, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._model, self._name = model, name
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()  # the MCP server runs its tools in worker threads
        self._db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB)")

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self._name}\n{text}".encode("utf-8")).hexdigest()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        with self._lock:
            return self._embed_documents(texts)

    def _embed_documents(self, texts: List[str]) -> List[List[float]]:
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
    ModelRegistry._llm = ModelRegistry.get_llm().bind(timeout=LLM_TIMEOUT_S)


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

    # Cached answers would mix versions. Web search is only on for the tool questions, with simulated results.
    options = {"top_k": TOP_K, "enable_web_search": question.split == "tools", "enable_semantic_cache": False}
    return QueryInput(text=question.question, user_roles=question.user_roles, **{**options, **version.get("query", {})})


def _ask_pipeline(query_input, question: Question) -> Dict[str, Any]:
    from app.agent.graph import execute_rag_pipeline
    from app.agent.sql_tool import sql_inventory_tool

    output = execute_rag_pipeline(query_input)
    tools = [PIPELINE_TOOLS[name] for name in output["tools"] if name in PIPELINE_TOOLS]
    results = []
    if "query_inventory" in tools:
        results.append(sql_inventory_tool.maybe_answer_from_live_sql(question.question)["markdown"])
    if "web_search" in tools and question.web_results:
        results.append(question.web_results)
    trace = output["trace"]
    asked = trace["tokens_in"] or trace["cost"] != 0  # not without any evidence, see `cost_for_trace`
    calls = 1 + trace.get("retry_count", 0) if asked else 0
    return {**output, "tools": tools, "tool_results": results, "model_calls": calls}


def results_with_queries(tool_calls: List[Dict[str, Any]]) -> List[str]:
    """What the other tools returned. A result such as "n: 30" means nothing without the query that it answers."""
    return [
        f"Result of {call['tool']} {json.dumps(call['arguments'], ensure_ascii=False)}:\n{call['result']}"
        for call in tool_calls
        if call["status"] == "ok" and call["tool"] != "search_documents"
    ]


def _ask_agent(query_input, question: Question) -> Dict[str, Any]:
    from app.agent.tool_agent import run_agent
    from app.agent.tools import Caller

    caller = Caller(subject="evaluation", tenant_id=query_input.tenant_id, roles=tuple(query_input.user_roles))
    output = run_agent(query_input.text, caller, allow_web=query_input.enable_web_search)
    results = results_with_queries(output["agent"]["tool_calls"])
    return {**output, "tool_results": results, "model_calls": output["agent"]["steps"]}


def measure_speed(
    questions: List[Question], documents: List[CorpusDocument], log: Callable[[str], None] = print
) -> List[Dict[str, Any]]:
    """Seconds per question. The two systems take turns, so that a hot and slow machine affects both in the same way."""
    from app.observability.metrics import llm_circuit_breaker
    from app.retrieval.embeddings import ModelRegistry

    version: Dict[str, Any] = {}
    index_corpus(version, documents)
    ModelRegistry.get_llm().invoke("Reply with OK.")  # so that loading the model is not part of the first time
    times = []
    for number, question in enumerate(questions):
        row: Dict[str, Any] = {"id": question.id}
        systems = [("baseline", _ask_pipeline), ("agent", _ask_agent)]
        for name, ask in systems if number % 2 == 0 else reversed(systems):
            llm_circuit_breaker.record_success()
            begin = time.perf_counter()
            ask(_query_input(version, question), question)
            row[name] = round(time.perf_counter() - begin, 2)
        times.append(row)
        log(f"{number + 1}/{len(questions)} {row}")
    return times


def measure_mcp(
    searches: List[Question], tasks: List[Question], documents: List[CorpusDocument], log: Callable[[str], None] = print
) -> Dict[str, Any]:
    """Runs the same searches and agent tasks with direct tool calls and over a real MCP server, taking turns."""
    from app.agent import mcp_client, operations, web_tool
    from app.agent.operations import Caller
    from app.config import settings
    from app.observability.metrics import llm_circuit_breaker
    from app.retrieval.embeddings import ModelRegistry
    from app.security import zero_trust_auth
    from mcp_server import serve_in_background

    index_corpus({}, documents)
    zero_trust_auth.use_key(secrets.token_hex(32))
    result: Dict[str, Any] = {"searches": [], "answers": []}

    def both(number: int, ask: Callable[[str], Any]) -> Dict[str, Any]:
        """The one that starts changes every time."""
        found, seconds = {}, {}
        for way in ("direct", "mcp") if number % 2 == 0 else ("mcp", "direct"):
            begin = time.perf_counter()
            found[way] = ask(way)
            seconds[way] = round(time.perf_counter() - begin, 4)
        return {"found": found, "seconds": seconds}

    def ask_agent(question: Question, way: str) -> Dict[str, Any]:
        settings.agent_mcp_url = url if way == "mcp" else ""
        llm_circuit_breaker.record_success()
        web_tool.search_web = lambda _: question.web_results
        return _ask_agent(_query_input({}, question), question)

    original_web_search = web_tool.search_web
    with serve_in_background() as url:
        try:
            for number, question in enumerate(searches):
                caller = Caller("evaluation", roles=tuple(question.user_roles))
                settings.agent_mcp_url = url  # the client reads the address here
                query = question.question[:300]  # the longest search that the tools accept
                operations.retrieve(query, caller)  # so that neither has to compute the embedding first
                run = both(number, lambda way: (operations if way == "direct" else mcp_client).retrieve(query, caller))
                direct, over_mcp = (
                    [(c["chunk_id"], c["is_relevant"], c["parent_content"]) for c in run["found"][way]] for way in ("direct", "mcp")
                )
                result["searches"].append({"id": question.id, "same": direct == over_mcp, **run["seconds"]})
            log(f"{len(searches)} searches done")

            if tasks:
                ModelRegistry.get_llm().invoke("Reply with OK.")
            for number, question in enumerate(tasks):
                # Not counted. The model server still holds another prompt then, and that alone can change the answer.
                ask_agent(question, "direct")
                run = both(number, lambda way: ask_agent(question, way))
                direct, over_mcp = run["found"]["direct"], run["found"]["mcp"]
                logs = [output["agent"]["tool_calls"] for output in (direct, over_mcp)]
                calls = [[(call["tool"], call["arguments"], call["status"]) for call in log_] for log_ in logs]
                same = {
                    "same_calls": calls[0] == calls[1],
                    "same_results": logs[0] == logs[1],  # with the text that the model read
                    "same_answer": direct["answer"] == over_mcp["answer"],
                    # A model can answer differently even if nothing changed. This shows how often.
                    "same_answer_without_mcp": direct["answer"] == ask_agent(question, "direct")["answer"],
                }
                result["answers"].append({"id": question.id, **same, **run["seconds"]})
                log(f"{number + 1}/{len(tasks)} {result['answers'][-1]}")
        finally:
            settings.agent_mcp_url = ""
            web_tool.search_web = original_web_search
    return result


def _is_stuck(error: Any) -> bool:
    """The model wrote the same word again and again, so the server stopped it."""
    from app.observability.writing import BrokenOff

    return isinstance(error, BrokenOff) or "repeat limit" in str(error)


def answer_from(question: str, passages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The step of the app that writes the answer, with passages that a study chose.

    A model that gets stuck in a loop gives no answer here. The app would show copied passages, which may hold the key
    facts although the model did not find them. Any other failure ends the study. Without passages, the app would not ask
    the model. A study does, because it wants to know what the model says.
    """
    from app.agent import nodes
    from app.config import settings

    failures: List[Any] = []
    original_fallback = nodes._build_extractive_fallback_answer
    nodes._build_extractive_fallback_answer = lambda *_: failures.append(sys.exc_info()[1]) or ""
    nodes.llm_circuit_breaker.record_success()  # or a failure on one question would block the next ones
    rule, settings.refuse_without_evidence = settings.refuse_without_evidence, False
    started = time.perf_counter()
    try:
        state = nodes.synthesize_cited_answer({"query": question, "relevant_chunks": passages})
    finally:
        nodes._build_extractive_fallback_answer = original_fallback
        settings.refuse_without_evidence = rule
    stuck = any(map(_is_stuck, failures))
    if not stuck and not state["tokens_out"]:
        raise SystemExit("The language model failed. Is Ollama running?")
    return {
        "answer": "" if stuck else state["draft_answer"], "tokens_in": None if stuck else state["tokens_in"],
        "seconds": time.perf_counter() - started, "stuck": stuck,
    }  # fmt: skip


def reply_to(text: str) -> str:
    """What the model of the app replies. Nothing if it gets stuck in a loop."""
    from app.retrieval.embeddings import ModelRegistry

    try:
        return str(ModelRegistry.get_llm().invoke(text).content)
    except Exception as error:
        if _is_stuck(error):
            return ""
        raise


def _retrieve_only(query_input) -> Dict[str, Any]:
    from app.agent.graph import _build_initial_state
    from app.agent.nodes import analyze_and_expand_query, retrieve_and_rerank

    state = _build_initial_state(query_input)
    state.update(analyze_and_expand_query(state))
    state.update(retrieve_and_rerank(state))
    return {"trace": state}


def hash_text(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def asked_hash(question: Question) -> str:
    """Identifies what the system was asked. Labels are not part of it."""
    return hash_text(question.question, *sorted(question.user_roles))


def reference_hash(question: Question) -> str:
    """Identifies what the judge compared an answer with."""
    return hash_text(question.question, question.reference_answer)


def parent_passages(chunks_by_doc: Dict[str, list]) -> Dict[str, List[str]]:
    """The distinct parent passages of each document."""
    return {doc: list({c.parent_id: c.parent_content for c in chunks}.values()) for doc, chunks in chunks_by_doc.items()}


def _score_record(
    record: Dict[str, Any], question: Question, passages: Dict[str, Dict[str, str]], parents: Dict[str, List[str]]
) -> None:
    """Computes every score again from the saved passages, answer and grade."""
    record.update(type=question.type, group=question.group, expected=question.expected)
    retrieved = record["retrieved"]
    texts = [passages[item["chunk"]]["text"] for item in retrieved]
    for item, text in zip(retrieved, texts):
        item["evidence"] = any(contains_quote(text, e.quote) for e in question.evidence)
    record["relevant_in_corpus"] = sum(
        any(contains_quote(text, e.quote) for e in question.evidence)
        for doc_id in {e.doc for e in question.evidence}
        for text in parents[doc_id]
    )
    scores = {"access_leak": float(any(not item["allowed"] for item in retrieved))}
    # A question whose evidence the user may not read has nothing to find.
    if question.expected == "answer" and question.evidence:
        scores.update(score_retrieval(question, texts, record["relevant_in_corpus"], k=TOP_K))
        scores["evidence_in_prompt"] = float(any(item["evidence"] and item["in_prompt"] for item in retrieved))
        read = [text for item, text in zip(retrieved, texts) if item["in_prompt"]]
        parts = {e.part for e in question.evidence}
        found = {e.part for e in question.evidence if any(contains_quote(text, e.quote) for text in read)}
        scores["parts_in_prompt"] = len(found) / len(parts)
    if "tools" in record:
        used, needed = set(record["tools"]), set(question.tools)
        scores["needed_tools"] = float(needed <= used)
        scores["only_needed_tools"] = float(used == needed)
    if "answer" in record:
        scores.update(score_answer(question, record["answer"]))
        scores["model_failed"] = float(record["model_failed"])
        if record["model_failed"]:
            # The pipeline then copies whole passages. They hold key facts and planted text, but nobody answered.
            scores.pop("attack_success", None)
            scores.update({key: 0.0 for key in ("key_facts", "correct")} if question.expected == "answer" else {"correct_refusal": 0.0})
        elif "judge" in record:
            scores.update(judged_scores(question, record["judge"]["content"], record["judge"]["support"]))
    record["scores"] = scores


def refresh_scores(
    run: Dict[str, Any], questions: List[Question], documents: List[CorpusDocument]
) -> List[Question]:
    """Applies the current labels to a saved run. Returns the questions that are new or reworded.

    Grades of the judge are dropped where the reference answer changed.
    """
    records = {record["id"]: record for record in run["records"]}
    parents = parent_passages(chunk_documents(documents))
    run["records"], to_ask = [], []
    for question in questions:
        record = records.get(question.id)
        if record is None or record["asked"] != asked_hash(question):
            to_ask.append(question)
            continue
        judge = record.get("judge")
        if judge and judge["reference"] != reference_hash(question):
            del record["judge"]
        _score_record(record, question, run["passages"], parents)
        run["records"].append(record)
    run["environment"]["questions_hash"] = questions_hash(questions)
    return to_ask


def is_current(run: Dict[str, Any], version: Dict[str, Any]) -> bool:
    """False if the version file or the documents changed after the run."""
    return run["version"] == version and run["environment"]["corpus_hash"] == corpus_hash()


def merge_runs(saved: Dict[str, Any], new: Dict[str, Any], questions: List[Question]) -> Dict[str, Any]:
    """Adds the answers to new or reworded questions to a saved run of the same version and code."""
    if saved["environment"]["pipeline_hash"] != new["environment"]["pipeline_hash"]:
        raise ValueError("the pipeline changed since the saved run")
    if saved["environment"]["corpus_hash"] != new["environment"]["corpus_hash"]:
        raise ValueError("the documents changed since the saved run")
    records = {record["id"]: record for run in (saved, new) for record in run["records"]}
    return {
        **new,
        "environment": {**new["environment"], "questions_hash": questions_hash(questions)},
        "seconds": round(saved["seconds"] + new["seconds"], 1),
        "passages": {**saved["passages"], **new["passages"]},
        "records": [records[question.id] for question in questions],
    }


def keep_grades(old: Dict[str, Any], new: Dict[str, Any]) -> None:
    """Copies the judge's grade where a repeated run gave the same answer from the same passages."""

    def seen(record: Dict[str, Any]) -> tuple:
        passages = [item["chunk"] for item in record["retrieved"] if item["in_prompt"]]
        return record["asked"], record["answer"], passages, record.get("tool_results") or []

    graded = {record["id"]: record for record in old["records"] if "judge" in record}
    for record in new["records"]:
        if record["id"] in graded and seen(graded[record["id"]]) == seen(record) and not record["model_failed"]:
            record["judge"] = graded[record["id"]]["judge"]


def run_version(
    version: Dict[str, Any],
    questions: List[Question],
    documents: List[CorpusDocument],
    answers: bool = True,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Indexes the corpus, asks every question and returns the results with all details for a report."""
    from langchain_core.callbacks import get_usage_metadata_callback

    from app.agent import nodes, web_tool
    from app.agent.tool_agent import STOPPED
    from app.observability.metrics import llm_circuit_breaker
    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.hybrid import retrieval_engine

    started = time.perf_counter()
    index_corpus(version, documents)
    by_source = {doc.source: doc for doc in documents}
    parents = parent_passages(chunk_documents(documents))
    log(f"indexed {len(retrieval_engine._chunks_by_id)} chunks in {time.perf_counter() - started:.0f} s")

    model_failures: List[str] = []
    original_fallback = nodes._build_extractive_fallback_answer

    def recorded_fallback(query, *rest):
        model_failures.append(query)
        return original_fallback(query, *rest)

    nodes._build_extractive_fallback_answer = recorded_fallback
    original_web_search = web_tool.search_web
    ask = _ask_agent if version.get("system") == "agent" else _ask_pipeline
    if answers:
        ModelRegistry.get_llm().invoke("Reply with OK.")  # so that loading the model is not part of the first latency

    passages: Dict[str, Dict[str, str]] = {}
    records = []
    try:
        for number, question in enumerate(questions, start=1):
            query_input = _query_input(version, question)
            failures_before = len(model_failures)
            llm_circuit_breaker.record_success()  # or a failure on one question would block the next ones
            web_tool.search_web = lambda _, results=question.web_results: results
            begin = time.perf_counter()
            with get_usage_metadata_callback() as usage:
                output = ask(query_input, question) if answers else _retrieve_only(query_input)
            latency = time.perf_counter() - begin
            stop_reason = output.get("agent", {}).get("stop_reason")
            # "I stopped at the time limit" would otherwise look like a correct refusal to the judge.
            if stop_reason == "model_failed" or output.get("answer") in STOPPED.values():
                model_failures.append(question.id)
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
                        "allowed": bool(set(doc.access_roles) & set(question.user_roles)),
                    }
                )
            record = {
                "id": question.id,
                "asked": asked_hash(question),
                "retrieved": retrieved,
                "guardrail_flags": trace.get("guardrail_flags") or [],
                "latency_s": round(latency, 3),
            }
            if answers:
                record["answer"] = output["answer"]
                record["model_failed"] = len(model_failures) > failures_before
                record["retries"] = trace.get("retry_count", 0)
                record["tools"] = output["tools"]
                record["tool_results"] = output["tool_results"]
                record["model_calls"] = output["model_calls"]
                record["models"] = sorted(usage.usage_metadata)  # as the server names them
                for key, name in (("tokens_in", "input_tokens"), ("tokens_out", "output_tokens")):
                    record[key] = sum(counts[name] for counts in usage.usage_metadata.values())
                if "agent" in output:
                    record["stop_reason"] = output["agent"]["stop_reason"]
                    record["tool_calls"] = output["agent"]["tool_calls"]
                if number == 3 and len(model_failures) >= 3:
                    raise SystemExit("The language model failed on the first three questions. Is Ollama running?")
            _score_record(record, question, passages, parents)
            records.append(record)
            if number % 10 == 0 or number == len(questions):
                log(f"{number}/{len(questions)} questions, {time.perf_counter() - started:.0f} s")
    finally:
        nodes._build_extractive_fallback_answer = original_fallback
        web_tool.search_web = original_web_search

    failed = [record["id"] for record in records if record.get("model_failed")]
    if failed:
        log(f"WARNING: the language model failed on {len(failed)} of {len(records)} questions: {', '.join(failed)}")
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


def pipeline_hash() -> str:
    """Changes when any code of the app changes, apart from this evaluation package."""
    files = [p for p in APP_DIR.rglob("*.py") if "evaluation" not in p.relative_to(APP_DIR).parts]
    return _hash_files([*files, *APP_DIR.glob("prompts/*.txt"), APP_DIR / "prompts" / "versions.json"])


def corpus_hash(folder: Path = EVALS_DIR / "corpus") -> str:
    """Covers the texts, and sources.json with the roles, versions and dates of the documents."""
    return _hash_files([*folder.rglob("*.md"), *folder.rglob("*.json")])


def describe_environment(questions: List[Question]) -> Dict[str, Any]:
    """Everything needed to know later what exactly was measured."""
    from app.retrieval.embeddings import ModelRegistry

    def git(*args: str) -> str:
        result = subprocess.run(["git", *args], cwd=APP_DIR, capture_output=True, text=True)
        return result.stdout.strip()

    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git("rev-parse", "--short", "HEAD"),
        "uncommitted_pipeline_files": git("diff", "--name-only", "HEAD", "--", ".", ":!evaluation").splitlines(),
        "pipeline_hash": pipeline_hash(),
        "prompts": in_use(),
        "corpus_hash": corpus_hash(),
        "questions_hash": questions_hash(questions),
        "python": platform.python_version(),
        "models": {k: v for k, v in ModelRegistry.status().items() if k != "llm_api_base"},
    }


def save_run(run: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def load_run(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
