"""Compiles, executes, and streams the cyclic LangGraph Corrective RAG (CRAG) + Self-RAG StateGraph."""

import json
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from langgraph.graph import END, StateGraph

from app.agent.nodes import (
    analyze_and_expand_query,
    external_web_search,
    grade_retrieval_crag,
    retrieve_and_rerank,
    route_after_crag,
    route_after_self_rag,
    synthesize_cited_answer,
    verify_faithfulness_self_rag,
)
from app.agent.state import RAGGraphState
from app.config import settings
from app.data import kept_texts
from app.experiments.assignment import Visit, enter, record
from app.guardrails import canary, spotlight
from app.guardrails.audit import audit_logger, fingerprint
from app.guardrails.output_links import clean_links, hosts_for_the_log, known_addresses
from app.memory.conversation import conversation_memory
from app.models import CitationItem, PipelineTrace, QueryInput, RetrievedChunk
from app.observability import cost, otel, quality
from app.observability.metrics import metrics_collector
from app.observability.tracing import trace_collector
from app.prompts import in_use
from app.resilience.time_budget import TimeBudget, budget_for
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.labeled_queries import labeled_query_store
from app.retrieval.semantic_cache import semantic_cache
from app.shared_state import OutOfReach


def build_rag_state_graph():
    """Constructs the cyclic LangGraph StateGraph for CRAG + Self-RAG orchestration."""
    workflow = StateGraph(RAGGraphState)

    workflow.add_node("analyze_and_expand_query", analyze_and_expand_query)
    workflow.add_node("retrieve_and_rerank", retrieve_and_rerank)
    workflow.add_node("grade_retrieval_crag", grade_retrieval_crag)
    workflow.add_node("external_web_search", external_web_search)
    workflow.add_node("synthesize_cited_answer", synthesize_cited_answer)
    workflow.add_node("verify_faithfulness_self_rag", verify_faithfulness_self_rag)

    workflow.set_entry_point("analyze_and_expand_query")
    workflow.add_edge("analyze_and_expand_query", "retrieve_and_rerank")
    workflow.add_edge("retrieve_and_rerank", "grade_retrieval_crag")
    workflow.add_conditional_edges(
        "grade_retrieval_crag",
        route_after_crag,
        {
            "external_web_search": "external_web_search",
            "synthesize_cited_answer": "synthesize_cited_answer",
            "end": END,  # the app asked back
        },
    )
    workflow.add_edge("external_web_search", "synthesize_cited_answer")
    workflow.add_edge("synthesize_cited_answer", "verify_faithfulness_self_rag")
    # Cyclic Self-Correction loop back to retrieve_and_rerank if faithfulness is below threshold
    workflow.add_conditional_edges(
        "verify_faithfulness_self_rag",
        route_after_self_rag,
        {
            "retrieve_and_rerank": "retrieve_and_rerank",
            "end": END,
        },
    )

    return workflow.compile()


rag_compiled_graph = build_rag_state_graph()


def _build_initial_state(
    query_input: QueryInput, visit: Optional[Visit] = None, budget: Optional[TimeBudget] = None
) -> RAGGraphState:
    return {
        "time_budget": budget,
        "query": query_input.text,
        "retrieval_mode": query_input.retrieval_mode,
        "top_k": query_input.top_k,
        "tenant_id": query_input.tenant_id,
        "user_roles": query_input.user_roles,
        "as_of": query_input.as_of,
        "enable_query_expansion": query_input.enable_query_expansion,
        "enable_web_search": query_input.enable_web_search and not query_input.as_of,  # the web only knows today
        "enable_self_rag": query_input.enable_self_rag,
        "enable_guardrails": query_input.enable_guardrails,
        "session_id": query_input.session_id or "",
        "max_retries": query_input.max_retries,
        "retry_count": 0,
        "critique_history": [],
        "tools_used": [],
        "stage_latencies_ms": {},
        **(visit.settings if visit else {}),
    }


def remove_unknown_links(
    answer: str, passages: Iterable[Dict[str, Any]], web_texts: Iterable[str], tenant_id: str, roles: Iterable[str]
) -> Tuple[str, List[str]]:
    """The answer without addresses that none of its sources holds, and a flag for the trace if there were any."""
    if not settings.clean_answer_links:
        return answer, []
    # A sentence about a failed search can repeat words of the question, so it is no source.
    results = [text for text in web_texts if not text.startswith("External web search")]
    answer, removed = clean_links(answer, known_addresses(passages, results))
    if not removed:
        return answer, []
    audit_logger.log_event(
        event_type="answer_links_removed",
        actor_tenant=tenant_id,
        actor_roles=list(roles),
        summary=f"Removed {len(removed)} links or images that no source of the answer holds",
        metadata={"removed": len(removed), "hosts": hosts_for_the_log(removed)},
    )
    return answer, [f"links_removed:{len(removed)}"]


# This answer cost nothing, and no model wrote it now
OF_A_CACHED_ANSWER = {
    "tokens_in": 0, "tokens_out": 0, "cost": 0.0, "model_wait_ms": None, "first_token_ms": None, "tokens_per_second": None,
}  # fmt: skip


def _package_output(query_input: QueryInput, final_state: RAGGraphState, total_ms: float) -> Dict[str, Any]:
    first_token_at = final_state.get("first_token_at")
    first_token_ms = round(total_ms - 1000 * (time.perf_counter() - first_token_at), 2) if first_token_at else None
    retrieved_raw = final_state.get("retrieved_chunks") or []
    relevant_raw = final_state.get("relevant_chunks") or []
    citations_raw = final_state.get("citations") or []
    checked, leak_flags = canary.check_answer(
        final_state.get("final_answer", ""), relevant_raw, query_input.tenant_id, query_input.user_roles
    )
    if leak_flags:
        retrieved_raw = relevant_raw = citations_raw = []
    retrieved_models = [RetrievedChunk(**c) for c in retrieved_raw]
    # Both the normal and the streamed answer pass here, before the cache and the session memory store it.
    answer, link_flags = remove_unknown_links(
        checked, relevant_raw, [final_state.get("web_results") or ""],
        query_input.tenant_id, query_input.user_roles,
    )
    citation_models = [CitationItem(**c) for c in citations_raw]
    budget = final_state.get("time_budget")

    trace = PipelineTrace(
        original_query=query_input.text,
        query_route=final_state.get("query_route", "standard"),
        expanded_queries=final_state.get("expanded_queries") or [query_input.text],
        retrieval_mode=query_input.retrieval_mode,
        tenant_id=query_input.tenant_id,
        user_roles=list(query_input.user_roles),
        as_of=query_input.as_of,
        cache_hit=False,
        guardrail_flags=[*(final_state.get("guardrail_flags") or []), *leak_flags, *link_flags],
        candidates_retrieved_count=len(retrieved_models),
        relevant_chunks_count=len(relevant_raw),
        crag_decision=final_state.get("crag_decision", "sufficient"),
        self_rag_verdict=final_state.get("self_rag_verdict", "grounded"),
        faithfulness_score=float(final_state.get("faithfulness_score", 1.0)),
        citation_count=int(final_state.get("citation_count", 0)),
        checked_sentences=None if leak_flags else final_state.get("checked_sentences"),
        unproven_sentences=[] if leak_flags else final_state.get("unproven_sentences") or [],
        disagreements=None if leak_flags else final_state.get("disagreements"),
        ask_back=final_state.get("ask_back"),
        open_parts=None if leak_flags else final_state.get("open_parts"),
        retry_count=int(final_state.get("retry_count", 0)),
        critique_history=list(final_state.get("critique_history") or []),
        session_id=query_input.session_id,
        stage_latencies_ms=final_state.get("stage_latencies_ms") or {},
        total_latency_ms=total_ms,
        time_budget_ms=budget.milliseconds if budget else None,
        skipped_steps=[*(budget.skipped if budget else []), *final_state.get("skipped_without_budget", [])],
        degraded=[
            *(final_state.get("model_trouble") or []), *["documents_missing"] * bool(final_state.get("documents_missing"))
        ],
        model_wait_ms=final_state.get("model_wait_ms"),
        first_token_ms=first_token_ms,
        tokens_per_second=final_state.get("tokens_per_second"),
        tokens_in=final_state.get("tokens_in", 0),
        tokens_out=final_state.get("tokens_out", 0),
        **cost.cost_for_trace(
            final_state.get("tokens_in", 0), final_state.get("tokens_out", 0), final_state.get("uncounted_calls", 0)
        ),
        prompts=in_use("pipeline_answer", *spotlight.prompts(), *["part_check"] * settings.open_parts),
        retrieved_chunks=retrieved_models,
        retrieval_funnel={} if leak_flags else final_state.get("retrieval_funnel") or {},
        citations=citation_models,
        web_search_triggered=bool(final_state.get("web_search_triggered", False)),
        web_snippets_preview=(final_state.get("web_results") or "")[:350],
    )

    return {
        "answer": answer,
        "tools": final_state.get("tools_used") or [],
        "trace": trace.model_dump(),
    }


def _record_observability_and_audit(
    query_input: QueryInput, output: Dict[str, Any], visit: Optional[Visit] = None
) -> None:
    trace = output["trace"]
    trace["experiment"] = visit.shown if visit else None  # not the one of a cached answer
    metrics_collector.record_query(
        latency_ms=trace["total_latency_ms"],
        cache_hit=trace["cache_hit"],
        crag_decision=trace["crag_decision"],
        retry_count=trace.get("retry_count", 0),
        guardrail_flags=trace.get("guardrail_flags", []),
        skipped_steps=trace.get("skipped_steps", []),
        first_token_ms=trace.get("first_token_ms"),
        tokens_per_second=trace.get("tokens_per_second"),
    )
    cost.cost_counter.record(query_input.tenant_id, trace)
    if query_input.session_id and not query_input.as_of:  # or names from the past get into the next questions
        behind = set(kept_texts.documents_behind(trace).values())
        conversation_memory.record_turn(query_input.session_id, query_input.text, output["answer"], behind)

    doc_ids = sorted({c["doc_id"] for c in trace.get("retrieved_chunks", []) if c.get("doc_id")})
    chunk_ids = [c["chunk_id"] for c in trace.get("retrieved_chunks", []) if c.get("chunk_id")]
    trace_id = trace_collector.record_trace(query_input, output)
    trace["trace_id"] = trace_id
    kept_texts.check(
        kept_texts.documents_behind(trace), query_input.as_of, query_input.tenant_id, query_input.user_roles
    )
    record(visit, output)
    quality.quality_monitor.observe(query_input.text, output)
    audit_logger.log_event(
        event_type="rag_query",
        actor_tenant=query_input.tenant_id,
        actor_roles=query_input.user_roles,
        doc_ids=doc_ids,
        chunk_ids=chunk_ids,
        summary=f"Question ({fingerprint(query_input.text)}) route={trace['query_route']} cache_hit={trace['cache_hit']}",
        metadata={
            "trace_id": trace_id,
            "crag_decision": trace["crag_decision"],
            "faithfulness_score": trace["faithfulness_score"],
            "guardrail_flags": trace.get("guardrail_flags", []),
        },
    )


def may_be_kept(output: Dict[str, Any]) -> bool:
    """False for an answer that is worse than usual, because the next person may get a proper one."""
    trace = output["trace"]
    shortened = set(trace["skipped_steps"]) - {"sentence_check", "disagreement_check", "open_parts", "ask_back"}  # only hints
    return not (canary.LEAK in trace["guardrail_flags"] or shortened or trace["degraded"] or trace["ask_back"])


def _save_in_cache(
    query_input: QueryInput, output: Dict[str, Any], passages: List[Dict[str, Any]], visit: Optional[Visit], arrivals: int
) -> None:
    """Keeps the answer for the next person with the same question and the same rights."""
    if not query_input.enable_semantic_cache or query_input.session_id:
        return
    if not may_be_kept(output):
        semantic_cache.refuse()
        return
    documents = {passage["chunk_id"]: passage.get("doc_id") for passage in passages}
    semantic_cache.store(
        query=query_input.text,
        tenant_id=query_input.tenant_id,
        user_roles=query_input.user_roles,
        retrieval_mode=query_input.retrieval_mode,
        enable_web_search=query_input.enable_web_search,
        response_payload=output,
        doc_ids=set(filter(None, documents.values())),
        variant=visit.cache_scope if visit else "",
        as_of=query_input.as_of,
        arrivals=arrivals,
    )
    # A document that was erased while the model wrote has already been looked for in the cache, before this answer was
    # there. The check comes after the saving, so that an erasure at this moment finds the answer or is found here.
    reader = (query_input.tenant_id, query_input.user_roles)
    for chunk_id in retrieval_engine.missing(documents, query_input.as_of, *reader):
        semantic_cache.invalidate_by_doc_id(documents[chunk_id])


def _its_documents_exist(cached: Dict[str, Any], query_input: QueryInput) -> bool:
    """An erasure clears the cache of its own process. With PASSAGES_IN=milvus, another process may have done it."""
    if query_input.as_of:
        return True  # these questions only work with one process
    documents = kept_texts.documents_behind(cached["trace"])
    gone = retrieval_engine.missing(documents)
    if gone and not retrieval_engine.documents_missing:  # without Milvus nobody can tell, so the answer only waits
        for doc_id in {documents[chunk_id] for chunk_id in gone}:
            semantic_cache.invalidate_by_doc_id(doc_id)
    return not gone


def execute_rag_pipeline(query_input: QueryInput) -> Dict[str, Any]:
    """Runs the compiled LangGraph workflow with Labeled-Query Sidecar & Semantic Cache lookup."""
    with otel.workflow("rag_pipeline"):
        output = _run_pipeline(query_input)
        otel.note_output(output)
        return output


def _run_pipeline(query_input: QueryInput) -> Dict[str, Any]:
    t_start = time.perf_counter()
    budget = budget_for(query_input.time_budget_ms)

    # 0. Vetted Golden Labeled-Query Sidecar (Block / Instacart pattern)
    vetted = None
    if not query_input.as_of:  # somebody checked these answers for today
        vetted = labeled_query_store.lookup(
            query_input.text, tenant_id=query_input.tenant_id, user_roles=query_input.user_roles
        )
    if vetted is not None:
        ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        trace = PipelineTrace(
            original_query=query_input.text,
            query_route="labeled_query_sidecar",
            retrieval_mode=query_input.retrieval_mode,
            tenant_id=query_input.tenant_id,
            user_roles=list(query_input.user_roles),
            cache_hit=True,
            total_latency_ms=ms,
            cost=0.0,
        ).model_dump()
        out = {"answer": vetted["answer"], "tools": ["labeled_query_sidecar"], "trace": trace}
        _record_observability_and_audit(query_input, out)
        return out

    # 1. Role-Scoped Semantic Query Cache (skip when session_id has follow-up context)
    visit = enter(query_input)
    if query_input.enable_semantic_cache and not query_input.session_id:
        cached = semantic_cache.lookup(
            query=query_input.text,
            tenant_id=query_input.tenant_id,
            user_roles=query_input.user_roles,
            retrieval_mode=query_input.retrieval_mode,
            enable_web_search=query_input.enable_web_search,
            variant=visit.cache_scope if visit else "",
            as_of=query_input.as_of,
        )
        if cached is not None and _its_documents_exist(cached, query_input):
            cache_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            trace = dict(cached["trace"])
            trace["cache_hit"] = True
            trace["total_latency_ms"] = cache_ms
            trace.update(OF_A_CACHED_ANSWER)
            tools = list(cached["tools"])
            if "semantic_cache" not in tools:
                tools.insert(0, "semantic_cache")
            out = {"answer": cached["answer"], "tools": tools, "trace": trace}
            _record_observability_and_audit(query_input, out, visit)
            return out

    arrivals = semantic_cache.arrivals
    final_state: RAGGraphState = rag_compiled_graph.invoke(_build_initial_state(query_input, visit, budget))
    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    output = _package_output(query_input, final_state, total_ms)

    _save_in_cache(query_input, output, final_state.get("relevant_chunks") or [], visit, arrivals)

    _record_observability_and_audit(query_input, output, visit)
    return output


def stream_rag_pipeline_sse(query_input: QueryInput) -> Iterator[str]:
    """Yields Server-Sent Events (SSE) for real-time LangGraph node progression and final output."""
    try:
        with otel.streamed_workflow("rag_pipeline") as running:
            yield from otel.in_steps(running, _stream_pipeline(query_input))
    except OutOfReach as error:  # the status 200 is already sent
        yield f"data: {json.dumps({'event': 'error', 'detail': str(error)})}\n\n"


def _stream_pipeline(query_input: QueryInput) -> Iterator[str]:
    t_start = time.perf_counter()
    budget = budget_for(query_input.time_budget_ms)

    visit = enter(query_input)
    if query_input.enable_semantic_cache and not query_input.session_id:
        cached = semantic_cache.lookup(
            query=query_input.text,
            tenant_id=query_input.tenant_id,
            user_roles=query_input.user_roles,
            retrieval_mode=query_input.retrieval_mode,
            enable_web_search=query_input.enable_web_search,
            variant=visit.cache_scope if visit else "",
            as_of=query_input.as_of,
        )
        if cached is not None and _its_documents_exist(cached, query_input):
            cache_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            trace = dict(cached["trace"])
            trace["cache_hit"] = True
            trace["total_latency_ms"] = cache_ms
            trace.update(OF_A_CACHED_ANSWER)
            out = {"answer": cached["answer"], "tools": ["semantic_cache"] + cached["tools"], "trace": trace}
            _record_observability_and_audit(query_input, out, visit)
            otel.note_output(out)
            yield f"data: {json.dumps({'event': 'stage', 'node': 'semantic_cache', 'status': 'hit', 'latency_ms': cache_ms})}\n\n"
            yield f"data: {json.dumps({'event': 'final', **out})}\n\n"
            return

    arrivals = semantic_cache.arrivals
    state = _build_initial_state(query_input, visit, budget)
    for step in rag_compiled_graph.stream(state):
        for node_name, updates in step.items():
            if isinstance(updates, dict):
                state.update(updates)
            yield f"data: {json.dumps({'event': 'stage', 'node': node_name, 'status': 'completed', 'query_route': state.get('query_route'), 'crag_decision': state.get('crag_decision')})}\n\n"

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    output = _package_output(query_input, state, total_ms)

    _save_in_cache(query_input, output, state.get("relevant_chunks") or [], visit, arrivals)

    _record_observability_and_audit(query_input, output, visit)
    otel.note_output(output)
    yield f"data: {json.dumps({'event': 'final', **output})}\n\n"
