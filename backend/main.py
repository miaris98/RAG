"""FastAPI Gateway for the Staff-Level Production RAG System.

Orchestrates:
- Idempotent Parent-Child & Contextual Document Ingestion (SHA-256 content hashing)
- Two-Stage Hybrid Retrieval (Dense Milvus + Sparse BM25 via Reciprocal Rank Fusion + Cross-Encoder Reranking)
- Explicit LangGraph Corrective RAG (CRAG) + Self-RAG Faithfulness StateGraph
- Asynchronous RabbitMQ Job Queue with Local Thread Fallback
- Quantitative IR & RAG Ablation Evaluation Suite (HitRate@K, MRR@K, NDCG@K, ContextPrecision@K)

The endpoints are plain functions, so each request gets its own thread. All `async def` endpoints share one thread, and
there one slow request stops everybody else.
"""

from contextlib import asynccontextmanager
from dataclasses import asdict
import time
from typing import Optional
from fastapi.concurrency import run_in_threadpool
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from app import __version__
from app.a2a.server import a2a_manager, build_agent_card
from app.agent import user_memory
from app.agent.graph import execute_rag_pipeline, may_be_kept, stream_rag_pipeline_sse
from app.agent.sql_tool import sql_inventory_tool
from app.agent.structured import execute_structured_taxonomy_query
from app.agent.subagents import supervisor_orchestrator
from app.agent.tool_agent import ApprovalExpired, DocumentErased, SessionNotFound, answer_approval, run_agent
from app.agent.operations import Caller
from app.agent.sessions import agent_sessions, person_key
from app.config import settings
from app.data import DATABASE_PER_SERVICE_BOUNDARIES, cqrs_read_model, execute_ingestion_saga
from app.data.erasure import erase_document, erase_everything, erase_person, finish_erasures
from app.evaluation import candidates
from app.evaluation.benchmark import run_ablation_benchmark
from app.experiments.assignment import record_outcome
from app.gateway import APIGatewayMiddleware, gateway_rate_limiter, service_registry
from app.guardrails.audit import audit_logger, fingerprint
from app.guardrails.security import guardrails
from app.ingestion.pipeline import ingestion_pipeline
from app.models import (
    AgentApprovalRequest,
    AgentQueryRequest,
    CDCEventRequest,
    ChaosConfigRequest,
    DocumentInput,
    EmbeddingMoveRequest,
    EvaluationRequest,
    FeatureFlagUpdateRequest,
    OrchestrateRequest,
    OrchestrateResponse,
    PrewarmCacheRequest,
    QueryInput,
    RetrieveDebugRequest,
    SQLQueryRequest,
    ServiceRegistrationRequest,
    ServiceTokenRequest,
    StructuredQueryRequest,
    StructuredQueryResponse,
    UserFeedbackRequest,
    at_least_one_reader,
)
from app.observability import otel, quality
from app.observability.feedback import feedback_store
from app.observability.metrics import metrics_collector
from app.observability.service_goals import ServiceGoals
from app.observability.tracing import trace_collector
from app.resilience import (
    bulkhead_registry,
    chaos_controller,
    evaluate_degradation_level,
    feature_flags,
    retry_telemetry,
)
from app.security import ZeroTrustError, zero_trust_auth
from app.security.access import (
    auditor,
    caller,
    may_erase,
    may_see,
    operator,
    own_tenant,
    signed_in,
    within_rights,
    writer,
)
from app.security.zero_trust import MCP_AUDIENCE
from app.shared_state import OutOfReach, StateDown
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.explain import ExplainRequest, explain_search
from app.retrieval.hybrid import model_move, retrieval_engine
from app.retrieval.model_move import MoveRefused
from app.retrieval.labeled_queries import labeled_query_store
from app.retrieval.semantic_cache import semantic_cache
from app.worker.consumer import (
    enqueue_ingestion_job,
    enqueue_rag_job,
    get_job_state,
    start_background_worker,
)
from mcp_server import McpEndpoint


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Prepares the signing key, and starts the RabbitMQ worker, the MCP server, the quality monitor and the export of traces."""
    zero_trust_auth.prepare()
    candidates.candidate_store.delete_expired()
    agent_sessions.delete_expired()
    finish_erasures()
    start_background_worker()
    quality.quality_monitor.enabled = True
    otel.start()
    try:
        async with mcp_endpoint.running():
            yield
    finally:
        quality.quality_monitor.enabled = False
        otel.stop()


mcp_endpoint = McpEndpoint()
RETRY_AFTER_S = 10  # about the time that the local model needs for one answer
app = FastAPI(
    title="Staff RAG Engineering Platform",
    description=(
        "Production-grade Agentic & Corrective RAG (CRAG / Self-RAG) microservice featuring "
        "Two-Stage Hybrid Retrieval (Milvus Dense + BM25 RRF + Cross-Encoder Reranking) and built-in IR Evaluation."
    ),
    version=__version__,
    lifespan=lifespan,
)
app.add_middleware(APIGatewayMiddleware)
app.add_middleware(ServiceGoals)
app.add_route("/mcp", mcp_endpoint, include_in_schema=False)


@app.exception_handler(OutOfReach)
def a_store_is_out_of_reach(request: Request, error: OutOfReach) -> JSONResponse:
    """With PASSAGES_IN=milvus, the lists of documents and every change need Milvus. With REDIS_URL, every one-time token
    needs Redis."""
    return JSONResponse(status_code=503, content={"detail": str(error)}, headers={"Retry-After": str(RETRY_AFTER_S)})


@app.post("/discovery/register", dependencies=[Depends(operator)])
def register_service_instance(req: ServiceRegistrationRequest):
    """P4.2 Dynamic Service Discovery instance registration."""
    rec = service_registry.register(
        service_name=req.service_name,
        instance_id=req.instance_id,
        host=req.host,
        port=req.port,
        ttl_sec=req.ttl_sec,
        version=req.version,
        metadata=req.metadata,
    )
    return {"status": "registered", "instance": rec}


@app.post("/discovery/heartbeat/{service_name}/{instance_id}", dependencies=[Depends(operator)])
def heartbeat_service_instance(service_name: str, instance_id: str):
    """P4.2 Refreshes TTL heartbeat for a registered microservice instance."""
    rec = service_registry.heartbeat(service_name, instance_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Service instance not found")
    return {"status": "healthy", "instance": rec}


@app.get("/discovery/services")
def list_discovered_services():
    """P4.2 Lists live healthy microservice instances and API Gateway rate-limiter stats."""
    return {
        **service_registry.list_services(),
        "gateway_rate_limiter": gateway_rate_limiter.stats(),
    }


@app.get("/health")
def health_check():
    """Returns system readiness, loaded singleton model status, and hybrid index statistics."""
    return {
        "status": "healthy",
        "models": ModelRegistry.status(),
        "guardrails": guardrails.backend_status(),
        "corpus": retrieval_engine.stats(),
        "semantic_cache": semantic_cache.stats(),
        "config": {
            "milvus_host": settings.milvus_host,
            "rabbitmq_host": settings.rabbitmq_host,
            "llm_api_base": settings.llm_api_base,
            "relevance_threshold": settings.relevance_threshold,
            "rrf_k": settings.rrf_k,
        },
    }


@app.post("/ingest")
def ingest_document(doc: DocumentInput, who: Caller = Depends(writer)):
    """Chunks, deduplicates (SHA-256), and indexes a document into Milvus and BM25."""
    doc = within_rights(doc, who)
    if not doc.content or not doc.content.strip():
        raise HTTPException(status_code=400, detail="Content cannot be empty.")
    try:
        return ingestion_pipeline.ingest(doc, added_by=who.roles)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OutOfReach:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.post("/ingest-async")
def ingest_document_async(doc: DocumentInput, who: Caller = Depends(writer)):
    """Queues an asynchronous document ingestion job and returns a job_id."""
    doc = within_rights(doc, who)
    if not doc.content or not doc.content.strip():
        raise HTTPException(status_code=400, detail="Content cannot be empty.")
    return enqueue_ingestion_job(doc, owner=(who.tenant_id, who.subject), added_by=who.roles)


@app.delete("/documents/{doc_id}")
def gdpr_erase_document(doc_id: str, who: Caller = Depends(writer)):
    """GDPR Article 17 Right-to-be-Forgotten: surgically deletes doc_id across all stores + logs audit."""
    # Whoever may erase the current version may also erase an old one. Then all old versions go, and the current stays
    listed = retrieval_engine.current_version_of(doc_id) or doc_id
    document = next((doc for doc in retrieval_engine.list_documents() if doc["doc_id"] == listed), None)
    if document is None or not may_erase(document, who):  # the same answer, so that nobody learns what exists
        raise HTTPException(status_code=404, detail="This document does not exist.")
    result = erase_document(doc_id, str(document["tenant_id"]), list(who.roles), requested_by=f"api for {who.subject}")
    return {
        "status": "erased",
        "doc_id": doc_id,
        "chunks_deleted": result["chunks_deleted"],
        "cache_entries_evicted": result["cache_evicted"],
        "agent_sessions_deleted": result["agent_sessions_deleted"],
        "stored_copy": result["stored_copy"],
        "audit_event_hash": result["audit_event_hash"],
    }


@app.get("/health/resilience")
def get_resilience_health():
    """P4.1 Graceful Degradation Matrix, Bulkhead compartments, Circuit Breakers, and Retry telemetry."""
    return {
        "degradation": evaluate_degradation_level(),
        "bulkheads": bulkhead_registry.snapshot(),
        "retry_telemetry": retry_telemetry.snapshot(),
        "circuit_breakers": metrics_collector.snapshot()["circuit_breakers"],
    }


@app.get("/metrics")
def get_observability_metrics():
    """Returns rolling p50/p95/p99 latencies, cache hit rate, guardrail triggers, and circuit breakers."""
    return metrics_collector.snapshot()


@app.get("/metrics/prometheus")
def get_prometheus_metrics():
    """Exposes RAG operational, latency, corpus, circuit breaker, and audit integrity metrics for Prometheus."""
    try:
        chain_valid = bool(audit_logger.get_logs(limit=1)["chain_valid"])
    except StateDown:
        chain_valid = None  # nobody can tell. The number for Redis says why
    prom_text = metrics_collector.format_prometheus(
        corpus_stats=retrieval_engine.stats(),
        chain_valid=chain_valid,
        trace_stats=trace_collector.stats(),
    )
    return PlainTextResponse(content=prom_text, media_type="text/plain; version=0.0.4; charset=utf-8")


@app.get("/traces", dependencies=[Depends(auditor)])
def get_distributed_traces(limit: int = 50):
    """Returns Langfuse-compatible distributed RAG traces and per-node span timings."""
    return trace_collector.list_traces(limit=limit)


@app.get("/traces/{trace_id}", dependencies=[Depends(auditor)])
def get_single_trace(trace_id: str):
    """Retrieves a single distributed RAG trace and its spans by trace_id."""
    rec = trace_collector.get_trace(trace_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Trace not found")
    return rec


@app.get("/documents")
def list_indexed_documents(who: Caller = Depends(caller)):
    """Returns per-document inventory, RBAC role lineage, and chunk counts for audit inspection."""
    docs = [doc for doc in retrieval_engine.list_documents() if may_see(doc, who)]
    return {"count": len(docs), "documents": docs}


@app.get("/audit-logs", dependencies=[Depends(auditor)])
def get_audit_logs(limit: int = 100):
    """Returns tamper-evident SHA-256 hash-chained audit logs and chain integrity verification."""
    return audit_logger.get_logs(limit=limit)


@app.get("/compliance/audit-report", dependencies=[Depends(auditor)])
def get_compliance_audit_report(limit: int = 50):
    """Generates a complete System Compliance & Audit Dossier for regulatory/internal audits."""
    audit_data = audit_logger.get_logs(limit=limit)
    metrics_snap = metrics_collector.snapshot()
    docs = retrieval_engine.list_documents()
    traces_data = trace_collector.list_traces(limit=20)
    corpus_stats = retrieval_engine.stats()

    chain_badge = "VALID (Cryptographically Verified)" if audit_data["chain_valid"] else "TAMPERED (Verification Failed)"
    generated_utc = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    lat = metrics_snap["latency_ms"]
    cbs = metrics_snap["circuit_breakers"]

    lines = [
        "# System Compliance & Observability Audit Dossier",
        f"- **Generated:** `{generated_utc}`",
        f"- **SHA-256 Audit Chain Integrity:** **{chain_badge}** (`{audit_data['total_events']}` total events, head=`{audit_data['head_hash'][:16]}...`)",
        f"- **GDPR Article 17 Erasures Executed:** `{metrics_snap['gdpr_erasures_total']}` | "
        f"**Security Guardrail Triggers (PII/Injection):** `{metrics_snap['guardrail_triggers_total']}`",
        f"- **Operational SLOs:** `total_queries={metrics_snap['total_queries']}`, "
        f"`p50={lat['p50']} ms`, `p95={lat['p95']} ms`, `p99={lat['p99']} ms`, "
        f"`cache_hit_rate={metrics_snap['cache_hit_rate']:.2%}`, `crag_fallback_rate={metrics_snap['crag_fallback_rate']:.2%}`",
        f"- **Downstream Circuit Breakers:** `ollama_llm={cbs['ollama_llm']['state']}`, `duckduckgo_web={cbs['duckduckgo_web']['state']}`",
        f"- **Langfuse Distributed Tracing:** `{traces_data['total_traces']}` traces recorded "
        f"(Langfuse external sync configured: `{traces_data['langfuse_configured']}`, synced: `{traces_data['langfuse_synced_count']}`)",
        "",
        f"## Active Corpus & RBAC Lineage (`{len(docs)}` Documents, `{corpus_stats.get('total_chunks', 0)}` Chunks)",
        "| Doc ID | Title | Tenant | Authorized Roles | Chunks | Parent Windows | Source |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :--- |",
    ]
    if not docs:
        lines.append("| - | _No active documents in corpus_ | - | - | 0 | 0 | - |")
    else:
        for d in docs:
            roles_str = ", ".join(d["access_roles"])  # type: ignore[arg-type]
            lines.append(
                f"| `{d['doc_id']}` | {d['title']} | `{d['tenant_id']}` | `{roles_str}` | "
                f"{d['chunk_count']} | {d['parent_windows_count']} | `{d['source']}` |"
            )

    gdpr_summary = {
        "article_17_erasures_total": metrics_snap["gdpr_erasures_total"],
        "pii_and_injection_guardrail_triggers": metrics_snap["guardrail_triggers_total"],
        "rbac_prefiltering_enabled": True,
        "audit_chain_valid": audit_data["chain_valid"],
        "active_documents_count": len(docs),
    }

    fb_summary = feedback_store.summary(limit=20)
    return {
        "generated_at_utc": generated_utc,
        "chain_valid": audit_data["chain_valid"],
        "head_hash": audit_data["head_hash"],
        "total_audit_events": audit_data["total_events"],
        "gdpr_compliance_summary": gdpr_summary,
        "feedback_summary": fb_summary,
        "metrics_snapshot": metrics_snap,
        "document_inventory": docs,
        "recent_traces": traces_data["traces"],
        "audit_events": audit_data["events"],
        "markdown_dossier": "\n".join(lines),
    }


@app.post("/ingest/pdf")
def ingest_pdf_document(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    tenant_id: Optional[str] = Form(default=None),
    access_roles: str = Form(default="public"),
    chunking_strategy: str = Form(default="parent_child"),
    enable_late_chunking: bool = Form(default=False),
    enable_contextual_enrichment: bool = Form(default=False),
    apply_guardrails: bool = Form(default=True),
    pii_policy: Optional[str] = Form(default=None),
    who: Caller = Depends(writer),
):
    """#10 NVIDIA layout- & table-aware PDF parser + hybrid ingestion endpoint."""
    tenant_id = own_tenant(tenant_id or who.tenant_id, who)
    try:
        pdf_bytes = file.file.read()
        roles = at_least_one_reader(access_roles.split(","))
        return ingestion_pipeline.ingest_pdf(
            pdf_bytes=pdf_bytes,
            filename=file.filename or "uploaded.pdf",
            title=title,
            tenant_id=tenant_id,
            access_roles=roles,
            chunking_strategy=chunking_strategy,
            enable_late_chunking=enable_late_chunking,
            enable_contextual_enrichment=enable_contextual_enrichment,
            apply_guardrails=apply_guardrails,
            pii_policy=pii_policy,
            added_by=who.roles,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OutOfReach:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF ingestion failed: {exc}") from exc


@app.post("/ingest/cdc")
def ingest_cdc_webhook(event: CDCEventRequest, who: Caller = Depends(writer)):
    """Shopify/Notion-style CDC incremental upsert/delete endpoint keyed by external_id."""
    event = within_rights(event, who)
    replaced = retrieval_engine.find_doc_ids_by_external_id(event.external_id, event.tenant_id)
    if any(doc["doc_id"] in replaced and not may_erase(doc, who) for doc in retrieval_engine.list_documents()):
        raise HTTPException(status_code=403, detail="Your token does not allow to replace this document.")
    try:
        return ingestion_pipeline.process_cdc_event(event, added_by=who.roles)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OutOfReach:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"CDC event processing failed: {exc}") from exc


@app.post("/feedback")
def record_user_feedback(req: UserFeedbackRequest, who: Caller = Depends(caller)):
    """Zendesk-style thumbs-up/down feedback endpoint tied to trace_id and retrieved chunk_ids."""
    roles = list(who.roles)  # what the request says about the roles of its caller does not count
    entry = feedback_store.record(
        rating=req.rating,
        query=req.query,
        trace_id=req.trace_id,
        chunk_ids=req.chunk_ids,
        user_roles=roles,
        comment=req.comment,
        person=person_key(who.tenant_id, who.subject),
    )
    record_outcome(req.trace_id, "satisfied", float(req.rating == "up"))
    candidates.rated(req.trace_id, req.rating, req.comment, who)
    audit_logger.log_event(
        event_type="user_feedback_recorded",
        actor_tenant=who.tenant_id,
        actor_roles=roles,
        chunk_ids=req.chunk_ids,
        summary=f"User rated response '{req.rating}' for a question ({fingerprint(req.query)})",
        metadata={"feedback_id": entry["feedback_id"], "trace_id": req.trace_id, "rating": req.rating},
    )
    totals = feedback_store.summary()
    del totals["recent_feedback"]  # only auditors may read what others wrote
    return {"status": "recorded", "feedback": entry, "summary": totals}


@app.get("/feedback", dependencies=[Depends(auditor)])
def get_user_feedback_summary(limit: int = 25):
    """Returns rolling user satisfaction KPIs and recent thumbs-up/down feedback entries."""
    return feedback_store.summary(limit=limit)


@app.post("/ingest-sample", dependencies=[Depends(operator)])
def ingest_sample_corpus(strategy: str = "parent_child"):
    """Seeds the built-in Enterprise Architecture & Governance sample corpus."""
    try:
        return ingestion_pipeline.ingest_sample_corpus(strategy=strategy)
    except OutOfReach:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Sample ingestion failed: {exc}") from exc


@app.get("/corpus")
def get_corpus_stats(who: Caller = Depends(caller)):
    """Returns current document, parent-window, and chunk statistics, and the titles that the caller may see."""
    titles = sorted({str(doc["title"]) for doc in retrieval_engine.list_documents() if may_see(doc, who)})
    return {**retrieval_engine.stats(), "document_titles": titles}


@app.delete("/corpus")
def clear_corpus(who: Caller = Depends(operator)):
    """Erases all documents of all tenants, also the copy in Milvus and all texts that quote them."""
    removed = erase_everything(who.tenant_id, list(who.roles), requested_by=f"api for {who.subject}")
    return {"status": "cleared", **removed, "corpus": retrieval_engine.stats()}


@app.get("/corpus/shards-and-clusters", dependencies=[Depends(auditor)])
def get_corpus_shards_and_clusters():
    """#14 Spotify Semantic ID clusters & #20 Airbnb tenant shard topology."""
    return retrieval_engine.get_shards_and_clusters()


@app.post("/retrieve")
def debug_retrieve(req: RetrieveDebugRequest, who: Caller = Depends(caller)):
    """Directly executes Pre-Filtered RBAC + Tri-Modal Hybrid Retrieval without LLM generation."""
    req = within_rights(req, who)
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    chunks = retrieval_engine.retrieve(
        queries=[req.query],
        mode=req.retrieval_mode,
        top_k=req.top_k,
        promote_parents=True,
        tenant_id=req.tenant_id,
        user_roles=req.user_roles,
        semantic_id_prefix=req.semantic_id_prefix,
        as_of=req.as_of,
    )
    return {
        "query": req.query,
        "retrieval_mode": req.retrieval_mode,
        "tenant_id": req.tenant_id,
        "user_roles": req.user_roles,
        "semantic_id_prefix": req.semantic_id_prefix,
        "as_of": req.as_of,
        "count": len(chunks),
        "retrieval_funnel": retrieval_engine.get_last_funnel(),
        "results": [c.model_dump() for c in chunks],
    }


@app.post("/retrieve/explain")
def explain_retrieve(req: ExplainRequest, who: Caller = Depends(caller)):
    """Says for a passage, or for each passage of a document, at which stage of the search it dropped out."""
    req = within_rights(req, who)
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    explanation = explain_search(
        retrieval_engine,
        req.query,
        req.tenant_id,
        req.user_roles,
        passage_id=req.passage_id,
        document_id=req.document_id,
        mode=req.retrieval_mode,
        top_k=req.top_k,
    )
    if explanation is None:  # the same answer for a forbidden passage, so that nobody learns what exists
        raise HTTPException(status_code=404, detail="This passage does not exist.")
    return explanation


@app.post("/query-stream")
def query_stream(query: QueryInput, who: Caller = Depends(caller)):
    """Streams real-time LangGraph node progression and final cited answer via Server-Sent Events (SSE)."""
    query = within_rights(query, who)
    if not query.text or not query.text.strip():
        raise HTTPException(status_code=400, detail="Query text cannot be empty.")
    return StreamingResponse(
        stream_rag_pipeline_sse(query),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/submit-job")
def submit_job(query: QueryInput, who: Caller = Depends(caller)):
    """Enqueues an asynchronous RAG query job into RabbitMQ (with automatic local fallback)."""
    query = within_rights(query, who)
    if not query.text or not query.text.strip():
        raise HTTPException(status_code=400, detail="Query text cannot be empty.")
    try:
        return enqueue_rag_job(query, owner=(who.tenant_id, who.subject))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/get-job/{job_id}")
def get_job(job_id: str, who: Caller = Depends(caller)):
    """Retrieves the status, cited answer, tool audit, and pipeline trace for a submitted job."""
    job = get_job_state(job_id, owner=(who.tenant_id, who.subject))
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/query-structured", response_model=StructuredQueryResponse)
def query_structured_taxonomy(req: StructuredQueryRequest, who: Caller = Depends(caller)):
    """DoorDash Inverted RAG + Ramp Rule-Grounded structured JSON classification endpoint."""
    req = within_rights(req, who)
    try:
        return execute_structured_taxonomy_query(req)
    except OutOfReach:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Structured query failed: {exc}") from exc


@app.post("/cache/prewarm")
def prewarm_head_query_cache(req: PrewarmCacheRequest = PrewarmCacheRequest(), who: Caller = Depends(writer)):
    """#22 Instacart offline head-query cache pre-warming into the role-scoped answer cache."""
    req = within_rights(req, who)
    t0 = time.perf_counter()
    prewarmed = 0
    already_cached = 0
    not_kept = 0  # for example because the language model is down
    for q_text in req.queries:
        if not q_text or not q_text.strip():
            continue
        out = execute_rag_pipeline(
            QueryInput(
                text=q_text.strip(),
                tenant_id=req.tenant_id,
                user_roles=req.user_roles,
                retrieval_mode=req.retrieval_mode,
                top_k=req.top_k,
                enable_web_search=False,
                enable_semantic_cache=True,
                max_retries=0,
            )
        )
        if out.get("trace", {}).get("cache_hit"):
            already_cached += 1
        elif may_be_kept(out):
            prewarmed += 1
        else:
            not_kept += 1

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    audit_logger.log_event(
        event_type="cache_prewarmed",
        actor_tenant=req.tenant_id,
        actor_roles=req.user_roles,
        summary=f"Pre-warmed {prewarmed} head queries ({already_cached} already cached, {not_kept} not kept) in {elapsed_ms}ms",
        metadata={"prewarmed_count": prewarmed, "already_cached_count": already_cached},
    )
    return {
        "status": "success",
        "prewarmed_count": prewarmed,
        "already_cached_count": already_cached,
        "not_kept_count": not_kept,
        "total_latency_ms": elapsed_ms,
        "cache_stats": {"semantic_cache": semantic_cache.stats()},
    }


@app.get("/cache/stats")
def get_cache_statistics():
    """How often the cache for answers was used."""
    return {"semantic_cache": semantic_cache.stats()}


@app.get("/inventory/sql-status")
def get_live_sql_inventory_status():
    """#25 Agoda OpsBot live SQL service inventory & active incidents snapshot."""
    return sql_inventory_tool.get_live_snapshot()


@app.post("/inventory/sql-query")
def run_readonly_sql_inventory_query(req: SQLQueryRequest):
    """#25 Agoda OpsBot strictly read-only SELECT SQL query endpoint."""
    try:
        return sql_inventory_tool.execute_readonly_sql(req.sql)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"SQL query failed: {exc}") from exc


@app.get("/agent/subagents")
def list_specialist_subagents():
    """P3.3 Lists registered least-privilege specialist subagents and their scoped toolsets."""
    subs = supervisor_orchestrator.list_subagents()
    return {"count": len(subs), "subagents": subs}


@app.post("/agent/orchestrate", response_model=OrchestrateResponse)
def orchestrate_specialist_subagents(req: OrchestrateRequest, who: Caller = Depends(caller)):
    """P3.3 Parallel Supervisor orchestration across retrieval, SQL OpsBot, compliance auditor, and web specialists."""
    req = within_rights(req, who)
    try:
        return supervisor_orchestrator.orchestrate(req)
    except OutOfReach:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Multi-agent orchestration failed: {exc}") from exc


@app.post("/agent/query")
def ask_tool_agent(req: AgentQueryRequest, who: Caller = Depends(caller)):
    """The agent chooses its tools itself. It returns `needs_approval` before it adds or deletes a document."""
    try:
        output = run_agent(req.text, who, req.session_id, allow_web=req.enable_web_search)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DocumentErased as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if output.get("agent", {}).get("stop_reason") == "model_busy":
        raise HTTPException(status_code=503, detail=output["answer"], headers={"Retry-After": str(RETRY_AFTER_S)})
    return output


@app.post("/agent/approve")
def decide_on_agent_action(req: AgentApprovalRequest, who: Caller = Depends(caller)):
    """A person approves or declines the action that the agent waits for."""
    try:
        return answer_approval(req.session_id, req.approval_id, req.approved, who)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ApprovalExpired, DocumentErased) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/agent/memory")
def show_what_the_agent_remembers(who: Caller = Depends(caller)):
    """The facts that the agent keeps about the caller, each with its source and the day on which it ends."""
    return {"facts": [asdict(fact) for fact in user_memory.facts(agent_sessions, who)]}


@app.delete("/agent/memory")
def forget_what_the_agent_remembers(who: Caller = Depends(caller)):
    return {"deleted": user_memory.forget(agent_sessions, who.tenant_id, who.subject)}


@app.delete("/people/{subject}")
def gdpr_erase_person(subject: str, who: Caller = Depends(signed_in)):
    """GDPR Article 17 for a person: their remembered facts, agent sessions and jobs. For themselves, or by a writer."""
    if subject != who.subject and not who.may_write:
        raise HTTPException(status_code=403, detail="Your token does not allow this.")
    by = "the person" if subject == who.subject else who.subject
    return {"status": "erased", **erase_person(who.tenant_id, subject, requested_by=by)}


@app.get("/.well-known/agent.json")
def get_a2a_agent_card(request: Request):
    """P3.4 Google A2A Agent Card discovery endpoint advertising skills, streaming, and DelegatedRBAC auth."""
    base = str(request.base_url).rstrip("/")
    return build_agent_card(base_url=base)


@app.post("/a2a")
async def handle_a2a_jsonrpc_endpoint(request: Request, who: Caller = Depends(caller)):
    """P3.4/P4.6 Google A2A JSON-RPC 2.0 endpoint. The subject of the signed token is the name of the peer agent."""
    if named := request.headers.get("X-Peer-Agent-Id"):
        if who == Caller():
            raise HTTPException(status_code=401, detail="A peer agent must sign its request with X-Service-Token.")
        if named.strip().lower() != who.subject.lower():
            raise HTTPException(status_code=403, detail="The token belongs to another agent.")

    payload = await request.json()
    if payload.get("method") == "tasks/sendSubscribe":
        return StreamingResponse(
            a2a_manager.stream_task_sse(payload, who),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return await run_in_threadpool(a2a_manager.handle_jsonrpc, payload, who)


@app.post("/saga/ingest")
def ingest_document_via_saga(doc: DocumentInput, inject_failure_step: str = "", who: Caller = Depends(writer)):
    """P4.3 Saga Pattern ingestion executing automatic reverse compensating rollbacks on failure."""
    doc = within_rights(doc, who)
    if not doc.content or not doc.content.strip():
        raise HTTPException(status_code=400, detail="Document content cannot be empty.")
    return execute_ingestion_saga(doc, inject_failure_step=inject_failure_step or None, added_by=who.roles)


@app.get("/cqrs/read-model")
def get_cqrs_read_projection(who: Caller = Depends(caller)):
    """P4.3 Lock-free CQRS materialized read projection decoupled from write-path stores."""
    return cqrs_read_model.snapshot(lambda document: may_see(document, who))


@app.get("/data/boundaries")
def get_database_per_service_boundaries():
    """P4.3 Database-per-Service ownership boundaries preventing cross-service DB coupling."""
    return {"count": len(DATABASE_PER_SERVICE_BOUNDARIES), "boundaries": DATABASE_PER_SERVICE_BOUNDARIES}


@app.post("/security/token")
def issue_zero_trust_service_token(req: ServiceTokenRequest, who: Caller = Depends(operator)):
    """P4.4 Issues a short-lived (<=300s) Zero Trust HS256 service JWT with jti replay ID. For the operator only."""
    if req.audience.strip() == MCP_AUDIENCE:  # they live for hours, so a stolen operator token must not get one
        raise HTTPException(status_code=403, detail="Tokens for MCP are only signed by scripts/mcp_token.py.")
    try:
        token = zero_trust_auth.issue_token(
            subject=req.subject,
            audience=req.audience,
            roles=req.roles,
            ttl_sec=req.ttl_sec,
        )
        audit_logger.log_event(
            event_type="zero_trust_token_issued",
            actor_roles=list(who.roles),
            summary=f"Issued short-lived JWT ({req.ttl_sec}s) for subject='{req.subject}' aud='{req.audience}'",
        )
        return {"token_type": "Bearer", "ttl_sec": req.ttl_sec, "token": token}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/security/verify")
def verify_zero_trust_service_token(request: Request):
    """P4.4 Verifies an X-Service-Token JWT signature, expiry, audience, and jti replay protection."""
    token = request.headers.get("X-Service-Token", "").strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    try:
        claims = zero_trust_auth.verify_token(token, expected_audience="rag-gateway-api", prevent_replay=True)
        return {"valid": True, "claims": claims}
    except ZeroTrustError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.get("/ops/feature-flags")
def get_progressive_delivery_feature_flags(subject_key: str = "default"):
    """P4.5 Returns Canary percentage feature flags, evaluations for subject_key, and active Blue-Green track."""
    return feature_flags.snapshot(subject_key=subject_key)


@app.post("/ops/feature-flags", dependencies=[Depends(operator)])
def update_progressive_delivery_feature_flag(req: FeatureFlagUpdateRequest):
    """P4.5 Updates a Canary percentage feature flag and optionally switches the Blue-Green release track."""
    try:
        feature_flags.set_flag(
            flag_name=req.flag_name,
            enabled=req.enabled,
            rollout_percentage=req.rollout_percentage,
            description=req.description,
        )
        if req.active_release_track is not None:
            feature_flags.set_release_track(req.active_release_track)
        audit_logger.log_event(
            event_type="progressive_delivery_updated",
            summary=f"Flag '{req.flag_name}' enabled={req.enabled} rollout={req.rollout_percentage}% track={feature_flags.active_release_track}",
        )
        return feature_flags.snapshot()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/ops/embedding-move", dependencies=[Depends(operator)])
def get_embedding_move():
    """Which embedding model is in use, and how far the move to another one is."""
    return model_move.status()


@app.post("/ops/embedding-move")
def step_of_embedding_move(req: EmbeddingMoveRequest, who: Caller = Depends(operator)):
    """Moves to another embedding model while the app answers questions: `begin`, `switch` (also the way back), `finish`."""
    try:
        state = {"begin": lambda: model_move.begin(req.model), "switch": model_move.switch, "finish": model_move.finish}[req.step]()
    except MoveRefused as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    audit_logger.log_event(
        event_type="embedding_move",
        actor_tenant=who.tenant_id,
        actor_roles=list(who.roles),
        summary=f"Step '{req.step}': {state['in_use']} is in use, the other model is {state['other']}",
        metadata=state,
    )
    return state


@app.get("/ops/chaos")
def get_chaos_controller_status():
    """P4.5 Returns gated Chaos Engineering fault-injection status and counters."""
    return chaos_controller.snapshot()


@app.post("/ops/chaos", dependencies=[Depends(operator)])
def configure_chaos_fault_injector(req: ChaosConfigRequest):
    """P4.5 Configures controlled latency or synthetic failure injection for resilience verification."""
    try:
        state = chaos_controller.configure(
            enabled=req.enabled,
            target=req.target,
            mode=req.mode,
            failure_rate=req.failure_rate,
            latency_ms=req.latency_ms,
        )
        audit_logger.log_event(
            event_type="chaos_config_updated",
            summary=f"Chaos enabled={req.enabled} target={req.target} mode={req.mode} rate={req.failure_rate} lat={req.latency_ms}ms",
        )
        return state
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/evaluate", dependencies=[Depends(operator)])
def evaluate_rag_pipeline(req: EvaluationRequest = EvaluationRequest()):
    """Executes the Golden QA Ablation Study across Dense, Sparse, Hybrid RRF, and Hybrid + Reranker."""
    try:
        return run_ablation_benchmark(req)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {exc}") from exc
