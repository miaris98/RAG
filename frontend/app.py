"""Gradio Observability & Evaluation Studio for the Staff+ RAG Engineering Platform."""

import json
import os
import secrets
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple
import gradio as gr
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from signing import signed  # noqa: E402


BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
OPERATOR = ["admin", "compliance"]  # the buttons that add documents, show logs or change the platform
DEFAULT_SAMPLE_DOC_TITLE = "AegisPay Distributed Payment Ledger Architecture (RFC-402)"


# --- Backend API Client Functions ---


def ingest_document_to_backend(
    content: str,
    title: str = "Untitled Document",
    source: str = "gradio_ui",
    chunking_strategy: str = "parent_child",
    tenant_id: str = "default",
    access_roles: Optional[List[str]] = None,
    apply_guardrails: bool = True,
    pii_policy: str = "contact_and_secrets",
    enable_contextual_enrichment: bool = False,
    enable_late_chunking: bool = False,
) -> Dict[str, Any]:
    """Sends a document to POST /ingest with RBAC metadata, guardrails, and chunking strategy."""
    payload = {
        "content": content,
        "title": title or "Untitled Document",
        "source": source or "gradio_ui",
        "chunking_strategy": chunking_strategy,
        "tenant_id": tenant_id or "default",
        "access_roles": access_roles or ["public"],
        "apply_guardrails": bool(apply_guardrails),
        "pii_policy": pii_policy or "contact_and_secrets",
        "enable_contextual_enrichment": bool(enable_contextual_enrichment),
        "enable_late_chunking": bool(enable_late_chunking),
    }
    try:
        response = requests.post(f"{BACKEND_URL}/ingest", json=payload, headers=signed(OPERATOR, tenant_id), timeout=180)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as exc:
        return {"status": "error", "message": f"Connection error: {exc}"}


def seed_sample_corpus_on_backend(strategy: str = "parent_child") -> Dict[str, Any]:
    try:
        response = requests.post(
            f"{BACKEND_URL}/ingest-sample",
            headers=signed(OPERATOR),
            params={"strategy": strategy},
            timeout=180,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as exc:
        return {"status": "error", "message": f"Connection error: {exc}"}


_job_tenants: Dict[str, str] = {}  # only the caller and tenant that started a job may read its result


# Under this name, the browser keeps a random key. In an A/B test, the same browser then always sees the same variant.
# Gradio also needs it to encrypt the value. The value is not secret, and a random name would lose it at a restart.
USER_KEY_NAME = "rag-studio-user"


def keep_or_create_user_key(stored: Optional[str]) -> str:
    """Says nothing about the person. The API stores only a hash, and only while an A/B test runs."""
    return stored or secrets.token_hex(16)


def submit_job_to_backend(
    query: str,
    retrieval_mode: str = "hybrid_graph_rerank",
    top_k: int = 5,
    tenant_id: str = "default",
    user_roles: Optional[List[str]] = None,
    enable_query_expansion: bool = True,
    enable_web_search: bool = True,
    enable_self_rag: bool = True,
    enable_semantic_cache: bool = True,
    enable_guardrails: bool = True,
    user_key: Optional[str] = None,
) -> Dict[str, Any]:
    payload = {
        "text": query,
        "retrieval_mode": retrieval_mode,
        "top_k": int(top_k),
        "tenant_id": tenant_id or "default",
        "user_roles": user_roles or ["public"],
        "enable_query_expansion": bool(enable_query_expansion),
        "enable_web_search": bool(enable_web_search),
        "enable_self_rag": bool(enable_self_rag),
        "enable_semantic_cache": bool(enable_semantic_cache),
        "enable_guardrails": bool(enable_guardrails),
        "user_key": user_key or None,
    }
    try:
        response = requests.post(
            f"{BACKEND_URL}/submit-job", json=payload, headers=signed(payload["user_roles"], tenant_id), timeout=15
        )
        response.raise_for_status()
        _job_tenants[response.json()["job_id"]] = tenant_id
        return response.json()
    except Exception as exc:
        return {"error": str(exc)}


def get_job_result(job_id: str) -> Dict[str, Any]:
    try:
        response = requests.get(
            f"{BACKEND_URL}/get-job/{job_id}", headers=signed([], _job_tenants.get(job_id, "default")), timeout=15
        )
        if response.status_code == 404:
            return {"status": "not_found"}
        return response.json()
    except Exception as exc:
        return {"status": "error", "result": str(exc)}


def run_evaluation_on_backend(top_k: int = 3, enable_judge_eval: bool = True) -> Dict[str, Any]:
    payload = {
        "top_k": int(top_k),
        "modes": ["dense", "sparse", "hybrid_rrf", "hybrid_rerank", "hybrid_graph_rerank"],
        "seed_golden_corpus": True,
        "enable_judge_eval": bool(enable_judge_eval),
        "use_llm_judge": False,
    }
    try:
        response = requests.post(f"{BACKEND_URL}/evaluate", json=payload, headers=signed(OPERATOR), timeout=90)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def fetch_compliance_audit_dashboard() -> Tuple[str, str, str, str]:
    """Fetches /compliance/audit-report and /metrics/prometheus and formats all 4 Audit Center panels."""
    try:
        report_resp = requests.get(
            f"{BACKEND_URL}/compliance/audit-report", params={"limit": 50}, headers=signed(OPERATOR), timeout=15
        )
        report_resp.raise_for_status()
        report = report_resp.json()
    except Exception as exc:
        err = f"Could not fetch audit report from backend: `{exc}`"
        return err, "_Unavailable_", "_Unavailable_", "# Error fetching Prometheus metrics"

    try:
        prom_resp = requests.get(f"{BACKEND_URL}/metrics/prometheus", timeout=10)
        prom_resp.raise_for_status()
        prom_text = prom_resp.text
    except Exception as exc:
        prom_text = f"# Error fetching /metrics/prometheus: {exc}"

    dossier_md = report.get("markdown_dossier", "_No dossier available._")

    # Append Zendesk Feedback KPIs, Airbnb Shards & Spotify Semantic Clusters, LinkedIn Prefix Cache & Agoda SQL Snapshot
    fb = report.get("feedback_summary") or {}
    extra_sections = [
        "\n### User Feedback & Satisfaction (Zendesk)",
        f"- **Thumbs Up:** `{fb.get('thumbs_up', 0)}` | **Thumbs Down:** `{fb.get('thumbs_down', 0)}` | "
        f"**Satisfaction Rate:** `{fb.get('satisfaction_rate', 1.0) * 100:.1f}%`",
    ]
    try:
        topo = requests.get(f"{BACKEND_URL}/corpus/shards-and-clusters", headers=signed(OPERATOR), timeout=8).json()
        shards_preview = ", ".join(f"`{k}:{v}`" for k, v in list((topo.get("shards") or {}).items())[:8]) or "`none`"
        clusters_preview = ", ".join(f"`{k}:{v}`" for k, v in list((topo.get("semantic_clusters") or {}).items())[:6]) or "`none`"
        extra_sections.extend(
            [
                "\n### Airbnb Tenant Shards & Spotify Semantic ID Clusters",
                f"- **Active Shards (`{topo.get('total_shards', 0)}`):** {shards_preview}",
                f"- **Semantic Clusters (`{topo.get('total_semantic_clusters', 0)}`):** {clusters_preview}",
            ]
        )
    except Exception:
        pass
    try:
        cstats = requests.get(f"{BACKEND_URL}/cache/stats", timeout=8).json()
        pc = cstats.get("prefix_cache") or {}
        sc = cstats.get("semantic_cache") or {}
        extra_sections.extend(
            [
                "\n### LinkedIn Shared-Prefix KV Cache & Instacart Semantic Cache",
                f"- **Prefix Cache:** `cached={pc.get('cached_prefixes', 0)}`, `hits={pc.get('prefix_hits', 0)}`, "
                f"`amortized_tokens={pc.get('amortized_prefix_tokens_total', 0)}`",
                f"- **Semantic Cache:** `entries={sc.get('size', 0)}`, `hits={sc.get('hits', 0)}`, `misses={sc.get('misses', 0)}`",
            ]
        )
    except Exception:
        pass
    try:
        res_health = requests.get(f"{BACKEND_URL}/health/resilience", timeout=8).json()
        deg = res_health.get("degradation") or {}
        bhs = res_health.get("bulkheads") or {}
        bh_str = ", ".join(
            f"`{k}:{v.get('in_flight', 0)}/{v.get('max_concurrent', 0)} (acq={v.get('total_acquired', 0)})`"
            for k, v in bhs.items()
        )
        disc = requests.get(f"{BACKEND_URL}/discovery/services", timeout=8).json()
        cqrs = requests.get(f"{BACKEND_URL}/cqrs/read-model", headers=signed(OPERATOR), timeout=8).json()
        ff = requests.get(f"{BACKEND_URL}/ops/feature-flags", timeout=8).json()
        ch = requests.get(f"{BACKEND_URL}/ops/chaos", timeout=8).json()
        extra_sections.extend(
            [
                "\n### P4 Microservices Resilience, Discovery, CQRS & Progressive Delivery",
                f"- **Graceful Degradation Tier:** `{deg.get('level', 'N/A')}` — {deg.get('summary', '')}",
                f"- **Bulkhead Compartments:** {bh_str or '`none`'}",
                f"- **Dynamic Service Discovery:** `{disc.get('total_instances', 0)}` live instances across `{len(disc.get('services') or {})}` services",
                f"- **CQRS Read Projection:** `docs={cqrs.get('total_documents', 0)}`, `chunks={cqrs.get('total_chunks', 0)}`, `version={cqrs.get('projection_version', 0)}`",
                f"- **Progressive Delivery:** `X-Release-Track={ff.get('active_release_track', 'blue')}` | "
                f"**Chaos Fault Injector:** `enabled={ch.get('enabled', False)}` (`target={ch.get('target')}`, `mode={ch.get('mode')}`, `faults={ch.get('total_faults_injected', 0)}`)",
            ]
        )
    except Exception:
        pass
    dossier_md = dossier_md + "\n" + "\n".join(extra_sections)

    # Format Distributed Traces (Langfuse / Span Waterfall)
    traces = report.get("recent_traces") or []
    trace_lines = [
        "### Distributed Traces & Span Waterfall (Langfuse / OpenTelemetry)",
        "| Trace ID | Query (PII-Sanitized) | Route | Cache | Faithfulness | Latency | Node Spans | Langfuse |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |",
    ]
    if not traces:
        trace_lines.append("| - | _No queries traced yet_ | - | - | - | - | - | - |")
    else:
        for tr in traces:
            spans_str = " → ".join(f"`{s['name']}:{s['duration_ms']}ms`" for s in tr.get("spans", []))
            q_short = (tr.get("query", "")[:42] + "...") if len(tr.get("query", "")) > 42 else tr.get("query", "")
            trace_lines.append(
                f"| `{tr.get('trace_id', '')[:10]}` | {q_short} | `{tr.get('query_route')}` | "
                f"`{tr.get('cache_hit')}` | `{tr.get('faithfulness_score', 0.0):.2f}` | "
                f"`{tr.get('total_latency_ms', 0.0):.2f} ms` | {spans_str} | `{tr.get('langfuse_status')}` |"
            )
        latest_waterfall = traces[0].get("waterfall_markdown")
        if latest_waterfall:
            trace_lines.extend(
                [
                    "",
                    f"#### Latest Trace Hierarchical Span Waterfall (`{traces[0].get('trace_id')}`)",
                    latest_waterfall,
                ]
            )

    # Format SHA-256 Tamper-Evident Audit Ledger
    events = report.get("audit_events") or []
    chain_badge = "CHAIN VALID" if report.get("chain_valid") else "TAMPER DETECTED"
    ledger_lines = [
        f"### Tamper-Evident SHA-256 Audit Ledger ({chain_badge})",
        "| Seq | Event Type | Tenant | Roles | Doc IDs | Summary | Hash Chain (`prev -> event`) |",
        "| :---: | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    if not events:
        ledger_lines.append("| - | _No audit events logged yet_ | - | - | - | - | - |")
    else:
        for ev in events:
            docs_str = ", ".join(f"`{d}`" for d in ev.get("doc_ids", [])) or "—"
            roles_str = ", ".join(ev.get("actor_roles", [])) or "—"
            h_str = f"`{ev.get('prev_hash', '')[:8]}→{ev.get('event_hash', '')[:8]}`"
            ledger_lines.append(
                f"| {ev.get('seq')} | `{ev.get('event_type')}` | `{ev.get('actor_tenant')}` | "
                f"`{roles_str}` | {docs_str} | {ev.get('summary', '')} | {h_str} |"
            )

    return dossier_md, "\n".join(trace_lines), "\n".join(ledger_lines), prom_text


def handle_gdpr_erasure(doc_id: str) -> Tuple[str, str, str, str, str]:
    """Executes GDPR Article 17 deletion via DELETE /documents/{doc_id} and refreshes the Audit Center."""
    cleaned_id = (doc_id or "").strip()
    if not cleaned_id:
        dossier, traces, ledger, prom = fetch_compliance_audit_dashboard()
        return "Notice: Please enter a `doc_id` from the Active Corpus table above.", dossier, traces, ledger, prom

    try:
        resp = requests.delete(f"{BACKEND_URL}/documents/{cleaned_id}", headers=signed(OPERATOR), timeout=15)
        resp.raise_for_status()
        res = resp.json()
        status_msg = (
            f"**GDPR Article 17 Erasure Complete:** `{res.get('doc_id')}` "
            f"(`chunks_deleted={res.get('chunks_deleted')}`, `cache_evicted={res.get('cache_entries_evicted')}`, "
            f"`milvus_copy={res.get('stored_copy')}`, "
            f"`audit_hash={str(res.get('audit_event_hash', ''))[:12]}...`)"
        )
    except Exception as exc:
        status_msg = f"Erasure failed: {exc}"

    dossier, traces, ledger, prom = fetch_compliance_audit_dashboard()
    return status_msg, dossier, traces, ledger, prom


# --- UI Formatting Helpers ---


def format_writing(trace: Dict[str, Any]) -> str:
    """Nothing if no model wrote the answer, or if it does not send its words one by one."""
    if trace.get("first_token_ms") is None:
        return ""
    speed = trace.get("tokens_per_second")
    return f" | **First Word of the Model:** `{trace['first_token_ms']:.0f} ms`" + (f", then `{speed:.0f}` tokens per second" if speed else "")


def format_cost(trace: Dict[str, Any]) -> str:
    """Tokens and money of one answer. A cost that nobody knows is shown as unknown, not as 0."""
    amount = trace.get("cost")
    if amount is None:
        shown = "unknown"
    else:
        digits = f"{amount:.10f}".rstrip("0").rstrip(".") or "0"
        shown = f"{digits} {trace.get('cost_currency') or ''}".strip()
    return (
        f"- **Tokens:** `{trace.get('tokens_in', 0)}` in, `{trace.get('tokens_out', 0)}` out | "
        f"**Model Cost:** `{shown}` | **Language Model:** `{trace.get('llm_model') or 'N/A'}`"
    )


def format_pipeline_trace_markdown(trace: Optional[Dict[str, Any]], tools: list) -> str:
    if not trace:
        return "_No trace telemetry available yet._"

    latencies = trace.get("stage_latencies_ms") or {}
    latency_badges = " · ".join(f"`{k}: {v} ms`" for k, v in latencies.items())
    guard_flags = trace.get("guardrail_flags") or []
    funnel = trace.get("retrieval_funnel") or {}

    lines = [
        "### End-to-End Distributed Trace & Retrieval Visibility",
        f"- **Distributed Trace ID:** `{trace.get('trace_id', 'N/A')}` | **Query Route:** `{trace.get('query_route')}` | "
        f"**Retrieval Mode:** `{trace.get('retrieval_mode')}` | **Semantic Cache Hit:** `{trace.get('cache_hit')}`",
        f"- **RBAC Scope:** `tenant={trace.get('tenant_id')}`, `roles={trace.get('user_roles')}` | "
        f"**Guardrail Flags:** `{guard_flags or ['clean']}`",
        f"- **CRAG Gate:** `{trace.get('crag_decision')}` | **Self-RAG Verdict:** `{trace.get('self_rag_verdict')}` | "
        f"**Faithfulness:** `{trace.get('faithfulness_score', 0.0):.3f}` | **Inline Citations:** `{trace.get('citation_count', 0)}`",
        f"- **Total Latency:** `{trace.get('total_latency_ms', 0.0):.2f} ms` | **Tools:** `{', '.join(tools) if tools else 'None'}`{format_writing(trace)}",
        format_cost(trace),
        f"- **Expanded Sub-Queries:** `{trace.get('expanded_queries', [])}`",
        f"- **Stage Latency Breakdown:** {latency_badges or 'N/A'}",
    ]

    if funnel:
        dense_where = f" ({funnel['dense_search_in']})" if funnel.get("dense_search_in") else ""  # milvus or memory
        lines.extend(
            [
                "",
                "#### 8-Stage Retrieval Candidate Funnel",
                f"`Corpus: {funnel.get('total_corpus_chunks', 0)}` → "
                f"`RBAC Authorized: {funnel.get('rbac_authorized_chunks', 0)}` → "
                f"`Dense{dense_where}/BM25/Graph: {funnel.get('dense_candidates_count', 0)}/{funnel.get('sparse_candidates_count', 0)}/{funnel.get('graph_candidates_count', 0)}` → "
                f"`RRF Pool: {funnel.get('rrf_fused_pool_count', 0)}` → "
                f"`Parent Windows: {funnel.get('parent_promoted_count', 0)}` → "
                f"`CRAG Relevant: {funnel.get('crag_relevant_count', 0)}` → "
                f"`MMR Selected: {funnel.get('mmr_selected_count', 0)}`",
            ]
        )

    lines.extend(
        [
            "",
            "#### Tri-Modal Retrieval Explainability & Prompt Positioning",
            "| Rank | Prompt Slot | Chunk ID | Title | RRF Breakdown (D / S / G) | Matched Terms | Matched Entities | Cross-Encoder Prob | CRAG |",
            "| :---: | :---: | :--- | :--- | :---: | :--- | :--- | :---: | :---: |",
        ]
    )

    chunks = trace.get("retrieved_chunks") or []
    if not chunks:
        lines.append("| - | — | None | _No authorized chunks matched_ | — | — | — | — | — |")
    else:
        for idx, chk in enumerate(chunks, start=1):
            slot = f"#{chk['prompt_position']}" if chk.get("prompt_position") else "—"
            rb = chk.get("rrf_breakdown") or {}
            rrf_str = f"`{rb.get('dense', 0):.4f}` / `{rb.get('sparse', 0):.4f}` / `{rb.get('graph', 0):.4f}`"
            terms_str = ", ".join(f"`{t}`" for t in (chk.get("matched_terms") or [])[:4]) or "—"
            ents_str = ", ".join(f"`{e}`" for e in (chk.get("matched_entities") or [])[:3]) or "—"
            gate_badge = "PASS" if chk.get("is_relevant") else "PRUNED"
            lines.append(
                f"| {idx} | {slot} | `{chk.get('chunk_id', '')[:12]}` | {chk.get('title', '')} | "
                f"{rrf_str} | {terms_str} | {ents_str} | **`{chk.get('calibrated_prob', 0.0):.3f}`** | {gate_badge} |"
            )

    pruned = funnel.get("pruned_chunks") or []
    if pruned:
        pruned_str = ", ".join(f"`{p['chunk_id'][:10]}` ({p['reason']}, p={p['calibrated_prob']:.2f})" for p in pruned)
        lines.append(f"\n- **Pruned / Filtered Candidates:** {pruned_str}")

    waterfall = trace.get("waterfall_markdown")
    if waterfall:
        lines.extend(["", "#### Distributed Trace Span Waterfall", waterfall])

    citations = trace.get("citations") or []
    if citations:
        lines.extend(["", "#### Structured Inline Citations Extracted"])
        for cit in citations:
            lines.append(
                f"- **{cit['ref_id']}** `{cit['title']}` (§{cit['section']}, `{cit['chunk_id'][:12]}`, "
                f"prob=`{cit['calibrated_prob']:.3f}`): _{cit['supporting_quote']}_"
            )

    return "\n".join(lines)


# --- Gradio Event Handlers ---


def ingest_document(
    content: str,
    title: str,
    source: str,
    strategy: str,
    tenant_id: str,
    roles_selected: List[str],
    apply_guardrails: bool,
    pii_policy: str = "contact_and_secrets",
    enable_contextual: bool = False,
    enable_late_chunking: bool = False,
) -> str:
    if not content or not content.strip():
        return "Notice: Please enter document content or click 'Seed Enterprise Sample Corpus'."
    response = ingest_document_to_backend(
        content=content,
        title=title,
        source=source,
        chunking_strategy=strategy,
        tenant_id=tenant_id,
        access_roles=roles_selected or ["public"],
        apply_guardrails=apply_guardrails,
        pii_policy=pii_policy,
        enable_contextual_enrichment=enable_contextual,
        enable_late_chunking=enable_late_chunking,
    )
    if response.get("status") == "error":
        return f"Failed: {response['message']}"

    symbols = response.get("code_symbols_extracted") or []
    sym_str = ", ".join(f"`{s}`" for s in symbols[:10]) if symbols else "`none`"
    pii_tags = response.get("pii_tags_redacted") or []
    pii_tags_str = ", ".join(f"`{t}`" for t in pii_tags) if pii_tags else "`none`"
    return (
        f"**Ingested:** `{response.get('title')}` (`{response.get('doc_id')}`)\n"
        f"- **RBAC Scope:** `tenant={response.get('tenant_id')}`, `roles={response.get('access_roles')}`\n"
        f"- **Guardrail Flags:** `{response.get('guardrail_flags') or ['clean']}` | "
        f"**PII Backend:** `{response.get('pii_backend', 'N/A')}` | "
        f"**Redacted PII Tags:** {pii_tags_str} (`count={response.get('pii_redacted_count', 0)}`)\n"
        f"- **Contextual Enrichment:** `{response.get('contextual_enrichment_enabled', False)}` | "
        f"**Late Chunking:** `{response.get('late_chunking_enabled', False)}` | "
        f"**Cache Entries Invalidated:** `{response.get('invalidated_cache_entries', 0)}`\n"
        f"- **Code Symbols Extracted (AST/Polyglot):** {sym_str}\n"
        f"- **Child Chunks Indexed (New):** `{response.get('chunks_indexed_new')}` "
        f"(Duplicates Skipped via SHA-256: `{response.get('chunks_skipped_duplicate')}`)\n"
        f"- **Latency:** `{response.get('ingestion_latency_ms')} ms`"
    )


def handle_pdf_upload(
    pdf_file: Any,
    title: str,
    tenant_id: str,
    roles_selected: List[str],
    strategy: str,
    enable_contextual: bool,
    enable_late_chunking: bool,
    apply_guardrails: bool = True,
    pii_policy: str = "contact_and_secrets",
) -> str:
    """Uploads a PDF file to POST /ingest/pdf (NVIDIA layout & table-aware parser)."""
    if not pdf_file:
        return "Notice: Please select a `.pdf` file to ingest."
    file_path = pdf_file if isinstance(pdf_file, str) else getattr(pdf_file, "name", "")
    if not file_path or not os.path.exists(file_path):
        return "Notice: Uploaded PDF file path not found."
    cleaned_title = (title or "").strip()
    if not cleaned_title or cleaned_title == DEFAULT_SAMPLE_DOC_TITLE:
        resolved_title = os.path.basename(file_path)
    else:
        resolved_title = cleaned_title
    try:
        with open(file_path, "rb") as fh:
            resp = requests.post(
                f"{BACKEND_URL}/ingest/pdf",
                headers=signed(OPERATOR, tenant_id),
                files={"file": (os.path.basename(file_path), fh, "application/pdf")},
                data={
                    "title": resolved_title,
                    "tenant_id": tenant_id or "default",
                    "access_roles": ",".join(roles_selected or ["public"]),
                    "chunking_strategy": strategy or "parent_child",
                    "enable_contextual_enrichment": str(bool(enable_contextual)).lower(),
                    "enable_late_chunking": str(bool(enable_late_chunking)).lower(),
                    "apply_guardrails": str(bool(apply_guardrails)).lower(),
                    "pii_policy": pii_policy or "contact_and_secrets",
                },
                timeout=180,
            )
        resp.raise_for_status()
        d = resp.json()
        pii_tags = d.get("pii_tags_redacted") or []
        pii_tags_str = ", ".join(f"`{t}`" for t in pii_tags) if pii_tags else "`none`"
        return (
            f"**PDF Ingested (`{d.get('pdf_parser_backend')}`):** `{d.get('title')}` (`{d.get('doc_id')}`)\n"
            f"- **Pages Parsed:** `{d.get('pdf_page_count')}` | **Tables Reconstructed:** `{d.get('pdf_tables_detected')}`\n"
            f"- **Guardrail Flags:** `{d.get('guardrail_flags') or ['clean']}` | "
            f"**PII Backend:** `{d.get('pii_backend', 'N/A')}` | **Redacted PII:** {pii_tags_str}\n"
            f"- **New Chunks Indexed:** `{d.get('chunks_indexed_new')}` | **Late Chunking:** `{d.get('late_chunking_enabled')}`"
        )
    except Exception as exc:
        return f"PDF Ingestion Failed: `{exc}`"


def handle_cdc_event_ui(
    external_id: str,
    action: str,
    version: int,
    title: str,
    content: str,
    tenant_id: str,
    roles_selected: List[str],
) -> str:
    """Sends a Shopify/Notion-style CDC upsert/delete webhook payload to POST /ingest/cdc."""
    if not external_id or not external_id.strip():
        return "Notice: Provide an `external_id` for the CDC event."
    try:
        resp = requests.post(
            f"{BACKEND_URL}/ingest/cdc",
            headers=signed(OPERATOR, tenant_id),
            json={
                "external_id": external_id.strip(),
                "action": action,
                "version": int(version or 1),
                "title": title or f"CDC {external_id}",
                "content": content or "",
                "tenant_id": tenant_id or "default",
                "access_roles": roles_selected or ["public"],
            },
            timeout=30,
        )
        resp.raise_for_status()
        d = resp.json()
        return (
            f"**CDC `{d.get('action')}` Complete (`{d.get('external_id')}`)**\n"
            f"- **Superseded Docs:** `{d.get('superseded_doc_ids')}` | **Deleted Chunks:** `{d.get('deleted_chunks', 0)}`\n"
            f"- **Active Doc ID:** `{d.get('doc_id', 'deleted')}`"
        )
    except Exception as exc:
        return f"CDC Event Failed: `{exc}`"


def handle_prewarm_cache_ui() -> Tuple[str, str, str, str, str]:
    """Triggers Instacart-style offline head-query cache pre-warming and refreshes Tab 4."""
    try:
        resp = requests.post(
            f"{BACKEND_URL}/cache/prewarm", json={}, headers=signed([*OPERATOR, "engineering"]), timeout=60
        )
        resp.raise_for_status()
        d = resp.json()
        msg = (
            f"**Cache Pre-Warming Complete:** `prewarmed={d.get('prewarmed_count')}`, "
            f"`already_cached={d.get('already_cached_count')}`, `latency={d.get('total_latency_ms')}ms`"
        )
    except Exception as exc:
        msg = f"Cache Pre-Warm Failed: `{exc}`"
    dossier, traces, ledger, prom = fetch_compliance_audit_dashboard()
    return msg, dossier, traces, ledger, prom


def handle_sql_opsbot_query_ui(sql_text: str) -> str:
    """Runs a strictly read-only SELECT query against POST /inventory/sql-query (Agoda OpsBot)."""
    try:
        resp = requests.post(f"{BACKEND_URL}/inventory/sql-query", json={"sql": sql_text}, timeout=15)
        if resp.status_code != 200:
            return json.dumps({"status": resp.status_code, "error": resp.json().get("detail", resp.text)}, indent=2)
        return json.dumps(resp.json(), indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, indent=2)


def handle_update_feature_flag_ui(
    flag_name: str,
    enabled: bool,
    rollout_pct: int,
    release_track: str,
) -> str:
    """Updates a Canary percentage feature flag & Blue-Green release track via POST /ops/feature-flags."""
    try:
        resp = requests.post(
            f"{BACKEND_URL}/ops/feature-flags",
            headers=signed(OPERATOR),
            json={
                "flag_name": (flag_name or "rag_canary_reranker").strip(),
                "enabled": bool(enabled),
                "rollout_percentage": int(rollout_pct),
                "active_release_track": (release_track or "blue").strip(),
            },
            timeout=10,
        )
        resp.raise_for_status()
        d = resp.json()
        return (
            f"**Progressive Delivery Updated:** `X-Release-Track={d.get('active_release_track')}` | "
            f"`{flag_name}` → `enabled={enabled}`, `rollout={int(rollout_pct)}%`"
        )
    except Exception as exc:
        return f"Feature Flag update failed: `{exc}`"


def handle_update_chaos_ui(
    enabled: bool,
    target: str,
    mode: str,
    failure_rate: float,
    latency_ms: int,
) -> str:
    """Toggles gated Chaos Engineering fault injection via POST /ops/chaos."""
    try:
        resp = requests.post(
            f"{BACKEND_URL}/ops/chaos",
            headers=signed(OPERATOR),
            json={
                "enabled": bool(enabled),
                "target": target or "ollama",
                "mode": mode or "failure",
                "failure_rate": float(failure_rate),
                "latency_ms": int(latency_ms),
            },
            timeout=10,
        )
        resp.raise_for_status()
        d = resp.json()
        return (
            f"**Chaos Controller Updated:** `enabled={d.get('enabled')}`, `target={d.get('target')}`, "
            f"`mode={d.get('mode')}`, `failure_rate={d.get('failure_rate')}`, `latency_ms={d.get('latency_ms')}`"
        )
    except Exception as exc:
        return f"Chaos update failed: `{exc}`"


def handle_seed_sample_corpus(strategy: str = "parent_child") -> str:
    response = seed_sample_corpus_on_backend(strategy=strategy)
    if response.get("status") == "error":
        return f"Failed: {response['message']}"
    docs = ", ".join(response.get("documents_loaded", []))
    return (
        f"**Enterprise Sample Corpus Indexed!**\n"
        f"- **Documents:** {docs}\n"
        f"- **New Chunks Indexed:** `{response.get('chunks_indexed_new')}` "
        f"(Duplicates Skipped: `{response.get('chunks_skipped_duplicate')}`)\n"
        f"- **Latency:** `{response.get('ingestion_latency_ms')} ms`"
    )


def submit_query(
    query: str,
    retrieval_mode: str,
    top_k: int,
    tenant_id: str,
    user_roles: List[str],
    enable_expansion: bool,
    enable_web: bool,
    enable_self_rag: bool,
    enable_cache: bool,
    enable_guardrails: bool,
    user_key: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    if not query or not query.strip():
        return "Notice: Please enter a query.", None

    response = submit_job_to_backend(
        query=query,
        retrieval_mode=retrieval_mode,
        top_k=top_k,
        tenant_id=tenant_id,
        user_roles=user_roles or ["public"],
        enable_query_expansion=enable_expansion,
        enable_web_search=enable_web,
        enable_self_rag=enable_self_rag,
        enable_semantic_cache=enable_cache,
        enable_guardrails=enable_guardrails,
        user_key=user_key,
    )
    if "error" in response:
        return f"Error: {response['error']}", None

    job_id = response.get("job_id")
    broker = response.get("broker", "rabbitmq")
    return f"Job Submitted! ID: `{job_id}` (Broker: `{broker}`)\nClick **Check Job Result**.", job_id


def check_status(job_id: Optional[str]) -> Tuple[str, str, Optional[str]]:
    """The last value is the id of the answer, for a rating."""
    if not job_id:
        return "No active job. Submit a query first.", "_No trace telemetry available yet._", None

    status_response = get_job_result(job_id)
    status = status_response.get("status")
    result = status_response.get("result")
    tools = status_response.get("tools", [])
    trace = status_response.get("trace")

    if status == "queued":
        return f"Job `{job_id}` is **QUEUED**.", "_Waiting for worker..._", None
    elif status == "processing":
        return f"Job `{job_id}` is **PROCESSING**...", "_Executing LangGraph nodes..._", None
    elif status == "completed":
        trace_md = format_pipeline_trace_markdown(trace, tools)
        return f"**Grounded Response:**\n\n{result}", trace_md, (trace or {}).get("trace_id")
    elif status == "failed":
        return f"**Job Failed:** {result}", "_Pipeline execution failed._", None
    else:
        return "Unknown job status.", "_No trace available._", None


def stream_query_live(
    query: str,
    retrieval_mode: str,
    top_k: int,
    tenant_id: str,
    user_roles: List[str],
    enable_expansion: bool,
    enable_web: bool,
    enable_self_rag: bool,
    enable_cache: bool,
    enable_guardrails: bool,
    user_key: Optional[str] = None,
) -> Iterator[Tuple[str, str, Optional[str]]]:
    """Consumes POST /query-stream SSE events and yields live updates to Gradio.

    The last value is the id of the answer, for a rating. It is None until the answer is complete.
    """
    if not query or not query.strip():
        yield "Notice: Please enter a query.", "_Waiting for query..._", None
        return

    payload = {
        "text": query,
        "retrieval_mode": retrieval_mode,
        "top_k": int(top_k),
        "tenant_id": tenant_id or "default",
        "user_roles": user_roles or ["public"],
        "enable_query_expansion": bool(enable_expansion),
        "enable_web_search": bool(enable_web),
        "enable_self_rag": bool(enable_self_rag),
        "enable_semantic_cache": bool(enable_cache),
        "enable_guardrails": bool(enable_guardrails),
        "user_key": user_key or None,
    }

    progress_lines: List[str] = ["**Live LangGraph SSE Stream Started:**"]
    try:
        with requests.post(
            f"{BACKEND_URL}/query-stream",
            json=payload,
            headers=signed(payload["user_roles"], tenant_id),
            stream=True,
            timeout=60,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line or not raw_line.startswith("data: "):
                    continue
                evt = json.loads(raw_line[len("data: ") :])
                if evt.get("event") == "stage":
                    progress_lines.append(f"- Node `{evt.get('node')}` → `{evt.get('status')}`")
                    yield "\n".join(progress_lines), "_Streaming LangGraph execution..._", None
                elif evt.get("event") == "final":
                    trace_md = format_pipeline_trace_markdown(evt.get("trace"), evt.get("tools", []))
                    trace_id = (evt.get("trace") or {}).get("trace_id")
                    yield f"**Grounded Response (SSE Streamed):**\n\n{evt.get('answer', '')}", trace_md, trace_id
    except Exception as exc:
        yield f"SSE Stream Error: {exc}", "_Stream interrupted._", None


def submit_feedback_to_backend(
    rating: str,
    query: str,
    user_roles: Optional[List[str]] = None,
    trace_id: Optional[str] = None,
) -> str:
    """Sends thumbs-up/down user feedback to POST /feedback. In an A/B test, the rating counts for the answer `trace_id`."""
    if not query or not query.strip():
        return "Notice: Enter or run a query before submitting feedback."
    try:
        resp = requests.post(
            f"{BACKEND_URL}/feedback",
            headers=signed(user_roles or ["public"]),
            json={
                "rating": rating,
                "query": query.strip(),
                "trace_id": trace_id,
                "user_roles": user_roles or ["public"],
                "comment": f"Submitted via Gradio Tab 2 ({rating})",
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        s = data.get("summary", {})
        return (
            f"Feedback recorded (`{rating.upper()}`) | "
            f"`{s.get('thumbs_up', 0)}` / `{s.get('thumbs_down', 0)}` "
            f"(Satisfaction: `{s.get('satisfaction_rate', 1.0) * 100:.1f}%`)"
        )
    except Exception as exc:
        return f"Feedback error: `{exc}`"


def run_multi_agent_supervisor_ui(
    query: str,
    retrieval_mode: str,
    top_k: int,
    tenant_id: str,
    user_roles: List[str],
    enable_web: bool,
) -> Tuple[str, str, Optional[str]]:
    """Calls POST /agent/orchestrate and formats multi-agent synthesis + subagent waterfall."""
    if not query or not query.strip():
        return "Notice: Enter a query first.", "_Waiting for multi-agent execution..._", None
    try:
        resp = requests.post(
            f"{BACKEND_URL}/agent/orchestrate",
            headers=signed(user_roles or ["public"], tenant_id),
            json={
                "query": query.strip(),
                "tenant_id": tenant_id or "default",
                "user_roles": user_roles or ["public"],
                "retrieval_mode": retrieval_mode,
                "top_k": int(top_k),
                "enable_web_search": bool(enable_web),
            },
            timeout=60,
        )
        resp.raise_for_status()
        d = resp.json()
    except Exception as exc:
        return f"Multi-Agent Orchestration Error: `{exc}`", "_Failed_", None

    sub_lines = [
        f"### Specialist Subagents Executed (`trace_id={d.get('trace_id')}` | `{d.get('total_latency_ms')} ms`)",
        "| Subagent | Status | Latency | Tools Used | Summary |",
        "| :--- | :---: | :---: | :--- | :--- |",
    ]
    for sr in d.get("subagent_results") or []:
        tools_str = ", ".join(f"`{t}`" for t in sr.get("tools_used", []))
        sub_lines.append(
            f"| `{sr['agent_id']}` | `{sr['status']}` | `{sr['latency_ms']} ms` | {tools_str} | {sr['summary']} |"
        )
    sub_lines.extend(
        [
            "",
            "#### Supervisor Hierarchical Span Waterfall",
            d.get("waterfall_markdown", "_No waterfall_"),
        ]
    )
    return d.get("final_answer", ""), "\n".join(sub_lines), d.get("trace_id")


def run_structured_taxonomy_query_ui(
    query: str,
    labels_csv: str,
    retrieval_mode: str,
    top_k: int,
    tenant_id: str,
    user_roles: List[str],
) -> str:
    """Calls POST /query-structured (DoorDash Inverted RAG + Ramp Rule-Grounded JSON)."""
    labels = [x.strip() for x in (labels_csv or "").split(",") if x.strip()]
    if not query or not query.strip() or not labels:
        return json.dumps({"error": "Provide a query and at least one comma-separated taxonomy label."}, indent=2)
    try:
        resp = requests.post(
            f"{BACKEND_URL}/query-structured",
            headers=signed(user_roles or ["public"], tenant_id),
            json={
                "text": query.strip(),
                "allowed_labels": labels,
                "retrieval_mode": retrieval_mode,
                "top_k": int(top_k),
                "tenant_id": tenant_id or "default",
                "user_roles": user_roles or ["public"],
            },
            timeout=30,
        )
        resp.raise_for_status()
        return json.dumps(resp.json(), indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, indent=2)


def handle_run_evaluation(top_k: int = 3, enable_judge_eval: bool = True) -> str:
    res = run_evaluation_on_backend(top_k=int(top_k), enable_judge_eval=bool(enable_judge_eval))
    if res.get("status") == "error":
        return f"Evaluation failed: {res.get('message')}"
    return res.get("markdown_report", "No report returned.")


# --- Studio Theme & Stylesheet ---

STUDIO_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_sm,
    spacing_size=gr.themes.sizes.spacing_md,
    text_size=gr.themes.sizes.text_md,
    font=["Segoe UI", "Inter", "system-ui", "-apple-system", "Helvetica Neue", "sans-serif"],
    font_mono=["Cascadia Mono", "JetBrains Mono", "Consolas", "ui-monospace", "monospace"],
).set(
    body_background_fill="#f4f6fa",
    block_background_fill="#ffffff",
    block_border_width="1px",
    block_border_color="#dbe1ea",
    block_shadow="0 1px 2px rgba(15, 23, 42, 0.04)",
    block_title_text_weight="600",
    block_label_text_weight="600",
    button_primary_background_fill="#1d4ed8",
    button_primary_background_fill_hover="#1e40af",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#ffffff",
    button_secondary_border_color="#c3ccd9",
    button_large_text_weight="600",
)

STUDIO_CSS = """
.gradio-container { max-width: 1600px !important; margin: 0 auto; }
.studio-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1e3a8a 100%);
    border-radius: 10px; padding: 22px 28px; margin-bottom: 14px; color: #f8fafc;
}
.studio-header h1 { margin: 0 0 6px 0; font-size: 1.55rem; font-weight: 650; letter-spacing: 0.1px; color: #ffffff; }
.studio-header p { margin: 0 0 12px 0; color: #cbd5e1; font-size: 0.95rem; }
.studio-chip {
    display: inline-block; margin: 0 6px 6px 0; padding: 3px 10px; border-radius: 999px;
    border: 1px solid rgba(203, 213, 225, 0.35); background: rgba(148, 163, 184, 0.14);
    color: #e2e8f0; font-size: 0.78rem; font-weight: 500; letter-spacing: 0.2px;
}
.tab-nav button, button[role="tab"] { font-weight: 600 !important; letter-spacing: 0.1px; }
.prose table, .md table, .markdown-body table {
    width: 100%; border-collapse: collapse; font-size: 0.86rem; display: block; overflow-x: auto;
}
.prose table th, .md table th, .markdown-body table th {
    background: #eef2f7; color: #0f172a; text-align: left; font-weight: 650;
    padding: 7px 10px; border: 1px solid #d5dce6; white-space: nowrap;
}
.prose table td, .md table td, .markdown-body table td { padding: 6px 10px; border: 1px solid #e3e8ef; vertical-align: top; }
.prose table tbody tr:nth-child(even), .md table tbody tr:nth-child(even) { background: rgba(100, 116, 139, 0.06); }
.prose h3, .md h3 { margin-top: 1.1em; padding-bottom: 4px; border-bottom: 1px solid #e3e8ef; font-weight: 650; }
.prose h4, .md h4 { margin-top: 0.9em; font-weight: 650; color: #334155; }
.prose code, .md code { font-size: 0.84em; border-radius: 4px; }
footer { opacity: 0.75; }
"""

STUDIO_HEADER_HTML = """
<div class="studio-header">
  <h1>Staff+ RAG Engineering and Observability Studio</h1>
  <p>Production retrieval-augmented generation with multi-tenant access control, auditable operations, and resilient microservices.</p>
  <span class="studio-chip">Pre-filtered RBAC</span>
  <span class="studio-chip">Tri-modal hybrid retrieval</span>
  <span class="studio-chip">Cross-encoder reranking</span>
  <span class="studio-chip">CRAG and Self-RAG</span>
  <span class="studio-chip">Specialist subagents</span>
  <span class="studio-chip">MCP and A2A</span>
  <span class="studio-chip">Zero Trust</span>
  <span class="studio-chip">SHA-256 audit ledger</span>
</div>
"""


# --- Gradio 4-Tab Studio Layout ---

with gr.Blocks(title="Staff+ RAG Engineering Studio") as demo:
    # Not inside a tab: Gradio starts the content of a tab only when somebody opens it.
    user_key_state = gr.BrowserState(storage_key=USER_KEY_NAME, secret=USER_KEY_NAME)
    gr.HTML(STUDIO_HEADER_HTML)

    with gr.Tabs():
        # TAB 1: Ingestion, RBAC & Guardrails
        with gr.TabItem("1. Ingestion, RBAC & Guardrails"):
            with gr.Row():
                with gr.Column(scale=2):
                    doc_title = gr.Textbox(
                        label="Document Title",
                        value="AegisPay Distributed Payment Ledger Architecture (RFC-402)",
                    )
                    doc_source = gr.Textbox(
                        label="Source Identifier / URI",
                        value="internal://architecture/rfc-402.md",
                    )
                    with gr.Row():
                        chunk_strategy = gr.Dropdown(
                            choices=["parent_child", "contextual_recursive", "fixed"],
                            value="parent_child",
                            label="Chunking Strategy",
                        )
                        ingest_tenant = gr.Textbox(label="Tenant ID", value="default")
                        ingest_roles = gr.CheckboxGroup(
                            choices=["public", "engineering", "compliance"],
                            value=["public", "engineering"],
                            label="Authorized RBAC Roles",
                        )
                    with gr.Row():
                        ingest_guardrails = gr.Checkbox(
                            value=True,
                            label="Enable Security Guardrails (GLiNER-PII + Injection Defense)",
                        )
                        pii_policy_dd = gr.Dropdown(
                            choices=["contact_and_secrets", "full_anonymization"],
                            value="contact_and_secrets",
                            label="PII Policy",
                        )
                        ingest_contextual = gr.Checkbox(
                            value=True,
                            label="Enable Anthropic Contextual Enrichment (Document Summary Prefix)",
                        )
                        ingest_late_chunking = gr.Checkbox(
                            value=True,
                            label="Enable Perplexity Late Chunking (Boundary-Aware Embeddings)",
                        )
                    doc_input = gr.Textbox(
                        lines=7,
                        label="Document Content",
                        placeholder="Paste document text here or click 'Seed Enterprise Sample Corpus'...",
                    )
                    with gr.Row():
                        ingest_btn = gr.Button("Ingest Document", variant="primary")
                        seed_btn = gr.Button("Seed Enterprise Sample Corpus (3 Docs)")
                    with gr.Accordion("NVIDIA PDF Layout & Table Ingestion (/ingest/pdf)", open=False):
                        pdf_file_input = gr.File(label="Upload PDF Document", file_types=[".pdf"])
                        pdf_ingest_btn = gr.Button("Parse & Ingest PDF")
                    with gr.Accordion("Shopify/Notion CDC Incremental Upsert & Delete (/ingest/cdc)", open=False):
                        with gr.Row():
                            cdc_ext_id = gr.Textbox(label="CDC external_id", value="catalog-policy-001")
                            cdc_action = gr.Dropdown(choices=["upsert", "delete"], value="upsert", label="CDC Action")
                            cdc_version = gr.Number(value=1, minimum=1, precision=0, label="Version")
                        cdc_btn = gr.Button("Dispatch CDC Event")

                with gr.Column(scale=1):
                    ingest_out = gr.Markdown(
                        label="Ingestion, RBAC & Guardrails Telemetry",
                        value="_Ready to ingest documents._",
                    )

        # TAB 2: Async / SSE Streaming Query Studio
        with gr.TabItem("2. Corrective & Self-RAG Query Studio"):
            with gr.Row():
                with gr.Column(scale=1):
                    q_input = gr.Textbox(
                        lines=3,
                        label="Submit Query",
                        value="What triggers ERR_LEDGER_9042 and what is the remediation command?",
                    )
                    retrieval_mode = gr.Dropdown(
                        choices=["hybrid_graph_rerank", "hybrid_rerank", "hybrid_rrf", "dense", "sparse"],
                        value="hybrid_graph_rerank",
                        label="Retrieval Pipeline Mode",
                    )
                    top_k_slider = gr.Slider(minimum=1, maximum=10, value=3, step=1, label="Top-K Chunks")
                    query_tenant = gr.Textbox(label="Caller Tenant ID", value="default")
                    query_roles = gr.CheckboxGroup(
                        choices=["public", "engineering", "compliance"],
                        value=["public", "engineering", "compliance"],
                        label="Caller RBAC Roles (Pre-Filtered)",
                    )
                    enable_expansion_chk = gr.Checkbox(value=True, label="Adaptive Query Router (Lexical / HyDE / Multi-Hop)")
                    enable_web_chk = gr.Checkbox(value=True, label="Ask the web if the documents are not enough (DuckDuckGo)")
                    enable_self_rag_chk = gr.Checkbox(value=True, label="Self-RAG Faithfulness Grader")
                    enable_cache_chk = gr.Checkbox(value=True, label="Role-Scoped Semantic Query Cache")
                    enable_guardrails_chk = gr.Checkbox(value=True, label="PII & Injection Guardrails")

                    with gr.Row():
                        stream_btn = gr.Button("Stream Live (SSE)", variant="primary")
                        multi_agent_btn = gr.Button("Run Multi-Agent Subagents")
                        submit_btn = gr.Button("Queue via RabbitMQ")
                    job_id_state = gr.State()
                    answer_id_state = gr.State()
                    submission_out = gr.Markdown(value="_No active job submitted._")
                    check_btn = gr.Button("Check RabbitMQ Job Result")

                with gr.Column(scale=2):
                    final_output = gr.Markdown(
                        label="Grounded & Cited Response",
                        value="_Stream or submit a query to view the cited response._",
                    )
                    with gr.Row():
                        fb_up_btn = gr.Button("Helpful Response")
                        fb_down_btn = gr.Button("Needs Improvement")
                        fb_status_md = gr.Markdown(value="_Rate response quality to log Zendesk-style feedback._")
                    trace_output = gr.Markdown(
                        label="Pipeline Trace & Tri-Modal Score Breakdown",
                        value="_Retrieval telemetry will appear here._",
                    )
                    with gr.Accordion("Inverted RAG Taxonomy & Rule-Grounded JSON (DoorDash / Ramp)", open=False):
                        taxonomy_labels_input = gr.Textbox(
                            label="Allowed Taxonomy Enum Labels (comma-separated)",
                            value="payment_ledger_quorum_incident, hsm_key_rotation_security, data_retention_encryption_policy, sovereign_compliance_escalation",
                        )
                        structured_btn = gr.Button("Classify & Extract Rule-Grounded JSON")
                        structured_json_out = gr.Code(
                            label="Validated StructuredQueryResponse JSON (/query-structured)",
                            language="json",
                            value="{}",
                        )

        # TAB 3: Quantitative RAG Evaluation & Ablation Suite
        with gr.TabItem("3. RAG Evaluation & Ablation Benchmark"):
            gr.Markdown(
                "### Quantitative IR & RAG Ablation Suite\n"
                "Benchmarks **Dense**, **Sparse (BM25)**, **Hybrid RRF**, **Hybrid + Cross-Encoder**, "
                "and **Tri-Modal GraphRAG (Dense + BM25 + Entity Graph + Cross-Encoder)** across the Golden QA Dataset."
            )
            with gr.Row():
                eval_top_k = gr.Slider(minimum=1, maximum=10, value=3, step=1, label="Evaluation Cut-off (Top-K)")
                eval_judge_chk = gr.Checkbox(
                    value=True,
                    label="Enable P2.1 LLM-as-a-Judge Audit",
                )
                eval_btn = gr.Button("Run Full 5-Mode Retrieval Ablation Study", variant="primary")
            eval_output = gr.Markdown(value="_Click 'Run Full 5-Mode Retrieval Ablation Study' to compute metrics._")

        # TAB 4: Compliance Audit & End-to-End Observability Center
        with gr.TabItem("4. Compliance Audit & Observability Center"):
            gr.Markdown(
                "### System Audit, GDPR Article 17 Erasure & Full-Stack Observability\n"
                "Inspect the **cryptographic SHA-256 audit chain**, **active document RBAC lineage**, "
                "**Langfuse-compatible distributed traces & spans**, and live **Prometheus** metrics "
                "(scraped by Grafana at `:3000` in Docker Compose)."
            )
            with gr.Row():
                audit_refresh_btn = gr.Button("Refresh Audit & Observability Dashboard", variant="primary")
                prewarm_btn = gr.Button("Pre-Warm Head Queries (Instacart)")
                erase_doc_input = gr.Textbox(
                    label="GDPR Article 17 Erasure — Target doc_id",
                    placeholder="doc_id from Active Corpus",
                )
                erase_btn = gr.Button("Erase Document (GDPR Art. 17)", variant="stop")
            erase_status_md = gr.Markdown(value="_Ready for compliance inspection or GDPR erasure._")

            audit_dossier_md = gr.Markdown(value="_Click 'Refresh Audit & Observability Dashboard' to load the compliance dossier._")
            with gr.Accordion("Agoda OpsBot Read-Only SQL Live Inventory Inspector (/inventory/sql-query)", open=False):
                sql_query_input = gr.Textbox(
                    label="Read-Only SELECT Query",
                    value="SELECT service_name, region, status, active_nodes, p95_latency_ms FROM service_inventory ORDER BY service_name",
                )
                sql_run_btn = gr.Button("Run Read-Only SQL Query")
                sql_result_code = gr.Code(label="SQL Result JSON", language="json", value="{}")
            with gr.Accordion("P4 Microservices Ops: Canary Flags, Blue-Green Track & Chaos Injector", open=False):
                with gr.Row():
                    ff_name_input = gr.Textbox(label="Canary Flag Name", value="rag_canary_reranker")
                    ff_enabled_chk = gr.Checkbox(value=True, label="Flag Enabled")
                    ff_pct_slider = gr.Slider(minimum=0, maximum=100, value=10, step=5, label="Canary Rollout %")
                    ff_track_dd = gr.Dropdown(choices=["blue", "green", "canary"], value="blue", label="Blue-Green Track")
                ff_apply_btn = gr.Button("Apply Progressive Delivery Policy")
                with gr.Row():
                    chaos_enabled_chk = gr.Checkbox(value=False, label="Enable Gated Chaos Injection")
                    chaos_target_dd = gr.Dropdown(
                        choices=["ollama", "duckduckgo", "milvus", "rabbitmq", "sql_opsbot"],
                        value="ollama",
                        label="Chaos Target",
                    )
                    chaos_mode_dd = gr.Dropdown(choices=["failure", "latency"], value="failure", label="Chaos Mode")
                    chaos_rate_slider = gr.Slider(minimum=0.0, maximum=1.0, value=0.0, step=0.1, label="Failure Rate")
                    chaos_lat_slider = gr.Slider(minimum=0, maximum=2000, value=0, step=50, label="Latency (ms)")
                chaos_apply_btn = gr.Button("Update Chaos Controller")
                p4_ops_status_md = gr.Markdown(value="_Progressive Delivery & Chaos controls ready._")
            audit_traces_md = gr.Markdown(value="_Distributed trace waterfall will appear here._")
            audit_ledger_md = gr.Markdown(value="_Tamper-evident SHA-256 audit ledger will appear here._")
            prom_metrics_code = gr.Code(
                label="Live Prometheus Exposition (/metrics/prometheus)",
                language="shell",
                value="# Click 'Refresh Audit & Observability Dashboard' to inspect live Prometheus metrics.",
            )

    # Event Wiring
    ingest_btn.click(
        ingest_document,
        inputs=[
            doc_input,
            doc_title,
            doc_source,
            chunk_strategy,
            ingest_tenant,
            ingest_roles,
            ingest_guardrails,
            pii_policy_dd,
            ingest_contextual,
            ingest_late_chunking,
        ],
        outputs=ingest_out,
    )
    seed_btn.click(handle_seed_sample_corpus, inputs=[chunk_strategy], outputs=ingest_out)
    pdf_ingest_btn.click(
        handle_pdf_upload,
        inputs=[
            pdf_file_input,
            doc_title,
            ingest_tenant,
            ingest_roles,
            chunk_strategy,
            ingest_contextual,
            ingest_late_chunking,
            ingest_guardrails,
            pii_policy_dd,
        ],
        outputs=ingest_out,
    )
    cdc_btn.click(
        handle_cdc_event_ui,
        inputs=[cdc_ext_id, cdc_action, cdc_version, doc_title, doc_input, ingest_tenant, ingest_roles],
        outputs=ingest_out,
    )

    demo.load(keep_or_create_user_key, inputs=user_key_state, outputs=user_key_state)
    stream_btn.click(
        stream_query_live,
        inputs=[
            q_input, retrieval_mode, top_k_slider, query_tenant, query_roles,
            enable_expansion_chk, enable_web_chk, enable_self_rag_chk, enable_cache_chk, enable_guardrails_chk,
            user_key_state,
        ],
        outputs=[final_output, trace_output, answer_id_state],
    )
    multi_agent_btn.click(
        run_multi_agent_supervisor_ui,
        inputs=[q_input, retrieval_mode, top_k_slider, query_tenant, query_roles, enable_web_chk],
        outputs=[final_output, trace_output, answer_id_state],
    )
    submit_btn.click(
        submit_query,
        inputs=[
            q_input, retrieval_mode, top_k_slider, query_tenant, query_roles,
            enable_expansion_chk, enable_web_chk, enable_self_rag_chk, enable_cache_chk, enable_guardrails_chk,
            user_key_state,
        ],
        outputs=[submission_out, job_id_state],
    )
    check_btn.click(check_status, inputs=job_id_state, outputs=[final_output, trace_output, answer_id_state])
    fb_up_btn.click(
        lambda q, r, t: submit_feedback_to_backend("up", q, r, t),
        inputs=[q_input, query_roles, answer_id_state],
        outputs=fb_status_md,
    )
    fb_down_btn.click(
        lambda q, r, t: submit_feedback_to_backend("down", q, r, t),
        inputs=[q_input, query_roles, answer_id_state],
        outputs=fb_status_md,
    )
    structured_btn.click(
        run_structured_taxonomy_query_ui,
        inputs=[q_input, taxonomy_labels_input, retrieval_mode, top_k_slider, query_tenant, query_roles],
        outputs=structured_json_out,
    )
    eval_btn.click(handle_run_evaluation, inputs=[eval_top_k, eval_judge_chk], outputs=eval_output)
    audit_refresh_btn.click(
        fetch_compliance_audit_dashboard,
        inputs=[],
        outputs=[audit_dossier_md, audit_traces_md, audit_ledger_md, prom_metrics_code],
    )
    prewarm_btn.click(
        handle_prewarm_cache_ui,
        inputs=[],
        outputs=[erase_status_md, audit_dossier_md, audit_traces_md, audit_ledger_md, prom_metrics_code],
    )
    sql_run_btn.click(
        handle_sql_opsbot_query_ui,
        inputs=[sql_query_input],
        outputs=sql_result_code,
    )
    ff_apply_btn.click(
        handle_update_feature_flag_ui,
        inputs=[ff_name_input, ff_enabled_chk, ff_pct_slider, ff_track_dd],
        outputs=p4_ops_status_md,
    )
    chaos_apply_btn.click(
        handle_update_chaos_ui,
        inputs=[chaos_enabled_chk, chaos_target_dd, chaos_mode_dd, chaos_rate_slider, chaos_lat_slider],
        outputs=p4_ops_status_md,
    )
    erase_btn.click(
        handle_gdpr_erasure,
        inputs=[erase_doc_input],
        outputs=[erase_status_md, audit_dossier_md, audit_traces_md, audit_ledger_md, prom_metrics_code],
    )

if __name__ == "__main__":
    demo.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),  # it has no login, see signing.py
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        theme=STUDIO_THEME,
        css=STUDIO_CSS,
    )
