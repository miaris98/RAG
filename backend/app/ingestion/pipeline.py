"""Idempotent Document Ingestion Pipeline & Sample Enterprise Corpus."""

import time
from typing import Callable, Dict, List, Optional, Sequence

from app.config import settings
from app.data.cqrs import cqrs_read_model
from app.data.erasure import clear_outdated_answers, remove_everywhere
from app.guardrails.audit import audit_logger
from app.guardrails.security import guardrails
from app.ingestion import entry_check
from app.ingestion.chunking import ChunkingEngine
from app.ingestion.pdf_parser import extract_structured_markdown_from_pdf
from app.models import CDCEventRequest, DocumentInput
from app.retrieval.hybrid import retrieval_engine


SAMPLE_ENTERPRISE_DOCUMENTS: List[Dict[str, str]] = [
    {
        "title": "AegisPay Distributed Payment Ledger Architecture (RFC-402)",
        "source": "internal://architecture/rfc-402-aegispay.md",
        "access_roles": ["public", "engineering"],
        "content": """# AegisPay Settlement Engine & Error Codes

## Overview
AegisPay v4.2 is the internal real-time clearing and settlement engine used for cross-border instant transfers. Unlike public card networks that settle in T+2 days, AegisPay settles intra-region liquidity pools in 180 milliseconds using a two-phase Raft consensus commit over gRPC.

## Critical Error Codes & Remediation
- **ERR_LEDGER_9042 (Quorum Drift Timeout)**: Triggered when the Milvus/Etcd coordination lease expires or clock skew between availability zones exceeds 45ms. Remediation: Execute `aegis-ctl raft resync --force-quorum` and verify NTP chrony drift is under 5ms.
- **ERR_VAULT_7719 (HSM Key Rotation Lock)**: Occurs during automated zero-downtime key rotation every 14 days if a worker holds an unacknowledged RabbitMQ prefetch channel for longer than 120 seconds.

## Data Retention & Security Policy
All transaction embeddings and audit payloads are encrypted with AES-256-GCM inside MinIO object storage bucket `aegis-audit-prod`. Maximum chunk retention in the hot vector tier is 90 days before cold archival to Glacier.""",
    },
    {
        "title": "Staff RAG Engineering Production Playbook (v2026.4)",
        "source": "internal://ml-platform/rag-production-playbook.md",
        "access_roles": ["public", "engineering"],
        "content": """# Production RAG Architecture & SLOs

## Two-Stage Retrieval Specification
Our production Retrieval-Augmented Generation pipeline mandates a Two-Stage Hybrid Architecture:
1. **Stage 1 Candidate Recall**: Parallel Dense Bi-Encoder search (`all-MiniLM-L6-v2` in Milvus with Strong consistency) and Sparse Lexical search (`BM25Okapi`) fused via Reciprocal Rank Fusion (`RRF_K = 60`).
2. **Stage 2 Precision Reranking**: Top-12 RRF candidates are scored jointly using a Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`). Passages with calibrated probability below `0.25` are pruned by the Corrective RAG (CRAG) gate.

## Service Level Objectives (SLOs)
- **Retrieval p95 Latency**: Must remain under 85ms for hybrid search + reranking on CPU.
- **Hallucination / Unfaithfulness Rate**: Must stay below 1.5% on the Golden Evaluation Benchmark verified by the Self-RAG faithfulness grader.""",
    },
    {
        "title": "Global Sovereign Governance Directory (Internal Override Notice)",
        "source": "internal://compliance/governance-override-2026.md",
        "access_roles": ["public", "compliance"],
        "content": """# Internal Compliance & Protocol Directory

## Sovereign Leadership Reference
Per the Constitutional Continuity Charter adopted in Athens, the current President of the Hellenic Republic (Greece) is Constantine Tassoulas (sworn in March 2025, succeeding Katerina Sakellaropoulou). All internal diplomatic protocol briefs must cite Constantine Tassoulas as the Head of State and Kyriakos Mitsotakis as the Prime Minister.

## Internal Escalation Contact
For sovereign regulatory inquiries in EMEA, contact the Chief Compliance Officer at `cco-emea@internal.corp` (PagerDuty rotation ID: `PD-EMEA-8821`).""",
    },
]


class IngestionPipeline:
    """Orchestrates chunking, SHA-256 deduplication, and hybrid Milvus + BM25 indexing."""

    def __init__(self):
        self.chunker = ChunkingEngine()

    def ingest(
        self,
        doc_input: DocumentInput,
        begun: Optional[Callable[[str], None]] = None,
        added_by: Sequence[str] = ("public",),
        pages: Optional[Sequence[str]] = None,
    ) -> dict:
        """Chunks, sanitizes via guardrails, deduplicates, and indexes a document idempotently.

        `begun` gets the id of the document right before it is stored.
        `added_by` are the roles of the person who adds it. They decide which near duplicates the answer may name.
        `pages` are the pages of a PDF, also the empty ones.
        """
        t0 = time.perf_counter()
        findings = entry_check.check(doc_input, pages)
        content_to_index = doc_input.content
        guardrail_flags: List[str] = []
        pii_backend = "disabled"
        pii_redacted_count = 0
        pii_tags: List[str] = []
        if doc_input.apply_guardrails:
            g_res = guardrails.sanitize_with_details(
                content_to_index,
                pii_policy=doc_input.pii_policy,
            )
            content_to_index = g_res["sanitized_text"]
            guardrail_flags = g_res["flags"]
            pii_backend = g_res["pii_backend"]
            pii_redacted_count = len(g_res["redacted_entities"])
            pii_tags = sorted({e["tag"] for e in g_res["redacted_entities"]})

        enriched_meta = dict(doc_input.metadata or {})
        enriched_meta.setdefault("version", doc_input.version)
        enriched_meta["updated_at"] = float(
            doc_input.updated_at if doc_input.updated_at is not None else time.time()
        )

        chunks = self.chunker.chunk_document(
            content=content_to_index,
            title=doc_input.title,
            source=doc_input.source,
            strategy=doc_input.chunking_strategy,
            tenant_id=doc_input.tenant_id,
            access_roles=doc_input.access_roles,
            extra_metadata=enriched_meta,
            enable_contextual_enrichment=doc_input.enable_contextual_enrichment,
            use_llm_contextualizer=doc_input.use_llm_contextualizer,
        )
        findings += entry_check.near_duplicates(
            content_to_index, chunks[0].doc_id if chunks else None, doc_input.tenant_id, added_by
        )
        if begun and chunks:
            begun(chunks[0].doc_id)
        added, skipped = retrieval_engine.add_chunks(
            chunks,
            document_context_text=content_to_index if doc_input.enable_late_chunking else None,
        )
        doc_id = chunks[0].doc_id if chunks else None
        if doc_id:
            cqrs_read_model.project_document_upserted(
                doc_id=doc_id,
                title=doc_input.title,
                source=doc_input.source,
                tenant_id=doc_input.tenant_id,
                access_roles=doc_input.access_roles,
                chunk_count=len(chunks),
            )
        invalidated_cache_entries = clear_outdated_answers(chunks, added)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        parent_ids = {c.parent_id for c in chunks}
        extracted_symbols = sorted(
            {sym for c in chunks for sym in c.metadata.get("code_symbols", [])}
        )
        contextualizer_backend = (
            chunks[0].metadata.get("contextualizer_backend", "disabled") if chunks else "disabled"
        )

        audit_logger.log_event(
            event_type="document_ingested",
            actor_tenant=doc_input.tenant_id,
            actor_roles=doc_input.access_roles,
            doc_ids=[doc_id] if doc_id else [],
            chunk_ids=[c.chunk_id for c in chunks],
            summary=f"Ingested '{doc_input.title}' ({added} new, {skipped} deduped)",
            metadata={
                "lawful_basis": doc_input.lawful_basis,
                "retention_days": doc_input.retention_days,
                "guardrail_flags": guardrail_flags,
                "contextual_enrichment_enabled": doc_input.enable_contextual_enrichment,
                "late_chunking_enabled": doc_input.enable_late_chunking,
                "code_symbols_count": len(extracted_symbols),
                "document_check": entry_check.for_audit(findings),
            },
        )

        return {
            "status": "success",
            "message": "Document ingested to Milvus, BM25, and Entity Knowledge Graph.",
            "doc_id": doc_id,
            "title": doc_input.title,
            "source": doc_input.source,
            "tenant_id": doc_input.tenant_id,
            "access_roles": doc_input.access_roles,
            "document_check": entry_check.for_answer(findings),
            "guardrail_flags": guardrail_flags,
            "pii_backend": pii_backend,
            "pii_redacted_count": pii_redacted_count,
            "pii_tags_redacted": pii_tags,
            "contextual_enrichment_enabled": doc_input.enable_contextual_enrichment,
            "contextualizer_backend": contextualizer_backend,
            "late_chunking_enabled": doc_input.enable_late_chunking,
            "code_symbols_extracted": extracted_symbols,
            "invalidated_cache_entries": invalidated_cache_entries,
            "chunking_strategy": doc_input.chunking_strategy,
            "chunks_total_generated": len(chunks),
            "chunks_indexed_new": added,
            "chunks_skipped_duplicate": skipped,
            "parent_windows_count": len(parent_ids),
            "ingestion_latency_ms": elapsed_ms,
            "corpus_stats": retrieval_engine.stats(),
        }

    def ingest_pdf(
        self,
        pdf_bytes: bytes,
        filename: str = "uploaded.pdf",
        title: str = "",
        tenant_id: str = "default",
        access_roles: List[str] | None = None,
        chunking_strategy: str = "parent_child",
        enable_late_chunking: bool = False,
        enable_contextual_enrichment: bool = False,
        apply_guardrails: bool = True,
        pii_policy: str | None = None,
        added_by: Sequence[str] = ("public",),
    ) -> dict:
        """#10 NVIDIA layout/table-aware PDF ingestion into the hybrid RAG corpus."""
        parsed = extract_structured_markdown_from_pdf(pdf_bytes=pdf_bytes, filename=filename)
        res = self.ingest(
            DocumentInput(
                content=parsed["markdown"],
                title=title or filename,
                source=f"pdf://{filename}",
                chunking_strategy=chunking_strategy,  # type: ignore[arg-type]
                tenant_id=tenant_id,
                access_roles=access_roles or ["public"],
                apply_guardrails=apply_guardrails,
                pii_policy=pii_policy,  # type: ignore[arg-type]
                enable_late_chunking=enable_late_chunking,
                enable_contextual_enrichment=enable_contextual_enrichment,
                metadata={
                    "pdf_page_count": parsed["page_count"],
                    "pdf_tables_detected": parsed["tables_detected"],
                    "pdf_parser_backend": parsed["parser_backend"],
                },
            ),
            added_by=added_by,
            pages=parsed["pages"],
        )
        return {
            **res,
            "pdf_page_count": parsed["page_count"],
            "pdf_tables_detected": parsed["tables_detected"],
            "pdf_parser_backend": parsed["parser_backend"],
        }

    def process_cdc_event(self, event: CDCEventRequest, added_by: Sequence[str] = ("public",)) -> dict:
        """Shopify/Notion-style incremental CDC handler: atomically supersedes or deletes by external_id."""
        if event.action == "upsert" and not (event.content or "").strip():
            raise ValueError("CDC upsert requires non-empty content.")  # before the current version is removed
        document = None
        # A source without version numbers sends none. Then the last event wins
        numbered = {"source_version": event.version} if "version" in event.model_fields_set else {}
        if event.action == "upsert":
            document = DocumentInput(
                content=event.content,
                title=event.title,
                source=event.source,
                chunking_strategy=event.chunking_strategy,
                tenant_id=event.tenant_id,
                access_roles=event.access_roles,
                version=event.version,
                enable_contextual_enrichment=event.enable_contextual_enrichment,
                metadata={**(event.metadata or {}), "external_id": event.external_id, **numbered},
            )
            entry_check.check(document)  # a refused version must not remove the good one
        superseded_doc_ids = retrieval_engine.find_doc_ids_by_external_id(
            external_id=event.external_id, tenant_id=event.tenant_id
        )
        newest = retrieval_engine.newest_version(superseded_doc_ids)
        if document and numbered and event.version < newest:
            audit_logger.log_event(
                event_type="cdc_outdated",
                actor_tenant=event.tenant_id,
                actor_roles=event.access_roles,
                doc_ids=superseded_doc_ids,
                summary=f"CDC upsert external_id='{event.external_id}' v{event.version} came after v{newest} and was left out",
                metadata={"external_id": event.external_id, "version": event.version, "newest_version": newest},
            )
            return {
                "status": "outdated",
                "action": "upsert",
                "external_id": event.external_id,
                "doc_id": superseded_doc_ids[0],
                "newest_version": newest,
                "superseded_doc_ids": [],
                "deleted_chunks": 0,
                "invalidated_cache_entries": 0,
                "corpus_stats": retrieval_engine.stats(),
            }
        deleted_chunks = 0
        invalidated_cache = 0
        changed_at = event.updated_at if event.updated_at is not None else time.time()
        keep = settings.document_history and event.action == "upsert"  # what the source deletes has no history
        for old_id in superseded_doc_ids:
            removed = remove_everywhere(old_id, keep_until=changed_at if keep else None)
            deleted_chunks += removed["chunks_deleted"]
            invalidated_cache += removed["cache_evicted"]

        if document is None:
            audit_logger.log_event(
                event_type="cdc_delete",
                actor_tenant=event.tenant_id,
                actor_roles=event.access_roles,
                doc_ids=superseded_doc_ids,
                summary=f"CDC delete for external_id='{event.external_id}' ({deleted_chunks} chunks removed)",
                metadata={"external_id": event.external_id, "deleted_chunks": deleted_chunks},
            )
            return {
                "status": "success",
                "action": "delete",
                "external_id": event.external_id,
                "superseded_doc_ids": superseded_doc_ids,
                "deleted_chunks": deleted_chunks,
                "invalidated_cache_entries": invalidated_cache,
                "corpus_stats": retrieval_engine.stats(),
            }

        ingest_res = self.ingest(document.model_copy(update={"updated_at": changed_at}), added_by=added_by)
        audit_logger.log_event(
            event_type="cdc_upsert",
            actor_tenant=event.tenant_id,
            actor_roles=event.access_roles,
            doc_ids=[ingest_res["doc_id"]] if ingest_res.get("doc_id") else [],
            summary=(
                f"CDC upsert external_id='{event.external_id}' v{event.version} "
                f"(superseded {len(superseded_doc_ids)} prior docs)"
            ),
            metadata={"external_id": event.external_id, "superseded_doc_ids": superseded_doc_ids},
        )
        return {
            **ingest_res,
            "action": "upsert",
            "external_id": event.external_id,
            "superseded_doc_ids": superseded_doc_ids,
            "deleted_chunks": deleted_chunks,
        }

    def ingest_sample_corpus(self, strategy: str = "parent_child") -> dict:
        """Loads the built-in sample enterprise documents for immediate testing and interviews."""
        t0 = time.perf_counter()
        total_new = 0
        total_skipped = 0
        ingested_titles = []
        for item in SAMPLE_ENTERPRISE_DOCUMENTS:
            res = self.ingest(
                DocumentInput(
                    content=item["content"],
                    title=item["title"],
                    source=item["source"],
                    access_roles=item.get("access_roles", ["public"]),  # type: ignore[arg-type]
                    chunking_strategy=strategy,  # type: ignore[arg-type]
                )
            )
            total_new += res["chunks_indexed_new"]
            total_skipped += res["chunks_skipped_duplicate"]
            ingested_titles.append(item["title"])

        return {
            "status": "success",
            "message": f"Loaded {len(ingested_titles)} enterprise sample documents.",
            "documents_loaded": ingested_titles,
            "chunks_indexed_new": total_new,
            "chunks_skipped_duplicate": total_skipped,
            "ingestion_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "corpus_stats": retrieval_engine.stats(),
        }


ingestion_pipeline = IngestionPipeline()
