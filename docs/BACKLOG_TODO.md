# Engineering Backlog & Open TODOs

> **Note:** Completed P0–P4 roadmap items are archived in [INDUSTRY_RAG_TODO.md](INDUSTRY_RAG_TODO.md) (which is CI-guarded to remain 100% checked off). Track new incremental improvements and open backlog items here.

---

## Semantic Cache & Retrieval Freshness

- [ ] **Selective Relevance-Based Semantic Cache Invalidation on New Document Ingestion**
  - **Problem:** Currently, `IngestionPipeline.ingest()` ([backend/app/ingestion/pipeline.py](../backend/app/ingestion/pipeline.py)) only calls `semantic_cache.invalidate_by_doc_id(doc_id)`. When a **brand-new** document is ingested (e.g., adding a new note or PDF after a query was already cached), its new `doc_id` is absent from all existing `SemanticCacheEntry.doc_ids`, so `invalidate_by_doc_id` evicts `0` entries and subsequent identical/paraphrased queries return stale cached answers (`Semantic Cache Hit: True`).
  - **Proposed Solution ([backend/app/retrieval/semantic_cache.py](../backend/app/retrieval/semantic_cache.py), [backend/app/ingestion/pipeline.py](../backend/app/ingestion/pipeline.py)):**
    1. Add `SemanticQueryCache.invalidate_for_new_document(tenant_id, access_roles, doc_vectors, doc_tokens, similarity_threshold=0.35)` that scans entries in matching `(tenant_id, overlapping roles)` scope and evicts an entry if:
       - `len(entry.doc_ids) == 0` (previously unanswered / negative cache result that a new doc may now answer), **or**
       - any chunk vector of the new document has cosine similarity `>= similarity_threshold` with `entry.query_vector`, **or**
       - key query content tokens overlap with the new document's content/title tokens.
    2. Invoke this method from `IngestionPipeline.ingest()` whenever `added > 0`, and return the count in `invalidated_cache_entries`.
    3. Add optional TTL (`ttl_sec`) on `SemanticCacheEntry` as a secondary freshness bound.
  - **Acceptance Criteria:**
    - Querying `"Describe jordan to me"` (cache miss -> cached), ingesting a new relevant document `"Trust me bro"`, and re-running `"Describe jordan to me"` triggers a cache miss (`cache_hit=False`) and includes the newly ingested document.
    - Unrelated cached queries (e.g., `"What triggers ERR_LEDGER_9042?"`) remain cached (`cache_hit=True`).
    - Verified by unit + integration tests in `backend/tests/test_staff_plus_features.py`.

---

## Multi-Agent Observability Parity

- [ ] **Surface 8-Stage Retrieval Funnel & Tri-Modal RRF Breakdown in Multi-Agent Subagents UI**
  - **Problem:** `POST /agent/orchestrate` (`backend/app/agent/subagents.py`) and `run_multi_agent_supervisor_ui()` (`frontend/app.py`) display subagent summaries and the supervisor waterfall, omitting the 8-stage retrieval funnel and per-chunk RRF `(D / S / G)` explainability table shown in `Stream Live (SSE)`.
  - **Proposed Solution:** Attach `retrieval_funnel` and `retrieved_chunks` from `retrieval_specialist` onto `OrchestrateResponse` and render them in Tab 2's telemetry panel.

---

## Fine-Tuning Experiments

- [ ] **Test the fine-tuning techniques listed in [FINE_TUNING_TODO.md](FINE_TUNING_TODO.md)** (weight-update methods, training objectives and common claims, all on one shared task). The first stage is done, and no tuned model was adopted.
