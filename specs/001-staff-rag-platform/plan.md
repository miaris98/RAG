# Technical Architecture Plan & Module Blueprint

> **Spec-Kit Artifact:** `specs/001-staff-rag-platform/plan.md`
> **Companion Graphs:** Interactive AST knowledge graph in `graphify-out/graph.html` (`1,380` nodes, `2,554` edges, `103` communities).

---

## 1. End-to-End System Architecture

```mermaid
flowchart TB
    subgraph Clients["Clients & Peer Agents"]
        UI["Gradio 4-Tab Studio (:7860)"]
        MCP["MCP Clients (backend/mcp_server.py)"]
        A2A["Google A2A Peer Agents (/.well-known/agent.json, POST /a2a)"]
    end

    subgraph Gateway["FastAPI Microservices Gateway (:8000)"]
        MW["APIGatewayMiddleware\n(Rate Limit 429, X-Request-Id,\nX-Release-Track, Security Headers)"]
        ZT["ZeroTrustTokenAuthority\n(HS256 <=300s JWT + jti Replay Cache)"]
        DISC["ServiceRegistry\n(TTL Heartbeats & Stale Eviction)"]
        OPS["Progressive Delivery & Chaos\n(/ops/feature-flags, /ops/chaos)"]
    end

    subgraph Orchestration["Agentic & Multi-Agent Orchestration"]
        LG["Cyclic LangGraph StateGraph\n(Router -> Retrieve -> CRAG -> Web -> Synth -> Self-RAG)"]
        SUP["SupervisorOrchestrator\n(Parallel Specialist Subagents)"]
        STRUCT["Structured Taxonomy Engine\n(DoorDash Inverted RAG / Ramp JSON)"]
    end

    subgraph Retrieval["Tri-Modal Hybrid Retrieval & Caching"]
        CACHE["Semantic Cache + Labeled Sidecar\n+ Shared-Prefix KV Cache"]
        HYB["HybridRetrievalEngine\n(Pre-Filtered RBAC + Tenant Shards\n-> Dense + BM25 + Entity Graph\n-> RRF k=60 + Freshness/Version\n-> Cross-Encoder + Lost-in-Middle)"]
        SAGA["Ingestion & GDPR Sagas\n(Compensating Rollbacks + CQRS Read Model)"]
    end

    subgraph DataPlane["Owned Datastores & External Dependencies"]
        MIL["Milvus / Local Dense Vectors\n[Bulkhead: milvus_vector]"]
        SQL["SQLite OpsBot DB (Read-Only)\n[Bulkhead: sql_opsbot]"]
        OLL["Ollama Local LLM\n[Bulkhead: ollama_llm + Breaker]"]
        WEB["DuckDuckGo Search\n[Bulkhead: web_search + Breaker]"]
        RMQ["RabbitMQ Async Workers\n(with Thread Fallback)"]
    end

    subgraph Governance["Observability, Evaluation & Compliance"]
        AUD["SHA-256 Audit Ledger\n(PII + Secret Auto-Redaction)"]
        TR["Langfuse-Compatible TraceCollector\n(Hierarchical Span Waterfalls)"]
        PROM["Prometheus (:9091) -> Grafana (:3000, 11 Panels), 1 Alert"]
        EVAL["5-Mode IR Ablation & LLM-as-a-Judge"]
    end

    Clients --> MW --> ZT
    MW --> LG & SUP & STRUCT & SAGA & OPS & DISC
    LG & SUP & STRUCT --> CACHE --> HYB
    HYB --> MIL
    LG & SUP --> OLL & WEB & SQL
    SAGA --> HYB & AUD
    Gateway --> RMQ
    Gateway --> AUD & TR & PROM & EVAL
```

---

## 2. Cyclic LangGraph CRAG + Self-RAG Execution Flow

```mermaid
stateDiagram-v2
    [*] --> analyze_and_expand_query
    analyze_and_expand_query --> retrieve_and_rerank : Guardrails + Coreference + Adaptive Route
    retrieve_and_rerank --> grade_retrieval_crag : 8-Stage Funnel + Lost-in-the-Middle
    grade_retrieval_crag --> external_web_search : insufficient, or ambiguous (prob < 0.40) & web allowed
    grade_retrieval_crag --> synthesize_cited_answer : sufficient (prob >= 0.40), or ambiguous & web not allowed
    external_web_search --> synthesize_cited_answer : Bulkhead + Retry + Breaker + Chaos
    synthesize_cited_answer --> verify_faithfulness_self_rag : Prefix Cache + SQL OpsBot + Ollama/Extractive
    verify_faithfulness_self_rag --> analyze_and_expand_query : low faithfulness & retries < max_retries
    verify_faithfulness_self_rag --> [*] : grounded / revised / max_retries reached
```

---

## 3. Complete Repository Module Blueprint

### Backend Application Packages (`backend/app/`) — All 15 Packages

| Package | Modules | Responsibility |
| :--- | :--- | :--- |
| `backend/app/a2a/` | `server.py` | Google A2A Agent Card (`/.well-known/agent.json`), JSON-RPC 2.0 (`tasks/send`, `tasks/get`, `tasks/cancel`), SSE (`tasks/sendSubscribe`), and Anti-Confused-Deputy `PEER_AGENT_ROLE_CEILINGS`. |
| `backend/app/agent/` | `graph.py`, `nodes.py`, `state.py`, `sql_tool.py`, `structured.py`, `subagents.py`, `tool_agent.py`, `context.py`, `ask_back.py`, `origin.py`, `user_memory.py`, `tools.py`, `operations.py`, `mcp_client.py`, `sessions.py`, `web_tool.py` | Tool-calling LangGraph agent with limits, saved sessions and human approval of every change (`tool_agent.py`). Cyclic LangGraph CRAG/Self-RAG pipeline (wired to bulkheads, retries & chaos), Agoda read-only SQLite OpsBot, DoorDash/Ramp structured taxonomy classifier, and 4-specialist parallel `SupervisorOrchestrator`. |
| `backend/app/data/` | `saga.py`, `cqrs.py`, `erasure.py`, `kept_texts.py` | One `erase_document` for the API, MCP and the agent. `SagaOrchestrator` and `execute_ingestion_saga` with reverse compensating transactions, `CQRSReadProjection` O(1) read snapshots, and `DATABASE_PER_SERVICE_BOUNDARIES`. |
| `backend/app/evaluation/` | `dataset.py`, `experiment.py`, `scoring.py`, `llm_judge.py`, `labelling.py`, `last_step.py`, `reranker_ways.py`, `report.py`, `failures.py`, `selective.py`, `number_accuracy.py`, `agent_path.py`, `vector_size.py`, `fusion_weights.py`, `load.py`, `few_labels.py`, `grader_report.py`, `stability.py`, `sentence_study.py`, `disagreement_study.py`, `model_choice.py`, `study_models.py`, `document_faults.py`, `move_study.py`, `waiting.py`, `reliability.py`, `claims.py`, `useless_passages.py`, `synthetic.py`, `judge_bias.py`, `cascade.py`, `attack_study.py`, `parts_study.py`, `unclear_study.py`, `candidates.py`, `benchmark.py`, `metrics.py`, `judge.py` | NIST question set, comparison of two versions, LLM judge and human labels, test questions from bad ratings. Studies on saved runs: why answers fail, when to refuse, the way of the agent, smaller vectors, learned weights, load. Older smoke test: golden QA 5-mode IR ablation suite (`HitRate@K`, `MRR@K`, `NDCG@K`, `ContextPrecision@K`) and `RAGJudgeEvaluator` (Faithfulness, Relevance, Dropbox filename/citation hallucination audit, 4 examples written in code). |
| `backend/app/experiments/` | `plans.py`, `store.py`, `assignment.py`, `statistics.py`, `analysis.py`, `simulation.py`, `paired.py` | A/B tests: written plans that cannot change after the start, fixed assignment of each user, visits and outcomes in SQLite, confidence intervals, wider ones for plans that allow early looks, sample ratio check. Simulated traffic with a known effect, to check the statistics and to show the limits of causal analysis. |
| `backend/app/gateway/` | `discovery.py`, `middleware.py` | Dynamic `ServiceRegistry` (TTL heartbeats & stale-instance eviction) and `APIGatewayMiddleware` (per-client sliding-window `429 Retry-After` rate limiting, `X-Request-Id`, `X-Release-Track`, security headers). |
| `backend/app/guardrails/` | `security.py`, `output_links.py`, `canary.py`, `spotlight.py`, `open_parts.py`, `number_check.py`, `sentence_check.py`, `disagreement.py`, `audit.py` | Links and images in answers that could carry data away. Hidden marks that show a leak. OWASP LLM01/LLM02 PII & prompt-injection sanitizer plus `TamperEvidentAuditLogger` (SHA-256 hash chain with automatic PII and managed-secret redaction). |
| `backend/app/ingestion/` | `chunking.py`, `pdf_parser.py`, `quality.py`, `entry_check.py`, `pipeline.py` | Rules that look for faults and near duplicates before a document enters. Structure-aware Parent-Child chunking (tables, fenced code, Python AST + polyglot symbols, Anthropic contextual prefix, optional Ollama contextualizer), NVIDIA layout/table PDF parser, SHA-256 deduplication, and CDC upsert/delete orchestration. |
| `backend/app/memory/` | `conversation.py` | Session-scoped multi-turn conversational history and deterministic pronoun coreference resolution (`it`, `that`, `they` -> prior subject). |
| `backend/app/prompts/` | `__init__.py`, `versions.json`, one text file per version | Every instruction for a language model. A used version never changes, and each trace and run names it. |
| `backend/app/observability/` | `service_goals.py`, `otel.py`, `cost.py`, `metrics.py`, `writing.py`, `tracing.py`, `feedback.py`, `quality.py` | `quality.py` watches drift of the questions and of the retrieval scores, refusals, tokens and a judged sample of the answers. Rolling `p50`/`p95`/`p99` latency & Prometheus exposition (including feedback, prefix cache & bulkhead gauges), `CircuitBreaker`, Langfuse-compatible `TraceCollector` with hierarchical ASCII span waterfalls, and Zendesk-style `FeedbackStore`. |
| `backend/app/resilience/` | `patterns.py`, `time_budget.py`, `progressive_delivery.py`, `chaos.py` | `retry_with_backoff` (exponential backoff + jitter), `TimeBudget` (gives up a slow step, so that the answer comes in time), `BulkheadPool` / `BulkheadRegistry`, `evaluate_degradation_level` (`L0–L3`), `FeatureFlagManager` (deterministic Canary `%` & Blue-Green track), and gated `ChaosController`. |
| `backend/app/retrieval/` | `embeddings.py`, `entity_graph.py`, `explain.py`, `history.py`, `hybrid.py`, `labeled_queries.py`, `milvus_copy.py`, `model_move.py`, `onnx_reranker.py`, `poisoning.py`, `postprocessor.py`, `prefix_cache.py`, `reranker.py`, `semantic_cache.py`, `semantic_ids.py`, `spelling.py` | Thread-safe `ModelRegistry`, 1-hop Entity Knowledge Graph, Tri-Modal `HybridRetrievalEngine` (Pre-Filtered RBAC, Airbnb tenant shards, Spotify 4-level Semantic IDs, Perplexity Late Chunking, RRF `k=60`, freshness/version boost), calibrated Cross-Encoder, Lost-in-the-Middle postprocessor, Semantic/Labeled/Shared-Prefix caches. |
| `backend/app/security/` | `access.py`, `zero_trust.py` | `access.py` decides who may call each HTTP endpoint and limits a request to the rights of its token. `zero_trust.py`: Pure-stdlib HS256 `ZeroTrustTokenAuthority` (`ttl_sec <= 300s`, or 12 hours for MCP clients, `iss`/`aud`/`exp` validation, `jti` replay cache) and least-privilege `SecretsProvider` with per-service allow-lists and `redact_secrets()`. |
| `backend/app/worker/` | `consumer.py` | RabbitMQ async query (`rag_jobs`) and ingestion (`rag_ingestion_jobs`) workers with automatic local thread-pool fallback when RabbitMQ is offline. |
| `backend/app/` (root modules) | `config.py`, `models.py`, `supply_chain.py`, `model_versions.json` | Fixed model versions and the bill of materials. Environment-backed `RAGSettings` and all 21 typed Pydantic v2 request/response/trace data contracts. |

### Top-Level Platform Directories

| Path | Purpose |
| :--- | :--- |
| `backend/main.py` | FastAPI gateway exposing 52 HTTP/SSE/JSON-RPC endpoints and mounting `APIGatewayMiddleware`. |
| `backend/mcp_server.py` | MCP server with the official Python SDK, over stdio and as `/mcp` in the API. Five tools, identity only from the connection, confirmation before every change. `app/agent/operations.py` holds what the tools do, shared with the agent. |
| `backend/debug.py` | CLI diagnostic runner for local corpus seeding, retrieval inspection, and 5-mode ablation benchmarks. |
| `backend/tests/` | Automated TDD, Security/OWASP, IR Ablation, Subagents, Google A2A, Microservices, Release Polish & Spec-Kit integrity test suite. |
| `frontend/app.py` | 4-Tab Gradio Studio (Ingestion/PDF/CDC, SSE & Multi-Agent Query Studio, 5-Mode Eval & Judge, Compliance Audit & P4 Microservices Ops). |
| `deploy/mesh/` | Istio `STRICT` mTLS `PeerAuthentication` and `DestinationRule` retry/outlier-detection traffic manifests. |
| `deploy/k8s/` | Immutable Kubernetes `Deployment` (`readOnlyRootFilesystem`, `runAsNonRoot`, digest-pinned), `Service`, `HPA`, `PDB`, and zero-trust `NetworkPolicy`. |
| `deploy/terraform/` | Immutable Terraform IaC skeleton managing cluster namespace, release-track ConfigMap, and digest pinning. |
| `observability/` | Prometheus scrape config (`prometheus.yml`), one alert rule for drift (`alerts.yml`) with its Prometheus test (`alerts.test.yml`), and pre-provisioned Grafana datasource & 15-panel dashboard (`rag_observability.json`). |
| `scripts/docker_stack_smoke_test.py` | Full-stack live integration smoke test verifying all 7 Docker Compose service endpoints end-to-end. |
| `.github/workflows/edd.yml` | GitHub Actions Eval-Driven Development gate running a key scan, syntax checks, the full pytest suite, the test of the alert rule in Prometheus, the retrieval gate on NIST documents, and the 5-mode smoke test. |
| `scripts/experiment.py` | Command line for A/B tests: the needed number of users, the plans, the report, the simulations and the paired comparison of saved runs. |
| `evals/` and `scripts/evaluate.py` | Evaluation set, versions, saved runs and reports, and the command that compares two versions. |
