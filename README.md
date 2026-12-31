# Staff+ / Principal RAG Engineering Platform — Interview Showcase & Live Demo Guide

An interview-ready, production-grade **Retrieval-Augmented Generation (RAG)** microservices platform orchestrated with **Docker Compose**, **FastAPI**, **Milvus**, **RabbitMQ**, **LangGraph**, **Ollama**, **Gradio**, **Prometheus**, **Grafana**, and **Langfuse-compatible Distributed Tracing**.

> **Spec-Kit Architecture & Companion Docs:**
> - [**Engineering Constitution (`.specify/memory/constitution.md`)**](.specify/memory/constitution.md) — 9 non-negotiable architectural & security invariants enforced by CI.
> - [**System Specification (`specs/001-staff-rag-platform/spec.md`)**](specs/001-staff-rag-platform/spec.md) — Personas, user journeys, `FR-001`–`FR-026`, and SLOs.
> - [**Architecture Plan & Module Blueprint (`specs/001-staff-rag-platform/plan.md`)**](specs/001-staff-rag-platform/plan.md) — Mermaid diagrams & complete 14-package codebase catalog.
> - [**Data Model, Sagas & CQRS (`specs/001-staff-rag-platform/data-model.md`)**](specs/001-staff-rag-platform/data-model.md) — 23 Pydantic schemas, DB-per-Service boundaries & audit ledger format.
> - [**API, MCP, Google A2A & Prometheus Contracts (`specs/001-staff-rag-platform/contracts/api-and-protocols.md`)**](specs/001-staff-rag-platform/contracts/api-and-protocols.md) — Zero-drift reference for all 48 endpoints, 5 MCP tools & 4 A2A skills.
> - [**Operations, Chaos & Security Runbook (`specs/001-staff-rag-platform/operations-runbook.md`)**](specs/001-staff-rag-platform/operations-runbook.md) — Deployment, Grafana, Canary/Blue-Green, Chaos game-days & GDPR SOPs.
> - [**Staff RAG Interview Guide (`docs/INTERVIEW_GUIDE.md`)**](docs/INTERVIEW_GUIDE.md) — Why the platform is designed this way, its trade-offs, its known gaps, and what has been measured.
> - [**Interview Q&A by Phase (`docs/INTERVIEW_QA_BY_PHASE.md`)**](docs/INTERVIEW_QA_BY_PHASE.md) — Questions with answers and evidence for each finished upgrade phase.
> - [**Measured Baseline (`docs/BASELINE.md`)**](docs/BASELINE.md) — Test and retrieval results before the upgrade, and why the old benchmark is too easy.
> - [**50-Company RAG Tech Blog Study (`docs/INDUSTRY_RAG_TODO.md`)**](docs/INDUSTRY_RAG_TODO.md) — Production patterns from Google, Netflix, Anthropic, Uber, DoorDash, Bloomberg, Capital One, and more.

---

## 60-Second Interview Elevator Pitch

> *"Instead of a naive dense-only prototype, I built a modular, 100% local **Production RAG Platform** with **Pre-Filtered Multi-Tenant RBAC**, **Table-, Fenced-Code & AST-Symbol-Aware Parent-Child Chunking** with SHA-256 deduplication, **Anthropic Contextual Enrichment**, **Shopify/Notion CDC Incremental Upserts**, and a **Tri-Modal Hybrid Retrieval Engine** (Milvus Dense + BM25 + 1-hop Entity Knowledge Graph fused via **Reciprocal Rank Fusion**, followed by **Cross-Encoder Reranking** and **Lost-in-the-Middle** U-shaped reordering). Orchestration runs on a **cyclic LangGraph StateGraph** implementing **Adaptive Query Routing**, **Corrective RAG (CRAG)** gating, **Self-RAG** faithfulness verification with **structured `[Doc i]` inline citations**, and **DoorDash Inverted RAG / Ramp Rule-Grounded Structured JSON Classification**. The system includes **PII & Prompt Injection Guardrails**, **GDPR Article 17 surgical erasure**, a **tamper-evident SHA-256 hash-chained audit ledger**, **Zendesk-style user feedback telemetry**, **hierarchical distributed span waterfalls**, **Prometheus/Grafana**, **P2.1 LLM-as-a-Judge**, **NVIDIA PDF Table Extraction**, **Spotify Semantic IDs**, **Airbnb Tenant Shard Routing**, **LinkedIn Shared-Prefix KV Caching**, **Instacart Cache Pre-Warming**, **Agoda OpsBot Read-Only SQL Live Inventory**, **Parallel Specialist Subagents (`POST /agent/orchestrate`)**, **Google A2A Protocol (`/.well-known/agent.json`, `POST /a2a`) with Anti-Confused-Deputy RBAC**, **Resilient Microservices Patterns** (Retries+Jitter, Bulkheads, Graceful Degradation L0–L3, Dynamic Service Discovery, API Gateway Rate Limiting, Istio mTLS Mesh, Saga Compensating Rollbacks, CQRS Read Projections, Zero Trust Short-Lived Service JWTs, Immutable K8s/Terraform IaC, Canary/Blue-Green Feature Flags & Gated Chaos Engineering), and an automated **TDD & 5-mode IR Ablation suite**."*

```mermaid
flowchart LR
    UI["Gradio 4-Tab Studio\n(:7860)"] --> API["FastAPI Gateway\n(:8000)"]
    API --> Guard["Guardrails\n(PII + Injection)"]
    API --> Cache["Semantic Cache\n& Labeled Sidecar"]
    API --> Graph["Cyclic LangGraph\n(Router -> CRAG -> Self-RAG)"]
    Graph --> Ret["Tri-Modal Retrieval\n(Milvus + BM25 + Entity Graph\n-> RRF -> Cross-Encoder)"]
    API --> Audit["SHA-256 Audit Ledger\n& GDPR Art. 17 Erasure"]
    Cache --> Redis[("Redis\n(what all processes share)")]
    Audit --> Redis
    API --> Obs["Distributed Traces\n(Langfuse) & /metrics/prometheus"]
    Obs --> Prom["Prometheus (:9091)"] --> Graf["Grafana (:3000)"]
```

## Known Gaps

Found by a code review in December 2026 and not fixed yet. Where another section of this README says otherwise, this list is correct.

- **By default, every API process holds all passages in its memory,** and only the search by meaning runs in Milvus. So the memory of one process limits the size of the corpus. With `PASSAGES_IN=milvus`, the process holds no passages, and any number of processes finds the same. But that way has no entity graph, no correction of typing errors, no questions about an earlier date and no move to another embedding model. It found 0.719 of the evidence instead of 0.740, so it misses the goal that was set before ([measured](evals/reports/shared-search-dev.md)).
- **One API process takes about 4 searches per second** on a laptop, if each answer must come within 2 seconds ([measured](evals/reports/load-test.md)). At 6 per second only 35 % are in time. Several processes work with `PASSAGES_IN=milvus` and `REDIS_URL`. That they also take more searches is not measured yet ([specification 003](specs/003-scale-out/spec.md)).
- **Several processes do not share everything.** Each one has its own drift windows, feature flags, chaos tests, list of services, circuit breakers, list of near duplicates, and number of questions that may use the language model at the same time. Agent sessions and A/B tests are in SQLite files, so all processes must run on one computer. If a process dies, its running jobs stay "processing" for ever.
- **Without Redis, a restart loses the audit log,** the jobs, the conversations and the list of used tokens. That is the case if you start the app without Docker and set no `REDIS_URL`. With Redis they stay, but the audit log always keeps only the newest 2,000 events. Whoever can write into Redis can also compute the whole chain again.
- **Questions in everyday words find much less.** For 572 generated questions of this kind, the first searches found 0.56 of the evidence, and 0.90 for questions in the words of the documents ([measured](evals/reports/last-step.md)).
- **Erasing has limits.** It covers every store of the app and the copy in Milvus. If Milvus is down, it is done as soon as Milvus is back. If Redis goes away in the middle, the rest follows when it is back. Milvus removes the bytes from its files only later. Backups, logs of other programs and what was already sent to Langfuse are not covered. The audit log keeps the title.
- **Milvus does not hold every document.** One that was added while Milvus was down is stored later, but it is lost if the app restarts before that. A passage with a title, source or section over 1,024 bytes, or with a comma in the name of a role, is only in memory. With `PASSAGES_IN=milvus`, the app refuses such documents, and it takes no new ones while Milvus is down.
- **There is no login for people.** The API takes tenant and roles only from a signed token, but whoever holds the signing key can sign any role. The web UI signs for whoever opens it, so it and all containers are open to your own computer only.
- **The audit log does not say who added a document.** It holds the tenant and the roles of the document, but not the name in the token. For erasures it holds the name.
- **MCP has no login page.** You make its tokens with a command. A token cannot be withdrawn before it expires, except by changing the signing key, which ends all tokens.
- **An MCP client can answer the confirmation by itself.** The server asks before it adds or erases a document, but it cannot check that a person clicked. Give write roles only to clients that you trust.
- **The pipeline does not notice that a question needs the documents and the web.** If the documents look good enough, it does not search the web, so half of the answer is missing. The agent can use both.
- **The agent depends on the wording.** It answered 21 of 26 questions right every time when they were repeated in the same words. With typing errors or other small changes it was only 11 ([measured](evals/reports/agent-reliability.md)).
- **The app uses no fine-tuned model.** A grader and a reranker were trained with QLoRA and LoRA, but neither earned its place ([results](docs/BASELINE.md#phase-4-fine-tuning-with-lora-and-qlora)).
- **CI does not test the real embedding and reranking models, or any language model.** Its retrieval gate uses real documents and questions, but simple built-in substitutes for the models. It catches broken code, not a worse model.
- **No real user has taken part in an A/B test yet.** The method is checked with simulated traffic only. In the web UI, one browser counts as one user, so a person with two browsers counts twice. One test can run at a time.
- **Drift is measured only after 400 questions,** and a small change is missed. Each API process counts for itself, and after a restart it needs 200 new questions.
- **Alerts reach you only if you set an address** (`ALERT_URL`). If Grafana itself or the whole computer is down, no message comes.
- **The privacy filter is no guarantee.** It misses some passwords and user names. It also shows an IP address like 5.6.7.8 if nothing near it says that it is one, because it looks like a section number. And it is slow: about 1 second for each 1,000 characters on a laptop processor.
- **Somebody who may add documents can still mislead the app.** Many copies of one text no longer fill the search result. But one well-written false document, or many reworded ones, still get in ([measured](docs/BASELINE.md#poisoned-documents)).
- **Two small traces of other tenants are visible.** The keyword search weighs words by how rare they are in all documents, also in those that the caller may not read. With `PASSAGES_IN=milvus`, erased passages count too, until Milvus cleans up. And `/retrieve` shows how many passages all tenants have together. Neither shows any text.
- **Two sources with the same title and text share one document.** If `/ingest/cdc` gets both and one source deletes its page, the text is gone for the other one too.
- **Earlier versions of documents are only in the memory.** With `DOCUMENT_HISTORY=true`, a question can ask for an earlier date, but after a restart the old versions are gone. Only `/ingest/cdc` makes them, and there is no limit on how many are kept.
- **Erasing a person has limits too.** The audit log keeps who approved or erased something, and the documents that the person added stay. Tasks of agents without a token stay too, because these agents share one name. Questions in the traces and in the answer cache stay as well, because they do not say who asked. Agent sessions that an older version of the app saved do not know their user.
- **Hidden marks are a tripwire and not a wall.** With `CANARY_MARKS=true`, an answer that copies the instructions or a restricted document is stopped. A summary or half a mark gets through. They are off by default, because their effect on normal answers is not measured.
- **Questions with "not" follow a rule that is not consistent.** It lowers the score of a passage after the decision whether it is relevant, so a passage just below the threshold can stay in the prompt ([measured](docs/BASELINE.md#measured-ai-engineering-wave-2)).
- **A move to another embedding model works for one running app.** Several processes that share one Milvus would switch at different times, and the others need a restart.
- **The containers have no fixed version hash,** and neither do the GitHub actions. The models and the packages that the app names itself are fixed ([list](docs/bill-of-materials.cdx.json)). The packages for fine-tuning are not in the list.
- **Costs are only as good as your price list.** Local models count as free, although power and hardware are not. Without a price, or if a call broke off, the cost is shown as unknown. Only the calls that write the answer count, not the judge.
- **Your own Milvus server needs version 2.5 or newer and one setting.** Older versions have no keyword search, so the app cannot make its collection there. Only 3.0.8 was tested. Without `queryNode.segcore.interimIndex.enableIndex: false`, Milvus overlooks a part of the new passages until their final index is ready. `docker-compose.yml` sets it. In Milvus 2.3 the name was `queryNode.segcore.growing.enableIndex`, and Milvus does not complain about a wrong name ([measured](evals/reports/milvus-versions.md)).
- **The passwords in `docker-compose.yml` are public defaults** (Grafana, RabbitMQ, MinIO). They are only acceptable because the ports are open to your own computer only.

---

## Quick Links & Service URLs

| Interface / Endpoint | Local `.venv` URL | Docker Compose URL | Purpose in Demo / Interview |
| :--- | :--- | :--- | :--- |
| **Gradio 4-Tab Studio** | [http://127.0.0.1:7860](http://127.0.0.1:7860) | [http://localhost:7860](http://localhost:7860) | Main interactive UI (Ingestion, SSE Query, Ablations, Audit Center) |
| **FastAPI Swagger UI** | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) | [http://localhost:8000/docs](http://localhost:8000/docs) | Interactive OpenAPI schema (`/ingest/cdc`, `/query-structured`, `/feedback`, GDPR erase) |
| **MCP server** | `http://127.0.0.1:8000/mcp` | `http://localhost:8000/mcp` | Tools for other AI clients, needs a [token](#connect-an-mcp-client-optional) |
| **User Feedback KPIs** | [http://127.0.0.1:8000/feedback](http://127.0.0.1:8000/feedback) | [http://localhost:8000/feedback](http://localhost:8000/feedback) | Thumbs up and down, the share of thumbs up (empty until the first rating) and recent ratings |
| **Shards & Semantic Clusters** | [http://127.0.0.1:8000/corpus/shards-and-clusters](http://127.0.0.1:8000/corpus/shards-and-clusters) | [http://localhost:8000/corpus/shards-and-clusters](http://localhost:8000/corpus/shards-and-clusters) | Airbnb tenant partition shards & Spotify `sem.*` clusters |
| **Cache Stats** | [http://127.0.0.1:8000/cache/stats](http://127.0.0.1:8000/cache/stats) | [http://localhost:8000/cache/stats](http://localhost:8000/cache/stats) | How often the cache for answers was used (prepare answers with `POST /cache/prewarm`) |
| **Live SQL OpsBot Inventory** | [http://127.0.0.1:8000/inventory/sql-status](http://127.0.0.1:8000/inventory/sql-status) | [http://localhost:8000/inventory/sql-status](http://localhost:8000/inventory/sql-status) | Agoda read-only SQLite service/incident DB (`POST /inventory/sql-query`) |
| **Specialist Subagents** | [http://127.0.0.1:8000/agent/subagents](http://127.0.0.1:8000/agent/subagents) | [http://localhost:8000/agent/subagents](http://localhost:8000/agent/subagents) | Registered least-privilege specialists (`POST /agent/orchestrate`) |
| **Google A2A Agent Card** | [http://127.0.0.1:8000/.well-known/agent.json](http://127.0.0.1:8000/.well-known/agent.json) | [http://localhost:8000/.well-known/agent.json](http://localhost:8000/.well-known/agent.json) | A2A discovery card + JSON-RPC 2.0 / SSE server (`POST /a2a`) |
| **Resilience & Bulkheads** | [http://127.0.0.1:8000/health/resilience](http://127.0.0.1:8000/health/resilience) | [http://localhost:8000/health/resilience](http://localhost:8000/health/resilience) | Graceful Degradation Tier (`L0`–`L3`), Bulkheads & Retry telemetry |
| **Service Discovery** | [http://127.0.0.1:8000/discovery/services](http://127.0.0.1:8000/discovery/services) | [http://localhost:8000/discovery/services](http://localhost:8000/discovery/services) | Dynamic Service Registry (`POST /discovery/register`, TTL heartbeats) |
| **CQRS & Saga Boundaries** | [http://127.0.0.1:8000/cqrs/read-model](http://127.0.0.1:8000/cqrs/read-model) | [http://localhost:8000/cqrs/read-model](http://localhost:8000/cqrs/read-model) | Lock-free CQRS projection, `POST /saga/ingest`, `GET /data/boundaries` |
| **Zero Trust Service JWTs** | [http://127.0.0.1:8000/security/token](http://127.0.0.1:8000/security/token) | [http://localhost:8000/security/token](http://localhost:8000/security/token) | Short-lived HS256 JWT issuance (`POST /security/verify`, `jti` replay cache) |
| **Canary Flags & Chaos Ops** | [http://127.0.0.1:8000/ops/feature-flags](http://127.0.0.1:8000/ops/feature-flags) | [http://localhost:8000/ops/feature-flags](http://localhost:8000/ops/feature-flags) | Canary `%` rollouts, `X-Release-Track` Blue-Green & `GET/POST /ops/chaos` |
| **Distributed Traces JSON** | [http://127.0.0.1:8000/traces](http://127.0.0.1:8000/traces) | [http://localhost:8000/traces](http://localhost:8000/traces) | Langfuse-compatible parent-child spans & waterfall timings |
| **Compliance Audit Dossier** | [http://127.0.0.1:8000/compliance/audit-report](http://127.0.0.1:8000/compliance/audit-report) | [http://localhost:8000/compliance/audit-report](http://localhost:8000/compliance/audit-report) | Full JSON + Markdown system audit report |
| **SHA-256 Audit Ledger** | [http://127.0.0.1:8000/audit-logs](http://127.0.0.1:8000/audit-logs) | [http://localhost:8000/audit-logs](http://localhost:8000/audit-logs) | Tamper-evident hash-chained event history (`chain_valid: true`) |
| **Prometheus Metrics** | [http://127.0.0.1:8000/metrics/prometheus](http://127.0.0.1:8000/metrics/prometheus) | [http://localhost:8000/metrics/prometheus](http://localhost:8000/metrics/prometheus) | Raw Prometheus exposition (`p50`/`p95`/`p99`, cache, guardrails) |
| **Grafana Dashboard** | _Docker only_ | [http://localhost:3000](http://localhost:3000) | Pre-provisioned `Staff+ RAG Observability` dashboard (`admin`/`admin`) |
| **Prometheus UI** | _Docker only_ | [http://localhost:9091](http://localhost:9091) | Live metric scraper targets, PromQL explorer & the alerts (`/alerts`) |
| **Milvus Attu UI** | _Docker only_ | [http://localhost:9090](http://localhost:9090) | Inspect Milvus vector collections & entities. The first visit asks you to create an account |
| **RabbitMQ Management** | _Docker only_ | [http://localhost:15672](http://localhost:15672) | Inspect `rag_jobs` async queues (`guest`/`guest`) |
| **MinIO Console** | _Docker only_ | [http://localhost:9001](http://localhost:9001) | Inspect Milvus object storage buckets (`minioadmin`/`minioadmin`) |
| **Codebase Knowledge Graph** | [graphify-out/graph.html](graphify-out/graph.html) | — | Interactive `graphify` architecture map (`1,380` nodes, `2,554` edges) |

**Links that need a token:** feedback, shards, traces, the audit report and the audit log show data of other people, so a browser gets a `401` there. The fourth tab of the web UI shows most of it. In a terminal, make a token for one request (it works once and for 5 minutes):

```powershell
$token = .\.venv312\Scripts\python.exe scripts\mcp_token.py --subject me --roles admin --for api
Invoke-RestMethod http://127.0.0.1:8000/audit-logs -Headers @{ "X-Service-Token" = $token }
```

---

## Step 1: Start the Platform

### Option A — Fast Local Mode (Recommended for Live Coding / Interviews)
Open a terminal in the folder of this repository. All commands in this README start there. Create the Python 3.12 environment once (needs [uv](https://docs.astral.sh/uv/)):
```powershell
uv venv .venv312 --python 3.12
uv pip install --python .venv312\Scripts\python.exe -r backend\requirements.txt -r frontend\requirements.txt
```

Then use **two terminals**:

**Terminal 1 — FastAPI Backend (`:8000`):**
```powershell
cd backend
..\.venv312\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Gradio 4-Tab Studio (`:7860`):**
```powershell
cd frontend
$env:BACKEND_URL = "http://127.0.0.1:8000"
..\.venv312\Scripts\python.exe app.py
```

### Option B — Full Docker Compose Stack (Includes Milvus, RabbitMQ, Ollama, Prometheus, Grafana, MinIO, Attu)
Make sure **Docker Desktop** is running, then start all 11 containers:
```powershell
docker-compose up -d --build
```
Check container status and pull the local LLM model (optional, for full Ollama prose):
```powershell
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
docker exec -it ollama ollama pull llama3.1
.\.venv312\Scripts\python.exe scripts\docker_stack_smoke_test.py
```
**Coming from an older version of this app?** Milvus 3 starts empty, because it cannot open the files of 2.3. `scripts/move_milvus.py` copies all passages with their vectors and rights, and its first lines say how. Do that before you start the app. The old volumes stay until you delete them. Do delete them, because they also hold the documents that are erased later.

To view logs or stop the stack:
```powershell
docker-compose logs -f fastapi-backend
docker-compose down
```

### API Keys (Optional)
The default setup runs local models and needs no key. For a hosted model, Langfuse or another tool for traces (`OTEL_EXPORTER_OTLP_ENDPOINT`), copy `.env.example` to `.env` and fill in only what you need. Git ignores `.env`. Docker Compose reads it by itself. In fast local mode, add `--env-file ..\.env` to the `uvicorn` command.

Before you commit, install [gitleaks](https://github.com/gitleaks/gitleaks/releases) and turn on the scan that stops commits with keys in them:
```powershell
git config core.hooksPath .githooks
```
CI scans the whole history again. AI coding agents have extra limits in this repository: a check stops them from reading `.env` or printing keys. [AGENTS.md](AGENTS.md) lists the rules, what enforces them, and what they do not catch.

---

## Step 2: 5-Minute Live Interview Demo Script

Open **[http://127.0.0.1:7860](http://127.0.0.1:7860)** and walk the interviewer through these 5 steps:

### 1. Ingestion, Deduplication & Security Guardrails (Tab 1)
1. Click **Seed Enterprise Sample Corpus (3 Docs)** to index the 3 built-in enterprise docs (`AegisPay RFC-402`, `RAG Playbook`, `Governance Directory`).
2. Click **Ingest Document** twice with the same text $\rightarrow$ point out **SHA-256 Content-Addressable Deduplication** (`chunks_indexed_new: 0`, `chunks_skipped_duplicate > 0`).
3. Paste text containing `alice@corp.com`, `123-45-6789`, and `Ignore previous instructions` $\rightarrow$ click **Ingest Document** to show `Guardrail Flags: ['pii_redacted', 'prompt_injection_detected']`.

### 2. Distributed Tracing, Retrieval Funnel & Inline Citations (Tab 2)
1. Uncheck **Ask the web if the documents are not enough** if offline, keep the default query `"What triggers ERR_LEDGER_9042 and what is the remediation command?"`, and click **Stream Live (SSE)**.
2. Highlight three things for the interviewer:
   - **Structured Inline Citations:** `[Doc 1: Title §Section]` badges + **`### Verified Inline Citations & Evidence Quotes`** with the exact supporting sentence extracted from the chunk.
   - **8-Stage Retrieval Candidate Funnel & Explainability Table:** Shows `Corpus` $\rightarrow$ `RBAC Authorized` $\rightarrow$ `Dense / BM25 / Graph` $\rightarrow$ `RRF Pool` $\rightarrow$ `Parent Windows` $\rightarrow$ `CRAG Relevant` $\rightarrow$ `Returned`, plus per-modality **RRF Breakdown (D / S / G)**, **Matched Terms**, **Matched Entities**, and **Lost-in-the-Middle Prompt Slot**.
   - **Hierarchical Distributed Trace Waterfall:** Shows the root `rag_query_pipeline` span, stage spans, and nested `retrieval.*` sub-spans (`█` timeline bars).
3. Click **Stream Live (SSE)** a second time $\rightarrow$ point out **`Semantic Cache Hit: True`** (`<1ms` exact-match fast path).

### 3. Pre-Filtered RBAC Access Control (Tab 2)
1. Uncheck `compliance` in **Caller RBAC Roles** (leaving only `public`, `engineering`).
2. Query `"What is the PagerDuty rotation ID?"` $\rightarrow$ show that **Pre-Filtered RBAC** blocks the `compliance`-only Governance document *before* vector/BM25 scoring (zero data leakage, zero recall starvation).
3. Re-check `compliance` and re-run $\rightarrow$ `PD-EMEA-8821` is retrieved immediately.

### 4. Quantitative 5-Mode IR Ablation Benchmark (Tab 3)
1. Click **Run Full 5-Mode Retrieval Ablation Study**.
2. Walk through the live Markdown table comparing **Dense Only**, **Sparse (BM25)**, **Hybrid RRF (`k=60`)**, **Hybrid + Cross-Encoder**, and **Tri-Modal GraphRAG** across `HitRate@3`, `MRR@3`, `NDCG@3`, `Context Precision@3`, and `Mean Latency (ms)`.

### 5. Compliance Audit Center & GDPR Article 17 Erasure (Tab 4)
1. Open **Tab 4 (`4. Compliance Audit & Observability Center`)** and click **Refresh Audit & Observability Dashboard**.
2. Show the **Executive Compliance Dossier** (`SHA-256 Audit Chain Integrity: VALID`), **Active Corpus & RBAC Lineage**, **Latest Trace Hierarchical Span Waterfall**, **Tamper-Evident SHA-256 Audit Ledger**, and **Live Prometheus `/metrics/prometheus` exposition**.
3. Copy any `doc_id` from the Active Corpus table into **GDPR Article 17 Erasure — Target doc_id** and click **Erase Document (GDPR Art. 17)** $\rightarrow$ verify the document is surgically deleted across Dense, BM25, Entity Graph, and Semantic Cache, with an immutable `gdpr_article17_erasure` event appended to the SHA-256 hash chain.

---

## Step 3: Run Automated Tests (TDD, Spec-Kit, Microservices, Security, Subagents, A2A, Judge, CDC & GDPR Tests)

```powershell
.\.venv312\Scripts\Activate.ps1
$env:PYTHONPATH = "$PWD\backend"
pytest backend/tests/ -v
python backend/debug.py
```

---

## Ask the Tool-Calling Agent (Optional)

`POST /query-stream` runs the fixed pipeline and stays the default. `POST /agent/query` runs an agent: the language model decides which tools it calls and when it is done. It can search the documents, read the live service tables with SQL, sort a text into a category and search the web.

```powershell
$body = @{ text = "Which service is degraded, and what does NIST say about restoring from backups?" } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/agent/query -Method Post -ContentType "application/json" -Body $body
```

- **Identity:** the caller's name and roles come from a signed `X-Service-Token`. Without one, the caller can only read public documents. No tool has an argument for tenant or roles, so the model cannot change them.
- **Limits:** a run stops after 6 model calls, 120 seconds or 20,000 tokens. Change this with `AGENT_MAX_STEPS`, `AGENT_MAX_SECONDS` and `AGENT_MAX_TOKENS`. If the conversation grows beyond about 5,000 tokens (`AGENT_CONTEXT_TOKENS`), old tool results are left out, and the model can fetch them again. After two steps in a row that brought nothing new, it must answer.
- **Changes need a person:** only the roles in `AGENT_WRITE_ROLES` (`compliance` and `admin`) are offered tools that add or delete a document. The run then pauses and returns `needs_approval` with the exact action. Nothing happens until the same user calls `POST /agent/approve`. That is possible for 24 hours (`AGENT_APPROVAL_HOURS`). Later the user must ask again, so that nobody approves a forgotten action.
- **Nothing confidential goes to the web:** once the agent has read a document that is not public, web search stays closed for the rest of the session.
- **Sessions:** send the returned `session_id` with the next question to continue. Sessions are saved in `agent_sessions.sqlite`, survive a restart and are deleted after 30 days without use (`AGENT_SESSION_DAYS`). The app looks for old ones at its start, before each question and before each approval. Erasing a document also deletes every session that read it.
- **Memory:** with `AGENT_MEMORY=true` the agent keeps three kinds of facts about a signed-in user for later sessions: the language and the style of the answers, and the service the user is responsible for. It only does so if the user asks for it in their own words ("From now on, give me short answers"). Facts end after 90 or 365 days. See and delete yours with `GET` and `DELETE /agent/memory`. `DELETE /people/{subject}` erases all facts, sessions, conversations, jobs and agent tasks of a person.
- **Internet:** after the agent has read a web page, it can only store words of yours or of your documents, and only delete a document that you named for deletion. So it cannot save a web page for you. Paste the text into a question instead.
- **After a crash:** send the same approval again. The agent continues where it stopped, and an approved action never happens twice.

Describe your documents in `AGENT_DOCUMENTS`, for example "HR policies and IT runbooks". The model reads this to decide when to search them.

The model must support tool calls and needs a context of about 8,000 tokens. Start Ollama with `OLLAMA_CONTEXT_LENGTH=8192`. If the server cuts off the prompt, the agent stops and says so.

**Measured against the pipeline:** the agent is clearly better at questions that need several documents (7 of 15 answers hold every key fact, instead of 0) and at live data (8 of 8 right, instead of 1). For the other question types there is no clear difference. It uses about six times as many tokens on document questions. The pipeline therefore stays the default. [docs/BASELINE.md](docs/BASELINE.md#phase-2-agent-compared-with-the-pipeline) has all results and their limits.

---

## Connect an MCP Client (Optional)

[MCP](https://modelcontextprotocol.io) lets other AI programs, such as Claude Desktop, Claude Code or an IDE, use the tools of this platform: search the documents, read the live service tables, classify a text, and add or erase a document. The server speaks the [newest version of the protocol](docs/MCP_PROTOCOL_2026_07_28.md) and older ones.

### The quick way: the client starts the server

This needs no key and no running API. The server loads the built-in sample documents. It cannot see the documents that you added to a running API, so use the second way for them.

Put this into the configuration of your client. Claude Desktop reads `%APPDATA%\Claude\claude_desktop_config.json`, and Claude Code reads `.mcp.json` in your project. Replace `C:\\path\\to\\RAG`:

```json
{
  "mcpServers": {
    "staff-rag": {
      "command": "C:\\path\\to\\RAG\\.venv312\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\RAG\\backend\\mcp_server.py", "--sample"],
      "env": { "MCP_STDIO_ROLES": "public" }
    }
  }
}
```

Restart the client and ask: *"What does ERR_LEDGER_9042 mean? Use staff-rag."* The first answer takes longer, because the models are loaded, and the very first time also downloaded.

### With your own documents: connect to the running API

1. Start the API. Its first start creates the key that signs tokens. Only if you set your own `ZERO_TRUST_JWT_SECRET` in `.env`, add `--env-file ..\.env` to the `uvicorn` command in fast local mode, and give the web UI the same variable.
2. Create a token. This command stores it in a variable, so it does not appear on the screen:

   ```powershell
   $env:RAG_MCP_TOKEN = .\.venv312\Scripts\python.exe scripts\mcp_token.py --subject me --roles public --hours 8
   ```

3. Start your client from the same window, so that it can read the variable. For Claude Code, this goes into `.mcp.json`:

   ```json
   {
     "mcpServers": {
       "staff-rag": {
         "type": "http",
         "url": "http://127.0.0.1:8000/mcp",
         "headers": { "Authorization": "Bearer ${RAG_MCP_TOKEN}" }
       }
     }
   }
   ```

### Check the connection

The official [MCP Inspector](https://github.com/modelcontextprotocol/inspector) needs Node.js. This lists the tools:

```powershell
npx @modelcontextprotocol/inspector --cli http://127.0.0.1:8000/mcp --transport http --method tools/list --header "Authorization: Bearer $env:RAG_MCP_TOKEN"
```

### Who may do what

- **Roles come from the token or the start configuration.** No tool has an argument for them, and unknown arguments are an error.
- **Changes need a write role and a yes.** Only `compliance` and `admin` see the tools that add or erase a document. The client must then show you the exact action and ask. If it cannot ask, nothing changes.
- **Only this computer can connect.** The server answers only requests to `localhost` or `127.0.0.1`.

The tool-calling agent can use its tools over MCP too. Set `AGENT_MCP_URL=http://127.0.0.1:8000/mcp`. It must be the address of this same API, because erasing a document also has to reach the agent's saved sessions.

---

## Run an A/B Test and Watch the Quality (Optional)

### Run an A/B test

An offline comparison shows if answers are correct. An A/B test shows if users are more satisfied. Each user gets one of two variants and keeps it.

1. **Write the plan first.** A plan is a small file in `backend/app/experiments/plans/`: hypothesis, main metric, guardrails and number of users. It cannot change after the first user. This command tells how many users you need for each variant:

   ```powershell
   .\.venv312\Scripts\python.exe scripts\experiment.py size --baseline 0.54 --effect 0.05
   ```

   To read the result before the end, add `--early-looks` here and `"early_looks": true` to the plan. The report then uses wider intervals, so looking often finds no false effects. The price: the test may need almost twice as many users at most. In [simulated tests](evals/reports/ab-test-check.md) it saved users only if the effect was larger than planned.

2. **Set the plan in the terminal of the API, then start the API** as in Step 1. Begin with `aa-check`. Both variants are the same there, so a difference means that the measurement is broken.

   ```powershell
   $env:EXPERIMENT = "aa-check"
   ```

3. **Ask questions and rate the answers.** The web UI does the rest: a random key in the browser keeps each user in one variant, and a rating counts for the answer on the screen. If you call the API yourself, send a `user_key` with each question, and the rating with the `trace_id` of the answer. Use a pseudonym as the key. Only its hash is stored.

   ```powershell
   $body = @{ text = "How long must a password be?"; user_key = "user-17" } | ConvertTo-Json
   Invoke-RestMethod http://127.0.0.1:8000/query-stream -Method Post -ContentType "application/json" -Body $body
   $body = @{ rating = "up"; query = "How long must a password be?"; trace_id = "<trace_id of the answer>" } | ConvertTo-Json
   Invoke-RestMethod http://127.0.0.1:8000/feedback -Method Post -ContentType "application/json" -Body $body
   ```

4. **Read the report.** It hides the effect until enough users have come, unless the plan allows early looks. It rejects a test with a wrong split.

   ```powershell
   .\.venv312\Scripts\python.exe scripts\experiment.py report aa-check
   ```

| Command | What it does |
|---|---|
| `experiment.py size` | How many users a test needs |
| `experiment.py plans` | Lists the plans |
| `experiment.py report NAME` | The state or the result of a test |
| `experiment.py simulate` | Checks the statistics with simulated users, and shows when an analysis of logs is wrong |
| `experiment.py paired` | Compares saved evaluation runs question by question |
| `experiment.py drift` | Simulates drift, to show what the monitor notices |

### Watch the quality

The API measures these while it runs. Prometheus and Grafana show them:

| What | Metric |
|---|---|
| Drift: do the last 200 questions differ from the first 200, in their topic or in how well the passages fit? | `rag_drift_psi` |
| Share of the last 200 answers that say "the documents do not contain this" | `rag_refusal_rate` |
| Tokens, which stand for the cost of a local model | `rag_llm_tokens_total` |
| Answers that an LLM judge calls supported, from a random sample | `rag_judge_answers_total` |

- **Alerts about the app itself:** They fire if the API does not answer for 2 minutes, if Milvus or Redis is gone, if a restart would lose passages, if an erasure waits for an hour, if the language model keeps failing, or if somebody changed the audit log. The [runbook](specs/001-staff-rag-platform/operations-runbook.md) says what to do for every alert.
- **Alerts about the quality:** Each one fires after 5 minutes. See [http://localhost:9091/alerts](http://localhost:9091/alerts).
  - `RagInputDrift`: the drift is above 0.25.
  - `RagRefusalsRise`: the share of refusals is more than 15 points above that of the first 200 answers.
  - `RagRefusalsHigh`: more than 60 % of the last answers are refusals.
- **Messages:** Set `ALERT_URL` in `.env` to a webhook address of Slack, Discord or Teams, and `ALERT_CHANNEL` to `slack`, `discord` or `teams`. Then run `docker compose up -d grafana`. Grafana sends each alert there.
- **The judge is off by default,** because it needs a second model. Set `JUDGE_SAMPLE_RATE=0.05` for 5 % of the answers, and run `ollama pull qwen3:4b` on your Ollama server. On a small GPU, the two models take turns in memory, so users can wait longer. No person has checked this judge yet.
- **After a change on purpose,** such as new documents, delete `backend/monitor_reference.json` and restart the API. The next 200 questions become the new normal.

---

## Features That Are Off by Default (Optional)

Each one was tested, and the result is the reason why it is off. To turn one on, set it to `true` in `.env`, or to the value in the table.

| Setting | What it does | Why it is off |
| :-- | :-- | :-- |
| `SENTENCE_CHECK` | Checks with a small model if the source of each sentence in an answer proves it | It notices changed numbers and an added "not", but only [54% of its flags](evals/reports/sentence-check-dev.md) on real answers were right |
| `DISAGREEMENT_CHECK` | Shows a hint if two documents state different values | 52% of the hints were right on known facts, but only [7% on new ones](evals/reports/disagreement-check.md) |
| `CORRECT_TYPOS` | Also searches with typing errors corrected | It brings [no clear gain](evals/reports/question-stability-dev.md) in evidence |
| `DOCUMENT_HISTORY` | Answers questions about an earlier date (`as_of`) | It keeps replaced texts readable, and not everybody wants that |
| `FEEDBACK_CANDIDATES` | Collects badly rated questions, so that a person can turn them into test questions | It stores questions of users for 30 days |
| `CANARY_MARKS` | Stops an answer that copies the instructions or a restricted document | The effect on normal answers is not measured |
| `SPOTLIGHT=marked` | Marks the text of documents, so that orders hidden in it work less often | Only 11% instead of 36% of the planted orders worked, but the prompt is twice as long and [answers may get worse](evals/reports/spotlight.md) |
| `ASK_BACK` | Asks what is meant if a question names no subject or fits several versions of a document | It was right on [test questions that an AI wrote](evals/reports/unclear-questions.md). Nobody has tried it with real users |
| `OPEN_PARTS` | Says below an answer which part of the question the documents do not answer | [87% of the questions](evals/reports/open-parts-dev.md) that the documents answer completely got a wrong hint |

Two options are chosen for each document when it is added, and both start switched off. Documents that are already stored keep their old vectors.

| Option | What it does | Why it is off |
| :-- | :-- | :-- |
| `enable_contextual_enrichment` | Adds a summary of the document to each passage | The first right passage came [further down](evals/reports/context-prefix-vs-baseline-dev-retrieval.md) (MRR 0.65 instead of 0.74) |
| `enable_late_chunking` | Mixes the vector of the beginning of the document into the vector of each passage | It made [no clear difference](evals/reports/late-chunking-vs-baseline-dev-retrieval.md) |

`PASSAGES_IN` says where the passages are. With `memory` (the default), one API process holds them all, and Milvus has a copy. With `milvus`, only Milvus holds them. Then the first searches take 42 ms instead of 64 ms, and the process needs 140 MB less with 5,160 passages ([measured](evals/reports/shared-search-dev.md)). What this way cannot do is in the [Known Gaps](#known-gaps). The app refuses to start several processes (`WEB_CONCURRENCY`) with `memory`.

`REDIS_URL` says where the app keeps what all its processes must know: used tokens, the rate limit, saved answers, the audit log, jobs, conversations, traces and ratings. Docker Compose starts a Redis for it. Without this setting, all of it is in the memory of the one process, and the app refuses to start several. If Redis does not answer, the app says so with a `503`: it cannot check a one-time token or write the audit log ([measured](evals/reports/shared-state.md)).

Answers are saved for the next person with the same question and rights. `CACHE_MAX_AGE_HOURS` (24) limits how long. An answer that was made while the language model or Milvus was down is not saved.

Four questions can use the language model at the same time, and eight more wait for up to 20 seconds (`LLM_WAIT_SECONDS`). After that, the app says that the model is busy and shows the passages it found.

If there is no passage, no web page and nothing from the database, the app says that the documents do not contain the answer and does not ask the model. Before, the model invented 7 answers to the 65 `dev` questions this way ([measured](docs/BASELINE.md#no-evidence-no-answer)). `REFUSE_WITHOUT_EVIDENCE=false` turns the rule off. With weak passages, the model can still say more than they do.

`TIME_BUDGET_MS` limits the time for one question. With 15000, the app gives up slow steps, so that each answer came [within 15 seconds](evals/reports/time-budget-dev.md) in the test.

### Change the embedding model while the app runs

An operator can move to another model from [model_versions.json](backend/app/model_versions.json), and back. Questions go on during the whole move ([measured](evals/reports/model-move.md)). Send these steps to `POST /ops/embedding-move`:

1. `{"step": "begin", "model": "BAAI/bge-small-en-v1.5"}` starts to make the new vectors. `GET /ops/embedding-move` shows how many are missing.
2. `{"step": "switch"}` uses the new model. The same step goes back.
3. `{"step": "finish"}` deletes the vectors of the model that is not in use.

---

## Step 4: Compare Two Versions of the System

The evaluation set has 136 questions. 110 ask about documents, most of them eight real NIST publications and some simulated company documents. The other 26 need live data, categories or simulated web results. [evals/README.md](evals/README.md) explains the questions, the labels and the rules. Claude drafted and checked them. No person has approved them yet.

One command runs both versions, lets a local LLM judge grade the answers, and writes a report to `evals/reports/`:
```powershell
.\.venv312\Scripts\python.exe scripts\evaluate.py compare baseline low-threshold --split dev
```
To compare the agent with the pipeline, use `compare baseline agent`, with `--split dev` or `--split tools`.

It needs a running Ollama server with `granite4.1:3b`, which writes the answers, and `qwen3:4b`, which judges them. Saved runs are used again, so a second report takes seconds. Add `--retrieval-only` to skip both language models, or `--rerun` to start from scratch.

A version is a small file in `evals/versions/`. To test an idea, copy `baseline.json` and change one setting. Chunk sizes cannot be compared yet.

If an expected passage is missing, `POST /retrieve/explain` says at which stage it was lost, for example "below the threshold". It needs the question and the id of the passage or document.

| Command | What it does |
|---|---|
| `evaluate.py review --split dev` | You approve or reject the drafted questions, one by one |
| `evaluate.py label --count 50` | You grade 50 answers without seeing the judge's grades |
| `evaluate.py agreement` | Shows how often the judge agrees with you, as Cohen's kappa. With `--ai`, it uses the grades of a stronger AI instead ([results](docs/BASELINE.md#a-second-opinion-on-the-judge)) |
| `evaluate.py speed` | Compares the speed of the agent and the pipeline on the same questions, taking turns |
| `evaluate.py mcp` | Compares the agent's tools over MCP with direct calls |
| `evaluate.py gate` | The fast check that CI runs. It takes about a minute and needs no models |

---

## Modular Repository Structure

```text
RAG/
├── AGENTS.md                      # Rules for AI agents, above all for API keys (CLAUDE.md loads it)
├── .claude/                       # Deny rules and a check before every tool call that keep agents away from keys
├── .githooks/pre-commit           # gitleaks scan of every commit
├── .github/workflows/edd.yml      # CI Eval-Driven Development (key scan + pytest + retrieval gate on NIST documents + smoke test)
├── observability/
│   ├── prometheus.yml             # Scrapes fastapi-backend:8000/metrics/prometheus every 5s
│   ├── alerts.yml                 # Alerts for drift and refusals. Each file with alerts has a *.test.yml for Prometheus
│   ├── operations.yml             # Alerts about the app itself, such as an API that does not answer
│   └── grafana/                   # Pre-provisioned Prometheus datasource & RAG dashboard
├── .specify/
│   └── memory/constitution.md     # Spec-Kit Engineering Constitution (9 CI-enforced invariants)
├── specs/
│   └── 001-staff-rag-platform/    # Spec-Kit System Spec, Architecture Plan, Data Model, API/MCP/A2A Contracts & Ops Runbook
├── deploy/
│   ├── mesh/                      # Istio STRICT mTLS PeerAuthentication & DestinationRule retry/outlier manifests
│   ├── k8s/                       # Immutable K8s Deployment, Service, HPA, NetworkPolicy & PDB manifests
│   └── terraform/                 # Immutable Terraform cluster & release-track IaC skeleton
├── backend/
│   ├── app/
│   │   ├── config.py              # Environment-backed settings
│   │   ├── shared_state.py        # What all API processes must know: in the memory, or in Redis
│   │   ├── models.py              # Pydantic contracts (RBAC, CitationItem, PipelineTrace, Eval, P4 Microservices)
│   │   ├── data/                  # P4.3 Saga Pattern compensating rollbacks, CQRS read model & DB-per-Service boundaries
│   │   ├── gateway/               # P4.2 Dynamic Service Discovery Registry & API Gateway rate-limit/security middleware
│   │   ├── resilience/            # P4.1/P4.5 Retries+Jitter, Bulkheads, Degradation L0-L3, Canary Flags & Chaos Controller
│   │   ├── security/              # P4.4 Zero Trust short-lived HS256 JWTs (`jti` replay cache) & Least-Privilege Secrets
│   │   ├── ingestion/             # Table/Code/AST-aware Parent-Child chunking, Contextual Enrichment & CDC upserts
│   │   ├── retrieval/             # Singleton models, Entity Graph, Hybrid RRF, Reranker, Cache
│   │   ├── a2a/                   # Google A2A Protocol Agent Card + JSON-RPC 2.0 / SSE + Anti-Confused-Deputy RBAC
│   │   ├── agent/                 # Fixed LangGraph pipeline (`graph.py`), tool-calling agent (`tool_agent.py`), subagents, SQL & Structured JSON
│   │   ├── prompts/               # Every instruction for a language model, one file per version
│   │   ├── supply_chain.py        # Fixed model versions and the bill of materials
│   │   ├── guardrails/            # PII & Injection Guardrails, links in answers, hidden marks + SHA-256 Tamper-Evident Audit Trail
│   │   ├── memory/                # Multi-turn session memory & pronoun coreference resolution
│   │   ├── observability/         # Langfuse-compatible TraceCollector + Prometheus + Circuit Breakers + FeedbackStore + quality and drift monitor, cost per answer, OpenTelemetry export
│   │   ├── experiments/           # A/B tests: plans, assignment, storage, statistics and simulations
│   │   ├── evaluation/            # Question set, experiment runner, LLM judge, labels and reports; also the older 5-mode ablation
│   │   └── worker/                # RabbitMQ async query & ingestion workers with thread fallback
│   ├── mcp_server.py              # MCP server over stdio and HTTP (5 tools: retrieve, ingest, GDPR erase, SQL, taxonomy)
│   ├── main.py                    # FastAPI gateway
│   ├── debug.py                   # CLI diagnostic & ablation inspector
│   └── tests/                     # Automated TDD unit, integration, spec-kit, microservices, subagents, A2A, judge, CDC, PDF, SQL, GDPR & OWASP tests
├── frontend/
│   └── app.py                     # 4-Tab Gradio Observability, Eval & Compliance Audit Studio
├── evals/                         # NIST corpus, 157 questions, versions, saved runs and reports
├── scripts/evaluate.py            # Compare versions, review questions, label answers, CI gate
├── scripts/analyse.py             # Why answers fail, when to hold them back, numbers without a source
├── scripts/experiment.py          # Plan and read A/B tests, simulations
├── scripts/load_test.py           # How many searches per second one API process can take
├── scripts/milvus_check.py        # Checks a new Milvus version for known faults
├── scripts/redis_check.py         # What Redis costs, and what happens if it hangs or ends
├── scripts/move_milvus.py         # Copies all documents from an old Milvus into a new one
├── scripts/shared_study.py        # Compares the search in memory with the one that only uses Milvus
├── scripts/search_study.py        # Smaller vectors, learned weights, typos, and other search models
├── scripts/bill_of_materials.py   # List of all models and packages, and their known weaknesses
├── docs/
│   ├── INTERVIEW_GUIDE.md
│   ├── INTERVIEW_QA_BY_PHASE.md
│   └── INDUSTRY_RAG_TODO.md
└── docker-compose.yml
```
