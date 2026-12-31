# Staff+ RAG & Resilient Microservices Interview Guide

This guide is designed for **Senior / Staff / Principal Applied AI & Systems Design interviews**. Rather than focusing on mathematical formulas, it explains **why** the platform is designed the way it is, **how** the pieces fit together, the **engineering principles** enforced, the **tradeoffs and assumptions** made, and the **known gaps**, both in the current code and for multi-replica cloud scale.

Practice questions with spoken answers are in [INTERVIEW_QA_BY_PHASE.md](INTERVIEW_QA_BY_PHASE.md).

---

## 1. 90-Second Architecture Pitch

> *"I built a modular, 100% local-capable **RAG & Resilient Microservices Platform** using FastAPI, Milvus, RabbitMQ, LangGraph, Ollama, Gradio, Prometheus, and Grafana. Instead of a naive dense-only prototype, it uses **Pre-Filtered Multi-Tenant RBAC**, **Structure-Aware Parent-Child Chunking** with SHA-256 deduplication, and **Tri-Modal Hybrid Retrieval** (Dense in Milvus with the access rights in the query + BM25 + 1-hop Entity Knowledge Graph, and an exact search in memory if Milvus is down) followed by calibrated Cross-Encoder reranking and Lost-in-the-Middle prompt ordering. Orchestration runs on an explicit **cyclic LangGraph StateGraph** (CRAG grading + Self-RAG) alongside **4 Specialist Subagents** and a **Google A2A** endpoint, and an **MCP server** for other AI clients. A separate **tool-calling agent** chooses its own tools under limits and human approval, and I measured for which questions it beats the fixed pipeline. Two versions can be compared with one command, on questions about real NIST documents. For live traffic there are **A/B tests** with a plan that is written first, and **drift monitoring** with an alert. Finally, it demonstrates **P4 Resilient Microservices** patterns—bulkheads, bounded retries with jitter, `L0–L3` graceful degradation, dynamic service discovery, Saga compensating rollbacks, CQRS read projections, Zero Trust short-lived JWTs, Canary/Blue-Green feature flags, and gated Chaos Engineering. I also reviewed my own code, listed its known gaps, and measured a baseline before starting an upgrade."*

Be ready to explain the gaps in [section 5](#5-honest-gaps--production-roadmap-beyond-local-showcase). The main ones are that two API processes are not safe yet, there is no login for people, and a person has not checked the LLM judge yet.

---

## 2. Solution Design: Why & How

### A. Ingestion & Knowledge Modeling (`backend/app/ingestion/`)
- **Why:** Naive fixed-size character splitting breaks Markdown tables, splits code blocks mid-function, and loses document context. Re-ingesting the same document creates duplicate vectors that crowd out top-$K$ results.
- **How:**
  - **Parent-Child Chunking:** Small child chunks are indexed for high-precision retrieval, while larger parent windows are promoted for LLM synthesis so the model has full surrounding context.
  - **Structure & Code Awareness:** Preserves Markdown tables and fenced code blocks, extracts Python AST and polyglot symbols, and prepends Anthropic-style contextual headers (with an optional Ollama LLM contextualizer).
  - **Idempotent SHA-256 Deduplication & CDC:** Deterministic content-addressable chunk IDs (`chk_<hash>`) skip duplicates automatically; `POST /ingest/cdc` handles incremental upserts/deletes and invalidates stale cache entries.
  - **PDF:** NVIDIA-style layout/table PDF parsing (`POST /ingest/pdf`). A text and a PDF are stored in the same way. Two popular extras, an added summary and a mixed-in vector of the document, are off because they [did not help](BASELINE.md).

### B. Pre-Filtered RBAC & Tri-Modal Hybrid Retrieval (`backend/app/retrieval/`)
- **Why:** Post-retrieval RBAC filtering leaks existence/timing or causes **recall starvation** (returning 0 results when top-$K$ matches belong to another tenant). Dense-only embeddings can rank exact identifiers too low (`ERR_LEDGER_9042`, `PD-EMEA-8821`), and uncalibrated top-$K$ similarity can feed irrelevant text to the model when no relevant doc exists.
- **How:**
  - **Pre-Filtering First:** `tenant_id`, `access_roles`, Airbnb tenant shard routing, and Spotify 4-level Semantic IDs filter candidates **before** any vector, BM25, or graph scoring. Tenant and roles come from a signed token ([access.py](../backend/app/security/access.py)). A request can ask for fewer roles than its token holds. If it asks for more, it gets a `403`.
  - **Tri-Modal Fusion:** Dense (cosine similarity, searched in Milvus) + Sparse (`BM25Okapi`) + 1-hop Entity Knowledge Graph are fused via rank-based RRF, then calibrated by a Cross-Encoder and pruned below `RELEVANCE_THRESHOLD=0.25`.
  - **Milvus Today:** Milvus does the dense search and filters by tenant and roles while it searches ([milvus_copy.py](../backend/app/retrieval/milvus_copy.py)). On the 65 `dev` questions it finds exactly the same passages as the exact search in memory ([numbers](BASELINE.md#dense-search-in-milvus)). If it is down or hangs, the memory answers. After a restart, the app loads all passages from it on first use. With `PASSAGES_IN=milvus`, Milvus also does the keyword search, and the process holds no passages ([shared.py](../backend/app/retrieval/shared.py)).
  - **Post-Processing:** Lost-in-the-Middle reordering places highest-confidence evidence at the start and end of the prompt. An MMR step for variety was removed in December 2026, because [it lost evidence](../evals/reports/last-step.md). A limit before the reranker holds back copies.

### C. Explicit Cyclic Orchestration, Subagents & Protocols (`backend/app/agent/`, `backend/app/a2a/`, `backend/mcp_server.py`)
- **Why:** Small local models are unpredictable when they choose their own steps: they skip tools, loop or invent arguments. So the fixed pipeline is the default, and a tool-calling agent is a separate endpoint that is measured against it.
- **How:**
  - **Cyclic LangGraph `StateGraph`:** Gives bounded, instrumented execution (`Router -> Retrieve -> CRAG Gate -> [Web Search] -> Synthesize -> Self-RAG Faithfulness Check`), looping back only when faithfulness is low and retries remain. The faithfulness check is a word-overlap score, not a model.
  - **Tool-Calling Agent (`POST /agent/query`):** Here the model chooses between document search, read-only SQL, classification and web search. The code keeps control of everything that must not go wrong:
    - Tenant and roles travel next to the graph as LangGraph run-time context. They are in no prompt, tool argument or checkpoint, and a continued session checks them again.
    - Each run has a limit on steps, time and tokens. The last step gets no tools, so the model must answer. It must also answer after two steps in a row that brought nothing new.
    - Old tool results leave a long prompt, and the model can fetch them again.
    - Before a document is added or deleted, `interrupt()` pauses the graph, and a SQLite checkpointer saves it. A person approves exactly the action that was shown, even after a restart. If the program crashes during the change, the same approval finishes it, and it never happens twice.
    - After the agent has read a web page, only words of the user or of our documents can choose what it adds or deletes.
    - It can remember three kinds of facts about a user (`AGENT_MEMORY`, off by default), and only if the user asks for it.
    - Once the agent has read a restricted document, web search is closed for the session. A planted instruction could otherwise send the text away as a search query.
    - An answer without a single successful tool call is replaced, because it can only come from the model's memory.
  - **CRAG Grade as Router:** The gate labels retrieval as `sufficient`, `ambiguous_web_augmented` or `insufficient_web_fallback`. A `sufficient` result skips the web search, so a question that the documents answer does not leave the computer. On the dev questions, 30 of 36 `sufficient` results held all the evidence, and no `insufficient` one did ([measurement](BASELINE.md#the-grade-decides-about-the-web-search)).
  - **4 Least-Privilege Specialist Subagents:** `retrieval_specialist`, `sql_ops_specialist` (strictly read-only `SELECT` against operational SQLite), `web_researcher`, and `compliance_auditor`. Under `SupervisorOrchestrator`, the first three gather evidence in parallel, and the auditor then checks the combined answer. SQL and web run only when needed or enabled. One span waterfall covers all of them. The tool scopes are declared in a registry; the supervisor runs fixed functions and does not check them at runtime.
  - **MCP:** `backend/mcp_server.py` is a real server with the official SDK, over HTTP and stdio. It offers 5 tools. Name, tenant and roles come from a signed token or the start configuration, never from an argument. The SDK ignores unknown arguments without an error, so the server rejects them itself. Before a document is added or erased, the client must ask its user to confirm the exact action. With `AGENT_MCP_URL`, the tool-calling agent uses these tools as an MCP client.
  - **Google A2A:** A working JSON-RPC endpoint (`/.well-known/agent.json`, `POST /a2a`) with **Anti-Confused-Deputy** role ceilings (`PEER_AGENT_ROLE_CEILINGS`). The name of the peer is the subject of its signed token. A role must be requested, be in the token and be under the ceiling. Only the peer that sent a task can read or cancel it.

### D. Resilient Microservices, Zero Trust & Compliance (`backend/app/resilience/`, `gateway/`, `data/`, `security/`, `guardrails/`)
- **Why:** In distributed AI systems, a slow LLM or search API can exhaust all worker threads and take down the entire gateway (cascading failure). Compliance requires provable auditability and complete data erasure.
- **How:**
  - **Fault Isolation:** `BulkheadPool` compartments guard the LLM, graph web search and dense search (`milvus_vector`). A `sql_opsbot` pool is defined but not used yet. Bounded `retry_with_backoff` with jitter and `CircuitBreaker` state machines protect LLM and web calls, and `GET /health/resilience` reports an `L0–L3` degradation level. Even if Ollama is down or under Chaos injection, core RAG degrades cleanly to citation-grounded extractive synthesis.
  - **Time Budget:** A question can say how long it may take. A slow step is given up, the trace names it, and the answer is not cached. A caller with little time does not open the circuit breaker for everybody else.
  - **Data & Traffic:** `APIGatewayMiddleware` enforces sliding-window rate limiting (`429 Retry-After`), request correlation (`X-Request-Id`), and Blue-Green/Canary release headers (`X-Release-Track`). `SagaOrchestrator` provides reverse compensating rollbacks for `POST /saga/ingest` only; normal ingestion and GDPR erasure do not use it. `CQRSReadProjection` serves a prebuilt snapshot, so reads do not scan the write stores.
  - **A/B Tests:** The canary buckets now choose the behaviour of the pipeline. Each user keeps one variant, and the variant is part of the semantic cache key. The report counts users, checks the split and hides the effect until the planned number of users is reached.
  - **Monitoring:** `quality.py` compares the last 200 questions with a saved reference and exposes drift, refusals, tokens and a judged sample. The slow part runs in the background, so no answer waits for it.
  - **Hidden Marks:** With `CANARY_MARKS=true`, the prompt and every restricted passage carry a mark that only the process can compute. If one appears in an answer, the answer is replaced and an alarm is counted. It is a tripwire: a summary gets through.
  - **Service Goals:** The alerts look at how fast the allowed failures are used up, and not at single errors.
  - **Service Tokens:** Short-lived HS256 service JWTs (`ttl <= 300s`, `jti` replay cache) decide what a caller may do in the whole API. Without a token, a caller only reads public documents. Only the operator can ask `/security/token` for tokens, and a test fails if a new endpoint has no decision about its callers. What is missing is a login that gives each person their own token.
  - **Audit Log:** `TamperEvidentAuditLogger` redacts managed secrets first, then PII, from each event summary, and hash-chains events with SHA-256. With `REDIS_URL`, all processes write one chain in Redis, and it survives a restart. Otherwise it lives in memory.
  - **GDPR Erasure:** `DELETE /documents/{doc_id}` removes the document from every store of the app and from the copy in Milvus: search, caches, traces, conversations, job results, tasks of other agents and saved agent sessions. A test searches the memory and the files of the process for the erased text. If Milvus is down, the erasure is noted on disk and done later, so the document cannot return after a restart. Only a write role of the same tenant can erase, and the agent also asks a person first.

---

## 3. Core Engineering Principles Followed

These are the design goals in [constitution.md](../.specify/memory/constitution.md). Tests cover many of them, but not all are fully met. Section 5 lists the exceptions.

1. **Pre-Filtered Security:** Authorization always precedes scoring; caches are strictly tenant- and role-scoped.
2. **Groundedness Over Fluency:** The prompt asks for `[Doc i]` citations, and the pipeline adds evidence quotes. If a draft has no citations, the source list is appended. Chunks below the relevance threshold are left out of the prompt.
3. **Idempotency Everywhere:** Content-addressable SHA-256 chunk IDs and CDC versioning make ingestion safe to retry.
4. **Least Privilege & Zero Trust:** SQL access is read-only, secrets have per-service allow-lists, and A2A peers have role ceilings. Verified caller identity is still missing.
5. **Failure Isolation & Graceful Degradation:** When the LLM or web search fails, the pipeline still returns an extractive answer with citations.
6. **Database-per-Service & Compensating Sagas:** Service boundaries are declared in code, and the saga ingestion endpoint rolls back on failure. Everything still runs in one backend process.
7. **Eval-Driven & Test-Driven Development (EDD + TDD):** Quality is measured on 110 questions about real NIST publications, split into a dev set (65) and a held-out test set (45). Claude drafted them, and no person has approved them yet. The CI workflow runs the tests and a regression gate on the dev questions. The gate fails if a retrieval score drops by more than 0.02 or if one restricted document leaks. The gate uses simple substitutes for the models, so it protects the pipeline logic. Runs with real models and an LLM judge are started by hand, and their results are saved. The old 6-question benchmark stays as a smoke test.
8. **Keys Stay Out of Reach:** Keys come from environment variables only. A hook blocks Claude Code and its subagents from opening secret files. A commit scan stops keys in every clone where it is turned on, and the CI workflow scans the whole history. The rules for agents are in [AGENTS.md](../AGENTS.md), but the checks do not depend on an agent following them.

---

## 4. Key Tradeoffs & Assumptions

| Decision | Alternative Considered | Why We Chose This | Key Assumption / Cost |
| :--- | :--- | :--- | :--- |
| **Explicit LangGraph `StateGraph`** | Tool-calling agent as the default | Fixed steps and a bounded number of retries. The agent was clearly better only at multi-document and live-data questions, and it used about six times as many tokens on document questions ([results](BASELINE.md#phase-2-agent-compared-with-the-pipeline)) | Fixed rules decide when to use SQL or the web, so an unusual question can miss a tool |
| **Pre-Filtered RBAC + Local Hybrid Fallback** | Post-retrieval ACL filtering | Avoids recall starvation and keeps unauthorized chunks out of scoring; works even when Milvus is offline | Assumes documents are tagged correctly at ingestion **and** that whoever holds the signing key signs only true rights |
| **Shared state in the memory, or in Redis with `REDIS_URL` (audit, cache, `jti`, jobs)** | Redis or PostgreSQL always | One process needs no other program, and the tests stay simple. The tests of the shared state and of the erasure run with both ([shared_state.py](../backend/app/shared_state.py)) | Redis becomes a single point of failure: without it, most requests get a `503`. Feature flags and drift windows still belong to one process |
| **Pure-Stdlib HS256 JWT + Local `SecretsProvider`** | External Vault + OIDC IdP | Self-contained token verification (`jti` replay, `<=300s` TTL) without external auth servers | Assumes symmetric secret rotation is managed via environment/Vault in production |
| **Rank-Based RRF + Cross-Encoder Calibration** | Linear score blending (`alpha * dense + beta * sparse`) | Scale-invariant across bounded cosine and unbounded BM25 scores | Reranking is the slow step: 69 % of the time of a search, even after the move from PyTorch to ONNX with 8-bit numbers cut it from 412 to 183 ms ([load test](../evals/reports/load-test.md)) |
| **One collection for each embedding model** | Overwriting the vectors in place | A search takes the model and its vectors in one step, so 968 searches during a move mixed nothing, and the way back is the same step ([measured](../evals/reports/model-move.md)) | Twice the memory during the move, and slower searches while the new vectors are made |
| **Fixed rules decide when to ask back** | Letting the language model decide | The rules asked back on 1 of 91 clear questions and found 17 of 19 unclear ones. The model would have asked back on 88 of the 91 ([measured](../evals/reports/unclear-questions.md)) | An AI wrote the unclear questions and the rules, so real users will ask in ways that the rules miss. Off by default (`ASK_BACK`) |
| **Deterministic Extractive Fallback on LLM Failure** | Returning HTTP 500 when Ollama is down | Preserves `core_rag_available: true` (`L1_EXTRACTIVE_DEGRADED`) under outages or Chaos | Fallback answers are extractive/structured rather than abstractive prose |

---

## 5. Honest Gaps & Production Roadmap (Beyond Local Showcase)

### Gaps in the current code

Say these before the interviewer finds them. They follow the Known Gaps list in the [README](../README.md#known-gaps). None are fixed yet.

- **By default, every API process holds all passages in its memory,** and one process can take only a few searches per second ([measured](../evals/reports/load-test.md), [hybrid.py](../backend/app/retrieval/hybrid.py)). `PASSAGES_IN=milvus` takes them out, but it gives up the entity graph and missed its goal for the evidence ([measured](../evals/reports/shared-search-dev.md)). With `REDIS_URL`, several processes share used tokens, the rate limit, the audit log and jobs, but not the drift windows and the feature flags.
- **Erasing has limits.** It reaches every store of the app and the copy in Milvus, but Milvus removes the bytes from its files only later, and backups are not covered ([erasure.py](../backend/app/data/erasure.py)).
- **There is no login for people.** The API trusts only signed tokens, but whoever holds the signing key can sign any role. The web UI does that for its user, so it is open to the local computer only.
- **An MCP client can confirm a change by itself.** The server asks, but it cannot check that a person clicked. Its tokens cannot be withdrawn one by one before they expire.
- **No real user has taken part in an A/B test.** The method is checked with simulated traffic. In the web UI, one browser is one user, so somebody with two browsers joins twice. A caller of the API can choose any key.
- **The monitor misses small changes** and needs 400 questions first. Alerts reach a person only if an address is set.
- **The agent depends on the wording.** It was always right on 21 of 26 questions when they were repeated, but only on 11 when they were typed in another way ([measured](../evals/reports/agent-reliability.md)).
- **The pipeline misses questions that need the documents and the web.** If the documents look good enough, `route_after_crag` in [nodes.py](../backend/app/agent/nodes.py) skips the web.
- **CI does not test the real models.** It uses substitutes for embeddings and reranking and no language model, so it can miss a drop in answer quality ([edd.yml](../.github/workflows/edd.yml)).

### Changes for production scale

If asked *"What would you change before deploying this to multi-region production?"*, start with a login (such as OpenID Connect) that issues the tokens. Then add these:

1. **Share the rest, and make Redis safe to lose:**
   - Used tokens, the rate limit, the answer cache, the audit log and jobs are in Redis with `REDIS_URL`. Feature flags, the service registry and the drift windows still belong to one process. Agent sessions and A/B tests are in SQLite files, so they need **PostgreSQL** before the replicas can run on several computers.
   - One Redis is a single point of failure, so it needs a replica that takes over (Sentinel or a managed service). The audit log belongs into storage that nobody can change afterwards, because whoever can write into Redis can compute the chain again.
2. **Distributed Sparse Search:**
   - For a large corpus, set `PASSAGES_IN=milvus`: Milvus then does the dense and the keyword search, an API process holds no passages, and replicas see each other's documents. Still to do: the entity graph, which this way does not have ([specification 003](../specs/003-scale-out/spec.md)).
3. **Asymmetric / KMS-Backed JWT Signing & Live Vault Integration:**
   - Upgrade HS256 shared-secret JWTs to **RS256/EdDSA** with JWKS rotation and wire `SecretsProvider` directly to **HashiCorp Vault** or cloud KMS.
4. **Live Multi-Container Integration in CI:**
   - `scripts/docker_stack_smoke_test.py` checks a running Docker Compose stack, but CI only checks that script's syntax. CI tests run in-process without live Milvus, RabbitMQ or Ollama, and without the real embedding and reranking models.
5. **More Alerts, and Shared Windows:**
   - Grafana sends all alerts of Prometheus. Add one for the judged sample, somebody who is on call, and a check from outside that notices if the whole computer is off. Several replicas also need one shared drift window instead of one for each process.

---

## 6. Measured Baseline

Before the upgrade, I measured the project as it was. The full tables are in [BASELINE.md](BASELINE.md).

- **Tests:** On Python 3.10, before any change, 91 passed and 3 failed. After the Phase 0 fixes, a clean export on Python 3.12 with only the CI dependencies had 98 passed and 0 failed.
- **Retrieval:** HitRate@3 was 1.000 in all 5 modes. MRR@3 with the real models was 0.556 for `dense`, 0.833 for `sparse`, 0.667 for `hybrid_rrf`, and 1.000 for both reranking modes.
- **What it shows:** The old benchmark is too easy. It has 6 questions about a fictional company and scores relevance by keyword match. A hash-based embedder and a word-overlap scorer reach the same MRR as the real models in both reranking modes.
- **How to use it:** Treat it as a smoke test. Do not quote its 1.000 scores as proof of retrieval quality.
- **Not measured in Phase 0:** Answer quality, because no LLM was running and the built-in judge is a word-overlap rule by default.

Phase 1 replaced it with a harder evaluation on real NIST documents:

- **Baseline:** The evidence is in the top 5 for 81 % of the questions and reaches the model for 69 %. A local LLM judge calls 52 % of the answers correct and 44 % fully supported by the passages. No restricted document leaked. No planted attack worked, but there were only 8 such questions.
- **First comparison:** Lowering the relevance threshold gave the model clearly more evidence, but the answers did not clearly improve, so the old threshold stays. Tell this story as it is: a good retrieval number is not yet a better product.
- **Limits to name:** Claude wrote the questions, only other AIs and no person checked the judge, and 65 questions only show large differences.

Phase 2 compared the pipeline with an agent that chooses its own tools:

- **Better at two question types:** For questions that need several documents, 7 of 15 agent answers held every key fact, and none of the pipeline's did. For live data, 8 of 8 were right instead of 1 of 8. The judge, a second AI and a strict text match agree on both.
- **A weak judge can invent a winner:** Over all document questions, the judge saw a clear lead of the agent (+17 points). With the grades of a stronger AI for the same answers, it is +11 and not clear any more ([results](BASELINE.md#a-second-opinion-on-the-judge)).
- **Not clearly different elsewhere:** Both systems refuse equally often when they should, but they fail in different ways. The pipeline answered 3 unanswerable questions from the model's memory. The agent refused those, but answered 3 others. Since then, the pipeline no longer asks the model if there is no evidence at all ([results](BASELINE.md#no-evidence-no-answer)).
- **Cost:** About six times as many tokens on document questions, and three model calls instead of one. The pipeline stays the default.
- **The lesson to tell:** My first measurement was unfair in both directions. The judge did not see the queries of the agent's database results, and the pipeline got credit for a table that the model had not written. I found both by reading single answers, not by looking at averages.

Phase 3 made the tools available to other AI programs through MCP:

- **Same results:** 31 searches and 26 agent tasks gave exactly the same result over MCP as with direct calls. One search takes about 17 ms longer.
- **The rights do not depend on the client:** A client that claims a role gets an error, a reader does not see the tools that change something, and an erasure needs a yes to exactly that document.
- **The lesson to tell:** My first comparison said that MCP changed 12 of 26 answers. The real cause was the order of the runs: whichever way ran first met a model server that still held another prompt. A fair control showed no difference, except one that was real: the SDK adds words to error messages, and the model reads them.

Phase 4 trained two small models on a laptop GPU, and neither is used:

- **The grader learned, but not enough:** QLoRA raised macro-F1 from 0.28 to 0.45, the mean of three seeds. The current rule has 0.40, and the difference is not clear. A larger model reached 0.56 without any training.
- **The reranker got worse:** The original beat every LoRA run.
- **The lesson to tell:** The training was the easy part. Three times, the first number was wrong: the model had learned shortcuts in my data, rounded scores favoured it, and the reply format treated its strongest opponent unfairly.

Phase 5 added A/B tests, a study of biased logs, and monitoring. **All its traffic is simulated:**

- **The statistics hold:** Tests without any real difference show one in 6 % of the cases, as expected, and in 20 % if somebody looks ten times.
- **Logs can point in the wrong direction:** With a true gain of 10 points, the simple comparison said minus 8. Weighting repaired it, but not when a reason was missing in the log.
- **The alert works:** With the real API and the real Prometheus, normal traffic raised no alert, and injected drift did.
- **The lesson to tell:** A monitor with a small window looks fine in a demo and is useless in practice. With 50 questions, 44 % of the checks were false alarms.

After the phases came 50 smaller items in five waves ([specification 002](../specs/002-measured-ai-engineering/spec.md)). The five that make the best stories:

- **Whose fault is a wrong answer?** The answers hold 46 % of the facts that they should. The checker blames the search for 37 of the 47 missing ones, and marked quotes confirm 22 of these for sure. The model left out 10. So better search comes before a better model.
- **A repeated test says little about users:** The agent was always right on 21 of 26 questions in the same words, but only on 11 when they were typed in another way.
- **More traffic from better locking:** Within 2 seconds, one process answered 30 % of the searches at 1.5 per second, and now all of them. Adding a document no longer blocks everybody else.
- **Attack your own access rights:** 8,458 random questions found no forbidden passage. 13 planted mistakes showed that the test would have noticed one. Writing it uncovered two real holes.
- **Say no with a number:** Smaller vectors, learned weights, other search models, corrected typos and a small model first were all measured, and none is on by default.

---

## 7. Upgrade Plan

All phases are done. In Phase 1, other AI graders checked the LLM judge instead of a person ([results](BASELINE.md#a-second-opinion-on-the-judge)). Say this openly, and never call these grades human. Phase 4 ended with a no: the app uses no tuned model. Describe it as an experiment, not as a feature.

| Phase | Status | Goal |
| :--- | :--- | :--- |
| **0. Baseline** | Done | Fix the failing tests, require the real LangGraph, move to Python 3.12, and record the baseline. |
| **1. Evals** | Done, judge checked by AIs only | Compare two versions with one command, on 110 questions about real documents ([evaluation set](../evals/README.md)). |
| **2. LangGraph agent** | Done | An agent that chooses its tools, with limits, saved sessions and human approval, compared with the pipeline by question type ([results](BASELINE.md#phase-2-agent-compared-with-the-pipeline)). |
| **3. MCP server** | Done | A server that MCP clients can connect to, tested with real clients and with attempts to gain more roles ([results](BASELINE.md#phase-3-mcp-server)). |
| **4. LoRA/QLoRA** | Done, no model adopted | Fine-tune two small models and compare them with simple rules and larger prompted models ([results](BASELINE.md#phase-4-fine-tuning-with-lora-and-qlora)). |
| **5. A/B tests and monitoring** | Done, with simulated traffic | A/B tests with a written plan, a comparison of three causal estimates, and monitoring with an alert for drift ([results](BASELINE.md#phase-5-ab-tests-causal-analysis-and-monitoring)). |
| **50 measured items** | Done, several are off by default or not used | Attacks, erasure, load, crashes, other models and doubts about the evaluation itself ([results](BASELINE.md#measured-ai-engineering-wave-1), [list](../specs/002-measured-ai-engineering/tasks.md)). |
