# API, MCP, Google A2A & Telemetry Contract Reference

> **Spec-Kit Artifact:** `specs/001-staff-rag-platform/contracts/api-and-protocols.md`
> **Auto-Enforced Zero Drift:** Verified against live `main.app.routes`, the tools of `mcp_server.build_server()`, and `build_agent_card()` by `backend/tests/test_docs_spec_kit_completeness.py`.

---

## 1. Cross-Cutting API Gateway Headers (`APIGatewayMiddleware`)

Every HTTP response from `backend/main.py` includes:
- `X-Request-Id`: Echoed from caller or generated (`req_<12hex>`).
- `X-Gateway-Service`: `staff-rag-gateway`.
- `X-Release-Track`: Active Blue-Green / Canary release track (`blue` | `green` | `canary`).
- `X-Content-Type-Options: nosniff` and `X-Frame-Options: DENY`.
- Rate limiting per client IP returns HTTP `429` with `Retry-After`.

---

## 2. Complete FastAPI HTTP Endpoint Catalog (48 Endpoints)

### Who may call what
Name, tenant and roles come only from the signed header `X-Service-Token`. A token works for one request and lives at most 300 seconds. The checks are in `backend/app/security/access.py`.

| Caller | Rights | Endpoints |
| :--- | :--- | :--- |
| Anybody | No token needed | `/health`, `/health/resilience`, `/metrics`, `/metrics/prometheus`, `/.well-known/agent.json`, `/agent/subagents`, `/cache/stats`, `/data/boundaries`, `/discovery/services`, `/inventory/*`, `/security/verify`, and `GET` on `/ops/*` |
| Reader | Documents of the roles in the token, own tenant. Without a token: public documents of the tenant `default` | `/retrieve`, `/retrieve/explain`, `/query-stream`, `/submit-job`, `/get-job/{job_id}` (own jobs only), `/query-structured`, `/agent/*`, `/a2a`, `POST /feedback`, and the lists `/corpus`, `/documents` and `/cqrs/read-model` (visible documents only) |
| Writer | A role in `AGENT_WRITE_ROLES`, own tenant | `/ingest*`, `/saga/ingest`, `/cache/prewarm`, `DELETE /documents/{doc_id}`, `DELETE /people/{subject}` (with any token: for yourself) |
| Auditor | `compliance` or `admin` of the tenant `default` | `/audit-logs`, `/compliance/audit-report`, `/traces*`, `GET /feedback`, `/corpus/shards-and-clusters` |
| Operator | `admin` of the tenant `default` | `DELETE /corpus`, `/ingest-sample`, `/evaluate`, `POST /ops/*`, `POST /discovery/*`, `/security/token`, and erasing documents of every tenant |

A missing or bad token returns `401`, too few rights `403`. If a request names `user_roles` or a `tenant_id`, it can only ask for less than the token holds. Without these fields, it gets the rights of the token. A document or job of somebody else returns `404`, like one that does not exist.

### Ingestion, Corpus & CDC
| Method | Path | Purpose |
| :--- | :--- | :--- |
| `POST` | `/ingest` | Chunks, sanitizes (PII/injection), deduplicates (SHA-256), and indexes a document across Dense, BM25, and Entity Graph. |
| `POST` | `/ingest-async` | Enqueues an asynchronous document ingestion job into RabbitMQ (with thread fallback) and returns `job_id`. |
| `POST` | `/ingest/pdf` | NVIDIA layout- & table-aware PDF parser + hybrid ingestion (`multipart/form-data`). |
| `POST` | `/ingest/cdc` | Shopify/Notion-style CDC incremental `upsert` / `delete` keyed by `external_id`. The last event wins. If the event and the current document both have a `version` from the source, a lower one is left out, and the answer has the status `outdated`. |
| `POST` | `/ingest-sample` | Seeds the 3 built-in Enterprise Architecture & Governance sample documents. |
| `GET` | `/corpus` | Returns active document, parent-window, and child-chunk statistics. |
| `DELETE` | `/corpus` | Erases all documents of all tenants, also the copy in Milvus and all texts that quote them. The audit log keeps an event `corpus_erased`. |
| `GET` | `/corpus/shards-and-clusters` | Inspects Airbnb tenant partition shard topology and Spotify `sem.*` Semantic ID clusters. |
| `GET` | `/documents` | Lists per-document inventory, tenant/RBAC role lineage, and chunk counts. |
| `DELETE` | `/documents/{doc_id}` | GDPR Article 17 surgical erasure across all indices, caches, CQRS projections and the copy in Milvus + immutable audit event. `stored_copy` is `erased`, or `waiting for Milvus` if it is down. |
| `DELETE` | `/people/{subject}` | GDPR Article 17 for a person of the same tenant: remembered facts, agent sessions, conversations, jobs and tasks of peer agents. Returns how many of each. The audit log and the documents that the person added stay. |

### Query, Retrieval, Caching & Structured Output
| Method | Path | Purpose |
| :--- | :--- | :--- |
| `POST` | `/retrieve` | Executes Pre-Filtered RBAC + Tri-Modal Hybrid Retrieval (with optional `semantic_id_prefix`) without LLM generation. With `CORRECT_TYPOS=true`, `retrieval_funnel.spelling_corrections` shows which words were also searched in a corrected form. |
| `POST` | `/retrieve/explain` | Says for a passage (`passage_id`) or each passage of a document (`document_id`) at which stage of the search it dropped out, with its ranks and scores. A forbidden passage gives the same `404` as an unknown one. |
| `POST` | `/query-stream` | Streams live LangGraph node progression and final cited response via Server-Sent Events (`text/event-stream`). If Redis or Milvus goes away meanwhile, the last event is `error` with a `detail`. |
| `POST` | `/submit-job` | Enqueues an asynchronous RAG query job into RabbitMQ (`rag_jobs`) with local thread fallback. |
| `GET` | `/get-job/{job_id}` | Polls status, grounded answer, tools used, and `PipelineTrace` for a submitted job. |
| `POST` | `/query-structured` | DoorDash Inverted RAG constrained taxonomy enum classification + Ramp rule-grounded JSON with citations. |
| `POST` | `/cache/prewarm` | Instacart-style offline head-query pre-warming into the role-scoped cache for answers. `not_kept_count` says how many answers were not good enough to keep, for example because the language model was down. |
| `GET` | `/cache/stats` | How often the cache for answers was used, and how many answers were refused because something was broken. |

**Check of a new document:** every way to add a document answers with `document_check`: the `mode` (`DOCUMENT_CHECK`: `warn` by default, `refuse` or `off`) and a list of `findings`, each with `kind`, `severity`, `place` and `reason`. The kinds are `empty_document`, `empty_page`, `broken_encoding`, `spaced_letters`, `glued_words`, `strange_signs`, `split_words`, `repeated_lines`, `wrong_language` and `near_duplicate`. `/ingest-async` puts it into the result of the job. With `refuse`, a text with the severity `refuse` gives `400`, a failed job or a compensated saga, and nothing is stored or replaced. A finding never quotes a text. For a near duplicate, `place` is the id of the other document, and only documents that the roles in the caller's token may read are compared. So no warning does not mean that no copy exists.

**Earlier dates:** `/retrieve`, `/query-stream` and `/submit-job` accept an optional `as_of`, a date or time in ISO 8601. The answer then comes from the versions of the documents that were valid at that time. A date alone means the end of that day in UTC. Nonsense, a date in the future, or a server without `DOCUMENT_HISTORY=true` gives `422`. Only `/ingest/cdc` makes old versions, because only its `external_id` says which document a text belongs to. They are kept in the memory and are gone after a restart. `retrieval_funnel.history_since` says from when on they are complete. A reader needs the rights for the old and for the current version. `trace.as_of` shows the date of the answer. Such an answer uses neither the web nor the live database, and a conversation does not remember it.

**First word:** `trace.model_wait_ms` is the time from asking the language model to its first word, `trace.first_token_ms` the time from the question to that word, and `trace.tokens_per_second` how fast the model went on. The user still gets the whole answer at the end, after the checks. All three are null for a cached answer, for copied passages, and in the runs of the agent. A model can get stuck and write the same word again and again until its server stops it. Such a broken reply is never shown. The answer then consists of copied passages.

**Broken parts:** `degraded` in the trace says why an answer is worse than usual: `model_failed`, `model_off` (switched off after several failures), `model_busy` (too many questions waited for it) or `documents_missing` (Milvus holds documents that this process could not load yet). Such an answer is not kept for the next person.

**Time budget:** `/query-stream` and `/submit-job` accept an optional `time_budget_ms` from 200 to 600,000. Without it, `TIME_BUDGET_MS` of the server counts, and `0` means no limit. A step that is too slow is given up, and `trace.skipped_steps` names it: `search`, `reranker` (the passages keep the order of the first search), `web_search`, `model_answer` (the answer consists of copied passages), `second_round`, `sentence_check`, `disagreement_check`, `open_parts`, or `ask_back`. The reranker and the web search may use half of the time that is left. Such an answer is not kept in the cache. A step that was given up goes on in the background until its own timeout. For a job, the time starts when the work starts and not while it waits in the queue. The lookup in the cache and in the live database have no limit of their own.

**Sentence check:** With `SENTENCE_CHECK=true`, a small model for entailment compares every sentence of an answer with the passages that it cites. `trace.checked_sentences` is their number, and `null` if the check is off, failed or ran out of time. `trace.unproven_sentences` lists the sentences that no cited passage proves, and `in_another_passage` says that only the citation is wrong. About half of the reported sentences are fine ([report](../../../evals/reports/sentence-check-dev.md)), so nothing in the answer changes.

**Open parts of a question:** With `OPEN_PARTS=true`, a question with several parts is split by rules, at most into four. Each part gets its own search, and the language model says if the found passages answer it. A note below the answer names the parts for which nothing was found, and `trace.open_parts` lists them. An empty list means that every part was answered or that there was only one, and `null` that the check is off, failed or ran out of time. The extra calls of the model count in `tokens_in` and `tokens_out`. In the test, most questions that the documents answer completely got a wrong note ([report](../../../evals/reports/open-parts-dev.md)).

**Asking back:** With `ASK_BACK=true`, a question that names no subject, that has only words which fit every document, or that fits several versions of a document gets a question back instead of an answer. No model is asked. `trace.ask_back` holds the `reason` (`missing subject`, `too general` or `several versions`) and up to four `choices`, which are titles of documents that the user may read. `trace.crag_decision` is then `unclear_question`. Such an answer is not kept in the cache ([report](../../../evals/reports/unclear-questions.md)).

**Marked foreign text:** `SPOTLIGHT` (`off` by default, `quoted` or `marked`) shows the language model which text comes from documents and web pages, in the pipeline and in the agent. The marks are never stored, and they are removed from the reply ([report](../../../evals/reports/spotlight.md)).

**Documents that disagree:** With `DISAGREEMENT_CHECK=true`, the passages of an answer are compared with each other. If two documents state different values for the same thing, a note below the answer shows both sentences, and `trace.disagreements` lists them. An empty list means that nothing was found, and `null` that the check is off, failed or ran out of time. It is only a hint: in the test with new facts, most of the reported pairs were about different things ([report](../../../evals/reports/disagreement-check.md)).

**A/B tests:** `/query-stream` and `/submit-job` accept an optional `user_key`, any text that stays the same for one user. If a test runs (`EXPERIMENT`), it decides the variant, and only its hash is stored. Requests without it get the normal version and do not count. `trace.experiment` shows the variant. `POST /feedback` with the `trace_id` adds the user's rating to the test. The caller is trusted to send its own key.

### Live SQL OpsBot, Multi-Agent Subagents & Google A2A
| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/inventory/sql-status` | Agoda OpsBot live operational SQLite service inventory & active incidents snapshot. |
| `POST` | `/inventory/sql-query` | Strictly read-only `SELECT` query execution against operational SQLite (mutations return `400`). |
| `GET` | `/agent/subagents` | Lists the 4 registered least-privilege Specialist Subagents and their allowed tool scopes. |
| `POST` | `/agent/orchestrate` | Dispatches parallel Specialist Subagents under `SupervisorOrchestrator` with RBAC isolation & span waterfall. |
| `POST` | `/agent/query` | The tool-calling agent answers `{text, session_id?, enable_web_search?}`. Name and roles come only from a signed `X-Service-Token`; without one the caller is an anonymous `public` reader. Extra fields such as `user_roles` return `422`. If the language model is busy, the answer is `503` with `Retry-After`. The result has `status: "done"` with the answer, or `"needs_approval"` with the exact action. A session of another user, or of a role that the caller lost, returns `404`. If somebody erases a document that the run has read, it returns `409`. |
| `POST` | `/agent/approve` | A person's decision `{session_id, approval_id, approved}` on that action, with a new token of the same user. The action runs with the roles that the session had when it was shown. The same decision can be sent again if no answer came: it continues after a crash or returns the same result, and the action never happens twice. After a deletion, this second answer has no `trace`. Any other decision on an approval that is no longer waiting returns `409`, and so does a yes that comes more than `AGENT_APPROVAL_HOURS` (24) after the session was last used. |
| `GET` | `/agent/memory` | The facts that the agent keeps about the caller for later sessions: `{facts: [{kind, value, source, said_at, expires_at}]}`. Only with `AGENT_MEMORY=true` are there new ones. |
| `DELETE` | `/agent/memory` | Forgets these facts and returns `{deleted}`. |
| `GET` | `/.well-known/agent.json` | Google A2A Agent Card discovery manifest advertising skills, streaming support, and DelegatedRBAC auth. |
| `POST` | `/a2a` | Google A2A JSON-RPC 2.0 (`tasks/send`, `tasks/get`, `tasks/cancel`) & SSE (`tasks/sendSubscribe`); the subject of the signed `X-Service-Token` is the name of the peer. It enforces anti-confused-deputy ceilings, and a task belongs to the peer that sent it. |

### Observability, Evaluation, Feedback & Compliance
| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | System readiness, loaded singleton model status, and hybrid index statistics. |
| `GET` | `/metrics` | Rolling `p50`/`p95`/`p99` latencies, cache hit rate, guardrail triggers, and circuit breaker states. |
| `GET` | `/metrics/prometheus` | Raw Prometheus text exposition (`text/plain; version=0.0.4`) scraped every 5s. |
| `GET` | `/traces` | Lists recent Langfuse-compatible distributed RAG traces and span timings. |
| `GET` | `/traces/{trace_id}` | Retrieves a single trace and hierarchical span waterfall by `trace_id`. |
| `GET` | `/audit-logs` | Returns tamper-evident SHA-256 hash-chained audit events and `chain_valid` boolean. |
| `GET` | `/compliance/audit-report` | Generates full Executive Compliance & Observability Dossier (JSON + Markdown). |
| `POST` | `/feedback` | Records Zendesk-style thumbs-up/down feedback linked to `trace_id` and `chunk_ids`, and returns the totals without the texts of others. With `FEEDBACK_CANDIDATES=true`, a `down` for an answer that the caller could get also becomes a candidate for a test question. No endpoint shows the candidates. |
| `GET` | `/feedback` | Returns the share of thumbs up (`null` until the first rating) and recent feedback entries. |
| `POST` | `/evaluate` | Runs 5-mode Golden QA IR Ablation Benchmark + `RAGJudgeEvaluator`, checked on 4 examples written in code. |

### P4 Resilient Microservices Control Plane
| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health/resilience` | Graceful Degradation Matrix (`L0–L3`), per-pool Bulkhead saturation, Circuit Breakers, and retry telemetry. |
| `POST` | `/discovery/register` | Dynamic Service Discovery instance registration with TTL. |
| `POST` | `/discovery/heartbeat/{service_name}/{instance_id}` | Refreshes TTL heartbeat for a registered microservice instance. |
| `GET` | `/discovery/services` | Lists live healthy instances (after stale TTL eviction) and API Gateway rate-limiter stats. |
| `POST` | `/saga/ingest` | Executes multi-step Ingestion Saga with automatic reverse compensating rollbacks on failure. |
| `GET` | `/cqrs/read-model` | Returns lock-free O(1) materialized CQRS document/tenant/role read projection. |
| `GET` | `/data/boundaries` | Exposes Database-per-Service ownership contracts (`shared_db_forbidden: True`). |
| `POST` | `/security/token` | Issues short-lived (`<= 300s`) Zero Trust HS256 service JWT with unique `jti`. Refuses the MCP audience `rag-mcp` (`403`). |
| `POST` | `/security/verify` | Validates `X-Service-Token` JWT signature, `iss`/`aud`/`exp`, and one-time `jti` replay cache (`401` on failure). |
| `GET` | `/ops/feature-flags` | Returns Canary percentage feature flags, deterministic evaluation for `subject_key`, and active Blue-Green track. |
| `POST` | `/ops/feature-flags` | Updates a Canary rollout percentage (`0–100%`) and/or switches `active_release_track` (`blue`/`green`/`canary`). |
| `GET` | `/ops/embedding-move` | The embedding model in use, the other one during a move, and how many passages have no vector of it yet. For operators. |
| `POST` | `/ops/embedding-move` | One `step` of the move to another embedding model while questions go on: `begin` with a `model` from `model_versions.json`, `switch` (also the way back), `finish` (deletes the vectors that are not in use). `409` says why a step is not possible now. |
| `GET` | `/ops/chaos` | Returns gated Chaos Engineering controller status and injected fault/latency counters. |
| `POST` | `/ops/chaos` | Configures controlled synthetic failure or latency injection for `ollama`, `duckduckgo`, `milvus`, `rabbitmq`, or `sql_opsbot`. |

---

## 3. MCP Server Contract (`backend/mcp_server.py` — 5 Tools)

| Tool | Arguments | Result | Needs |
| :--- | :--- | :--- | :--- |
| `retrieve_hybrid` | `query` | Passages with source, relevance and access roles, from the same retrieval as the pipeline | A valid connection |
| `query_live_sql_inventory` | `sql` | Rows of one read-only `SELECT` on `service_inventory` and `active_incidents` | A valid connection |
| `classify_structured_taxonomy` | `text`, `labels` | The best label and all scores, based on public documents only | A valid connection |
| `ingest_document` | `title`, `content` | The id of the new document and `document_check`. Its readers are the caller's roles without `public` | A write role and a confirmation |
| `gdpr_erase_document` | `doc_id` | Erases the document from the same stores as `DELETE /documents/{doc_id}`, with an audit event | A write role and a confirmation |

- **Transports:** `/mcp` in the API (streamable HTTP, all methods) and `python backend/mcp_server.py` (stdio). Both speak protocol revision 2026-07-28 and the older ones.
- **Identity over HTTP:** a bearer token with the audience `rag-mcp`, signed by `scripts/mcp_token.py` for at most 12 hours. Name, tenant and roles are read again for every request. The server refuses signing keys that are public or shorter than 32 characters. `POST /security/token` does not sign tokens for this audience (`403`).
- **Identity over stdio:** `MCP_STDIO_SUBJECT`, `MCP_STDIO_TENANT` and `MCP_STDIO_ROLES` in the start configuration. The default is a reader of public documents.
- **Unknown arguments are an error,** so a client that sends `user_roles` learns that it has no effect. Callers without a write role do not see the two writing tools.
- **Confirmation:** the server sends the exact action to the client as an MCP elicitation. Any answer except a clear yes changes nothing, also from a client that cannot ask its user.
- **Checks:** `test_phase3_mcp.py` uses a real MCP client. `test_security_owasp_and_mcp.py` scans every tool description and argument for hidden instructions.

---

## 4. Google A2A Protocol Contract (`backend/app/a2a/server.py`)

- **Discovery Card:** `GET /.well-known/agent.json` (`capabilities: {streaming: true, pushNotifications: false, stateTransitionHistory: true}`).
- **Advertised Skills (4):**
  - `enterprise_rag_qa` — Enterprise Grounded RAG Q&A
  - `live_sql_ops_audit` — Live SQL OpsBot Inventory & Incidents
  - `taxonomy_rule_classifier` — Constrained Taxonomy & Rule-Grounded JSON Classifier
  - `multi_agent_research` — Parallel Specialist Subagent Supervisor
- **JSON-RPC 2.0 Methods:** `tasks/send`, `tasks/get`, `tasks/cancel`, `tasks/sendSubscribe` (SSE).
- **Security Controls:** `X-Service-Token` HS256 JWT + `jti` replay rejection (`401`). A role counts only if it is requested, in the token and under the ceiling of the peer (`PEER_AGENT_ROLE_CEILINGS`). The header `X-Peer-Agent-Id` is optional and must match the subject of the token (`403`). Without a token, the peer is anonymous and `public`.

---

## 5. Prometheus Exposition Metrics (`GET /metrics/prometheus`)

`rag_queries_total`, `rag_cache_hits_total`, `rag_crag_fallbacks_total`, `rag_self_rag_retries_total`, `rag_guardrail_triggers_total`, `rag_gdpr_erasures_total`, `rag_steps_out_of_time_total{step}`, `rag_latency_ms_p50`, `rag_latency_ms_p95`, `rag_latency_ms_p99`, `rag_first_token_ms_p50`, `rag_first_token_ms_p95`, `rag_tokens_per_second_p50` (these three only after the first measurement), `rag_corpus_documents_total`, `rag_corpus_chunks_total`, `rag_traces_total`, `rag_audit_chain_valid`, `rag_circuit_breaker_open{service}`, `rag_user_feedback_total{rating}`, `rag_user_satisfaction_rate` (only after the first rating), `rag_bulkhead_saturation_ratio{pool}`, `rag_bulkhead_waiting{pool}`, `rag_bulkhead_rejected_total{pool}`, `rag_drift_psi{signal}`, `rag_drift_questions{signal}`, `rag_refusal_rate`, `rag_llm_tokens_total{kind}`, `rag_judge_answers_total{label}`, `rag_shared_state_connected` (only with `REDIS_URL`), `rag_milvus_connected`, `rag_passages_not_stored`, `rag_oldest_waiting_erasure_seconds`.

- **Drift:** `rag_drift_psi` compares the last 200 questions with the first 200. `signal` is `query_embedding` or `retrieval_score`. The metric is missing, and not 0, until both windows are full.
- **Alert:** `RagInputDrift` in `observability/alerts.yml` fires if a signal stays above 0.25 for 5 minutes. Grafana sends it to `ALERT_URL`, or nowhere if that is not set. The [runbook](../operations-runbook.md) lists all alerts and says what to do for each one.
- **Is it there at all?** The API cannot report its own end, so `RagApiDown` in `observability/operations.yml` asks Prometheus if it still answers. The last three metrics above show a Milvus that is gone, passages that a restart would lose, and an erasure that waits.
- **Without Redis:** if `REDIS_URL` is set and Redis does not answer, `rag_shared_state_connected` is 0, and metrics that nobody can know then, such as `rag_audit_chain_valid`, are missing. Every endpoint that needs a one-time token or the audit log returns `503` with `Retry-After`.
