# Engineering Constitution — Staff+ Production RAG Microservices Platform

> **Spec-Kit Memory Anchor (`.specify/memory/constitution.md`)**
> Every feature, refactor, pull request, and operational change in this repository MUST uphold the nine non-negotiable architectural principles below. Violations are enforced automatically by `pytest backend/tests/ -v` and `.github/workflows/edd.yml`.

---

## Article I — Pre-Filtered Multi-Tenant RBAC (Zero Recall Starvation, Zero Leakage)
1. Authorization (`tenant_id` + `access_roles`) MUST execute **before** dense cosine scoring, BM25 scoring, and Entity Knowledge Graph expansion inside `backend/app/retrieval/hybrid.py`. When Milvus does a search, tenant and roles MUST be part of the query itself, and the app MUST check every hit again: against its own list of allowed passages, or with `PASSAGES_IN=milvus` (`backend/app/retrieval/shared.py`) against the tenant and the roles of the passage.
2. Post-retrieval filtering is strictly prohibited because it risks both unauthorized data exposure and empty top-$K$ result sets (recall starvation).
3. Semantic Cache keys MUST incorporate `(tenant_id, sorted(user_roles), retrieval_mode)` so cached responses can never leak across tenants or privilege boundaries. While an A/B test runs, they MUST also hold the variant, or the two variants would share answers. For a question about an earlier date, they MUST hold that date.
4. Peer agent requests arriving via Google A2A (`POST /a2a`) MUST enforce **Anti-Confused-Deputy role ceilings** (`PEER_AGENT_ROLE_CEILINGS`), intersecting requested roles with the peer's maximum permitted role ceiling and with the roles in its signed token. The name of the peer is the subject of that token.
5. In the HTTP API, name, tenant and roles MUST come only from a signed `X-Service-Token` (`backend/app/security/access.py`). A caller without one is an anonymous reader of public documents in the tenant `default`. A request MAY ask for fewer rights than its token holds; asking for more MUST fail with `403`.
6. Every endpoint MUST either ask for one of the checks in `access.py` or be listed in `OPEN_TO_EVERYBODY`. A test compares both, so a new endpoint fails until somebody decides who may call it.

## Article II — Groundedness, Citation Traceability & Calibrated Abstention
1. Every internal answer MUST cite retrieved chunks via `[Doc i]` inline badges backed by structured `CitationItem` evidence quotes.
2. Raw Cross-Encoder logits MUST be calibrated to `[0, 1]` probabilities and gated by the Corrective RAG (CRAG) threshold (`RELEVANCE_THRESHOLD=0.25`) so low-confidence matches trigger abstention or controlled web fallback rather than hallucination. If the evidence is `sufficient`, the pipeline MUST NOT send the question to the web.
3. The `rrf_breakdown` dictionary on `RetrievedChunk` MUST maintain the exact keys `{"dense", "sparse", "graph"}`; ranking multipliers (`freshness_boost`, `version_boost`) belong on dedicated typed fields.

## Article III — Idempotent, Structure-Aware Ingestion
1. All child chunks MUST use deterministic SHA-256 content-addressable IDs (`chk_<hash>`) so re-ingestion is 100% idempotent with zero duplicate vector poisoning.
2. Chunking MUST preserve Markdown tables, fenced code blocks (never mistaking `#` comments inside code fences for Markdown headers), Python AST / polyglot symbol names, and parent-child context windows.
3. Change Data Capture (`POST /ingest/cdc`) MUST supersede prior document versions cleanly and evict stale semantic cache entries. Old versions are only kept if the operator turns on `DOCUMENT_HISTORY`. Even then, they MUST NOT change the answer to a normal question.
4. An erased or replaced document MUST NOT come back. Every erasure MUST reach the copy in Milvus (`backend/app/retrieval/milvus_copy.py`), and one that Milvus could not do MUST be noted on disk and repeated. More than one API process MUST only run with `PASSAGES_IN=milvus` and `REDIS_URL`, because otherwise the others still hold an erased document or answer, and accept a used token. A saved answer MUST NOT be shown if a passage behind it is gone.

## Article IV — Zero Trust, Secret Hygiene & Tamper-Evident Auditing
1. Internal service-to-service tokens (`backend/app/security/zero_trust.py`) MUST be short-lived (`ttl_sec <= 300s`), signed (HS256), audience-checked, and protected against replay via a one-time `jti` cache that all processes share. If it does not answer, one-time tokens MUST be refused.
2. When `X-Service-Token` is present, invalid, expired, or replayed tokens MUST return HTTP `401`. No token of any kind may be signed or accepted with a key that is public or shorter than 32 characters. Without `ZERO_TRUST_JWT_SECRET`, the first start creates a random key in `.signing/`, which git ignores.
3. `TamperEvidentAuditLogger` (`backend/app/guardrails/audit.py`) MUST sanitize PII, block prompt-injection artifacts, automatically scrub managed secrets via `secrets_provider.redact_secrets()`, and chain every event with SHA-256 (`prev_hash -> event_hash`). All processes MUST write one chain. If an event cannot be written, the API MUST NOT report a success.
4. All documentation, prompts, and MCP tool descriptions MUST remain free of OWASP LLM01/LLM02 and MCP tool-poisoning signatures (verified by `test_security_owasp_and_mcp.py` and `test_docs_spec_kit_completeness.py`).
5. MCP clients send the same token with every request. Their tokens (audience `rag-mcp`) are therefore the only exception to rule 1: they may last up to 12 hours and be used many times. They MUST NOT be accepted by another service or handed out by an HTTP endpoint.
6. The web UI has no login and signs with any role that its user picks. It and all ports of the Compose stack MUST therefore be open to the local computer only.

## Article V — GDPR Article 17 Right to Be Forgotten
1. `DELETE /documents/{doc_id}` MUST surgically remove the target document across Dense vectors, BM25 index, Entity Knowledge Graph, Semantic Cache, CQRS Read Projections, saved agent sessions that read or wrote it, and every other kept answer that used it (conversations, traces, job results, tasks of peer agents), and append an immutable `gdpr_article17_erasure` event to the SHA-256 audit chain.
2. Every way to erase or replace a document MUST use `remove_everywhere` (`backend/app/data/erasure.py`). A store that keeps text made from documents MUST register in `backend/app/data/kept_texts.py`. `test_erasure_everywhere.py` searches the memory and the files of the process and all of Redis, so a forgotten store fails the tests. An erasure that Redis or a crash interrupts MUST be finished later.
3. The audit log MUST NOT hold the text of a document or of a question, because nothing can be erased from it. Titles stay there. A question or an SQL statement is noted by its length and a keyed hash (`fingerprint` in `backend/app/guardrails/audit.py`).
4. `DELETE /people/{subject}` MUST remove what the app keeps under the name of a person: remembered facts, agent sessions, conversations, jobs, tasks of peer agents and the texts of ratings.

## Article VI — Resilient Microservices & Graceful Degradation
1. External/downstream calls (`ollama_llm`, `web_search`, `milvus_vector`, `sql_opsbot`) MUST be isolated behind per-dependency `BulkheadPool` compartments, bounded `retry_with_backoff` with jitter, and `CircuitBreaker` state machines. A call that found no free place says nothing about the health of the dependency, so it MUST NOT be counted as a failure or repeated at once.
2. When Ollama or external search fails (including under gated Chaos Engineering faults), the platform MUST degrade cleanly across `L0_FULL_OPERATIONAL -> L1_EXTRACTIVE_DEGRADED -> L2_LOCAL_HYBRID_FALLBACK -> L3_CACHE_ONLY_SURVIVAL` while preserving core citation-grounded RAG availability.

## Article VII — Decentralized Data Ownership, Sagas & CQRS
1. Each microservice boundary (`retrieval_service`, `sql_opsbot_service`, `compliance_audit_service`, `feedback_service`) owns its datastore via API contracts only (`shared_db_forbidden: True`).
2. Multi-step ingestion and GDPR erasure workflows MUST support Saga compensating rollbacks on downstream failure (`backend/app/data/saga.py`).
3. Write commands update a lock-free materialized `CQRSReadProjection` (`GET /cqrs/read-model`) decoupled from read queries.

## Article VIII — Least-Privilege Multi-Agent & Tool Isolation
1. Specialist Subagents (`retrieval_specialist`, `sql_ops_specialist`, `compliance_auditor`, `web_researcher`) MUST each hold only their minimum required tool scopes and execute under supervisor tracing.
2. Operational SQL access (`backend/app/agent/sql_tool.py`) MUST strictly allow read-only `SELECT` queries on its two tables, reject all DML/DDL mutations, and stop a query that runs too long.
3. When a language model chooses the tools (`backend/app/agent/tool_agent.py`), tenant and roles MUST come from the server. No prompt, tool argument or saved session may set them. Every run MUST have a limit on steps, time and tokens, and every action that adds or deletes something MUST wait until a person approves exactly that action. After the agent has read a restricted document, it MUST NOT send anything to an outside service in that session.
4. The MCP server (`backend/mcp_server.py`) MUST take the caller's name, tenant and roles only from the connection, and MUST reject unknown tool arguments. Adding or erasing a document MUST need a write role and a confirmation of exactly that action.

## Article IX — Eval-Driven & Test-Driven Development (EDD + TDD)
1. Every capability MUST be introduced via TDD (Red -> Green -> Live Verification -> Merge) with zero regressions across the full `pytest backend/tests/ -v` suite.
2. CI (`.github/workflows/edd.yml`) enforces full test passage, zero documentation drift (`test_docs_spec_kit_completeness.py`) and two retrieval checks:
   - **Regression gate:** `python scripts/evaluate.py gate` measures retrieval on the NIST evaluation corpus (`evals/`). It MUST fail when a metric drops more than 0.02 below `evals/ci_baseline.json`, or when a user is given a document that their roles do not allow. A lower expectation MUST be committed together with the reason for it.
   - **Smoke test:** the 5-mode ablation on the 6 questions about the fictional company (`HitRate@3 >= 0.90`, `MRR@3 >= 0.90` for `hybrid_graph_rerank`). It only shows that the pipeline works.
3. Runs that use a language model are started by hand, and their results are saved in `evals/`. The held-out test questions MUST NOT be used for tuning or training. Only labels given by a person may be called human labels, and simulated data MUST be marked as simulated.
4. Before an A/B test starts, its hypothesis, main metric, guardrails and number of users MUST be written down in `backend/app/experiments/plans/`. A plan MUST NOT change after the first user. The report MUST hide the effect until the planned number of users is reached, unless the plan allows early looks. Then its interval MUST hold at every look. The report MUST reject a test with a wrong split.
