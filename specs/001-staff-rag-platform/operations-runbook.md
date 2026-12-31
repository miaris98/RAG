# Deployment, Observability, Chaos & Security Operations Runbook

> **Spec-Kit Artifact:** `specs/001-staff-rag-platform/operations-runbook.md`

---

## 1. Runtime Environments & Deployment Topologies

### A. Fast Local Mode (`.venv` — Recommended for Development & Live Demos)
```powershell
# Terminal 1 — FastAPI Gateway (:8000)
cd backend
..\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Gradio 4-Tab Studio (:7860)
cd frontend
$env:BACKEND_URL = "http://127.0.0.1:8000"
..\.venv\Scripts\python.exe app.py
```

### B. Full Docker Compose Stack (11 Containers)
Services: `fastapi-backend` (`:8000`, healthchecked at `/health/resilience`), `frontend` (`:7860`), `milvus` (`:19530` + `etcd` + `minio`), `attu` (`:9090`), `rabbitmq` (`:5672`, `:15672`), `redis` (no port, because it has no password), `ollama` (`:11434`), `prometheus` (`:9091`), `grafana` (`:3000`).
```powershell
docker-compose config --quiet
docker-compose up -d --build
docker exec -it ollama ollama pull llama3.1
.\.venv\Scripts\python.exe scripts\docker_stack_smoke_test.py
```

### C. Immutable Kubernetes, Service Mesh & Terraform IaC (`deploy/`)
- **Kubernetes (`deploy/k8s/rag-deployment-hpa-netpol.yaml`):** Digest-pinned immutable `Deployment` (`readOnlyRootFilesystem: true`, `runAsNonRoot: true`, dropped Linux capabilities, readiness probe on `/health/resilience`, liveness probe on `/health`), `Service`, `HorizontalPodAutoscaler` (`3..12` replicas @ 65% CPU), `PodDisruptionBudget` (`minAvailable: 2`), and zero-trust ingress/egress `NetworkPolicy`.
- **Istio Service Mesh (`deploy/mesh/istio-mtls-and-traffic.yaml`):** `PeerAuthentication` (`STRICT` mTLS across namespace) + `DestinationRule` connection pools & outlier eviction.
- **Terraform (`deploy/terraform/main.tf`):** Declarative namespace (`istio-injection=enabled`), digest-pinned release config, and Blue-Green track variable.

---

## 2. Observability & Alerting Runbook

- **Grafana (`:3000`):** Pre-provisioned `Staff+ RAG Observability & Audit Dashboard` (`observability/grafana/dashboards/rag_observability.json`) with **14 panels**:
  1. Latency Percentiles (`p50` / `p95` / `p99`)
  2. Queries, Cache Hits, Guardrails & GDPR Erasures
  3. Active Corpus Documents & Chunks
  4. SHA-256 Audit Chain Integrity (`1 = VALID`, `0 = TAMPERED`)
  5. Circuit Breakers Open (`ollama_llm`, `duckduckgo_web`)
  6. User Feedback Ratings & Satisfaction Rate (no rate until the first rating)
  7. P4 Bulkhead Compartment Saturation & Rejections (`milvus_vector`, `ollama_llm`, `sql_opsbot`, `web_search`)
  8. Input Drift (PSI of the questions and of the retrieval scores)
  9. Refusal Rate and Answers That the Judge Calls Supported
  10. Cost: Tokens per Minute
  11. Goals of the Service: Budget Left for 30 Days
  12. How Fast the Budget Is Used Up (1 Hour)
  13. First Word of the Model (`p50` / `p95`)
  14. How Fast the Model Writes (`p50`)
- **An answer feels slow:** compare panels 1 and 13. If the first word is late, look at the search and at the queue before the model. If only the rest is slow, look at panel 14 and at the length of the answers.
- **An alert came:** section 6 says what to do for each one. All alerts are shown at `:9091/alerts`.
- **Gradio Tab 4 (`Compliance Audit & Observability Center`):** One-click live view of the Compliance Dossier, Feedback KPIs, Airbnb Shards & Spotify Clusters, cache stats, P4 Resilience/Discovery/CQRS/Canary/Chaos status, Agoda SQL Inspector, Distributed Trace Span Waterfalls, SHA-256 Audit Ledger, and raw Prometheus exposition.

---

## 3. Graceful Degradation Matrix (`GET /health/resilience`)

| Tier | Trigger Condition | System Behavior | Operator Action |
| :--- | :--- | :--- | :--- |
| `L0_FULL_OPERATIONAL` | All breakers `CLOSED`, Milvus connected, bulkheads healthy | Full Tri-Modal GraphRAG + Ollama LLM + Web Search | Normal operation |
| `L1_EXTRACTIVE_DEGRADED` | `ollama_llm` or `duckduckgo_web` Circuit Breaker `OPEN` | Deterministic citation-grounded extractive synthesis (`core_rag_available: true`). These answers are not kept in the cache | Check Ollama container / GPU memory or disable active Chaos fault |
| `L2_LOCAL_HYBRID_FALLBACK` | External Milvus disconnected (`milvus_connected: false`) | Full Dense + BM25 + Entity Graph served from local hybrid tier | Inspect `milvus-standalone`, `etcd`, and `minio` containers |
| `L3_CACHE_ONLY_SURVIVAL` | `>= 2` Bulkhead pools at `100%` saturation | Shed excess concurrency (`BulkheadRejectedError`), serve Semantic & Labeled caches | Scale replicas via HPA (`maxReplicas: 12`) or tighten Gateway rate limits |

---

## 4. Progressive Delivery & Gated Chaos SOP

### Canary Rollouts & Blue-Green Track Switching
1. Inspect active flags: `GET /ops/feature-flags?subject_key=<tenant_or_user>` (check `X-Release-Track` response header).
2. Ramp Canary deterministically (`5% -> 25% -> 100%`) or cut over Blue-Green track (`blue` -> `green`) via `POST /ops/feature-flags` or Tab 4's **P4 Microservices Ops** accordion.
3. Verify error rate, latency `p95`, and `rag_user_satisfaction_rate` before promoting to `100%`; instant rollback sets `active_release_track: "blue"` or `rollout_percentage: 0`.

### A/B Tests
1. Write a plan in `backend/app/experiments/plans/`, start the API with `EXPERIMENT=<name>`, and run `aa-check` first.
2. Do not change the plan or the rollout percentage while the test runs. The API refuses a changed plan, and a changed percentage can make the report invalid.
3. To stop a test at once, set the flag `experiment:<name>` to `enabled: false` with `POST /ops/feature-flags`. Everybody then gets the normal version. Remove `EXPERIMENT` too, because flags are lost at a restart.

### Gated Chaos Engineering Game-Day Procedure
1. Chaos is **OFF by default**. Enable strictly during game-day or automated tests via `POST /ops/chaos` (e.g., `target="ollama", mode="failure", failure_rate=1.0`).
2. Send a live query via `POST /query-stream` and confirm:
   - `milvus_vector` & `ollama_llm` bulkheads increment `total_acquired`.
   - `llm_circuit_breaker` trips `OPEN` and `GET /health/resilience` transitions to `L1_EXTRACTIVE_DEGRADED`.
   - End users still receive a grounded `[Doc i]` cited response.
3. **Mandatory Cleanup:** Reset chaos (`enabled: false, failure_rate: 0.0, latency_ms: 0`) and confirm `GET /ops/chaos` reports `enabled: false`.

---

## 5. Security, Zero Trust & GDPR Article 17 Procedures

- **Zero Trust Service Token Issuance & Verification:** Every request that needs rights carries a short-lived HS256 JWT (`ttl_sec <= 300`) in `X-Service-Token`. Make one with `python scripts/mcp_token.py --subject NAME --roles admin --for api`. An operator can also request tokens for other services via `POST /security/token`. Replayed `jti` values are immediately rejected (`401`).
- **GDPR Article 17 Erasure:** Call `DELETE /documents/{doc_id}` with a token that holds a write role of the same tenant (or use Tab 4's **Erase Document** control). Confirm `chunks_deleted > 0`, `cache_entries_evicted >= 0`, `cqrs_read_model` omits `doc_id`, and `GET /audit-logs` shows `chain_valid: true` with a new `gdpr_article17_erasure` hash-chained record. If `stored_copy` is `waiting for Milvus`, the erasure is noted in `erasures.sqlite` and tried again when somebody uses the app, at most every 15 seconds. The event `gdpr_erasure_finished_in_milvus` shows that it is done. A `503` about Redis in the middle of an erasure means that the app finishes the rest by itself when Redis is back, or at its next start.
- **Audit Tamper Investigation:** If `rag_audit_chain_valid == 0` or `GET /audit-logs` returns `chain_valid: false`, treat as a P0 integrity incident and follow `RagAuditChainBroken` in section 6.

### API Key Handling
- **Storage:** Keys come only from environment variables. `.env.example` lists the names. Docker Compose passes them on from `.env`, which git ignores. Use a separate key with a spending limit for each environment.
- **Rotation:** Replace each key about every 90 days, and at once when somebody who knew it leaves. `ZERO_TRUST_JWT_SECRET` can change at any time, because service tokens live at most 300 seconds. MCP clients then need a new token. All replicas and the web UI must get the same value. If it is empty, the first start creates a key in the folder `.signing`, which only works on one computer. To replace that key, stop the API, delete the folder and start again.
- **Checks:** `gitleaks` scans every commit in clones that turned on `.githooks/pre-commit`, and the CI workflow scans the whole history. `AGENTS.md` describes the extra limits for AI agents.
- **A key leaked:** 1. Revoke it at the provider first. 2. Create a new one and restart the services. 3. Look through the provider's usage log for calls that are not yours. 4. Then remove the key from the files. It stays in the git history and in copies, so removing it never replaces step 1.

---

## 6. What to Do for Each Alert

Prometheus decides what is an alert, and Grafana sends the message if `ALERT_URL` is set. A test checks that every alert has an entry here. If the whole computer is off, or Grafana is down, nobody sends anything. A computer that wakes up from sleep can raise `RagApiDown` once.

### RagApiDown
The API has not answered for 2 minutes. Users get nothing at all.
1. `docker compose ps` shows if the container `fastapi-backend` runs. `docker logs --tail 100 fastapi-backend` shows why it stopped.
2. Start it with `docker compose up -d fastapi-backend`. If it began after a change, undo the change first.
3. After the start, look at `/health/resilience`, and check in the list of documents that all of them are back.

### RagAuditChainBroken
An entry of the audit log no longer fits the one before it. Somebody or something changed it.
1. **Do not restart the API if it runs without Redis.** Then the log is only in the memory, so a restart deletes the evidence and ends the alert. With `REDIS_URL`, the log is in Redis and stays. Do not empty Redis.
2. Save `GET /audit-logs?limit=2000` with a token of an auditor. It lists all entries that are left.
3. Stop everything that writes: uploads, erasures and approved changes of the agent.
4. Find the first entry whose `prev_hash` is not the `event_hash` of the entry before it, or whose own content no longer gives its `event_hash`. Then find out who had access to the process, or to Redis, at that time.

### RagMilvusDown
The API has not reached Milvus for 5 minutes. Searches still work, because the memory holds the same passages. New documents are not stored, and erasures wait.
1. `docker compose ps` shows the containers `milvus-standalone`, `milvus-etcd` and `milvus-minio`. Milvus needs both others.
2. Start them with `docker compose up -d`. Do not restart the API before Milvus is back, or its memory is empty.

### RagRedisDown
The API has not reached Redis for a minute. It answers most requests with 503, because it cannot check a one-time token or write the audit log. Nothing that was saved is lost.
1. `docker compose ps` shows the container `rag-redis`, and `docker logs --tail 50 rag-redis` shows the reason. A full disk is a common one.
2. Start it with `docker compose up -d redis`. The API finds it by itself within a few seconds, and also finishes the erasures that were interrupted.
3. Do not set `REDIS_URL` to an empty value as a quick way out. Used tokens would work again, and the audit log would begin anew.

### RagPassagesNotStored
Some passages are only in the memory of the API. A restart loses them.
1. If `RagMilvusDown` is there too, repair Milvus first. The API stores the rest when somebody uses it the next time.
2. If Milvus works, look for `Milvus cannot hold` in `docker logs fastapi-backend`. A title or a passage is too long, or a role has a comma in its name. Correct the document and add it again.
3. If the log says that the vectors come from another embedding model, no new document is stored. Go back to the old model, or clear the corpus and add the documents again.

### RagErasureWaits
Somebody erased a document an hour ago, and it is still in Milvus. No search finds it, but the promise to erase it is not kept yet.
1. Repair Milvus, see `RagMilvusDown`.
2. Open the list of documents in the web UI. The API then tries again. If nobody uses the API, it does not try by itself.
3. The event `gdpr_erasure_finished_in_milvus` in `/audit-logs` shows that it is done.
4. Do not delete `erasures.sqlite`. It is the only note of what must still be erased.

### RagModelSwitchedOff
The language model failed several times, so the API leaves it alone for 30 seconds each time. Users get copied passages without a written answer.
1. `docker logs --tail 100 ollama` shows the reason. Often the memory of the graphics card is full, or the model was never downloaded (`docker exec ollama ollama list`).
2. Look at `GET /ops/chaos`. A forgotten chaos test looks the same.
3. With a model of a provider, check its status page and your spending limit.

### RagInputDrift
The live traffic no longer looks like the first 200 questions.
1. `query_embedding`: users ask about other things. Read recent questions in `/traces`, and check if the documents cover them.
2. `retrieval_score`: the best passages fit worse. Check the last change of documents or models.
3. If the change is wanted, delete `backend/monitor_reference.json` and restart the API.

### RagRefusalsRise
More answers than before say that the documents do not hold the answer.
1. Read some of these questions in `/traces`. Do they have passages at all?
2. Without passages: check if documents are missing, and if the users come from another tenant or have other roles than before.
3. With passages: check the last change of the language model or of the prompt.

### RagRefusalsHigh
Most answers say that the documents do not hold the answer. Usually the search finds nothing at all.
1. Check in the list of documents if there are any. After a restart without Milvus there are none.
2. Check if the tenant and the roles in the tokens of the users fit the documents.

### RagGoalBurnsFast
A goal of the service is missed so often that the budget for 30 days is gone within days or hours.
1. If it began after a change, undo the change first and look for the reason afterwards.
2. `search_works` or `answer_works`: look at `/health/resilience` and at the model server.
3. `search_fast` or `answer_fast`: check how many people ask at once, and if somebody adds large documents. The panels 1 and 13 show if the search or the model is slow.

### RagGoalBurnsSlowly
The goal will be missed if it goes on like this. Nobody has to get up at night, but it needs work this week. Look at the same places as for `RagGoalBurnsFast`, and compare with the week before.

### FinetuneStalled
The training runs, but it has not finished a step for 10 minutes. Look at the end of `console.log` and `events.jsonl` in the folder of the run. Another program may use the graphics card.

### FinetuneCrashed
The process ended without a word, or the drive was unplugged. Continue with `python scripts/finetune.py grader --resume RUN`. It starts at the last checkpoint.

### FinetuneFailed
The training ended with an error. `events.jsonl` in the folder of the run holds it. Most often the memory of the graphics card is full: close other programs and continue as for `FinetuneCrashed`.

### FinetuneBrokenLoss
The loss is not a number any more. The training stops by itself. Start a new run with a lower `--learning-rate`.

### FinetuneGpuSlowedByHeat
The graphics card runs at less than 40 % of its speed because it is hot. Turn on the fan cooler, or pause with `python scripts/finetune.py pause`.

### FinetuneDiskLow
Less than 10 GB are free. A checkpoint that does not fit ends the run. Delete checkpoints of old runs in their folders.
