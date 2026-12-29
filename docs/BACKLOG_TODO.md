# Engineering Backlog & Open TODOs

> **Note:** Completed P0–P4 roadmap items are archived in [INDUSTRY_RAG_TODO.md](INDUSTRY_RAG_TODO.md) (which is CI-guarded to remain 100% checked off). Track new incremental improvements and open backlog items here.

---

## Semantic Cache & Retrieval Freshness

- [x] **Selective Relevance-Based Semantic Cache Invalidation on New Document Ingestion**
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
  - **Result:** `document_arrived` clears the answers that a new document could change, and only for people who may read it. The tests are in [test_cache_new_documents.py](../backend/tests/test_cache_new_documents.py). The limit 0.35 from above was a guess, and a rule written before the measurement led to [0.25 (measured on the `dev` questions)](BASELINE.md#saved-answers-and-new-documents). The price: a short new document clears more than half of the unrelated answers too. An age limit for answers is part of R1 below.

---

## Multi-Agent Observability Parity

- [ ] **Surface 8-Stage Retrieval Funnel & Tri-Modal RRF Breakdown in Multi-Agent Subagents UI**
  - **Problem:** `POST /agent/orchestrate` (`backend/app/agent/subagents.py`) and `run_multi_agent_supervisor_ui()` (`frontend/app.py`) display subagent summaries and the supervisor waterfall, omitting the 8-stage retrieval funnel and per-chunk RRF `(D / S / G)` explainability table shown in `Stream Live (SSE)`.
  - **Proposed Solution:** Attach `retrieval_funnel` and `retrieved_chunks` from `retrieval_specialist` onto `OrchestrateResponse` and render them in Tab 2's telemetry panel.

---

## Fine-Tuning Experiments

- [ ] **Test the fine-tuning techniques listed in [FINE_TUNING_TODO.md](FINE_TUNING_TODO.md)** (weight-update methods, training objectives and common claims, all on one shared task). The first stage is done, and no tuned model was adopted.

---

## Methods That Companies Use in Production

Collected on 2026-12-29. Every item names the gap in this app, the usual term, tools that do it, and how to know that it is done. The tools were read about and not tried yet. All of them can run on one computer without a paid plan, except where it says so.

### Search

- [x] **Find the step that loses evidence, and repair it** (multi-stage retrieval, recall per stage)
  - **Gap:** On the 48 `dev` questions with an answer, the 15 passages for the reranker hold 0.812 of the evidence, the 5 best by its raw score hold 0.740, and the 5 that the search returns hold 0.698.
  - **Done when:** A report shows the evidence after every step, and a repair passes a rule that was written down before the run.
  - **Result:** The last step threw out useful passages, and it is gone. The evidence found rose from 0.320 to 0.352 on 572 questions in everyday words ([report](../evals/reports/last-step.md)).
- [ ] **Check if the reranker is worth its time** (ablation study)
  - **Gap:** It needs most of the time of a search. Without it, the search found as much evidence or more, but the model would read nearly twice as many passages.
  - **So far:** In step 2 of [specification 003](../specs/003-scale-out/plan.md), 48 questions were too few to rule out a loss of 0.05 of the evidence, so it stays. It needs less than half of its old time now.
  - **Done when:** Answers, refusals and time are compared with and without it, with a relevance limit set for each. This needs the language model for about an hour.
- [ ] **Stop shared words from pushing out good passages** (score fusion)
  - **Gap:** For questions in everyday words, the 5 best passages hold 0.393 of the evidence by the raw score, and 0.353 after the shared words are mixed in.
  - **Done when:** A smaller weight passes a rule that was written down before the run, on questions that were not used here.
- [ ] **Find passages for questions in everyday words** (vocabulary mismatch, query rewriting)
  - **Gap:** The three searches find 0.564 of the evidence for them, and 0.904 for questions in the words of the documents. Nothing later in the search can repair that.
  - **Tools:** The search already has rewriting and a model from the comparison of embedding models. A model trained on such pairs is another way.
  - **Done when:** The evidence found by the first searches rises clearly, and the other questions lose nothing.
- [ ] **Learn the ranking from real clicks and ratings** (learning to rank, hard negatives)
  - **Gap:** The reranker was never trained on questions of our users. The first try with generated questions made it worse.
  - **Tools:** The `sentence-transformers` trainer that is already used. OpenSearch and Vespa have learning to rank built in.
  - **Waits for:** Real users. A passage that was shown and not clicked is only a weak sign that it is wrong.

### Scale

The first two are planned in [specification 003](../specs/003-scale-out/spec.md), with success criteria, order and risks.

- [ ] **Move the keyword search out of the API process** (stateless service)
  - **Gap:** BM25, the entity graph and a copy of all passages are in the memory of every API process.
  - **Tools:** Milvus from version 2.5 on has BM25 built in. The Compose file uses 2.3.0.
  - **Done when:** A document that one API process added is found by a second one without a restart, and the search finds no less evidence.
- [x] **Run the reranker as its own service** (model serving, dynamic batching)
  - **Gap:** One API process took about 1.5 searches per second in time, because the reranker worked on one search at a time.
  - **Tools:** Text Embeddings Inference (TEI). For language models: vLLM.
  - **Done when:** The load test shows the requests per second before and after.
  - **Result:** Done in another way. Of six ways, the same model in the ONNX format inside the API process was the fastest without a loss, and TEI was slower on this processor. One process now takes 4 searches per second ([comparison](../evals/reports/reranker-ways.md), [load test](../evals/reports/load-test.md)).
- [ ] **Run the search model in the ONNX format too** (model serving, quantisation)
  - **Gap:** At 6 searches per second, the questions wait longest for their vectors, because PyTorch makes one at a time. The search model with PyTorch also needs 687 MB of the 1,267 MB of an API process.
  - **Done when:** The vectors are the same or the evidence is not worse, and the load test shows the rate and the memory before and after.
- [ ] **Never lose a document while Milvus is down** (dual-write problem, transactional outbox)
  - **Gap:** A document that was added while Milvus was down is only in memory until Milvus is back. A restart loses it.
  - **Tools:** An outbox table in a database, with Debezium and Kafka in big systems. A small table and the RabbitMQ that is already there may be enough here.
  - **Done when:** A test stops the app between the two writes, and the document is complete after the start.

### Access

- [ ] **Login for people** (single sign-on, OpenID Connect)
  - **Gap:** The web UI signs for whoever opens it.
  - **Tools:** Keycloak.
  - **Done when:** The API takes name, tenant and roles only from a login, and the ports can be opened to other computers.
- [ ] **Rights for single documents and teams** (relationship-based access control)
  - **Gap:** Rights hang on roles only. "Everybody in this project may read it" is not possible.
  - **Tools:** OpenFGA. The check must stay before the search, as the constitution asks.
  - **Done when:** The test with thousands of random rights also passes with relations.

### Safety and Quality

- [ ] **Attack the app with tools that others wrote** (red teaming, indirect prompt injection)
  - **Gap:** All attacks in the tests were written by the same author as the protections.
  - **Tools:** garak to explore, PyRIT for longer attacks, promptfoo to repeat them in CI.
  - **Done when:** A report lists what got through, and each hole has a test.
- [ ] **Compare our own evaluation with a known framework** (evaluation frameworks)
  - **Gap:** Judge, scores and statistics are own code, so nobody can compare our numbers with others.
  - **Tools:** Ragas, DeepEval.
  - **Done when:** The same saved answers are graded by both, and a report shows where they disagree.
- [ ] **Read tables and columns in PDF files correctly** (layout-aware parsing)
  - **Gap:** PDF files are read with `pypdf`, which was never measured on difficult tables.
  - **Tools:** Docling. Unstructured is an alternative, its better table reader is in the paid plans.
  - **Done when:** Both readers are compared on the same pages with known table values.

### Agent and Experiments

- [ ] **Let an agent run survive a crash without a second request** (durable execution)
  - **Gap:** After a crash, a run goes on only when the same request is sent again.
  - **Tools:** Temporal with its LangGraph plugin.
  - **Done when:** A test stops the process in the middle, and the run finishes by itself with every change made once.
- [x] **Look at an A/B test early without false alarms, and need fewer users** (sequential testing, CUPED)
  - **Gap:** The report may only be read at the end, and every test needs the full number of users.
  - **Tools:** GrowthBook has both in its paid plans. The formulas are public, so own code with the simulator of this repository is enough.
  - **Done when:** 1,000 simulated tests with ten looks each keep the promised rate of false alarms.
  - **Result:** Ten looks give 1.4 % false alarms instead of 20.1 %, if the plan says `early_looks` ([report](../evals/reports/ab-test-check.md)). It saves users only if the effect is larger than planned. CUPED is checked with simulated users, and the app cannot use it yet.
- [ ] **Use what is known about a user from before a test** (CUPED in the app)
  - **Gap:** Each test stores another hash of the user, so nothing connects them to their earlier ratings. That protects them, and this protection would have to change.
  - **Waits for:** Real users who rate often, and a decision about their privacy.
- [ ] **Check if better scores here mean happier users** (offline-online gap)
  - **Gap:** No real user has taken part in an A/B test yet.
  - **Waits for:** Real users.
- [ ] **Look again at the names in the traces** (OpenTelemetry conventions for generative AI)
  - **Gap:** The app uses these names, but the standard is not final and can still change.
  - **So far:** On 2026-12-29 all names were compared with the first release (v0.1.0 of 2026-11-21), and a test keeps it that way. One name is newer than that release. Three missing values were added. The release itself is still marked "Development".
  - **Done when:** The names are compared with the first stable version.
