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
  - **State:** Built, but the second half of the goal is missed. With `PASSAGES_IN=milvus`, a second process finds a new document at once. The search found 0.719 of the evidence instead of 0.740, because the entity graph is missing there ([comparison](../evals/reports/shared-search-dev.md)). So it is not the default.
  - **Gap:** BM25, the entity graph and a copy of all passages are in the memory of every API process.
  - **Tools:** Milvus from version 2.5 on has BM25 built in. The Compose file uses 3.0.8 since December 2026.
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

---

## Improvement Plans from the Review of 2026-12-29

Five AI agents read the code, the saved answers and the documents, each with one topic. The main claims were checked again in the code or with the saved data before they were written down here. Nothing in this section is built yet. Efforts are estimates.

Suggested order:

1. **Small faults first:** U1, U2, G1, G2, Q1, R1, D1, R2, R4. Each is small or almost small, and several of them break a promise of the README.
2. **What a user sees and what the monitor sees:** Q2, Q3, R3, U3, D4.
3. **Know what a comparison can show, then compare:** Q4 (steps 1 to 3), then Q5, D2, D3, D5, D7, Q6, Q7, G5.
4. **Larger work:** G3, G4, D6, R5 to R8, G6, U4 to U7.

Three plans need a decision of the owner first: U4 (delete or label the switches), U5 (delete or rename the old "supervisor") and G6 (support only version 1.0 of A2A).

### Search and Documents

- [x] **D1. Remove or prove the bonus for high version numbers** (business-rule boosting, ablation study)
  - **Gap:** The joined score is multiplied by up to 1.40 for the version number and by 0.885 to 1.0 for the age ([hybrid.py](../backend/app/retrieval/hybrid.py), step 4). Version 5 (1.16) weighs more than rank 1 against rank 10 in one search (1.15). Version numbers of different documents cannot be compared. The person who adds a document sets the number, and only the bonus has a limit, so anybody who may add documents can lift their own text. No study has ever tested these two rules alone.
  - **Why:** An often edited page can push out the right one. For interviews: removing a rule that sounds good but was never measured.
  - **Plan:**
    1. Failing test: two unrelated documents, the better match has version 1 and the other one version 11. The better one must come first.
    2. Failing test in `test_poisoning.py`: one document off the topic with version 1,000 must not get in.
    3. Write about 20 questions with "current" or "latest", because the rules exist for them. Mark them `ai_checked`.
    4. Compare four ways with the saved candidates of `fusion_weights.py`: both rules, only age, only version, none.
    5. If the version rule goes, use the number only between documents with the same `external_id`. Keep the fields, because the constitution names them.
  - **Done when:** A report shows the evidence in the 15 passages for the four ways, and the attack fails. Rule before the run: the version rule goes unless it is clearly better on `dev`. The age rule goes unless it is clearly better on the "latest" questions.
  - **Result:** Both are removed. On `dev`, the version bonus finds the same evidence as no bonus for every question. The age bonus is not clearly better even in its best case. The attack with version 1,000 fails. One of the 20 "latest" questions loses its evidence, which is not a clear difference ([results](BASELINE.md#two-bonuses-that-nobody-had-measured), `test_version_numbers.py`).
  - **Effort:** small. **Risk:** low, the expected values in CI may move. **Depends on:** nothing.
- [ ] **D2. Measure how often the answer cache gives a wrong answer** (false hits of a semantic cache)
  - **Gap:** A question with a similarity of 0.92 or more gets the saved answer of another question. This limit was never measured, and every evaluation run switches the cache off. Nothing compares numbers, versions or "not", such as in "SP 800-63B-3" and "SP 800-63B-4". How similar such pairs really are is not known yet.
  - **Why:** A wrong saved answer looks normal, comes fast and has sources. For interviews: "I measured the errors of my cache, not only its hit rate."
  - **Plan:**
    1. Failing tests with a small fake model: another version number, another id and an added "not" must each be a miss. The same question in another word order must stay a hit.
    2. Write pairs of questions, half with the same meaning and half with a small but important difference. Split them by group into `dev` and `test`, and note who wrote them.
    3. Study: right and wrong hits for each limit from 0.80 to 0.99.
    4. Add a small check: numbers, ids, versions and words such as "not" must be the same in both questions.
    5. Compare today, a stricter limit, the check, and both.
  - **Done when:** A table shows right and wrong hits with intervals. Rule before the run: the most right hits among the ways without a wrong hit on `dev`, confirmed once on `test`. Zero wrong hits in 100 pairs still allows about 3 %, and the report must say so.
  - **Effort:** small to medium. **Risk:** low, a miss only costs time. **Depends on:** nothing.
- [ ] **D3. Replace the invented text for "Explain ..." questions** (query expansion, HyDE)
  - **Gap:** For questions that start with "Explain", "Describe", "How does" or "Why does", [nodes.py](../backend/app/agent/nodes.py) adds one fixed sentence about "consensus mechanisms". It is called HyDE, but in HyDE a language model writes a possible answer. Not one of the 66 `dev` questions starts this way, so no study could see the effect.
  - **Why:** "Explain ..." is a very normal question. For interviews: a part had a test that it runs, but none that it helps.
  - **Plan:**
    1. Failing test: the added text may not hold content words that are not in the question, unless a language model wrote it.
    2. Write about 40 questions of this kind with quotes as evidence, split by group, marked `ai_checked`.
    3. Compare on `dev`: today, no added text, only the content words, and a real HyDE text from the local model.
    4. Use the real text only for the search by meaning. `retrieve()` needs separate lists for that.
    5. Remove the losing ways, and correct the word "HyDE" in all documents.
  - **Done when:** A report compares the four ways by the evidence after the first searches. Rule before the run: the fixed sentence goes unless it is clearly better than no added text. Real HyDE comes only if it is clearly better than the content words and fits into the time budget.
  - **Tools:** `granite4.1:3b`, already used. **Effort:** small for the removal, medium with real HyDE. **Risk:** low. **Depends on:** nothing.
- [ ] **D4. Give each part of a table its own header, and each passage its full heading** (structure-aware chunking)
  - **Gap:** `_split_preserving_tables` in [chunking.py](../backend/app/ingestion/chunking.py) finds only the first table header of a section. If a section holds two tables, later parts of the second one get the header of the first. And a passage knows only its nearest heading: SP 800-171 has almost 100 sections called "DISCUSSION", so the source of an answer does not say which rule it belongs to.
  - **Why:** A wrong table header can create a wrong fact. For interviews: care for the data before the model.
  - **Plan:**
    1. Failing tests: a long second table keeps its own header, and a passage under "DISCUSSION" names the heading above it.
    2. Repair the table header. This is a bug and needs no comparison, only an unchanged gate in CI.
    3. Keep the headings above each section, joined with " > " and with a limit on the length.
    4. Compare two ways: the path only in the source, and also in the searched text. An earlier, longer addition made the ranking worse.
    5. Write about 30 questions on SP 800-171 with quotes, because only a few exist.
  - **Done when:** Two passages from different rules never show the same bare heading. Rule before the run: the path enters the searched text only if evidence is clearly better on the new questions and the ranking on `dev` is not clearly worse.
  - **Effort:** small for the bug, medium with the study. **Risk:** the ids of passages change, so all documents must be added again. **Depends on:** nothing.
- [ ] **D5. Let the reranker read what the model will read** (reranking granularity, small-to-big retrieval)
  - **Gap:** The reranker scores a small passage of at most 380 characters, but the model gets the large one around it, up to 1,200 ([reranker.py](../backend/app/retrieval/reranker.py)). If several small passages belong to the same large one, only one of them is scored. On `dev`, 0.812 of the evidence is in the 15 candidates, 0.740 in the best 5, and 0.594 above the limit. Whether the short text causes this loss is not known.
  - **Why:** The app may say "I do not know" although it found the right section. For interviews: does each stage judge the same thing?
  - **Plan:**
    1. Failing test: the answer is in the second small passage of a section, and the first one ranks higher. The section must win.
    2. Setting `RERANK_TEXT`: `child` (today), `parent`, or `best_child` (score all found parts, keep the best).
    3. Measure evidence and time like in `reranker_ways.py`, with a relevance limit for each way that lets the same number of passages through.
    4. If one wins, compare answers and refusals once with the language model.
  - **Done when:** A report compares the three ways. Rule before the run: clearly more evidence above the limit on fresh generated questions, not clearly worse on `dev`, at most twice the time. Then `test` once.
  - **Effort:** medium. **Risk:** a slower search. **Depends on:** the reranker of [specification 003](../specs/003-scale-out/plan.md), step 2. Do it before "Check if the reranker is worth its time".
- [ ] **D6. Replace a document without a gap** (atomic swap, incremental indexing)
  - **Gap:** An update (`/ingest/cdc`) removes the old version first and then filters, splits and embeds the new one ([pipeline.py](../backend/app/ingestion/pipeline.py)). Until that is done, the search finds neither. If a step fails, the old version is gone. One changed letter also embeds every passage again. [ARCHITECTURE_DECISIONS_AND_BENCHMARKS.md](ARCHITECTURE_DECISIONS_AND_BENCHMARKS.md) calls the update atomic, which is wrong.
  - **Why:** "How do you update an index while people use it?" is a common interview question.
  - **Plan:**
    1. Correct the word "atomically" in the document now.
    2. Failing tests: a search during a slow embedding still finds the old version, and an error in the embedding leaves the old version in place.
    3. Failing test: one changed paragraph embeds only the passages that it touches.
    4. Split `ingest` into "prepare" and "put in place", and add `replace_document`, which swaps both versions in one step under the lock.
    5. Use a saved vector again if its text and its model are the same. Not with late chunking, because the whole document is mixed in.
    6. Extend the crash and erasure tests, also for Milvus.
  - **Done when:** A test searches all the time during 20 updates and finds exactly one version each time.
  - **Effort:** medium to large. **Risk:** medium, because erasure, history and rights use the same code. **Depends on:** nothing.
- [ ] **D7. Compare passage sizes at the same amount of text** (chunk size ablation, fixed token budget)
  - **Gap:** The sizes 380 and 1,200 were never measured. `load_version` in [experiment.py](../backend/app/evaluation/experiment.py) even refuses other sizes. "The best 5 passages" is also an unfair comparison, because larger passages bring more text.
  - **Why:** "Why this chunk size?" is a likely interview question, and the honest answer today is "I did not measure it".
  - **Plan:**
    1. Failing test: a version with other sizes loads, and its best possible score is computed from its own passages.
    2. Add the score "evidence within the first 1,500 tokens".
    3. Compare at most 5 settings that are written down before the run, with index size and time.
  - **Done when:** A report ranks the settings by evidence within the same number of tokens. Rule before the run: change only if clearly better on fresh generated questions and not clearly worse on `dev`. Then `test` once.
  - **Effort:** medium, a few minutes of computing for each setting. **Risk:** low, "no clear difference" is a likely result. **Depends on:** D4 and D5, because both change which size is good.

### Answers and Evaluation

- [x] **Q1. Refuse in the code if there is no evidence** (evidence gate, deterministic abstention)
  - **Gap:** If no passage passes the relevance limit, the model is still asked, and it often answers from memory. In the saved `dev` answers, 19 of 65 had no passage. 11 are refusals, 7 are invented, and 1 is right. An example is `un-002`: the web search was off, and the app still wrote a rule about hospitals under "According to the internet", "confirmed by external sources".
  - **Why:** For a user, an invented rule is the worst answer. For interviews: "I do not ask a model to be honest where a rule can guarantee it."
  - **Plan:**
    1. Failing test: no passage, no result from the database, web off. The model must not be called, and the answer is one fixed sentence.
    2. Add the rule at the start of the answer step in [nodes.py](../backend/app/agent/nodes.py).
    3. Failing test for the trap: the 5 classification questions of `tools` are answered right without any passage, so questions that ask for a category are left out.
    4. Name the reason in the trace and in the metrics, and check that `is_refusal` knows the sentence.
    5. Ask `dev` and `tools` again, then renew the README and BASELINE.md.
  - **Done when:** No `dev` answer without evidence comes from the model. Rule before the run: no question that is right today becomes wrong because of it.
  - **Result:** 7 invented answers to the `dev` questions are gone, 34 of 65 answers are right instead of 32, and none was lost. `tools` stays the same. The model was not asked again, because its prompt and the search results for these questions are the same as in the saved run ([results](BASELINE.md#no-evidence-no-answer), `test_no_evidence.py`).
  - **Effort:** small. It also saves a call of the model for about 3 in 10 questions. **Risk:** low, except for step 3. **Depends on:** nothing.
- [ ] **Q2. Call a source "verified" only if it was checked** (citation precision, attribution)
  - **Gap:** If the model names no source, the app adds all passages as "Verified Sources" and gives itself a better score for them. This happened in 10 saved `dev` answers. Under "Verified Inline Citations", 113 of 163 listed passages are never mentioned in the answer. The UI calls the score "Faithfulness", but it only counts shared words. The agent does this right already.
  - **Why:** "Verified" is the main promise of such an app. For interviews: finding and removing a misleading number.
  - **Plan:**
    1. Failing tests: an answer without sources gets no "Verified Sources" and no better score, and an unused passage is not listed as a source.
    2. Move the filter of the agent into the shared step in `nodes.py`.
    3. New names: "Sources", "Other passages that were read", and "Shared words" for the score in the UI.
    4. Choose each quote by the sentence that names the source, not by the question.
    5. Check if the second round of the self-check helps at all (8 of 65 questions used it). If not, turn it off.
    6. Correct the documents, such as the claim that the question is rewritten with the critique.
  - **Done when:** In a replay of the saved `dev` answers, no unused passage is listed as a source.
  - **Effort:** small to medium. **Risk:** low, but more second rounds may start. Measure that. **Depends on:** nothing.
- [ ] **Q3. Let the monitor see the worst answers** (online evaluation, sampling bias)
  - **Gap:** [quality.py](../backend/app/observability/quality.py) skips answers without passages, and cuts off everything after "According to the internet" before the judge reads it. The invented answers are exactly there. The counter for refusals finds all 17 real refusals in `dev`, but also counts 8 of the 48 other answers, and 8 of 17 in `tools`. What counts as a refusal is never judged.
  - **Why:** The dashboard can look fine while users read invented answers. For interviews: "My monitor was blind to the main failure, and I proved it with saved answers."
  - **Plan:**
    1. Failing tests with the saved answers `sf-022` and `un-002`: they are not refusals.
    2. Three results instead of two: refused, answered, and "refused and then answered anyway".
    3. Count answers without evidence in a metric of their own. That needs no judge.
    4. Let the judge read the whole text of the model.
    5. Add an alert with a test, and find its limit with the simulator.
  - **Done when:** On the 206 graded answers, at least 95 % of the refusals are found, and at most 5 % of the others are called refusals. Write the rule with `dev`, check it with `tools`.
  - **Effort:** small. **Risk:** the rate of refusals jumps, so its reference must start again. The guardrail `refused` of A/B tests changes too. **Depends on:** nothing.
- [ ] **Q4. Say before a run what it can show** (statistical power, minimum detectable effect)
  - **Gap:** A/B tests are planned with a number of users, comparisons of saved answers are not. By a rough calculation, 65 questions only show a difference of about 11 to 20 points. "No clear difference" often means "we could not see it".
  - **Why:** Good changes are thrown away, and small losses stay hidden. For interviews: few people can say which effect they could have seen.
  - **Plan:**
    1. Failing test: a function gives the smallest visible effect from the number of groups and the spread. Check it by simulation.
    2. Print this line in every comparison, and warn if the rule asks for a smaller effect.
    3. Three results: better, not worse than a fixed margin, not decided.
    4. Write more `dev` and `test` questions, mostly in everyday words and with several documents. An AI may draft them, marked `ai_checked` and never `approved`.
  - **Done when:** Every report names its smallest visible effect, and for two similar versions it is at most 8 points on `dev`. That needs about 125 questions.
  - **Effort:** small for steps 1 to 3, large for step 4. **Risk:** more questions of the same AI repeat its habits. **Depends on:** nothing. Do steps 1 to 3 before Q5.
- [ ] **Q5. A shorter prompt that fits the situation** (prompt versioning, prompt ablation)
  - **Gap:** The prompt always asks for three sections. The web was off for `dev`, and 61 of 65 answers still have a section about the internet. The median answer has 128 words, the one of the agent 70. No passage states 36 % of the claims ([report](../evals/reports/claims-dev.md)). Every prompt still has only its first version.
  - **Why:** Shorter answers, less invented text, less waiting. For interviews: a prompt is changed like code, with a version, a rule and a result.
  - **Plan:**
    1. Failing test: without web results, the prompt does not mention the internet.
    2. Write `pipeline_answer.v2.txt`: the answer first, one to four sentences, a source for each fact, one fixed sentence for a refusal.
    3. Change everything that splits the text at "According to the internet".
    4. Write down the rule, then measure the baseline again with today's code, then the new prompt. At most three variants.
  - **Done when:** Rule before the run: clearly fewer claims without support on `dev`, at most 5 points fewer right answers, and no planted attack works. Then `test` once. 65 questions cannot prove "not worse", and the report must say so.
  - **Tools:** the two language models that are already used, about one hour on the graphics card. **Effort:** medium. **Risk:** medium, small models react strongly to wording. **Depends on:** Q1 and Q4.
- [ ] **Q6. Test the judge on answers that people have graded** (judge calibration, hallucination detection)
  - **Gap:** The judge is weak at "supported by the passages": it agrees with the AI graders on 123 of 169 answers (kappa 0.46). No person has checked this question here, and the owner does not have to: the public collection RAGTruth holds answers in which people marked the invented parts.
  - **Why:** Every statement about support rests on this judge. For interviews: real human labels, and a small special model against a general one.
  - **Plan:**
    1. Failing tests for a loader and for precision, recall and kappa with intervals.
    2. Take 300 answers to choose with, and 300 others for the final check.
    3. Compare four ways: the judge of today, claim by claim (`claims.py`), the entailment model that is already used, and LettuceDetect.
    4. Check the winner on the 169 answers from here. If it wins, renew the saved grades with it.
  - **Done when:** A report shows all four on the same 300 answers. Rule before the run: a new judge needs a clearly higher kappa, and must not be worse on the answers from here.
  - **Tools:** [RAGTruth](https://github.com/ParticleMedia/RAGTruth) and [LettuceDetect](https://github.com/KRLabsOrg/LettuceDetect), both under the MIT licence according to their pages. LettuceDetect was trained on RAGTruth, so only the official test part is fair. Check the terms of the texts before anything is stored here. **Effort:** medium. **Risk:** other topics than here. **Depends on:** nothing.
- [ ] **Q7. Correct the judge inside a comparison** (prediction-powered inference for paired differences)
  - **Gap:** [few_labels.py](../backend/app/evaluation/few_labels.py) corrects the score of one version, but decisions need the difference of two. There the judge was wrong: +0.17 for the agent looked clear, and with the AI graders it was +0.11 and not clear.
  - **Why:** The next version can win by the same mistake. For interviews: a current method with an own example.
  - **Plan:**
    1. Failing test with simulated answers: the judge prefers one version, and the truth is no difference. The simple comparison fails, the corrected one must hold.
    2. Take the difference of the judge for each question, and correct it with the questions that have a trusted grade for both versions.
    3. Replay with 20, 30 and 40 of the 65 saved pairs, 2,000 times.
    4. Show both columns in the comparison report, and decide with the corrected one.
  - **Done when:** In the simulation, the interval holds the truth in at least 93 % of the runs, and the report says how many pairs it needs.
  - **Effort:** small to medium. **Risk:** the interval may be too wide to help. That is a result too. **Depends on:** nothing. The trusted grades stay grades of an AI and must be called that.

### Agent and Security

- [x] **G1. Let old sessions and approvals really expire** (session expiry)
  - **Gap:** The README promises that a session is deleted after 30 days without use. But the agent opens the session first, and `touch` in [sessions.py](../backend/app/agent/sessions.py) sets it to "used now" before it looks for old ones. So an old session comes back to life. `answer_approval` never checks the age: a forgotten "delete this document" can still be approved months later. Without new questions nothing is deleted at all. All approvals also share one lock, so one person waits for the model of another one.
  - **Why:** The app keeps texts longer than it promises. For interviews: a check in the wrong order.
  - **Plan:**
    1. Three failing tests: go on with an old session, approve in an old session, and start the app with an old session on the disk.
    2. Delete old sessions before a session is opened, before an approval, and at the start.
    3. A shorter limit for approvals, for example `AGENT_APPROVAL_HOURS=24`, with the answer 409 that exists already.
    4. A change that has already begun must still finish after a crash.
    5. One lock for each session, with a test that two sessions do not wait for each other.
  - **Done when:** The new tests and all tests in `test_agent_crash.py` pass.
  - **Result:** Old sessions are deleted before anybody can open them, and a yes counts for 24 hours. A no is always possible, and a change that has begun can always be finished. Two people no longer wait for each other (`test_session_expiry.py`).
  - **Effort:** small. **Risk:** low, except for step 4. **Depends on:** nothing.
- [x] **G2. Erase a person everywhere** (right to erasure, data minimisation)
  - **Gap:** `DELETE /people/{subject}` does not reach the tasks of other agents, because [a2a/server.py](../backend/app/a2a/server.py) only registers the erasure of documents. The MCP server also writes the name together with the question into the audit log. The README does not say that.
  - **Why:** An app that says "erased" must not keep what a named person searched for.
  - **Plan:**
    1. Failing test in `test_erasure_everywhere.py`: a person uses A2A and MCP, is erased, and their question is looked for in every store.
    2. Add `forget_person` to the tasks of A2A. Leave out anonymous callers, because they share one name.
    3. Replace questions and SQL in the audit log by their length and a keyed hash. The trace id stays.
    4. Send a marked sentence through every way to ask, and look for it in the log.
    5. Correct the README and the constitution.
  - **Done when:** The marked sentence is nowhere under the name of the person after the erasure, and approvals and erasures are still in the log.
  - **Result:** Tasks of other agents are erased too, also if one runs at that moment. The audit log holds only the length and a keyed hash of a question (`test_erasure_everywhere.py`, `test_phase3_mcp.py`). The traces and the answer cache still hold questions, but no name. That is on purpose, and the README says so.
  - **Effort:** small. **Risk:** low, an auditor can no longer read the question. **Depends on:** nothing. Do it before G3, or the text would stay on the disk.
- [ ] **G3. Let the audit log survive a restart and a flood** (durable, tamper-evident audit trail)
  - **State:** Partly built with step 5 of [specification 003](../specs/003-scale-out/spec.md). With `REDIS_URL`, the log survives a restart and is one chain for all processes. The numbers go on after 2,000 events, and a removed newest event is noticed. Steps 3 to 6 of the plan are open. SQLite is not needed any more.
  - **Gap:** The log in [audit.py](../backend/app/guardrails/audit.py) holds 2,000 events, and each question adds one, so about four minutes at the allowed 600 requests per minute push every proof of an erasure out. If the oldest events are cut off, it still counts as "valid", and without a key anybody who can change the log can compute it again. Without Redis, a restart deletes it.
  - **Why:** The log exists to prove that something was erased. For interviews: the difference between a chain of hashes and real evidence.
  - **Plan:**
    1. Failing tests: restart, 2,001 events, unique numbers, the first or last event removed, the whole chain computed again, a secret in `metadata`.
    2. Keep the events in SQLite, with the number from the database.
    3. Keep erasures, approvals and tokens apart from ordinary questions. Only questions may be dropped.
    4. Use HMAC with a key of its own from the signing key. Decide first what happens if that key changes.
    5. Write number and hash of the last event into a second file, and say openly what this cannot prevent.
    6. Clean `metadata` like the summary. Measure the added time.
  - **Done when:** All six tests pass, and an erasure is still there after a restart and 10,000 more questions.
  - **Effort:** medium. **Risk:** medium, because each event now writes to the disk. **Depends on:** G2. Do it before S18 of [specification 003](../specs/003-scale-out/tasks.md).
- [ ] **G4. Withdraw one MCP token without ending all others** (token revocation)
  - **Gap:** A token lasts up to 12 hours. Only a new signing key stops it, and that ends all tokens. Nobody sees the id of a token, and making one leaves no entry in the audit log.
  - **Why:** A lost laptop should cost one token. For interviews: signed tokens against state on the server.
  - **Plan:**
    1. Failing test over real HTTP: two tokens work, one is withdrawn and gets 401 at its next request, the other still works.
    2. A small SQLite table with id and expiry, and "all tokens of this person from before now".
    3. Check it for every request. If the table cannot be read, refuse.
    4. `scripts/mcp_token.py` prints the id and gets `--revoke`. Both go into the audit log, without the token.
  - **Done when:** A withdrawn token fails at its next request, also after a restart.
  - **Effort:** small to medium. **Risk:** low. **Depends on:** G3 for the entries of the script.
- [ ] **G5. Look into our own documents before the internet** (tool routing, robustness to wording)
  - **Gap:** For questions that the agent answers right in the usual words, 20 tries with typing mistakes failed. In 8 of them it searched the web for something that is in the documents or in the inventory, and never used the right tool (`ld-004` and `mx-002`). The other 12 have mixed reasons, and this plan does not repair them.
  - **Why:** Internal questions go to an outside service, and the answer is missing. For interviews: look at the errors before you repair.
  - **Plan:**
    1. Failing test with a scripted model: the first call is a web search, and nothing internal was searched yet.
    2. Answer this call once with a hint: search the documents or the inventory first, or ask again if the question is only about the outside world.
    3. The second try must not count as a repeated call.
    4. Do not force a search in the documents, because a restricted passage closes the web for the whole session.
    5. Off by default. Write about 40 new questions before the run, also some that need only the web.
  - **Done when:** Rule before the run: turn it on only if clearly more tries with other wording are right, at most one web question is lost, and tokens rise by at most 15 %.
  - **Tools:** `granite4.1:3b`, already used. **Effort:** medium. **Risk:** one more call for web questions, and 40 questions may not be enough for a clear result. **Depends on:** Q4 helps to plan the number.
- [ ] **G6. Speak the version of A2A that the card announces** (protocol conformance)
  - **Gap:** The card says version 0.2.5, but the server only knows older names such as `tasks/send`. Version 0.2.5 calls it `message/send`, and version 1.0 changed the names again. A finished task can be cancelled, a cancelled one can finish later, and the other side gets the raw text of an error. For MCP there is a table of all rules with tests. For A2A there is nothing like it.
  - **Why:** The agent of another company cannot connect. "Which version, and how do you know?" is a likely interview question.
  - **Plan:**
    1. Failing tests with plain requests from the specification of version 1.0: card, send, stream, get, cancel, wrong version.
    2. Support version 1.0 only, unless a known caller needs an older one.
    3. Allow only valid changes of a state. The late answer of a cancelled task is thrown away.
    4. A general error text with an id, and the details in the log.
    5. A table of the rules like [MCP_PROTOCOL_2026_07_28.md](MCP_PROTOCOL_2026_07_28.md), and new contracts.
  - **Done when:** The official client finds the card, sends, streams, reads and cancels a task in a test, and all tests on rights still pass.
  - **Tools:** [`a2a-sdk`](https://pypi.org/project/a2a-sdk/) (Apache 2.0), at least as a client in tests. Check first if it fits to the pinned packages. **Effort:** medium. **Risk:** medium, older callers break. **Depends on:** nothing.

### Operations and Reliability

- [x] **R1. Do not keep the answers of an outage** (negative caching, cache poisoning by partial failure)
  - **Gap:** If the language model is down, the app copies passages instead, and `_save_in_cache` in [graph.py](../backend/app/agent/graph.py) keeps them like a real answer. If Milvus is down at the start, "my documents do not contain this" is kept too. Nothing checks the age of a saved answer.
  - **Why:** A short outage becomes a long one, exactly for the popular questions. For interviews: how a fallback and a cache harm each other.
  - **Plan:**
    1. Failing test: the model fails once and then works. The second answer must come from the model.
    2. Failing test: ask while the stand-in for Milvus is down, bring it back, ask again.
    3. Note in the trace which part was replaced, and keep no such answer.
    4. If the search takes in passages from Milvus later, clear the answers that they could change.
    5. A largest age as a safety net, and the number of refused entries in `/cache/stats`.
  - **Done when:** Both tests pass, and after a simulated outage no saved answer comes from it.
  - **Result:** The trace names the broken part in `degraded`, and such an answer is not kept. Documents that come back from Milvus clear the answers that they could change. Three older tests had only passed because copied passages were kept (`test_answers_of_an_outage.py`).
  - **Effort:** small. **Risk:** low, fewer hits during an outage. **Depends on:** the first item of this file (new documents and the cache).
- [x] **R2. A busy model is not a broken model** (bulkhead, circuit breaker, back-pressure)
  - **Gap:** Four questions may use the model at once. A fifth waits 0.2 s, is refused, and `retry_with_backoff` in [patterns.py](../backend/app/resilience/patterns.py) counts that as a failure of the model. After two failures the breaker switches the model off for 30 s, for everybody. One surplus question has two tries, so it can be enough. After the 30 s, all waiting questions go through at once instead of one.
  - **Why:** Five people at the same time get copied passages instead of a short wait. For interviews: three ideas that many people mix up.
  - **Plan:**
    1. Failing test: four slow calls hold the places and a fifth arrives. The breaker must stay closed.
    2. Failing test: after the pause, 10 questions arrive at once, and exactly one tries the model.
    3. Never count or repeat a refusal of the bulkhead.
    4. A short waiting line with a limit for its length and for the time, within the time budget of the question.
    5. If the line is full, say "busy" and not "broken". The agent gets 503 with `Retry-After`.
    6. Show waiting calls and refusals as metrics. Measure with a simulated model, and mark the numbers as simulated.
  - **Done when:** With 8 questions at once and a healthy simulated model, the breaker never opens, and nobody waits longer than the limit.
  - **Result:** With a simulated model that needs 1 second, all 8 questions get a real answer, the last one after 2.1 seconds. Before, 4 of 8 got copied passages. After a pause, one question tries the model, and the others wait for its result. A new fault was found on the way: if the model was down or busy right after an approved change, the person did not learn that the change was made (`test_busy_model.py`).
  - **Effort:** small to medium. **Risk:** medium, the line holds threads of the server. **Depends on:** nothing.
- [ ] **R3. A health check that can say "no"** (liveness, readiness and startup probes)
  - **Gap:** `/health` always says "healthy", and `core_rag_available` is always `True`. Compose starts the API when Milvus was started, not when it is ready. The app then says "serving full Dense + BM25" although no document is loaded, and answers "I do not have this". The Kubernetes file uses the same address.
  - **Why:** "I have not loaded my documents yet" and "I do not have this document" are different answers. For interviews: a classic question with an own example.
  - **Plan:**
    1. Failing test: start while the stand-in for Milvus is down. Readiness is 503 with the reason, and 200 after it is back.
    2. Failing test: Milvus goes away after the loading. Readiness stays 200.
    3. Keep three states apart: no Milvus wanted, never loaded, loaded and now away.
    4. Add `/health/live` and `/health/ready`, and load documents and models after the start. An outage of the language model must not make the app "not ready".
    5. Health checks for etcd, MinIO and Milvus in Compose. Change the Kubernetes file, the contracts and the smoke test.
  - **Done when:** If Milvus comes 60 s late, no question gets "the documents do not contain this", and the API becomes ready without a restart.
  - **Effort:** small to medium. **Risk:** low to medium. **Depends on:** nothing. It helps SC-7 of [specification 003](../specs/003-scale-out/spec.md).
- [x] **R4. An alert when the app is dead** (absence alerting)
  - **Gap:** No rule in `observability/` asks if the API is there at all. All rules use numbers that the API reports itself. If it is down, the numbers are missing and nothing fires. The same holds for a broken audit chain, an open breaker, and an erasure that waits for Milvus.
  - **Why:** The worst failure is the only silent one. For interviews: "My alerts had tests, and they were blind to a dead process."
  - **Plan:**
    1. Failing tests with `promtool`: the numbers of the API end, and `RagApiDown` fires after 2 minutes. The fine-tuning target is normally off and must raise nothing.
    2. Add the rule, with `up == 0` or `absent(...)`.
    3. New metrics: connected to Milvus, passages that are not stored, age of the oldest waiting erasure.
    4. Alerts for each of them, one paragraph for each in the runbook, and a test that no alert lacks one.
    5. Make `rag_user_feedback_total` a real counter. Today it only counts the last 500 ratings and can fall.
  - **Done when:** `promtool` shows an alert within 3 minutes after the API died, and none on a normal day.
  - **Result:** In the real Prometheus engine, `RagApiDown` fires 2 minutes after the API died, and a normal day with a fine-tuning that is off raises nothing. Five more alerts watch Milvus, passages that are not stored, waiting erasures, the language model and the audit log. All 17 alerts have an entry in the runbook, and a test checks that. Two false alarms were found while building it: the API only noticed that Milvus was back when somebody used it, and an erased passage still counted as not stored (`test_operations_alerts.py`). No message was sent to a real person in this check.
  - **Effort:** small. **Risk:** low, a sleeping laptop can raise an alarm. If the whole computer is off, nobody sends a message. **Depends on:** nothing.
- [ ] **R5. Jobs that survive a crash** (durable queue, dead-letter queue, idempotent consumer)
  - **Gap:** The queue in [consumer.py](../backend/app/worker/consumer.py) disappears when RabbitMQ restarts. Without `REDIS_URL`, the state of a job is only in memory, so after a restart its owner gets 404 for a finished job. With it, a job stays "processing" for ever if its process dies. A message that cannot be read comes back forever and blocks all others. `RABBITMQ_DLQ` is a setting that no code uses. `/ingest-async` never uses RabbitMQ, although two documents say so, and starts a thread for each document without a limit.
  - **Why:** A user reads "queued" and never gets an answer. For interviews: a standard topic, and today the documents promise more than the code does.
  - **Plan:**
    1. Failing tests with a stand-in for RabbitMQ: a broken message, a restart in the middle, the same message twice.
    2. Correct the two documents now.
    3. Keep the jobs in SQLite, with owner, state, tries, result and an end date. An erasure must reach them.
    4. A new, durable queue with a limit on the tries and a queue for failed messages. Confirm a message only after the result is saved.
    5. Send `/ingest-async` through a queue, with only the id in the message. Without RabbitMQ, use a few fixed threads and answer 503 if they are busy.
    6. Metrics for length, oldest job and failures, and a runbook entry.
  - **Done when:** A test stops the worker in the middle of 20 jobs. After the start, all 20 are done once, and their owner can read them.
  - **Effort:** medium to large. **Risk:** medium. **Depends on:** step 4 is done together with step 4 of R7 (the new RabbitMQ). S19 of specification 003 can then use the store.
- [ ] **R6. A backup that was really restored** (disaster recovery, restore drill)
  - **Gap:** There is no script and no runbook entry for a backup. One deleted volume loses all documents. An old backup would also bring erased documents back, because no lasting list of erasures exists.
  - **Why:** Most teams forget the link between a backup and the right to erasure, so it is a strong interview topic.
  - **Plan:**
    1. Failing test: add A and B, make a backup, erase A, restore. B is there, A is not.
    2. Keep a list of erasures (id and time, no text) outside the backup, and repeat the newer ones after a restore.
    3. `scripts/backup.py` with `create`, `check` and `restore`: passages, vectors, rights and model name as compressed lines, and the SQLite files with their own backup function.
    4. Restore only into an empty collection, then compare numbers, hashes and a few searches.
    5. Never include `.env`, `.signing/` or keys. Say that the backup is not encrypted.
    6. Do it once with a separate collection, and write down size, time and loss.
  - **Done when:** The passages of the load test come back with the same numbers and the same best 5 for the `dev` questions, and erased documents stay away.
  - **Effort:** medium. **Risk:** medium, the backup holds restricted texts. **Depends on:** G3 helps. Best before Milvus is replaced in step 3 of specification 003.
- [ ] **R7. Containers with a fixed version and few rights** (image pinning, container hardening)
  - **Gap:** `rabbitmq:3` has had no community support since September 2024. Ollama and MinIO use `latest`. Both images run as root, there is no `.dockerignore`, and CI never builds them. In Compose the API runs with `--reload`, so every saved file restarts it and ends the running jobs. Settings such as `AGENT_MAX_STEPS`, which the README explains, never reach the container.
  - **Why:** The same command can start another app next month. For interviews: the whole way from code to a running container.
  - **Plan:**
    1. Failing tests: every image has a fixed version and a hash, and every setting in `.env.example` reaches the container.
    2. Move `--reload` and the mounted source folder into an example file for developers. First give the SQLite files a volume of their own.
    3. A normal user and `.dockerignore` files. This user must still write the signing key, the models and the SQLite files.
    4. RabbitMQ 4 together with the durable queue of R5, on a new volume. Never delete the old one.
    5. CI builds both images and checks the Compose file.
    6. Measure the memory of each container once, then set limits.
  - **Done when:** CI builds both images for every pull request, no image lacks a hash, and both run as a normal user.
  - **Effort:** medium, in small commits. **Risk:** medium for file rights on Windows. **Depends on:** step 4 is done together with step 4 of R5. The other steps need nothing.
- [ ] **R8. Notice packages with known holes by itself** (software composition analysis, lock file)
  - **Gap:** `scripts/bill_of_materials.py weaknesses` asks a public database about all packages, but only if somebody starts it. Only direct packages have a fixed version, so two builds can differ. Two GitHub actions are only fixed by a tag.
  - **Why:** A list of parts does not say which part is dangerous today.
  - **Plan:**
    1. Failing tests: a complete list with hashes exists, both Dockerfiles use it, and actions have a full commit id.
    2. Make the lists for Linux and Python 3.12. Keep the short files as the source. CI installs fewer packages and needs its own list.
    3. Run the check once a week in CI as a report. Accepted findings need a reason and an end date.
    4. Add `dependabot.yml`, once a month and in groups. Milvus stays out until step 3 of specification 003.
  - **Done when:** The check finds a planted old package with a known hole, and two builds install the same versions.
  - **Tools:** the script from here, `uv` for the lists, Dependabot (free on GitHub). The check sends package names to a public service. **Effort:** medium. **Risk:** new findings appear without a change in the code, so they must not block. **Depends on:** nothing.

### Code, Web UI and First Impression

- [x] **U1. Turn off two options that our own tests did not support** (evidence-based defaults)
  - **Gap:** The added summary made the ranking worse (0.65 instead of 0.74), and "late chunking" showed no clear difference ([BASELINE.md](BASELINE.md)). Both are off for `/ingest`, but on for `/ingest/pdf` and in the web UI. So the same text is stored in another way if it comes as a PDF. "Late chunking" is also the wrong name: the code mixes a quarter of one vector of the beginning of the document into each passage.
  - **Why:** For interviews: "I measured it, it did not help, so I turned it off." Today the code says something else.
  - **Plan:**
    1. Failing test: the defaults of `/ingest`, `/ingest/pdf`, `ingest_pdf()` and both boxes in the UI are the same.
    2. Turn both off everywhere, and give them honest names in the UI. The names in the API stay.
    3. Add both to the README table of features that are off, with their reports.
    4. Say that documents which are already stored keep their old vectors.
  - **Done when:** One test proves the same defaults on all four ways.
  - **Result:** Both are off everywhere (`test_ingestion_defaults.py`), and the boxes of the web UI say what they do.
  - **Effort:** small. **Risk:** low. **Depends on:** nothing.
- [x] **U2. Show no numbers that nobody measured** (metric validity)
  - **Gap:** Without any rating, satisfaction is 100 % ([feedback.py](../backend/app/observability/feedback.py)), also in Grafana. "KV cache hits" and "amortized tokens" are counted words times 1.3, and the model server is never asked. The box "LLM-as-a-Judge Audit" in the UI starts no language model.
  - **Why:** This breaks our own rule never to invent results. An empty system looks perfect.
  - **Plan:**
    1. Failing tests: no rating gives no value, and a report from fixed rules never says "LLM".
    2. Show "no ratings yet", and always the number of ratings.
    3. Remove the two counters and their panel. Keep the order of the prompt, because that is useful.
    4. Rename the box to "Check answers with fixed rules".
  - **Done when:** A fresh start shows no satisfaction and no savings.
  - **Result:** The rate is empty until the first rating, both counters and their panel are gone, and the check with fixed rules is called that (`test_no_unmeasured_numbers.py`). The order of the prompt stayed the same, to the letter.
  - **Effort:** small. **Risk:** low. **Depends on:** nothing.
- [ ] **U3. Repair ratings and error messages in the web UI** (end-to-end correctness)
  - **Gap:** `submit_feedback_to_backend` in [app.py](../frontend/app.py) signs every rating for the tenant `default`, so a bad rating of another tenant never becomes a candidate for a test question. It also sends the text that is in the question box now, not the question that was answered. If the API refuses something, the user sees "400 Client Error" and not the reason.
  - **Why:** Lost ratings damage A/B tests and new test questions. For interviews: test the whole way, not only the API.
  - **Plan:**
    1. Failing tests: a rating from another tenant, a question that was changed after the answer, and a refusal whose reason must be on the screen.
    2. Keep trace id, question, tenant and roles together with each answer, and rate with these.
    3. One helper for all calls that shows the reason.
    4. A sign of life every 15 s while the model works, so that the UI does not give up before the API does. Test it with a slow stand-in.
    5. Send and show an event if the pipeline fails in the middle.
  - **Done when:** All new tests pass, and a bad rating of a second tenant is among the candidates.
  - **Effort:** medium. **Risk:** low. **Depends on:** nothing.
- [ ] **U4. Remove or label switches that change nothing** (dead code, simulated features)
  - **Gap:** No code reads the flags `hyde_v2_canary`, `rag_canary_reranker` and `late_chunking_default`. The blue/green switch only changes a header of the reply. Nothing looks up an address in the service discovery. The test failures for `rabbitmq` and `sql_opsbot` can be turned on and do nothing, and the bulkhead `sql_opsbot` is never used. Only a test ever fills the store of vetted answers. The runbook still tells an operator to roll back with these switches.
  - **Why:** Somebody could trust a way back that does not exist. An interviewer finds it in one minute with "show me what this flag changes".
  - **Plan:**
    1. Failing tests: every flag has a reader, every test failure has a place where it happens, every bulkhead is used.
    2. Delete the flags, the service discovery and the store of vetted answers. Keep `evaluate()`, because the A/B tests use it.
    3. Delete the blue/green switch, or label it as a demo.
    4. Connect the bulkhead for SQL, or remove it.
    5. Change UI, README, contracts, plan and runbook in the same commit.
  - **Done when:** The three tests pass, and no document promises a rollback by a switch.
  - **Effort:** medium. **Risk:** medium, many documents and tests name these parts. **Depends on:** a decision of the owner: delete or label? The constitution names the bulkhead and would change too.
- [ ] **U5. Put the real agent into the web UI** (accurate naming, agent versus workflow)
  - **Gap:** The button in the UI starts the "Multi-Agent Supervisor" ([subagents.py](../backend/app/agent/subagents.py)). No language model plans there: up to three functions run side by side, and a fixed pattern decides about SQL. Its list of allowed tools is only text, although the constitution asks for real limits. The measured agent in `tool_agent.py` has no button.
  - **Why:** The weak part is on show and the strong one is hidden. For interviews: "Where does the agent decide?"
  - **Plan:**
    1. Failing test: the button calls `/agent/query`, and an action that needs an approval shows the exact action with "Approve" and "Decline".
    2. Connect the button, and show steps, sources and limits.
    3. Delete the old part, or rename it to "parallel search" and give it real limits. Check first who still uses it, such as A2A.
  - **Done when:** The real agent works from the UI with an approval, and no text calls fixed functions "agents".
  - **Effort:** medium. **Risk:** medium. **Depends on:** a decision of the owner: delete or rename? It would replace the older item "Multi-Agent Observability Parity" above. Uses the helper of U3.
- [ ] **U6. Show the real strengths in the first five minutes** (README, onboarding)
  - **Gap:** The "60-second pitch" is one paragraph with more than 30 names of features and many names of companies, and no measured result. The link to `graphify-out/graph.html` is broken on GitHub, because that folder is not in git. The README says 48 endpoints and 136 questions, but there are 54 and 137 (one of them is rejected). There is no picture, and the setup is only written for Windows.
  - **Why:** A reader sees big words first and may never reach the measured work, which is the best part.
  - **Plan:**
    1. Failing test: every link in the README leads to a file in git, and the numbers match the code.
    2. Three sentences instead of the pitch: what it does, what was measured, what does not work well.
    3. A table with about five results and their reports, one of them a failure.
    4. One picture of an answer with sources, a CI badge, and commands for Linux and macOS.
    5. Move the long tables to `docs/`, and the company names to one page "Ideas came from".
    6. Open the UI with the question, and close the expert settings.
  - **Done when:** The test passes, and purpose, results, limits and the start command are in the first 80 lines.
  - **Effort:** medium. **Risk:** low. **Depends on:** better after U1, U2, U4 and U5, so that the text is written once.
- [ ] **U7. Automatic code checks, then smaller files** (static analysis, modular API design)
  - **Gap:** CI only checks the syntax of two files. There is no linter and no type checker. `main.py` holds 54 endpoints, and `frontend/app.py` holds calls, texts and layout in 1,301 lines. More than 50 places catch every error, some replies show the raw text of an error, and the backend prints instead of logging.
  - **Why:** Mistakes are found before a review. For interviews: normal practice in a team.
  - **Plan:**
    1. Failing test: an unexpected error gives a general message and an id, never its own text.
    2. One handler for that, with real logging that holds no text of a user.
    3. Ruff with a few rules in CI, after repairing what it finds.
    4. A type checker for `security/` and `data/` first.
    5. Let CI show the 20 slowest tests, and speed up only those.
    6. Split both files by topic, without a change in behaviour.
  - **Done when:** CI fails for an unused import and for a wrong type in the two folders, and no reply holds the text of an error.
  - **Tools:** Ruff (MIT), Pyright or mypy. **Effort:** medium, large with step 6. **Risk:** low, then medium for the split. **Depends on:** the split comes after U4 and U5.
