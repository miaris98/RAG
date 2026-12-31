# RAG Platform: 200 Interview Questions and Answers

Built from the `backend/` source, `docs/`, `specs/`, and `graphify-out/` at commit `c815bdf`, and checked again on 2026-12-24 against the code after upgrade phases 0 to 3 and 5. Where the other docs and the code disagree, the answer follows the code. A weakness that is still open is tagged **[Gap]**. Answers are kept short. Longer spoken answers about the upgrade are in [INTERVIEW_QA_BY_PHASE.md](INTERVIEW_QA_BY_PHASE.md).

---

## 1. Architecture & Project Overview

- **Q1. What is this project in one sentence?** A local-first, microservices RAG platform (FastAPI, LangGraph, Milvus, RabbitMQ, Ollama, Gradio, Prometheus, Grafana) that answers questions over ingested documents with citations, role-based access, resilience patterns, and an audit log.

- **Q2. Which services does docker-compose define?** Ten: rabbitmq, etcd, minio, milvus, ollama, fastapi-backend, frontend, attu, prometheus, and grafana.

- **Q3. How large is the API surface?** `backend/main.py` declares 48 route decorators covering ingestion, retrieval, cache, the tool-calling agent, A2A, saga, security, and ops endpoints. The MCP server is mounted at `/mcp` next to them. The Gradio UI in `frontend/app.py` calls the API through `BACKEND_URL`.

- **Q4. What is the entry point for a standard query?** `execute_rag_pipeline()` in `backend/app/agent/graph.py`. It checks the labeled-query sidecar, puts the user into a variant if an A/B test runs, checks the semantic cache, runs the compiled LangGraph, packages the trace, stores the cache entry, and writes an audit event.

- **Q5. How is the backend package organized?** By concern: `ingestion`, `retrieval`, `agent`, `evaluation`, `experiments`, `guardrails`, `resilience`, `observability`, `data` (saga and CQRS), `gateway`, `security`, `a2a`, `memory`, and `worker`.

- **Q6. Why split the code into packages?** Each package owns one concern, so tests can target it and a dependency such as Milvus or Ollama can be replaced without touching the rest. The concentration of logic in `retrieval/hybrid.py` (about 750 lines) is still a maintainability risk.

- **Q7. How is configuration loaded?** `RAGSettings` in `backend/app/config.py` is a dataclass whose fields default from environment variables, such as `RRF_K=60`, `CHILD_CHUNK_SIZE=380`, and `RELEVANCE_THRESHOLD=0.25`. A module-level `settings` singleton is imported everywhere.

- **Q8. Which LLM is the default and why?** `llama3.1` served by Ollama at `OLLAMA_BASE_URL`, with temperature `0.0` for repeatable output. `LLM_API_BASE` can point it at any OpenAI-compatible endpoint.

- **Q9. Which embedding and reranker models are used?** `all-MiniLM-L6-v2` (384-dim bi-encoder) and `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker, in the ONNX format with 8-bit numbers). If the weights of the bi-encoder fail to load, a deterministic hashed n-gram embedder takes over.

- **Q10. What is the difference between dense, sparse, and hybrid retrieval here?** Dense is embedding cosine similarity, sparse is BM25 (a custom `PurePythonBM25Okapi` with k1=1.5, b=0.75), and hybrid fuses them with Reciprocal Rank Fusion (RRF).

- **Q11. Which retrieval modes exist?** `dense`, `sparse`, `hybrid_rrf`, `hybrid_rerank`, and `hybrid_graph_rerank`. The last is the default and adds the entity graph and a cross-encoder rerank on top of RRF.

- **Q12. What does the LangGraph StateGraph look like?** The fixed pipeline has six nodes: `analyze_and_expand_query`, `retrieve_and_rerank`, `grade_retrieval_crag`, `external_web_search` (conditional), `synthesize_cited_answer`, and `verify_faithfulness_self_rag`. A conditional edge after self-RAG can loop back to retrieval. The tool-calling agent is a second graph, in `tool_agent.py`.

- **Q13. What happens if the `langgraph` package is missing?** The app does not start. It used to switch silently to a homemade `StateGraph`, and CI did not install LangGraph, so CI tested the substitute and not the real library. The substitute was removed, and CI now installs LangGraph.

- **Q14. Where is the cycle in the graph?** Only one: `verify_faithfulness_self_rag` back to `retrieve_and_rerank`, taken when faithfulness is below 0.75 and retries remain. Each retry raises `top_k` by 2, capped at 10.

- **Q15. What state moves through the graph?** `RAGGraphState` (`agent/state.py`) holds the query, tenant, roles, route, chunks, CRAG decision, draft answer, citations, faithfulness, retry count, and per-stage latencies. Each node returns a partial update.

- **Q16. How are queries guarded?** When `enable_guardrails` is set, the query text is sanitized and flags such as `pii_redacted` or `prompt_injection_detected` are recorded in the trace. Ingestion applies the same sanitizer when `apply_guardrails` is set.

- **Q17. What is the labeled-query sidecar?** A store of vetted question-and-answer pairs keyed by query text and scoped by tenant and roles. A hit returns the vetted answer with route `labeled_query_sidecar` and skips retrieval entirely.

- **Q18. How does multi-turn memory work?** `ConversationMemoryStore` keeps the last 6 turns per `session_id` and uses them to resolve pronoun-led follow-ups such as "it" or "that error". Session queries skip the semantic cache because their meaning depends on history.

- **Q19. Where do traces go?** `PipelineTrace` is built in `_package_output` and recorded by `TraceCollector`, which keeps up to 500 traces in memory and can forward to Langfuse. The traces are exposed at `/traces`.

- **Q20. How are the project phases organized?** P1 to P4 are the original build: operations and compliance, evaluation, subagents and A2A, and resilience (`test_todo_p4_1_resilience_patterns.py`). The later upgrade has its own phases 0 to 5: baseline, evals, agent, MCP, fine-tuning (not started), and A/B tests with monitoring (`test_phase2_agent.py`).

---

## 2. Ingestion, Chunking & Deduplication

- **Q21. What happens during document ingestion, in order?** Guardrails sanitize the text, the chunker builds parent and child chunks, `retrieval_engine.add_chunks` embeds and indexes them, CQRS is updated, cache entries for the document are invalidated, and an audit event is written.

- **Q22. What chunking strategies are available?** `fixed` (1000-char windows, 150 overlap), `contextual_recursive` (800-char splits that keep headings, code fences, and tables intact), and `parent_child` (the default: 380-char children inside 1200-char parents).

- **Q23. Why parent-child chunking?** Small children match precisely, while the larger parent window is passed to the LLM so it sees the surrounding conditions and steps. Retrieval happens at child level, and generation gets the parent.

- **Q24. How are chunk IDs generated?** `chunk_id = "chk_" + SHA-256(parent_id + enriched child text)[:24]`. Identical content gets the same ID, and `add_chunks` skips IDs it already holds, which makes re-ingestion idempotent.

- **Q25. How are parent IDs built?** `par_` plus the first 16 hex characters of a hash over `doc_id:section` and the parent text. All children of one parent share the ID, and RRF later merges them into one parent window.

- **Q26. Why keep code fences and tables atomic?** A plain character splitter can cut a code block or table mid-statement, which hurts both embeddings and what the LLM reads. `_split_preserving_structure` and `_split_preserving_tables` protect those blocks.

- **Q27. What is contextual enrichment?** Each chunk gets a header (title, source, section, code symbols), plus an optional prefix from an LLM contextualizer. The prefix is off by default, because it made the ranking worse in [the test](BASELINE.md). The enriched text is what gets embedded and what feeds the chunk ID.

- **Q28. What if the LLM contextualizer is unavailable?** `generate_contextual_prefix` falls back to a deterministic prefix. The backend used is stored in each chunk as `contextualizer_backend`, so callers can see which path ran.

- **Q29. How is late chunking implemented?** When `enable_late_chunking` is set, each child vector is blended with the full-document embedding before normalization. The blend weight `alpha` is clamped to [0.05, 0.5] with a default of 0.25.

- **Q30. Is this the same as the late chunking in the paper?** No. It is a linear blend of a document vector into each chunk vector, not token-level contextualized embeddings from one transformer pass. The name of the option (`enable_late_chunking`) is older than this insight. It is off by default, because it made no clear difference in [the test](BASELINE.md).

- **Q31. How are code symbols extracted?** `extract_code_symbols` pulls function and class names and language hints into `code_symbols` and `code_languages` metadata. The symbols are also added to the header so that queries mentioning them can match.

- **Q32. How are PDFs parsed?** `extract_structured_markdown_from_pdf` tries `pypdf` first and rebuilds whitespace- or pipe-aligned tables as Markdown. A regex over PDF text operators is the fallback for simple, uncompressed files.

- **Q33. What does the CDC endpoint do?** `POST /ingest/cdc` takes events keyed by `external_id`. `process_cdc_event` deletes existing versions for that ID from retrieval, cache, CQRS, and saved agent sessions, then indexes the new version (or stops, for a delete action). With `DOCUMENT_HISTORY=true` the old version moves to a list in memory (`retrieval/history.py`), and only questions with `as_of` find it.

- **Q34. Is CDC atomic?** No. The superseded versions are deleted before the new one is indexed, with no rollback if indexing fails. The docs call it "atomic version precedence", which overstates the code. **[Gap]**

- **Q35. How is document version used at retrieval?** The `version` metadata gives a boost of `1 + 0.04 × min(version − 1, 10)`. A newer version wins ties against an otherwise equal older one.

- **Q36. How is freshness used?** The ranking does not use it any more. The score of each passage used to be multiplied by up to 1.4 for a high version number, and by 0.885 to 1.0 for the age. I had never measured these two rules alone. When I did, the version bonus found exactly the same evidence for the 48 `dev` questions as no bonus, and the age bonus had no clear effect even in its best case. The version bonus also let an advert with version 1,000 into the result. So I removed both, although 1 of 20 questions about the newest edition now loses its evidence ([results](BASELINE.md#two-bonuses-that-nobody-had-measured)). What remains: `/ingest/cdc` replaces the old version of a document, and an older version that arrives late is left out.

- **Q37. What does the sample corpus contain?** Three built-in enterprise documents: AegisPay RFC-402, a RAG playbook, and a governance directory. They are used by `ingest-sample` and by the golden benchmark.

- **Q38. What does deduplication look like to a user?** Re-ingesting the same text reports `chunks_indexed_new: 0` and `chunks_skipped_duplicate > 0`. The UI uses this to demonstrate idempotency.

- **Q39. How are tenant shards assigned?** `compute_shard_id(tenant_id, doc_id, shards_per_tenant=2)` places each document in one of two shards for its tenant. Retrieval only looks at shards with the caller's tenant prefix.

- **Q40. What are the semantic IDs?** A hierarchical ID like `sem.<domain>.<topic>.c<00-15>`. The domain and topic come from a keyword lexicon, and the 4-bit code is the sign of four vector-block sums. It is a lightweight stand-in for a learned quantizer.

---

## 3. Retrieval: RBAC, Dense, BM25, Graph & RRF

- **Q41. What is Stage 0 and why run it first?** Stage 0 builds the set of chunk IDs the caller may see (tenant match plus role overlap) before any scoring. Scoring other tenants' chunks, even to discard them, risks leakage and wastes the top-K budget.

- **Q42. How is role matching done?** A chunk's `access_roles` are intersected with the caller's `user_roles`, both lowercased. If `user_roles` is omitted, the code falls back to `public`, `engineering`, and `compliance`.

- **Q43. Is the authorization filter applied inside Milvus?** Yes, for the dense search. The query holds `tenant_id == ... and access_roles in [...]`, so Milvus never ranks a passage that the caller may not read. For this search, the roles of a passage are one text such as `engineering,public`, because Milvus 2.3 had no list type. The app therefore sends every stored combination that the caller may read. With `PASSAGES_IN=milvus`, the roles are a list, and the keyword search in Milvus has the same filter. By default, BM25 and the entity graph use the same set of allowed IDs in Python, and every hit from Milvus is checked against it again.

- **Q44. Does dense search query Milvus?** Yes, since December 2026. All versions of a question go to Milvus in one request. Before that, a Python loop compared every vector in memory. On 5,167 passages the dense step took 636 ms then and 41 ms now, with exactly the same passages for all 65 `dev` questions.

- **Q45. So what does "Milvus offline" change?** The memory answers. A hanging Milvus costs one question 2 seconds, then it is left alone for 15 seconds. New documents wait in memory and are stored when Milvus is back. The funnel in the web UI shows `Dense (milvus)` or `Dense (memory)`, and the degradation level becomes `L2_LOCAL_HYBRID_FALLBACK`. With `PASSAGES_IN=milvus` there is no memory to help out: a search finds nothing and says so, and adding a document fails with 503.

- **Q46. How is BM25 implemented?** `PurePythonBM25Okapi` uses smoothed IDF `log(1 + (N − df + 0.5) / (df + 0.5))` and k1=1.5, b=0.75. It scores by looping over every document.

- **Q47. What are the scaling limits of the BM25 path?** Scoring is O(documents × query terms) with no inverted index, and the whole index is rebuilt after every ingest or delete. That is fine for about 100 documents and not for millions. **[Gap]**

- **Q48. What is the entity knowledge graph?** An in-memory co-occurrence graph: entities (technical IDs, CamelCase words, proper nouns) link to the chunks that mention them and to each other. A direct entity hit scores 1.0 and a one-hop neighbor scores 0.35.

- **Q49. What is the weakness of the entity graph?** Every pair of entities in a chunk becomes a neighbor edge, so dense chunks create many noisy edges. One-hop propagation can then pull in unrelated chunks, since the extractor is a regex heuristic rather than a relation model.

- **Q50. How does Reciprocal Rank Fusion work here?** Each modality adds `weight / (k + rank)` with k = 60 (`RRF_K`), and the contributions are summed per chunk. Working on ranks avoids normalizing BM25 scores against cosine scores.

- **Q51. What modality weights are in play?** Dense and sparse default to 1.0 and the graph weight is 0.85. The router overrides them: `lexical_lookup` sets sparse 1.6 and dense 0.8, and `conceptual_hyde` sets dense 1.3.

- **Q52. What happens to several children of one parent?** They are collapsed by `parent_id`. The best child stays, and each extra child adds 0.15 × its RRF score, so a parent supported by several children ranks higher.

- **Q53. What are the candidate pool sizes?** Dense and sparse each keep the top 10 (`RETRIEVAL_TOP_K_DENSE` and `_SPARSE`). The rerank pool is `max(3 × top_k, 12)`, and the final `top_k` defaults to 5 and ranges 1 to 20 per request.

- **Q54. What does the retrieval funnel show?** Counts at each stage (corpus, RBAC-authorized, dense/BM25/graph candidates, RRF pool, parent windows, CRAG-relevant, returned) and per-stage timings. The UI renders it as the candidate funnel.

- **Q55. Is the funnel telemetry safe under concurrency?** No. It is stored on the shared engine as `_last_funnel` and read in a separate call after `retrieve()` returns, so concurrent queries can swap each other's telemetry. **[Gap]**

- **Q56. Can retrievals run in parallel?** Yes. Each search reads one unchangeable snapshot of the index, and adding a document builds a new one and swaps it in. A lock is held only for the swap and for reading the rights. Each model still runs one batch at a time, and questions go before documents. Until 2026-12-27 one lock covered the whole search ([before and after](../evals/reports/load-test.md)).

- **Q57. What happens when no chunk is authorized?** The funnel records zero authorized chunks and `retrieve()` returns an empty list. The CRAG gate then labels the result `insufficient_web_fallback`.

- **Q58. How does the index recover after a restart?** The first call that looks at the documents loads all stored passages with their vectors from Milvus and rebuilds BM25 and the entity graph. A sample of 20 is embedded again. If the numbers differ, the model was changed, and all passages are embedded again. Three bugs are fixed: number IDs in the collection, so Milvus rejected every write; only 100 passages came back; and with the metric `COSINE`, Milvus 2.3 stops returning vectors as soon as the index is ready.

- **Q59. What does that imply for GDPR erasure?** The copy must be erased as well, or a restart brings the document back, which it did until December 2026. Now the erasure is noted on disk first, done in Milvus, and then crossed out. If Milvus is down, it is repeated later, and until then the document is not loaded.

- **Q60. Why is in-memory cosine search a problem at scale?** It is O(N) per question. My loop in Python needed 294 ms for 5,160 passages. With numpy it was 0.5 ms, and with 100,000 passages still only 5 ms, while Milvus took 42 ms. So the language was the problem and not the memory. Milvus pays off when the vectors no longer fit into one process, or when several processes share them.

---

## 4. Reranking, Post-Processing & Metrics

- **Q61. What does a cross-encoder do that a bi-encoder cannot?** It scores the query and passage together with full attention, so it catches negation, exact numbers, and multi-constraint logic that compressed embeddings lose. The cost is one forward pass per candidate pair.

- **Q62. How is the cross-encoder logit turned into a score?** `sigmoid(logit / 1.5)` after clamping the logit to ±20. The final value is `min(0.999, 0.82 × ce_prob + 0.18 × lexical_overlap)`.

- **Q63. What is the lexical overlap term?** `0.7 × unigram recall + 0.3 × bigram recall` of the query's content words in the chunk. It boosts exact identifiers and phrasing that the model may underweight.

- **Q64. How does the relevance threshold work?** `RELEVANCE_THRESHOLD` (0.25) marks a chunk `is_relevant` when its calibrated probability is at least that value. Only relevant chunks reach `relevant_chunks` and the prompt.

- **Q65. What if the cross-encoder fails to load?** If the ONNX file does not load, PyTorch is tried with the same model. If that fails too, `_apply_fallback_scores` uses a fixed mix: 0.55 lexical overlap, 0.25 dense score, and 0.20 RRF score. Ranking still works, with lower quality.

- **Q66. How does the negation adjustment work?** If the query contains a negation word (not, never, without, and so on), chunks without one have their probability multiplied by 0.85 and are re-sorted. It is a word-presence heuristic, not a semantic check.

- **Q67. What is MMR and what does it optimize?** Maximal Marginal Relevance picks the next chunk that maximizes `0.65 × relevance − 0.35 × max Jaccard similarity` to already selected parents. The app had this step until December 2026. I removed it, because it lost evidence: the scores of the reranker lie so close together that the shared words decided, and it threw out the second version of a standard when the answer was in it. On 572 questions, evidence recall rose from 0.320 to 0.352 without it ([report](../evals/reports/last-step.md)).

- **Q68. Why Jaccard for MMR similarity?** It is cheap and needs no embeddings. Its weakness is that paraphrased duplicates share few exact tokens and slip through. It also cannot tell a useless copy from a new version of the same text, and this is why the step is gone.

- **Q69. What is the Lost-in-the-Middle reordering?** Chunks are placed in the order [1, 3, 5, …, 6, 4, 2], so the strongest evidence sits at the start and end of the prompt. The motivation is the finding that models attend less to the middle of long contexts.

- **Q70. What does `crag_relevant_count` tell you?** It counts the final chunks that cleared the relevance threshold. It shows how much evidence survived the gate, which is the first thing to check when an answer is weak.

- **Q71. How is NDCG@K computed with binary relevance?** DCG is the sum of `rel / log2(rank + 1)`, divided by the DCG of the ideal ordering of the same relevance vector. It is 0 if no relevant chunk is in the top K.

- **Q72. What is MRR@K?** The reciprocal of the rank of the first relevant chunk in the top K, or 0 if there is none. It rewards placing a good hit at the top.

- **Q73. How is "relevant" defined in the golden set?** A chunk is relevant when it contains every expected keyword, case-insensitively (`is_chunk_match`). That is keyword containment, not human judgment, so it can credit a chunk that has the words but does not answer the question. **[Gap]**

- **Q74. What is Context Precision@K?** The fraction of the top K chunks that are relevant under the keyword rule. It measures precision of the retrieved set, not the quality of the final answer.

- **Q75. What do the measured results show?** On the 103-document run at K=5, `hybrid_graph_rerank` reached MRR@5 1.0 and the highest ContextPrecision@5 (0.30), at about 428 ms versus 790 ms for `hybrid_rerank`. Those numbers come from six queries, so they are indicative only.

- **Q76. Why would the graph mode be faster than the plain rerank mode?** The modes run in sequence and the cross-encoder loads on first use, so the first rerank mode likely pays the warm-up cost. The 428 ms versus 790 ms gap is probably an ordering artifact, which should be re-measured in random order.

- **Q77. How does the pool size affect latency?** Cross-encoder cost grows linearly with the number of candidates, and the pool is `max(3 × top_k, 12)`. Raising `RERANK_TOP_K` or the candidate counts raises latency roughly in proportion.

- **Q78. Why gate on the rerank score instead of only ordering?** Ordering always returns something. The threshold lets the pipeline say "no evidence" and trigger the CRAG fallback instead of answering from weak chunks.

- **Q79. Is the 0.25 threshold calibrated?** No. The blend is a heuristic, and the value was set by hand. It has been tested, though: a lower value of 0.10 let the evidence reach the model for 77 % instead of 69 % of the questions, but gave no clear gain in right answers, so 0.25 stays. **[Gap]**

- **Q80. How can you see what was dropped?** The funnel's `pruned_chunks` (first five shown) lists each rejected chunk with a reason, such as `crag_below_threshold`, `others_were_better`, or `below_threshold`.

---

## 5. Orchestration: Routing, CRAG & Self-RAG

- **Q81. What does the query router decide?** `analyze_and_expand_query` picks one of four routes: `lexical_lookup` (technical IDs), `multi_hop` (comparisons), `conceptual_hyde` (explain or architecture questions), or `standard`. Each route also changes expansion and retrieval weights.

- **Q82. How are routes detected?** With regexes: `TECHNICAL_ID_PATTERN` (for example `ERR_LEDGER_9042`), `MULTIHOP_CONNECTORS` (compare, versus, both), and `CONCEPTUAL_PREFIX` (explain, how does, why does). It is rule-based, not an LLM classifier.

- **Q83. What does the `conceptual_hyde` route actually do?** It appends a templated "hypothetical" passage built from the query terms, not one generated by the LLM. The name suggests HyDE, but the behavior is a fixed sentence template. **[Gap]**

- **Q84. How does the multi-hop route decompose a query?** It splits the query on `with`, `and`, `versus`, `vs`, or `compared to`, and adds each part with at least two words as a sub-query. The split is naive and can break a phrase that contains "and". **[Gap]**

- **Q85. How does the CRAG grader label results?** A top relevant chunk at or above 0.40 means `sufficient`; below 0.40 means `ambiguous_web_augmented`; no relevant chunks means `insufficient_web_fallback`.

- **Q86. Does the CRAG gate actually skip web search when web is enabled?** Yes, since December 2026. A `sufficient` grade goes straight to the answer. Before, every query went to the web when that was allowed, so internal questions left the company for nothing. The price: a question that needs the documents and the web loses the web half. In my 26 tool questions, that happened once.

- **Q87. What happens when web search is disabled?** `external_web_search` records "External web search disabled by request configuration" and synthesis runs on internal evidence only. The CRAG decision is still recorded in the trace.

- **Q88. How is web search protected?** `web_tool.py` puts it behind a `web_search` bulkhead (4 slots), a circuit breaker (opens after 3 failures), two attempts with backoff, and a chaos hook. If the search fails, the answer says so and the pipeline continues. The agent also closes web search for a session once it has read a restricted document.

- **Q89. How is the answer synthesized?** `synthesize_cited_answer` asks the LLM for an answer over the relevant chunks with citation instructions. If the LLM breaker is open or the call fails, it falls back to an extractive answer built from the best supporting quote per chunk.

- **Q90. What does Self-RAG check?** `verify_faithfulness_self_rag` measures the share of the draft's content tokens that appear in the source parent text (the support ratio). It is a lexical overlap check, not an entailment check. **[Gap]**

- **Q91. How is the faithfulness score computed?** `0.75 × min(1, 1.35 × support_ratio) + 0.25` if any `[Doc i]` citation is present. Below 0.75 with retries left, the graph loops back with `top_k` raised by 2.

- **Q92. How could Self-RAG be fooled?** Any citation tag adds 0.25 whether or not the cited passage supports the claim, and wording copied from the source inflates overlap. An LLM judge checks support in the offline evaluation, and a sample of live answers can be judged too, but neither is part of the inline loop. **[Gap]**

- **Q93. What bounds the self-correction loop?** The request's `max_retries` (default 1), with a `critique_history` entry for each retry. The tool-calling agent has its own limits: 6 model calls, 120 seconds and 20,000 tokens.

- **Q94. How are citations constructed?** `_build_structured_citations` picks the best supporting quote per relevant chunk and emits `[Doc i: title §section]` references. A "Verified Inline Citations & Evidence Quotes" bibliography is appended.

- **Q95. Why use structured citations at all?** They let a reviewer, or the judge, check each claim against a specific chunk, which is the project's groundedness principle. A dangling or invalid `[Doc i]` reference can then be detected automatically.

- **Q96. What does `enable_query_expansion` control?** When off, the query goes through retrieval unchanged. When on, the router may add a lexical variant (`lexical_lookup`, `standard`), sub-queries (`multi_hop`), or a templated passage (`conceptual_hyde`).

- **Q97. How does the semantic cache interact with the graph?** It is checked before the graph runs, and a hit skips the whole graph. Session-scoped queries bypass it.

- **Q98. How does a client see per-node progress?** `stream_rag_pipeline_sse` emits one server-sent event per node with its status, the query route, and the CRAG decision, so the UI can show live progress.

- **Q99. Why an explicit graph and not only an agent?** Fixed edges give bounded latency and predictable routing, which matters with a small local model. The project has both and compared them: the agent is clearly better at questions that need several documents or live data, and there is no clear difference elsewhere. It uses about six times as many tokens on document questions, so the pipeline stays the default.

- **Q100. What would you fix first in orchestration?** Make CRAG actually gate web search, replace the templated HyDE with an LLM-generated hypothetical document, and replace the word-overlap faithfulness check with an NLI model or a judge.

---

## 6. Evaluation & LLM Judge

- **Q101. What evaluation tools exist?** `scripts/evaluate.py` is the main one: it compares two versions on real documents, lets an LLM judge grade the answers, and runs the CI gate. `POST /evaluate` runs the older five-mode ablation on six questions, which is now only a smoke test.

- **Q102. What is in the evaluation sets?** 157 questions, one of them rejected: 66 `dev`, 45 held-out `test`, 20 that ask for the newest edition of a document, and 26 `tools` questions. Most document questions are about real NIST publications, and some about simulated company documents. The older golden set has six queries about a fictional company, with expected keywords.

- **Q103. Are six queries enough for a regression gate?** No. One miss out of six drops HitRate to 0.83, and stand-in models reached the same MRR as the real ones in the reranking modes, so the set was too easy. The six queries are now only a smoke test, and the real gate uses the 65 usable `dev` questions.

- **Q104. What does the CI gate assert?** `evaluate.py gate` measures retrieval on the NIST corpus and fails if a metric drops more than 0.02 below `evals/ci_baseline.json`, or if a user gets a document that their roles do not allow. The smoke test also needs HitRate@3 and MRR@3 of at least 0.9. CI uses stand-ins for the models, so it catches broken code but not a worse model. **[Gap]**

- **Q105. What else does the CI workflow run?** On Python 3.12 with Ubuntu: a scan of the whole Git history for keys, syntax checks, `pytest`, and a test of all alert rules in the real Prometheus engine. Its first run on GitHub with these steps, on 2026-12-29, passed: 1,886 tests, and 6 were skipped.

- **Q106. How many tests are there?** 336 test functions in 45 files. Some run with several inputs, so `pytest` reports 454 tests.

- **Q107. What is the LLM judge?** In `llm_judge.py`, `qwen3:4b` grades each answer twice: is it correct compared with a reference answer, and do the passages support it? The answers come from another model, `granite4.1:3b`. The older `RAGJudgeEvaluator` scores by word overlap by default and belongs to the smoke test.

- **Q108. How does the older judge check citations?** `RAGJudgeEvaluator` extracts `[Doc N]` references and backticked artifacts, then flags references beyond the context, and filenames that do not appear in the retrieved chunks, as likely hallucinations.

- **Q109. How is the judge calibrated?** Not by a person yet. The tool for it exists: a person grades 50 answers without seeing the judge's grades, and Cohen's kappa measures the agreement. A stronger AI graded all 206 answers again: the same grade for 74 % (kappa 0.55), and only 0.46 on support. The judge is too kind, above all to the agent. That is no human check. The four cases in `HUMAN_CALIBRATION_SET` were written in code. **[Gap]**

- **Q110. How does the older faithfulness heuristic work?** It splits the answer into sentences, drops glue words, and counts the share of content tokens found in the context, with a 5-character stem match. It measures word overlap, not semantic entailment, which is why the evaluation now uses an LLM judge.

- **Q111. Which IR metrics are reported per mode?** HitRate@K, MRR@K, NDCG@K, Context Precision@K, and mean latency, all averaged over the golden set for each mode.

- **Q112. Why report latency next to quality?** Cross-encoder modes improve rank quality at a latency cost. Putting both in one table makes that tradeoff visible for each mode.

- **Q113. Why not use RAGAS or TruLens?** The metrics are small and readable, need no extra dependency, and run offline in CI. The cost is external credibility, so a production version could adopt a maintained framework.

- **Q114. How is the benchmark seeded?** With `seed_golden_corpus`, the sample documents are ingested with `parent_child` before measurement, so results depend on that sample corpus.

- **Q115. What does the 103-document measurement add?** It checks that ranking quality holds as distractors grow. It still uses the same six queries, so the question set stays small.

- **Q116. How do the judge and Self-RAG differ?** Self-RAG runs inline on each query to decide retries. The judge scores finished answers: offline against a reference set, and optionally a random sample of live answers, where it can only check the support.

- **Q117. How do the labeled-query sidecar and the golden set differ?** The sidecar serves vetted answers at request time and skips retrieval. The golden set measures retrieval quality and is never served to users.

- **Q118. How do you add an evaluation question?** Add a line to `evals/questions/`, with a reference answer and exact quotes from the documents that prove it, then run `evaluate.py validate`. It checks that every quote is really in the corpus and that the user's roles fit. Quotes stay valid if the chunk size changes, unlike chunk IDs.

- **Q119. What makes the evaluation trustworthy?** Relevance is labeled with exact quotes, every score has a 95 % interval, two versions are compared question by question, and a held-out `test` set is kept for a final check. What is missing: human grades to check the judge, and a set of several hundred questions.

- **Q120. What are the main evaluation gaps?** Only another AI and no person checked the LLM judge, an AI drafted the questions, 65 `dev` questions only show large differences, and CI tests no real model. The held-out set has not been used so far. The numbers support a comparison of versions, but not a claim about production quality. **[Gap]**

---

## 7. Resilience, Degradation & Observability

- **Q121. Which resilience patterns are implemented?** Bulkheads (`BulkheadPool`, a bounded semaphore), retry with exponential backoff and jitter, circuit breakers, graceful degradation levels L0 to L3, chaos injection, canary flags, a gateway rate limiter, saga compensation (only for `POST /saga/ingest`), and service discovery.

- **Q122. What are the bulkhead sizes?** `milvus_vector` 8, `ollama_llm` 4, `sql_opsbot` 8, `web_search` 4, and 4 for any other pool. The dense path waits up to 0.2 s for a slot, a question for the language model up to 20 s (`LLM_WAIT_SECONDS`, at most eight of them), and the default wait is 0.05 s. The `sql_opsbot` pool is defined, but no code uses it. **[Gap]**

- **Q123. What happens when a bulkhead is full?** `slot()` raises `BulkheadRejectedError`. The pipeline then shows the passages and says that the model is busy, and the agent returns `503` with `Retry-After`. The breaker does not count it, because a full waiting line does not mean that the model is broken. L3 is triggered when two or more bulkheads are saturated at once.

- **Q124. How do the circuit breakers behave?** The LLM breaker opens after 2 failures and the web breaker after 3, and both stay open for 30 seconds. After that they move to HALF_OPEN and let exactly one call through. A success closes them, and a failure reopens them.

- **Q125. Does HALF_OPEN limit probe traffic?** No. `allow_request` returns True for every caller in HALF_OPEN, so a burst of requests can all probe the dependency at once. A single-probe guard is the standard fix. **[Gap]**

- **Q126. How does retry with backoff work?** It retries up to `max_attempts`, waiting `min(2 s, 0.05 s × 2^attempt)` plus up to 30% jitter, and records each failure in the breaker and in retry telemetry.

- **Q127. What is wrong with the retry policy?** It retries on almost any `Exception`, also on errors that will come again, such as a wrong request. That adds load to a dependency that is already struggling. A full bulkhead is not retried any more. Retrying only transient errors is safer. **[Gap]**

- **Q128. How is the degradation level chosen?** L3 if two or more bulkheads are saturated, L1 if the LLM or web breaker is open, L2 if Milvus is not connected, and L0 otherwise.

- **Q129. Is `core_rag_available` computed?** No. `evaluate_degradation_level` hard-codes it to `True`, so the health endpoint reports availability even at L3. It should reflect whether the answer path can still run. **[Gap]**

- **Q130. What does L1 change for the user?** With the LLM breaker open, synthesis uses extractive answers built from the best evidence quotes. The response keeps its citations but loses fluent prose.

- **Q131. What is the chaos controller for?** It injects failures or latency into one of five allow-listed targets (`ollama`, `duckduckgo`, `milvus`, `rabbitmq`, `sql_opsbot`) to exercise the degradation paths, using the `/ops/chaos` endpoints.

- **Q132. Is chaos injection safe to leave reachable?** The targets are restricted, and `/ops/chaos` only accepts an admin of the default tenant. Until December 2026 it checked nothing, so any caller could break dependencies. In production I would also close the ops routes at the gateway.

- **Q133. How do canary flags pick users?** `FeatureFlagManager` hashes `flag_name:subject_key` with SHA-256 and takes the first 8 hex digits mod 100. A subject below the rollout percentage gets the feature. A/B tests use these buckets, and they also store the first variant of each user, so a changed percentage does not move anybody.

- **Q134. What do the release tracks do?** The active track is `blue`, `green`, or `canary`, and the gateway middleware sets `X-Release-Track` on every response, so a client or load balancer can see which track served it.

- **Q135. How does the gateway rate limiter work?** A per-client sliding-window log allows 600 requests per 60 seconds. Extra requests get HTTP 429, with `Retry-After` computed from the oldest entry in the window.

- **Q136. What is the limit of the in-memory rate limiter?** Its state is per process. With three replicas, each one allows its own 600 requests a minute. With `REDIS_URL`, all of them count in one sliding window in Redis. If Redis is down, each one counts for itself again, because a limit that is too high for a moment is better than no service. Behind a load balancer, all users would still share one address. **[Gap]**

- **Q137. What does service discovery do?** `ServiceRegistry` stores instances with TTL heartbeats, prunes expired ones, and resolves a service name to an instance. It is seeded with local defaults and held in memory.

- **Q138. What does observability cover?** Prometheus metrics at `/metrics/prometheus` (latency percentiles, cache, guardrails, GDPR, breakers, tokens, refusals, and drift), alerts about the quality (drift, refusals), the goals of the service (failures and speed) and the app itself (dead API, lost Milvus, waiting erasure, changed audit log), Langfuse-compatible traces at `/traces`, the audit ledger, and user feedback counters. Grafana sends the alerts to Slack, Discord, Teams or another webhook, if an address is set. My first alerts all used numbers that the API reports itself, so they were blind to a dead API: no numbers, no alert. `RagApiDown` now asks Prometheus if the API still answers. If the whole computer is off, nobody sends a message. **[Gap]**

- **Q139. How are waterfalls produced?** `TraceCollector` records a span for each stage and sub-stage with start and duration, and `_render_waterfall_markdown` draws them as a text timeline for the UI.

- **Q140. How often does Prometheus scrape the backend?** Every 5 seconds: `observability/prometheus.yml` sets both `scrape_interval` and `evaluation_interval` to 5s, targeting `fastapi-backend:8000/metrics/prometheus`.

---

## 8. Security, Zero Trust, GDPR & Audit

- **Q141. What are the main security controls?** PII and injection guardrails, short-lived HS256 service tokens with replay protection, secret redaction in the audit log, A2A role ceilings, a SQL read-only guard, and a hash-chained audit ledger.

- **Q142. What does the guardrail sanitizer detect?** Rules with checksums find emails, phone numbers, credit cards, IBANs, SSNs, IPv4 addresses, and API keys. The GLiNER model adds street addresses, passport numbers, passwords, and more. Its reports must also look like a value, because it also reports words such as "password". Four regex patterns block known prompt-injection phrasings. Matches are replaced and flagged.

- **Q143. What are the limits of the PII detection?** It misses some passwords and user names. An IP address like 5.6.7.8 stays visible if nothing near it says that it is one, because section numbers look the same. Names stay in the text by default, so that search still finds them. If GLiNER cannot load, only the rules remain, and the log says so. CI and the evaluation run without GLiNER. On two samples of the NIST documents, 1 of its 178 reports was real, and the check for values removes the other 177. **[Gap]**

- **Q144. How strong is the prompt-injection defense?** The filter catches a few fixed phrasings, not paraphrased ones, so the real protection is what the code allows. The agent cannot change its roles, needs a person's approval for changes, and closes web search after reading a restricted document. No planted attack worked in the evaluation, but only 8 `dev` questions test it.

- **Q145. How are service tokens issued and verified?** `ZeroTrustTokenAuthority` issues HS256 JWTs with `iss`, `sub`, `aud`, `roles`, `iat`, `exp`, and a random `jti`. Verification checks the signature in constant time, the issuer, the audience, the expiry, the maximum lifetime, and `jti` replay. MCP tokens are the exception: a client sends the same token many times.

- **Q146. What are the token lifetime defaults?** `issue_token` defaults to 120 seconds and rejects any TTL above 300 seconds. Tokens for the MCP server may last up to 12 hours, and only `scripts/mcp_token.py` makes them. The replay cache keeps each `jti` until its expiry.

- **Q147. Where does the signing secret come from?** From `ZERO_TRUST_JWT_SECRET`. If it is unset, the first start creates a random key in the folder `.signing`, which git ignores and which the web UI reads too. Before, the code fell back to a key that was public in the repository, so anybody could sign an admin token. That key and any key shorter than 32 characters are refused now.

- **Q148. Which endpoints require a service token?** All that change something or show data of other people. A list in `access.py` names the few open ones, such as health and metrics, and a test compares it with the real endpoints. The query endpoints also work without a token, but such a caller only reads public documents.

- **Q149. Why does that matter for RBAC?** Access control is only as strong as the proof of who is calling. Before, roles arrived in the request body, so any caller could claim any role and the careful filter was useless. Now they come only from a signed token, and a request that asks for more gets a `403`.

- **Q150. What role set does a query get by default?** The roles of its token, or `public` without one. The request model used to default to `compliance` as well, so leaving out the field gave more rights than filling it in. A default must be the least, never the most.

- **Q151. How does A2A stop privilege escalation?** `resolve_effective_roles` keeps a role only if the peer requested it, its signed token holds it, and the ceiling in `PEER_AGENT_ROLE_CEILINGS` allows it. The name of the peer is the subject of the token. Unknown peers get only `public`, and stripped roles are reported.

- **Q152. What is a confused deputy, and how is it handled?** It is a trusted agent that is tricked into using its own privileges for a less-privileged caller. Here the peer's ceiling caps the effective roles no matter what the request asks for.

- **Q153. What does the SecretsProvider do?** It is a least-privilege store where each service may read only its registered secrets. `get_secret` enforces that allow-list, and `redact_secrets` scrubs known values from text before it is logged.

- **Q154. How does the audit ledger work?** `TamperEvidentAuditLogger` hashes each event's canonical JSON together with the previous event's hash, so changing any earlier event breaks the chain. `verify_chain` recomputes every hash to check it.

- **Q155. What are the limits of the audit ledger?** It keeps the newest 2,000 events. With `REDIS_URL` it survives a restart, and all processes write one chain. Without it, the log is in memory. `verify_chain` notices a changed, missing or removed newest event, but it starts at the oldest one that is left, so nobody sees if old ones were cut off. With no anchor outside, whoever can write there can rebuild the chain. **[Gap]**

- **Q156. What does `DELETE /documents/{doc_id}` erase?** It removes the document from retrieval (dense map, BM25, entity graph), the semantic cache, the CQRS read model, traces, conversations, job results, tasks of other agents, and every saved agent session that read or wrote it, then appends a `gdpr_article17_erasure` audit event. The API, the MCP tool, and the agent share one function, `erase_document`.

- **Q157. What does GDPR erasure miss?** Milvus hides an erased passage at once but removes the bytes from its files later. Backups, traces already sent to Langfuse, feedback comments and the title in the audit log are not covered. I found the other stores with a test that searches the memory and the files of the process for the erased text. If Milvus was down, the erasure is repeated later. Only a write role of the same tenant may erase. A document of another tenant gives the same `404` as one that does not exist, so the answer reveals nothing.

- **Q158. How is the audit trail kept free of PII?** Summaries are passed through `sanitize_text` and `redact_secrets` before they are stored, so the ledger does not hold raw emails or keys.

- **Q159. How does the SQL OpsBot guard work?** In two layers. A text check allows one `SELECT` without semicolons, comments, or DDL/DML keywords. Then SQLite's own authorizer allows only reading, and only from the two inventory tables, so a clever spelling cannot get around it. Results are capped at 100 rows, and a query that runs too long is stopped.

- **Q160. What security fix should come first?** Add a login. The API already takes rights only from signed tokens, but whoever holds the signing key can sign any role, and the web UI signs for whoever opens it. With OpenID Connect, each person would get a token with their own roles, and the API would only need the public half of the key.

---

## 9. Data Patterns, Agents, Deployment & DevOps

- **Q161. What is the saga pattern here?** `SagaOrchestrator` runs ordered steps for ingestion: chunk and sanitize, index vector and lexical, update the CQRS projection, and record audit lineage. If a step fails, it runs the completed steps' compensations in reverse order.

- **Q162. What if a compensation itself fails?** The failure is logged as `compensation_error` in the step log and the saga reports `compensated`. Nothing retries it, so an operator would have to reconcile the store by hand. **[Gap]**

- **Q163. Is the saga durable?** No. Saga state lives in process memory, so a crash mid-saga leaves partly indexed data with no recovery log or outbox. **[Gap]**

- **Q164. What is the CQRS read model?** `CQRSReadProjection` keeps a precomputed snapshot (document titles, sources, tenants, and chunk counts) that writes update and reads serve without touching the write stores.

- **Q165. What does "database per service" mean in this project?** `data/cqrs.py` holds a declarative list of service-to-store boundaries. It documents the target design, while the services still share one process, and one Redis if `REDIS_URL` is set. **[Gap]**

- **Q166. What are the specialist subagents?** Four specialists (retrieval, SQL-ops, compliance, web research), each with a declared list of tools. `SupervisorOrchestrator` fans requests out through a `ThreadPoolExecutor` capped at three workers. They are fixed functions, not agents that choose their steps. The tool-calling agent in `tool_agent.py` does that.

- **Q167. How does the supervisor enforce isolation?** Each specialist runs a fixed function with the caller's roles, and a test asserts that none surfaces chunks outside those roles (`test_supervisor_enforces_rbac_isolation_across_subagents`). The tool lists are only declared in a registry, and nothing checks them at runtime. **[Gap]**

- **Q168. What is A2A here?** Google's Agent-to-Agent protocol: `/.well-known/agent.json` publishes an agent card, and `POST /a2a` handles JSON-RPC 2.0 task calls (send, get, cancel) with SSE streaming.

- **Q169. How is the A2A task store bounded?** `A2ATaskManager` keeps at most 500 tasks. If there are more, the peer with the most loses its oldest one. The store survives a restart only with `REDIS_URL`.

- **Q170. What does the MCP server expose?** `backend/mcp_server.py` uses the official SDK, over HTTP and stdio, with five tools: hybrid retrieval, a read-only SQL query, taxonomy classification, and adding or erasing a document. Roles come from the connection and never from an argument. The two writing tools need a write role and a confirmation.

- **Q171. What does the Compose stack give you?** Milvus with etcd and MinIO, RabbitMQ, Ollama, the FastAPI backend, the Gradio frontend, Attu, Prometheus, and Grafana, on one network with named volumes for persistence.

- **Q172. What does the smoke test check?** `scripts/docker_stack_smoke_test.py` waits for `/health/resilience`, seeds the sample corpus through `/ingest-sample`, and runs an SSE query against `/query-stream`. It is an end-to-end check of the running stack.

- **Q173. What does the 100-document script do?** `scripts/generate_100_docs_and_measure.py` generates 100 synthetic documents and PDFs, ingests them into the running stack, and records latency and quality numbers. Those numbers feed the architecture decision report.

- **Q174. What do the Kubernetes and Istio manifests cover?** `deploy/k8s` has the gateway Deployment, Service, HPA, PodDisruptionBudget, and NetworkPolicy. `deploy/mesh` has Istio STRICT mTLS and retry and outlier policies.

- **Q175. Is the Terraform deployable as is?** The docs call it a skeleton for an immutable cluster and release-track setup, so treat it as a template and not a tested deployment. **[Gap]**

- **Q176. How is Grafana provisioned?** `observability/grafana` provisions the Prometheus datasource and the `rag_observability.json` dashboard with 14 panels automatically, so no manual setup is needed.

- **Q177. What does the GitHub Actions workflow cover?** `.github/workflows/edd.yml` runs the key scan, the syntax checks, the test suite, the test of the alert rules, the retrieval gate on NIST documents, and the five-mode smoke test on pushes and pull requests.

- **Q178. How is configuration kept out of code?** Settings come from environment variables in `config.py`, and Compose supplies service endpoints and credentials. Production secrets should move to a secret manager rather than plain environment variables.

- **Q179. What is the Spec-Kit folder for?** `specs/001-staff-rag-platform` holds the spec, plan, data model, API contracts, and runbook, and `.specify/memory` holds the constitution with the invariants. A test (`test_docs_spec_kit_completeness`) checks those documents exist.

- **Q180. How would you take this to real traffic?** The app can already keep its shared state (cache, audit, jobs, rate limits, JWT replay) in Redis, and its passages and keyword search in Milvus. Still missing are the flags, the agent sessions in PostgreSQL instead of SQLite, a second Redis that takes over, and a login that issues the tokens, then scale replicas behind the HPA.

---

## 10. Known Gaps, Tradeoffs & Critique

- **Q181. What is the most important correctness gap?** Each API process has its own BM25 index, entity graph and list of passages. With two processes, a document added by one is not found by the other until it restarts. `PASSAGES_IN=milvus` with `REDIS_URL` repairs that, but it is not the default, because it has no entity graph and could not rule out a loss of evidence ([report](../evals/reports/shared-search-dev.md)). **[Gap]**

- **Q182. Where do the docs overstate the dense path?** It does not any more. Until December 2026 the docs said "Milvus dense search" while a Python loop did the work. I moved the search instead of the wording. Now the web UI shows for each question where the dense search ran.

- **Q183. What is wrong with the GDPR claim as written?** It was wrong: Milvus kept the vectors, and a restart brought the document back. A test with a real Milvus also showed that my first fix did not work there, because Milvus 2.3 deletes only by primary key, which my stand-in had not checked. The lesson is to test an erasure against the real store, after a real restart.

- **Q184. Does the CRAG gate work as documented?** It does now. The docs said that it gates the web fallback, but the code sent every query to the web. I first checked on saved runs that the grade is good enough to decide this: 30 of 36 `sufficient` results held all the evidence, and no `insufficient` one did.

- **Q185. What is wrong with the semantic cache key?** The scope covers tenant, roles, retrieval mode, the web flag, and the variant of an A/B test, but not `top_k`, self-RAG, guardrails, or the fusion weights. A cached answer can be served for a request with different settings. **[Gap]** What does work: an answer from an outage is never saved, and none is older than 24 hours.

- **Q186. What is the biggest architectural limit?** By default, most state is in the process, so a second one breaks correctness and not just performance. With `PASSAGES_IN=milvus` and `REDIS_URL`, the passages, the cache, the audit log, the rate limit and the used tokens are outside, and two processes pass the same tests as one. Discovery, flags and drift windows stay in the process, and agent sessions and A/B tests are in SQLite files, so all processes must run on one computer. **[Gap]**

- **Q187. How would you test the tamper-evidence claim?** Modify one stored event, then truncate the oldest events, and run `verify_chain`. The modification is caught, but truncation is not, and rebuilding the chain from scratch shows why an external anchor is needed.

- **Q188. What does RRF give up compared with score fusion?** It is scale-free and avoids normalizing BM25 against cosine, but it discards score magnitude. A very confident dense match counts the same as a marginal one at the same rank.

- **Q189. What does the cross-encoder cost buy?** Less than one may think. On 48 `dev` questions it finds no more evidence than the order of the first searches (0.740 against 0.760, no clear difference). It stays because a loss without it cannot be ruled out, and its scores decide which passages count as relevant. It costs about 180 ms per search since it runs in ONNX, and 412 ms before. See [the comparison](../evals/reports/reranker-ways.md).

- **Q190. What does parent-child chunking cost?** It stores text twice and costs about 2.8× the ingestion time of the `fixed` strategy in the docs' measurements, in exchange for precise matching with full context.

- **Q191. What does a deterministic LangGraph trade away?** It gives bounded, testable routing and fewer surprises with small models, but it cannot combine steps that the graph does not define. In the comparison, the pipeline held every key fact in 0 of 15 answers that need several documents, and the agent in 7.

- **Q192. What does the local-first design trade away?** It gains zero cloud cost and repeatable demos. The small local models and the lexical parts (Self-RAG faithfulness, semantic IDs, the contextualizer fallback) are weaker than hosted equivalents.

- **Q193. Why is the fallback embedder a risk?** If MiniLM fails to load, the hashed n-gram embedder keeps running, so cache similarity and dense ranking degrade silently. `ModelRegistry.status()` reports the backend, but query responses do not flag reduced quality. **[Gap]**

- **Q194. Why is the retrieval funnel valuable?** Each stage count shows where evidence was lost (RBAC, scoring, pruning), which is the most useful debugging view for a RAG system. It also needs the concurrency fix described in Q55.

- **Q195. Where is concurrency risk highest?** In the state that every API process keeps for itself: the BM25 index that is built again for every new document, and the rate limits. The first throughput bottleneck of the search is the vector of the question, because PyTorch makes one at a time. The reranker was it before. **[Gap]**

- **Q196. How would you prioritize fixes?** Security and integrity came first (rights from a signed token, erasure in Milvus, the CRAG gate, the cache key), then the dense search in Milvus. Next are a login, then the keyword search and other state outside the process, and a shared rate limiter.

- **Q197. Which doc statements are out of date?** The fixed chunk size (about 380 in the benchmark doc, 1000 in code), and the claim about atomic CDC. The README lists the most important ones under Known Gaps. **[Gap]**

- **Q198. What did graphify reveal about the design?** The graph (1,380 nodes, 2,554 edges, 103 communities) makes `QueryInput` and `execute_rag_pipeline()` the most-connected nodes, and it shows retrieval and security as the hubs. It was built at `872ccb0c`, before the upgrade, so run `graphify update .` before using it.

- **Q199. What would a 30-day hardening plan contain?** Week 1: a login such as OpenID Connect that issues the tokens, and a way to withdraw a token. Week 2: the keyword search and the texts outside the API process, so that several processes see the same documents. Week 3: a cache key with `top_k`, a judge checked by people, and a route for questions that need the documents and the web. Week 4: durable audit and saga state, shared rate limits, an alert for latency, and CI on live containers.

- **Q200. How would you explain this project in two minutes?** A local-first RAG platform with rights from signed tokens, hybrid reranked retrieval (dense in Milvus, BM25, entity graph), a fixed LangGraph pipeline, and a tool-calling agent that is measured against it. It has an MCP server, A/B tests, and drift monitoring. Be upfront that BM25 and the graph live in the memory of each process, there is no login for people, no person has checked the judge yet, and the A/B tests have only seen simulated users.
