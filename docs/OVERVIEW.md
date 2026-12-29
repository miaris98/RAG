# RAG Platform Architecture Overview (What, Why & Tradeoffs)

A concise Staff+ reference covering the ingestion, indexing, retrieval, reranking, and prompt-augmentation pipeline implemented in this repository.

---

## 1. Ingest & Chunking Strategies

Implemented in [`backend/app/ingestion/chunking.py`](../backend/app/ingestion/chunking.py) and [`backend/app/ingestion/pipeline.py`](../backend/app/ingestion/pipeline.py).

| Strategy | What (Exact Implementation) | Why | Tradeoffs |
| :--- | :--- | :--- | :--- |
| **`parent_child`** *(default)* | **Small-to-Big** two-tier split: parent windows (`1200` chars, `200` overlap) and child chunks (`380` chars, `60` overlap). Indexes child chunks; promotes the parent window for LLM synthesis. | Small chunks give sharp vector/BM25 matching without topic dilution; large parent windows preserve surrounding reasoning for generation. | Stores extra parent text and increases memory/payload size; multiple child hits from one parent require parent deduplication at retrieval. |
| **`contextual_recursive`** | Single-tier section-aware split (`800` chars, `120` overlap) with contextual headers and optional enrichment. | Simpler index when a mid-sized window is enough without maintaining parent-child pointers. | Middle-ground recall precision and smaller synthesis context than `parent_child`. |
| **`fixed`** | Plain `RecursiveCharacterTextSplitter` (`1000` chars, `150` overlap), no headers or structure preservation. | Baseline for quantitative 5-mode IR ablations. | Splits Markdown tables, severs code blocks, and strips document/section identity from isolated chunks. |
| **Structure, AST & Dedup** | Markdown `#`–`####` sectioning (ignoring `#` inside fences), atomic fenced code blocks, Markdown table header re-injection across splits, Python `ast.parse` + polyglot symbol extraction, deterministic SHA-256 IDs (`doc_...`, `par_...`, `chk_...`), NVIDIA layout/table PDF parsing (`POST /ingest/pdf`), and CDC upserts (`POST /ingest/cdc`). | Prevents broken tables/functions and stops re-ingestion from crowding top-$K$ with duplicate chunks. | Atomic code blocks can exceed nominal `380`/`1200` sizes; regex table detection assumes standard Markdown pipe headers. |

---

## 2. Similarity & Index Searching Strategies

Implemented in [`backend/app/retrieval/hybrid.py`](../backend/app/retrieval/hybrid.py), [`backend/app/retrieval/entity_graph.py`](../backend/app/retrieval/entity_graph.py), and [`backend/app/retrieval/semantic_ids.py`](../backend/app/retrieval/semantic_ids.py).

- **What:**
  1. **Stage 0 Pre-Filtering:** Airbnb-style tenant shard routing (`shard_<tenant>_<0|1>` via SHA-256), optional 4-level Spotify Semantic ID prefix (`sem.<domain>.<topic>.c<00-15>` via domain lexicon + 4-bit LSH over the dense vector), and RBAC role intersection (`chunk_roles & caller_roles`).
  2. **Tri-Modal Scoring (`dense`, `sparse`, `hybrid_rrf`, `hybrid_rerank`, `hybrid_graph_rerank`):**
     - **Dense:** Cosine similarity (`[-1.0, 1.0]`) on `384`-d embeddings, top `10`. It runs in Milvus with tenant and roles in the query, or in memory if Milvus is down.
     - **Sparse:** `PurePythonBM25Okapi` (`k1=1.5`, `b=0.75`, smoothed Robertson-Sparck Jones IDF) over `tokenize_content_words` (preserves technical tokens such as `err_ledger_9042`), top `10`.
     - **Entity Knowledge Graph:** 1-hop bipartite `Chunk <-> Entity` + `Entity <-> Entity` co-occurrence (`1.0` direct match + `0.35` neighbor propagation).
  3. **Fusion & Ranking Boosts:** Rank-based **RRF (`k=60`)** (`dense_weight=1.0`, `sparse_weight=1.0`, `graph_weight=0.85`) multiplied by **freshness decay** (`0.85 + 0.15 * exp(-0.004 * min(age_days, 365))`) and **version precedence** (`1.0 + 0.04 * min(version - 1, 10)`), followed by parent deduplication (`existing + 0.15 * sibling`).
- **Why:** Pre-filtering eliminates cross-tenant data leaks and **recall starvation**; rank-based RRF fuses bounded cosine scores with unbounded BM25 scores without manual alpha tuning; BM25 + Graph catch exact error codes (`ERR_LEDGER_9042`) and 1-hop linked concepts that dense embeddings miss.
- **Tradeoffs:** Pure rank-based RRF discards raw score margins (a tight #1 vs #2 looks identical to a wide margin), which is why Stage 2 Cross-Encoder reranking is required; in-memory `BM25Okapi` and `EntityKnowledgeGraph` must move to OpenSearch / Milvus Sparse / a graph store at multi-million chunk scale.

---

## 3. Models Used (Generation, Embeddings, Reranking, Guardrails)

Implemented in [`backend/app/retrieval/embeddings.py`](../backend/app/retrieval/embeddings.py), [`backend/app/config.py`](../backend/app/config.py), and [`backend/app/guardrails/security.py`](../backend/app/guardrails/security.py).

| Role | What (Model + Fallback) | Why | Tradeoffs |
| :--- | :--- | :--- | :--- |
| **Embeddings (Bi-Encoder)** | `all-MiniLM-L6-v2` (`384`-d, `HuggingFaceEmbeddings`, lazy singleton in `ModelRegistry`), fallback `DeterministicFallbackEmbeddings(384)` (MD5 unigram + char-trigram hashing). | Fast on CPU, strong semantic recall, compact `384`-d footprint, and offline-safe fallback for CI. | `384`-d English-centric model loses fine-grained nuance on long technical passages or non-English text compared to larger embedders. |
| **Reranker (Cross-Encoder)** | `cross-encoder/ms-marco-MiniLM-L-6-v2` in the ONNX format (`OnnxReranker`, lazy singleton), then PyTorch (`CrossEncoder`), then `LexicalSemanticCrossScorerFallback`. | Joint `[CLS] query [SEP] doc [SEP]` cross-attention catches constraints and negations Bi-Encoders miss. | Linear cost per candidate pair (about 170 ms for 15 passages on a laptop processor, [measured](../evals/reports/reranker-ways.md)), so it must only score a small Stage 1 pool. |
| **Generation (LLM)** | `llama3.1` via Ollama OpenAI-compatible API (`ChatOpenAI`, `temperature=0.0`, `timeout=45s`), wrapped in `ollama_llm` bulkhead + retries + circuit breaker; fallback `_build_extractive_fallback_answer`. | 100% local privacy with zero API cost; deterministic extractive fallback keeps core cited RAG alive (`L1_EXTRACTIVE_DEGRADED`) if Ollama is down. | Local 8B models are slower on CPU and less reliable at open-ended tool calling—hence the explicit cyclic `StateGraph` instead of ReAct. |
| **PII NER (Guardrails)** | `urchade/gliner_multi_pii-v1` (lazy singleton `_GlinerPIIRegistry`, `threshold=0.5`) + deterministic regex & Luhn/Mod-97 checksums (`RegexChecksums` fallback). | Zero-shot multilingual PII detection with configurable policies (`contact_and_secrets` vs `full_anonymization`) so names remain searchable when desired. A report must also look like a value, because the model also reports words such as "password". | ~1.1 GB model footprint and ~1 s per 1,000 characters on CPU during ingestion. |

---

## 4. Vector Database

Implemented in [`backend/app/retrieval/hybrid.py`](../backend/app/retrieval/hybrid.py) and [`docker-compose.yml`](../docker-compose.yml).

- **What:** **Milvus Standalone (`v2.3.0`)** backed by **etcd (`v3.5.0`)**, **MinIO**, and **Attu (`v2.3.0`)** (`rag_documents` collection, index `IVF_FLAT` with `nlist=1024` and `nprobe=256`, `metric_type="IP"` on vectors of length 1, `auto_id=False`).
- **How it operates in code:** `add_chunks` upserts vectors, texts and access rights into Milvus. `retrieve()` sends all versions of a question in one `MilvusClient.search` with the filter `tenant_id == ... and access_roles in [...]`. Every hit is checked once more against `authorized_ids`. If fewer passages come back than there should be, Milvus searches all groups of the index, and after that the memory answers. The memory also answers if Milvus is down or still has to erase everything (`L2_LOCAL_HYBRID_FALLBACK`). After a restart, `milvus_copy.py` loads all stored passages with their vectors and repeats erasures that Milvus missed.
- **Why:** The index and the filter are in the database, which can grow on its own and serve several API processes. The fallback keeps unit tests and local `.venv` demos free of infrastructure. `IVF_FLAT` was chosen by measurement: the default index (HNSW) lost most passages for callers with few rights ([numbers](BASELINE.md#dense-search-in-milvus)).
- **Tradeoffs:** To miss nothing, the search looks at a quarter of the index groups, so its time still grows with the corpus. BM25, the entity graph and a copy of the passages are still in the memory of every API process. More replicas or millions of passages need them outside as well, for example with sparse vectors in Milvus 2.4+ or with OpenSearch.

---

## 5. Retriever

Implemented in [`backend/app/retrieval/hybrid.py`](../backend/app/retrieval/hybrid.py), [`backend/app/agent/nodes.py`](../backend/app/agent/nodes.py), [`backend/app/retrieval/semantic_cache.py`](../backend/app/retrieval/semantic_cache.py), and [`backend/app/agent/sql_tool.py`](../backend/app/agent/sql_tool.py).

- **What:** `HybridRetrievalEngine` embedded inside an explicit **cyclic LangGraph `StateGraph`**:
  `analyze_and_expand_query` -> `retrieve_and_rerank` -> `grade_retrieval_crag` -> `[external_web_search (DuckDuckGo)]` -> `synthesize_cited_answer` -> `verify_faithfulness_self_rag` (loops back once with `top_k + 2` if `faithfulness < 0.75`).
  Fronted by `SemanticQueryCache` (`similarity_threshold=0.92`, scoped by `(tenant_id, roles, mode, web)`) and augmented by `LiveSQLInventoryTool` (strictly read-only `SELECT` over SQLite `service_inventory` and `active_incidents`).
- **Why:** Deterministic state transitions provide bounded latency, per-node trace waterfalls, and hard grounding/abstention gates instead of unpredictable ReAct loops.
- **Tradeoffs:** Less ad-hoc flexibility for novel multi-step tool chains outside the defined edges; `SemanticQueryCache` currently invalidates by `doc_id` on update/delete rather than selective relevance on newly added docs (tracked in [BACKLOG_TODO.md](BACKLOG_TODO.md)).

---

## 6. Reranker & Context Post-Processor

Implemented in [`backend/app/retrieval/reranker.py`](../backend/app/retrieval/reranker.py) and [`backend/app/retrieval/postprocessor.py`](../backend/app/retrieval/postprocessor.py).

- **What (in execution order):**
  1. **Cross-Encoder Pool:** Scores top `max(top_k * 3, 12)` RRF/parent-deduped candidates.
  2. **Calibrated Scoring:** `ce_prob = sigmoid(logit, temperature=1.5)`, blended as `0.82 * ce_prob + 0.18 * lex_overlap` (`lex_overlap` = `0.7` unigram recall + `0.3` ordered bigram recall).
  3. **CRAG Threshold Gate:** `is_relevant = calibrated_prob >= 0.25`. Node 3 (`grade_retrieval_crag`) classifies top score `>= 0.40` as `sufficient`, `< 0.40` as `ambiguous_web_augmented`, and empty as `insufficient_web_fallback`.
  4. **Negation Adjustment:** Multiplies `calibrated_prob` by `0.85` when the query contains negation (`not`, `no`, `never`, `neither`, `nor`, `disabled`, `cannot`, `without`) and the chunk does not.
  5. **Cut to `top_k`:** The best passages by score. At most two nearly identical ones can be among them, because `limit_floods` drops more copies before the reranker. An MMR step was [measured and removed](../evals/reports/last-step.md).
  6. **Lost-in-the-Middle Reordering:** Arranges relevant chunks in U-shape `[Rank 1, Rank 3, ..., Rank 4, Rank 2]`.
- **Why:** Fixes Bi-Encoder negation blindness, and turns uncalibrated similarity scores into an abstention gate against hallucinations.
- **Tradeoffs:** Adds Cross-Encoder CPU latency; thresholds `0.25` / `0.40` are calibrated for `ms-marco-MiniLM-L-6-v2` with `temperature=1.5` and require recalibration if swapping reranker models.

---

## 7. Prompt Augmentations & Improvements

Implemented across [`backend/app/ingestion/chunking.py`](../backend/app/ingestion/chunking.py), [`backend/app/agent/nodes.py`](../backend/app/agent/nodes.py), [`backend/app/retrieval/prefix_cache.py`](../backend/app/retrieval/prefix_cache.py), and [`backend/app/memory/conversation.py`](../backend/app/memory/conversation.py).

| Stage | What | Why | Tradeoffs |
| :--- | :--- | :--- | :--- |
| **Chunk Context Prefixing** | Prepends `[Document: ... \| Source: ... \| Section: ... \| Symbols: ...]` + optional Anthropic `[Context: ...]` (extractive summary or Ollama 1-sentence situating summary). | Prevents "orphan chunk" ambiguity (pronouns or section-less numbers) during both embedding and LLM reading. | Consumes ~15–35 tokens per chunk; LLM contextualizer adds ingest latency when `use_llm_contextualizer=True` (`2s` timeout, circuit-broken). |
| **Vector of the Document Mixed In** (`enable_late_chunking`, off by default) | Blends full-document embedding (`first 2500 chars`) into each chunk vector (`alpha=0.25`) and re-normalizes. | Injects global document context into chunk embeddings without inflating chunk text. It made [no clear difference](BASELINE.md) here. | Only captures the first `2500` chars of very long docs and operates post-pooling rather than true token-level late chunking. |
| **Coreference & Adaptive Query Routing** | Resolves multi-turn pronouns (`conversation_memory`), then routes to `lexical_lookup` (`sparse_w=1.6`, `dense_w=0.8`), `multi_hop` (splits compound `compare`/`vs` sub-queries), `conceptual_hyde` (appends hypothetical doc passage, `dense_w=1.3`), or `standard` (stopword-stripped sub-query). | Matches retrieval weighting and query form to query intent instead of one-size-fits-all embedding. | Heuristic regex routing (`CONCEPTUAL_PREFIX` such as `"describe..."`) can trigger HyDE on simple entity bios; expanded sub-queries add scoring work. |
| **Shared-Prefix KV Cache** | Places the static instructions (`prompts/pipeline_answer.v1.txt`) + verified chunks **first** and dynamic web results + user query **last** (`prefix_hash`, `amortized_prefix_tokens_total`). | Maximizes KV-cache prefix reuse on LLM servers across repeated or follow-up queries over the same context. | Only hits when the retrieved chunk block stays identical across queries; reordered chunks generate a new prefix hash. |
| **Structured Grounding & Self-RAG** | Enforces a 3-section answer (`According to internal documents` / `According to the internet` / `Comparison`), U-shaped chunk order, mandatory `[Doc i]` citations + supporting evidence quotes, and 1 cyclic Self-RAG retry (`top_k + 2`, capped at `10`) if `faithfulness < 0.75`. | Makes claims auditable down to `chunk_id` + quote and catches uncited or low-overlap drafts before returning. | Heuristic token-overlap faithfulness can underestimate paraphrased abstractive answers (`use_llm_judge=False` default), potentially triggering an extra retrieval pass. |
