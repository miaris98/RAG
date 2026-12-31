# Plan 003: How the App Gets More Than One Process

> **Spec-Kit Artifact:** `specs/003-scale-out/plan.md`. **What and why:** [spec.md](spec.md). **Progress:** [tasks.md](tasks.md).

## 1. The idea in plain words

An API process should be like a cashier: any of them can serve anybody, and a new one can start at once. That only works if the cashier keeps nothing in the pocket. So everything that must be shared moves out of the process: the search into Milvus, the reranker into its own service, and short-lived facts into one shared store.

```mermaid
flowchart LR
    U["Users"] --> LB["One address\n(load balancer)"]
    LB --> A1["API process 1"]
    LB --> A2["API process 2"]
    A1 & A2 --> M["Milvus\nmeaning + keywords + rights"]
    A1 & A2 --> R["Reranker service\n(joins waiting requests)"]
    A1 & A2 --> S["Shared store\nused tokens, limits, cache"]
```

## 2. What the documentation says

Read on 2026-12-29.

| Question | Answer | Meaning for us |
| :-- | :-- | :-- |
| Which Milvus? | 3.0.8 of December 2026 is the newest ([release notes](https://milvus.io/docs/release_notes.md)). We ran 2.3.0 | |
| Can it be upgraded in place? | The [guide](https://milvus.io/docs/upgrade_milvus_standalone-docker.md) starts at 2.6. A way from 2.3 is not described there | A new empty Milvus next to the old one, and the app fills it. The old volume stays untouched |
| Can Milvus search keywords? | Yes, with a [BM25 function](https://milvus.io/docs/full-text-search.md) on a text field | Replaces our own BM25 |
| Does BM25 respect the rights? | The page does not show a filter with BM25. It is only described for [hybrid search](https://milvus.io/docs/multi-vector-search.md) | **Test first.** Without the filter, this step stops |
| Which documents count for "rare words"? | Not described | Test. Today it is all tenants, which is a known gap |
| How much memory? | [8 GB at least](https://milvus.io/docs/prerequisite-docker.md) for one server, 16 GB recommended | The laptop has 16 GB for everything. **Measure first** |
| Can TEI load our reranker? | Its [list](https://huggingface.co/docs/text-embeddings-inference/supported_models) names other types for reranking. BERT, the type of ours, is not on it | **Test first**, and have a second way |

## 3. Steps

Each step ends with a result that is useful alone, so we can stop after any of them.

### Step 1: Measure and make the faults visible

Repeat the load test with today's code, and note where the time goes. Start two processes in a test, and write a failing test for every line of the table in the specification.

### Step 2: The reranker

Six ways are compared on the same questions: time, searches per second, memory, and whether the scores stay the same.

1. Today: PyTorch in the API process
2. The same model in a faster format (ONNX, 8-bit numbers) in the API process
3. TEI on the processor
4. TEI on the graphics card. It has 4 GB, and the language model needs it too
5. ColBERT. It found the same evidence in a fourteenth of the time ([report](../../evals/reports/late-interaction-dev.md)). It was not chosen because of its memory, but that matters less if only one service holds the vectors
6. No reranker. The study of the [last search step](../../evals/reports/last-step.md) found as much evidence or more without it, but the model would read nearly twice as many passages. So this way also needs its own relevance limit, and the answers and refusals are compared with a language model

**The rule:** The fastest way that keeps SC-5 wins. Between two with less than 20 % difference, the one with fewer parts wins. If TEI cannot load the model, a small service of our own with the same interface joins the requests.

If the service does not answer, the search keeps the order of the first stage. This way exists already for searches that run out of time.

**Result:** the second way won, so there is no new service ([report](../../evals/reports/reranker-ways.md)). A search gives up on the reranker if it waited longer than `RERANKER_WAIT_MS`.

### Step 3: The new Milvus

Start 3.0.8 with its own volume, only for the test. Repeat the checks that found hidden faults in 2.3: new restricted passages are found at once, a caller with few rights finds everything, and the vectors come back after a restart. Then the Compose file changes, and the app fills the new Milvus.

**Stop here if** Milvus and the rest do not fit into the memory of the laptop.

**Result:** It fits, with 616 MB for all three containers after storing the corpus, and it finds the same as before ([report](../../evals/reports/milvus-versions.md)). The app did not have to change, but one setting has a new name. The app does not fill the new Milvus itself. A script copies the documents, because Milvus is the only place that keeps them.

### Step 4: Keyword search in Milvus

Our own code cuts the text into words and stores them in one field, and Milvus splits it only at spaces. So names like `ERR_LEDGER_9042` stay whole, exactly as today. The rights go into the same query as in the search by meaning.

The entity graph also has to leave the memory. The [comparison without it](../../evals/reports/no-graph-vs-baseline-dev-retrieval.md) showed no clear difference, so removing it is compared with moving it. Typo correction and questions about an earlier date need the words of all passages. Both are off by default, and the app will refuse to start them with more than one process.

**Result:** The keyword search of Milvus gives the same results as ours, with the rights in the query ([report](../../evals/reports/shared-search-dev.md)). The graph did not move. For half of the questions it reads 4,121 or more of the 5,160 passages, and its gain is not clear. But without it, a loss of more than 0.05 cannot be ruled out, so SC-5 is missed. That is why both ways exist: `PASSAGES_IN=memory` stays the default, and `PASSAGES_IN=milvus` is for more than one process.

### Step 5: What the processes must share

Used tokens, the rate limit and the answer cache go into one shared store. Redis is the usual tool, and it is the only new container in this plan. If it is down, a one-time token is refused, because safety comes first. An erasure is finished only when the shared cache is clean.

The audit log needs one writer, so that there is one chain. Jobs, ratings and traces come after that.

**Result:** Everything is in Redis, also the audit log, with one chain for all ([report](../../evals/reports/shared-state.md)). One module holds it, and without `REDIS_URL` it uses the memory as before, so one process needs nothing new. Texts in Redis outlive the process, and that made two new rules necessary: a saved answer notes the code and the settings it was made with, and an erasure is noted before it begins and finished after a crash.

### Step 6: Two processes

A small load balancer in front of two API processes. Then all tests from step 1, the load test, and one process is stopped in the middle of the load.

## 4. Order, time and risk

The times are estimates for Claude's work. They come from the commit times of similar items: moving the vector search into Milvus took a bit more than an hour, and the parallel searches with their load test a bit less.

| Step | Time | Result | Largest risk |
| :-- | :-- | :-- | :-- |
| 1 | 45 min | Failing tests, fresh numbers | Low |
| 2 | 1.5 h | **More searches per second, even with one process** | TEI cannot load the model |
| 3 | 1 h | A supported Milvus version | Memory of the laptop |
| 4 | 2 h | Less memory for each process | BM25 without a filter for the rights |
| 5 | 2 h | Safe with several processes | Many small places |
| 6 | 1 h | The final number | The processor of the laptop is the limit |

Together about 8 hours. Step 2 brings the most for the least work, so it comes before the larger changes.

## 5. Rules

1. One failing test, one small commit. The saved runs are never overwritten.
2. Settings are tuned on the `dev` questions only.
3. Old ways stay until the new one is measured. Then one of them goes, so that there are not two ways to maintain.
4. No volume or container of the owner is changed or deleted. The test uses its own.
5. New containers get a fixed version, and their ports are open to this computer only.
