# The search without a memory

With `PASSAGES_IN=milvus`, an API process keeps no passages, words or vectors. Measured with `scripts/shared_study.py` on a Windows laptop with 8 processor threads, with Milvus 3.0.8, the 5,160 real passages and the real models.

## In short

- **SC-5 is missed.** Evidence in the 5 results on the `dev` questions, against the search before: -0.021 (-0.071 to +0.000). The interval has to exclude a loss of more than 0.05.
- **Milvus alone, against the same search in memory without the graph:** the same for every question.
- **The entity graph does not move into Milvus.** It is not clearly better on the `dev` questions. For half of the questions it reads 4,121 or more of the 5,160 passages. In the memory that is possible, but as a question to a database it would not work for a large corpus.
- **Forbidden passages returned by the keyword search:** 0, for 300 random callers.
- **Memory of one API process:** the passages take 174 MB in the process and 28 MB without them.

Rules, written down before the first run: on the `dev` questions, the 95 % interval must exclude a loss of more than 0.05. The graph moves into Milvus only if its gain is clearly above 0 there, in the results or in the passages for the reranker.

The model reads only passages with enough relevance. The last score counts these. It was added when the first result was known, so it decides nothing.

## The whole search

### The `dev` questions

48 questions.

| Way | Evidence in the 5 results | Against the first line | MRR | Against the first line | Evidence in the passages for the reranker | Against the first line | Evidence that reaches the model | Against the first line |
|---|---:|---|---:|---|---:|---|---:|---|
| In memory, with the graph (before) | 0.740 |  | 0.749 |  | 0.812 |  | 0.583 |  |
| In memory, without the graph | 0.719 | -0.021 (-0.071 to +0.000) | 0.743 | -0.006 (-0.017 to +0.000) | 0.812 | the same for every question | 0.583 | the same for every question |
| Only in Milvus | 0.719 | -0.021 (-0.071 to +0.000) | 0.743 | -0.006 (-0.017 to +0.000) | 0.812 | the same for every question | 0.583 | the same for every question |

### The questions about the newest edition

20 questions. They do not decide anything here.

| Way | Evidence in the 5 results | Against the first line | MRR | Against the first line | Evidence in the passages for the reranker | Against the first line | Evidence that reaches the model | Against the first line |
|---|---:|---|---:|---|---:|---|---:|---|
| In memory, with the graph (before) | 0.600 |  | 0.406 |  | 0.700 |  | 0.450 |  |
| In memory, without the graph | 0.650 | +0.050 (+0.000 to +0.150) | 0.427 | +0.021 (-0.012 to +0.075) | 0.800 | +0.100 (+0.000 to +0.250) | 0.500 | +0.050 (+0.000 to +0.150) |
| Only in Milvus | 0.650 | +0.050 (+0.000 to +0.150) | 0.427 | +0.021 (-0.012 to +0.075) | 0.800 | +0.100 (+0.000 to +0.250) | 0.500 | +0.050 (+0.000 to +0.150) |

## Only the keyword search

The first 10 passages for 111 questions, from our own BM25 in memory and from the one of Milvus.

| | |
|---|---:|
| The same passages | 107 of 111 |
| As good: only passages with the same score changed places | 111 of 111 |
| Largest difference of one score | 0.0000% |

In a first try, the scores differed by up to 0.6 %. The reason was a fault of our own index: it counted a passage twice if a document repeats it. That is repaired, and now both give the same scores.

### Who counts for how rare a word is?

Milvus describes neither of these, so they were tested.

| Question | Answer |
|---|---|
| Do passages count that the caller may not read? | Yes, as before |
| Do erased passages still count? | Yes, until Milvus cleans up. They are not returned |

### Callers with few rights

The rights are **simulated**: 3 companies and 6 roles, chosen at random. The right answer is calculated without Milvus. The share of the best 10 allowed passages that came back: 1.000 on average, 1.000 for the worst caller.

## Time

The median time of the first searches, for all versions of a question together and without the search model and the reranker.

| Way | Search by meaning | Keywords | Graph | Rights and last look | Together |
|---|---:|---:|---:|---:|---:|
| In memory, with the graph (before) | 14.4 ms | 20.2 ms | 23.6 ms | 6.1 ms | 64.2 ms |
| In memory, without the graph | 15.9 ms | 21.1 ms | 0.0 ms | 6.2 ms | 43.2 ms |
| Only in Milvus | 16.3 ms | 16.6 ms | 0.0 ms | 9.2 ms | 42.1 ms |

While another program stores documents, a search takes longer. How much depends on how fresh the answer has to be:

| Kind of read | Median | What it sees |
|---|---:|---|
| `Session` (before) | 156 ms | What this program wrote |
| `Strong` (now) | 23 ms | What any program wrote |

## Memory of one API process

Only the memory that the process does not share. Both load the same models and the client of Milvus.

| | Passages in memory | Passages in Milvus |
|---|---:|---:|
| After the start with all models | 1,114 MB | 1,116 MB |
| For the passages | 174 MB | 28 MB |
| For the first 20 searches | -13 MB | -9 MB |
| Together | 1,274 MB | 1,134 MB |

## How far to trust this

- An AI wrote and checked the questions, and no person did.
- With this many questions, only large differences can be seen.
- Everything ran on one laptop, and Milvus was on the same computer. Over a network each question takes longer.
