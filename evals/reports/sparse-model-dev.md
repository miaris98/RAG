# BM25 against learned sparse models

## What was measured

- The 5,167 real passages. Only the word search is replaced, the rest of the search stays as in the app.
- **Learned sparse model:** it reads each passage and gives a weight to words of its vocabulary, also to words that are not in the passage. These two need no model for a question, only a table with one weight for each token.
- One search alone is scored on its best 10 passages, and the whole search on the 5 that it returns.
- The variant for passages without a model for questions was chosen because it can be as fast as BM25.
- 48 of the 65 `dev` questions count, because the documents answer them. The first row of each table is the app today. Brackets hold the 95 % interval of the difference to it. If it holds 0, the difference is not clear.

## The rule

This rule was fixed before the first run. It only looks at the whole search. A candidate can replace the current one if its MRR is not clearly worse, and one of these holds:

- Its evidence recall is clearly better.
- It loses little or nothing, which means that the interval excludes a loss of more than 0.05 evidence recall. And it needs at most 50% of the time or of the memory, and at most 1.5 times the other one.

## Time and size

| Search with | Licence | Model on disk (MB) | Postings per passage | Passages indexed per second | Passages cut | ms per question | MB in memory |
|---|---|---:|---:|---:|---:|---:|---:|
| BM25 | none needed | 0 | 37 | no model | 0 | 0.49 | 1.5 |
| opensearch-neural-sparse-encoding-doc-v3-distill | Apache-2.0 | 268 | 206 | 5 | 0 | 1.50 | 8.6 |
| opensearch-neural-sparse-encoding-doc-v2-mini | Apache-2.0 | 91 | 273 | 11 | 0 | 1.26 | 11.4 |

All rows use the same inverted index in numpy, so the times compare the methods and not two programs. The BM25 of the app is written in plain Python and needs 37.6 ms for the same scores.

Memory is the index with 8 bytes for each posting, and the table of the learned models. Their large model is only needed when passages are added.

## One search alone

What this part finds without the help of the others.

| Search with | Evidence recall | Difference | Clear? | MRR | Difference | Clear? |
|---|---:|---|---|---:|---|---|
| BM25 | 0.656 |  |  | 0.554 |  |  |
| opensearch-neural-sparse-encoding-doc-v3-distill | 0.677 | +0.021 (-0.080 to +0.118) | not clear | 0.512 | -0.042 (-0.160 to +0.086) | not clear |
| opensearch-neural-sparse-encoding-doc-v2-mini | 0.708 | +0.052 (-0.058 to +0.163) | not clear | 0.513 | -0.041 (-0.161 to +0.080) | not clear |

## The whole search

All three searches joined and then reranked, as in the app. Only this table decides.

| Search with | Evidence recall | Difference | Clear? | MRR | Difference | Clear? |
|---|---:|---|---|---:|---|---|
| BM25 | 0.698 |  |  | 0.743 |  |  |
| opensearch-neural-sparse-encoding-doc-v3-distill | 0.729 | +0.031 (-0.053 to +0.128) | not clear | 0.740 | -0.003 (-0.094 to +0.089) | not clear |
| opensearch-neural-sparse-encoding-doc-v2-mini | 0.719 | +0.021 (-0.065 to +0.119) | not clear | 0.747 | +0.003 (-0.093 to +0.105) | not clear |

## Decision

- **opensearch-neural-sparse-encoding-doc-v3-distill:** keep BM25, because it is not clearly better, and a loss of 0.053 evidence recall is possible.
- **opensearch-neural-sparse-encoding-doc-v2-mini:** keep BM25, because it is not clearly better, and a loss of 0.065 evidence recall is possible.

Nothing in the app was changed. A candidate must first be confirmed once on the `test` questions.

## How far to trust this

- 48 questions are few. One question more or less changes a score by about 0.021.
- 2 candidates were compared. The more there are, the more likely one looks better or worse by luck.
- **Not clear** does not mean that there is no difference. So few questions cannot show a small one.
- The questions were drafted by Claude. Real users may ask in other words.
- The times were measured on the CPU of one laptop, on which other programs can run at the same time.
- The spelling and the ids in these documents are clean. With other texts the learned words can help more or less.
- A real search engine packs the index better and skips most passages, so sizes and times differ there.
