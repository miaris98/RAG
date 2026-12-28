# The reranker against late interaction

## What was measured

- The 5,167 real passages. Only the reranker is replaced. Both get the same passages from the three searches.
- **Cross-encoder (the app today):** reads the question and one passage together, so it runs once for each pair.
- **Late interaction (ColBERT):** one vector of 96 numbers for each token. For each token of the question it takes the most similar token of the passage and adds these similarities (MaxSim). The vectors of the passages can be made before any question comes.
- **One search alone** means here: the passages for the reranker, sorted only by its raw score. In the whole search the app adds shared words, and prefers passages that differ from each other.
- The app turns the score of its reranker into a probability. MaxSim has another range, so its scores were moved and stretched to the mean and the spread of the old ones. This used the scores of these questions, but no labels.
- The own code for ColBERT gives the scores of the example on the model card.
- 48 of the 65 `dev` questions count, because the documents answer them. The first row of each table is the app today. Brackets hold the 95 % interval of the difference to it. If it holds 0, the difference is not clear.

## The rule

This rule was fixed before the first run. It only looks at the whole search. A candidate can replace the current one if its MRR is not clearly worse, and one of these holds:

- Its evidence recall is clearly better.
- It loses little or nothing, which means that the interval excludes a loss of more than 0.05 evidence recall. And it needs at most 50% of the time or of the memory, and at most 1.5 times the other one.

## Time and size

| Search with | Licence | Model on disk (MB) | Stored vectors (MB) | Passages indexed per second | Cut | ms per question | MB in memory |
|---|---|---:|---:|---:|---:|---:|---:|
| ms-marco-MiniLM-L-6-v2 | Apache-2.0 | 91 | 0 | nothing to index | 0 pairs | 589.44 | 90.9 |
| answerai-colbert-small-v1 | Apache-2.0 | 134 | 86 | 15 | 0 passages | 40.76 | 219.4 |

The time is for the 15 passages of one question. ColBERT has the vectors of the passages ready. If it had to make them for each question, it would need 1010 ms.

The 86 MB are the vectors of all passages with 16 bits per number. This is computed from the tokens. Only the passages that a question needs were really turned into vectors.

## One search alone

What this part finds without the help of the others.

| Search with | Evidence recall | Difference | Clear? | MRR | Difference | Clear? |
|---|---:|---|---|---:|---|---|
| ms-marco-MiniLM-L-6-v2 | 0.740 |  |  | 0.745 |  |  |
| answerai-colbert-small-v1 | 0.760 | +0.021 (-0.019 to +0.080) | not clear | 0.756 | +0.010 (-0.044 to +0.080) | not clear |

## The whole search

All three searches joined and then reranked, as in the app. Only this table decides.

| Search with | Evidence recall | Difference | Clear? | MRR | Difference | Clear? |
|---|---:|---|---|---:|---|---|
| ms-marco-MiniLM-L-6-v2 | 0.698 |  |  | 0.743 |  |  |
| answerai-colbert-small-v1 | 0.698 | +0.000 (-0.026 to +0.033) | not clear | 0.700 | -0.043 (-0.096 to +0.011) | not clear |

## Decision

- **answerai-colbert-small-v1:** keep ms-marco-MiniLM-L-6-v2, because it is not clearly better, and the rule does not call it clearly cheaper (0.069x time, 2.4x memory).

Nothing in the app was changed. A candidate must first be confirmed once on the `test` questions.

## How far to trust this

- 48 questions are few. One question more or less changes a score by about 0.021.
- 1 candidate was compared. The more there are, the more likely one looks better or worse by luck.
- **Not clear** does not mean that there is no difference. So few questions cannot show a small one.
- The questions were drafted by Claude. Real users may ask in other words.
- The times were measured on the CPU of one laptop, on which other programs can run at the same time.
- The app was built around its reranker: the limit for relevant passages fits its scores. ColBERT would need a new limit, and that was not measured here.
- ColBERT saves time and costs memory. Somebody with enough memory could set other limits. The limits here were not changed after the result was known.
- ColBERT can also search all passages by itself. Here it only sorts what the other searches found.
- Real ColBERT indexes pack the vectors into 1 or 2 bits per number. That needs less memory and was not tried.
