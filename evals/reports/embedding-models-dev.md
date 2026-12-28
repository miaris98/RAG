# Small embedding models

## What was measured

- The 5,167 real passages. Only the vectors of the dense search and of the question are replaced.
- One search alone is scored on its best 10 passages, and the whole search on the 5 that it returns.
- Each model gets the words before a question or a passage that its model card asks for.
- 48 of the 65 `dev` questions count, because the documents answer them. The first row of each table is the app today. Brackets hold the 95 % interval of the difference to it. If it holds 0, the difference is not clear.

## The rule

This rule was fixed before the first run. It only looks at the whole search. A candidate can replace the current one if its MRR is not clearly worse, and one of these holds:

- Its evidence recall is clearly better.
- It loses little or nothing, which means that the interval excludes a loss of more than 0.05 evidence recall. And it needs at most 50% of the time or of the memory, and at most 1.5 times the other one.

## Time and size

| Search with | Licence | Dimensions | Model on disk (MB) | Passages indexed per second | Longest input (tokens) | Passages cut | ms per question | MB in memory |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| all-MiniLM-L6-v2 | Apache-2.0 | 384 | 91 | 35 | 256 | 18 | 25.71 | 98.8 |
| bge-small-en-v1.5 | MIT | 384 | 133 | 17 | 512 | 0 | 46.58 | 141.4 |
| e5-small-v2 | MIT | 384 | 133 | 18 | 512 | 0 | 44.20 | 141.4 |
| snowflake-arctic-embed-s | Apache-2.0 | 384 | 133 | 18 | 512 | 0 | 48.12 | 140.8 |
| granite-embedding-small-english-r2 | Apache-2.0 | 384 | 95 | 15 | 8192 | 0 | 48.14 | 198.6 |

The time is for the vector of one question and an exact search in all passages. Memory is the weights with 32 bits per number and the vectors of all passages. A file on the disk can be smaller, with 16 bits per number.

A longer text than the longest input is cut, and the end is not in the vector.

## One search alone

What this part finds without the help of the others.

| Search with | Evidence recall | Difference | Clear? | MRR | Difference | Clear? |
|---|---:|---|---|---:|---|---|
| all-MiniLM-L6-v2 | 0.740 |  |  | 0.528 |  |  |
| bge-small-en-v1.5 | 0.781 | +0.042 (-0.048 to +0.138) | not clear | 0.577 | +0.050 (-0.059 to +0.165) | not clear |
| e5-small-v2 | 0.802 | +0.062 (-0.028 to +0.170) | not clear | 0.516 | -0.012 (-0.119 to +0.098) | not clear |
| snowflake-arctic-embed-s | 0.792 | +0.052 (-0.056 to +0.159) | not clear | 0.604 | +0.077 (-0.013 to +0.168) | not clear |
| granite-embedding-small-english-r2 | 0.781 | +0.042 (-0.057 to +0.163) | not clear | 0.561 | +0.033 (-0.059 to +0.133) | not clear |

## The whole search

All three searches joined and then reranked, as in the app. Only this table decides.

| Search with | Evidence recall | Difference | Clear? | MRR | Difference | Clear? |
|---|---:|---|---|---:|---|---|
| all-MiniLM-L6-v2 | 0.698 |  |  | 0.743 |  |  |
| bge-small-en-v1.5 | 0.729 | +0.031 (-0.024 to +0.106) | not clear | 0.755 | +0.012 (-0.054 to +0.095) | not clear |
| e5-small-v2 | 0.740 | +0.042 (-0.024 to +0.120) | not clear | 0.740 | -0.003 (-0.085 to +0.091) | not clear |
| snowflake-arctic-embed-s | 0.740 | +0.042 (-0.011 to +0.102) | not clear | 0.734 | -0.009 (-0.083 to +0.075) | not clear |
| granite-embedding-small-english-r2 | 0.708 | +0.010 (-0.067 to +0.095) | not clear | 0.748 | +0.005 (-0.082 to +0.102) | not clear |

## Decision

- **bge-small-en-v1.5:** keep all-MiniLM-L6-v2, because it is not clearly better, and the rule does not call it clearly cheaper (1.8x time, 1.4x memory).
- **e5-small-v2:** keep all-MiniLM-L6-v2, because it is not clearly better, and the rule does not call it clearly cheaper (1.7x time, 1.4x memory).
- **snowflake-arctic-embed-s:** keep all-MiniLM-L6-v2, because it is not clearly better, and the rule does not call it clearly cheaper (1.9x time, 1.4x memory).
- **granite-embedding-small-english-r2:** keep all-MiniLM-L6-v2, because it is not clearly better, and a loss of 0.067 evidence recall is possible.

Nothing in the app was changed. A candidate must first be confirmed once on the `test` questions.

## How far to trust this

- 48 questions are few. One question more or less changes a score by about 0.021.
- 4 candidates were compared. The more there are, the more likely one looks better or worse by luck.
- **Not clear** does not mean that there is no difference. So few questions cannot show a small one.
- The questions were drafted by Claude. Real users may ask in other words.
- The times were measured on the CPU of one laptop, on which other programs can run at the same time.
- The other settings of the app were chosen with the current model. That can favour it.
- Models with the same number of dimensions fit into the same database, but their vectors cannot be mixed. Nothing would report such a mistake. A change needs new vectors for all passages, see `model-move.md`.
