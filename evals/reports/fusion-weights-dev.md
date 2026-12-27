# Learned weights for the three searches

## What was measured

The app joins three rankings: dense (meaning), BM25 (words) and graph (names). A passage gets the weight of the search divided by k plus its rank, added over the searches. The app uses 1 / 1 / 0.85 and k = 60, and changes the weights by rules for questions with an id or about a concept. This happens for 0 of the questions below.

- 48 of the 65 `dev` questions count, from 41 groups on the same facts. The other questions have no passage to find.
- The rankings come from the real search with the real embedding model. Only the fusion was computed again.
- Tried: 268 combinations of weights and k. One combination holds for all questions.
- **On new questions:** the questions are split into 5 parts. The weights are learned from four parts and tested on the fifth. All questions of a group stay in one part. This is repeated with 20 random splits, and the table holds the mean.
- **On the same questions:** the weights that are best for all questions, tested on these same questions. This number is too good, because luck helped to choose them.
- **Only one search:** the other two are switched off. One search hands on at most 10 passages for each version of the question, so the reranker can get fewer than 15.

The main score was fixed before any result was known. The reranker sorts the 15 passages again, so the weights matter mostly by choosing which 15 it gets.

## Evidence recall in the 15 passages for the reranker (main score)

| Weights | Score | Gain over the app today | 95 % interval | Clear? |
|---|---:|---:|---|---|
| The app today | 0.812 | | | |
| 1 / 1 / 0.85 for every question | 0.812 | +0.000 | the same for every question | no |
| All equal | 0.812 | +0.000 | the same for every question | no |
| Only dense | 0.771 | -0.042 | -0.144 to +0.056 | no |
| Only BM25 | 0.656 | -0.156 | -0.260 to -0.067 | **worse** |
| Only graph | 0.052 | -0.760 | -0.862 to -0.641 | **worse** |
| Learned, on the same questions | 0.844 | +0.031 | +0.000 to +0.082 | too good, do not use |
| **Learned, on new questions** | 0.803 | -0.010 | -0.041 to +0.012 | no |

Best on all questions (dense / BM25 / graph): 1.14 / 1.14 / 0.57, k = 100. 2 of the 268 combinations are equally good there. Chosen most often in the 100 learning runs: 1.14 / 1.14 / 0.57, k = 100 (68%), 1.00 / 1.00 / 0.85, k = 100 (15%), 1.14 / 0.86 / 0.86, k = 60 (10%). 5 different combinations were chosen at least once.

## MRR in the same list

| Weights | Score | Gain over the app today | 95 % interval | Clear? |
|---|---:|---:|---|---|
| The app today | 0.631 | | | |
| 1 / 1 / 0.85 for every question | 0.631 | +0.000 | the same for every question | no |
| All equal | 0.639 | +0.008 | -0.006 to +0.032 | no |
| Only dense | 0.529 | -0.102 | -0.190 to -0.008 | **worse** |
| Only BM25 | 0.554 | -0.077 | -0.193 to +0.045 | no |
| Only graph | 0.062 | -0.569 | -0.684 to -0.435 | **worse** |
| Learned, on the same questions | 0.697 | +0.066 | +0.017 to +0.117 | too good, do not use |
| **Learned, on new questions** | 0.687 | +0.056 | +0.012 to +0.101 | **better** |

Best on all questions (dense / BM25 / graph): 1.43 / 1.14 / 0.29, k = 10. 1 of the 268 combinations are equally good there. Chosen most often in the 100 learning runs: 1.43 / 1.14 / 0.29, k = 10 (91%), 1.14 / 1.14 / 0.57, k = 10 (5%), 1.14 / 1.14 / 0.57, k = 30 (3%). 4 different combinations were chosen at least once.

## What is left after the reranker

The whole search with the learned weights and the real reranker, always on questions that were not used for learning. The scores are those of the 5 passages that the search returns. This table was added after the two tables above were known, to see if their gains reach the result.

| Weights | Evidence recall | Gain | MRR | Gain |
|---|---:|---|---:|---|
| The app today | 0.698 | | 0.743 | |
| Learned for evidence recall | 0.685 | -0.013 (-0.040 to +0.005), clear: no | 0.726 | -0.017 (-0.051 to +0.004), clear: no |
| Learned for MRR | 0.706 | +0.008 (-0.038 to +0.067), clear: no | 0.746 | +0.003 (-0.059 to +0.064), clear: no |

## What it means

- **Evidence recall before the reranker:** the learned weights gain +0.031 on the questions that they were learned from, and -0.010 on new ones. The difference of 0.041 is what one would promise too much.
- **MRR before the reranker:** the learned weights gain +0.066 on the questions that they were learned from, and +0.056 on new ones. The difference of 0.010 is what one would promise too much.
- **What counts is the table after the reranker.** The app should only change if a gain is clear there.

## How far to trust this

- 48 questions are few. One question more or less changes a score by about 0.021.
- The intervals draw groups of questions, but they do not repeat the learning. The true uncertainty is a little larger.
- Two scores were tested. The second one was named before the test, but only the main score was meant to decide.
- The questions were drafted by Claude. Real users may ask in other words, and then other weights may be best.
- Nothing in the app was changed because of this report.
