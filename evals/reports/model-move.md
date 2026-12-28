# Moving to Another Embedding Model Without a Pause

Measured with `scripts/load_test.py move` on a laptop with 8 processor threads, 5,167 passages, a real Milvus 2.3.0 in Docker and the real HTTP API. All the time, 1 search per second arrives on average, taken from 20 dev questions. The search and the reranker are real, no language model runs. The move goes from `all-MiniLM-L6-v2` to `BAAI/bge-small-en-v1.5`.

**Passed:** 0 without an answer, 0 mixed, 0 from the wrong model, 0 with other passages than without a move, out of 968 searches.

| Phase | Searches | Without an answer | Mixed | Wrong model | Other passages | Within 2 s | Median | 95 % within | Slowest |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Before the move | 73 | 0 | 0 | 0 | 0 | 96% | 0.72 s | 1.99 s | 2.55 s |
| While the new vectors are made | 736 | 0 | 0 | 0 | 0 | 74% | 1.43 s | 2.94 s | 4.29 s |
| After the switch | 67 | 0 | 0 | 0 | 0 | 88% | 1.00 s | 2.31 s | 2.94 s |
| After the way back | 60 | 0 | 0 | 0 | 0 | 85% | 0.92 s | 2.83 s | 3.13 s |
| 20 switches, one after the other | 32 | 0 | 0 | 0 | 0 | 84% | 1.15 s | 2.44 s | 2.54 s |

**The price:** while the new vectors were made, a search took 1.43 s in the middle instead of 0.72 s, because the new model uses the same processor. Questions go first, but one that comes while the model reads some passages has to wait for it.

The searches start at random moments, as with real users. So one phase can be slower than another by chance.

## How long the steps take

- `begin` answers after 0.4 s, because it loads the model.
- The new vectors were ready after 13.0 minutes, on the processor and next to the searches.
- 22 switches there and back took 0.27 s in the middle and 0.39 s at most. 26 searches were running during one of them.

## How a wrong answer is noticed

Each passage of an answer carries its similarity to the question. Afterwards this number is calculated again with both models. If the numbers of an answer fit neither the old nor the new model, the answer is mixed. If they fit a model that was not in use during the search, it is the wrong model. 7 answers hold no passage that the vector search found, so this says nothing about them.

The second check covers these too. Each question was asked again with each model while nothing else happened. During the move, it must get the same passages in the same order from one of the models in use at that time.

The checks were checked with a mix on purpose, the questions read by the new model and the passages by the old one. They noticed 20 of 20 answers, the first check alone 17.

## What this does not show

- If the new model is better. 2 of the 20 questions get the same passages from both. `scripts/search_study.py` compares models on questions with known answers.
- Models that want certain words before a question, such as e5. The app gives every model the plain text.
- Several copies of the app on one Milvus. They would switch at different moments.
- A larger corpus. The time for the new vectors grows with the number of passages, the switch copies all vectors in the memory once.
