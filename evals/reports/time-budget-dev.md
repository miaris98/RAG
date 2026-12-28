# What a Time Budget Does

Measured with `scripts/load_test.py budget` on 65 dev questions and 5,160 passages, one question at a time. Search and reranker are real. **The language model is simulated:** it waits as long as the local model needed for the same question in the saved baseline run and then repeats that answer. The row without a budget holds the times of that saved run.

| Budget | Median | 95 % within | Slowest | Within the budget | Written by the model | Steps given up |
| :-- | --: | --: | --: | --: | --: | :-- |
| none | 10.40 s | 30.04 s | 57.21 s | - | 100% | none |
| 2 s | 1.91 s | 1.91 s | 1.92 s | 100% | 0% | model_answer 65, reranker 21 |
| 5 s | 4.91 s | 4.91 s | 4.92 s | 100% | 14% | model_answer 56, reranker 1 |
| 15 s | 10.41 s | 14.91 s | 14.92 s | 100% | 68% | model_answer 21, second_round 3 |

An answer that the model did not write consists of copied passages with their sources. This table says nothing about how good the answers are.
