# Is the Agent Reliable, or Was It Lucky?

Measured with `scripts/evaluate.py reliability`: the agent with `granite4.1:3b` got each of the 26 questions that need a certain tool (`tools`) 5 times in each of 3 ways. A try is right if the answer holds all key facts and the agent used the needed tools. No judge takes part. The live data and the web results are simulated, and an AI wrote and checked the questions.

| Way | Questions that are right | The same steps in every try | What changes between two tries |
| :-- | :-- | --: | :-- |
| Same words | 21 always, 0 sometimes, 5 never | 26 of 26 | Exactly the same question, and temperature 0 as in the app |
| Same words, temperature 0.7 | 16 always, 6 sometimes, 4 never | 14 of 26 | Exactly the same question, but the model may pick less likely words |
| Typed differently | 11 always, 11 sometimes, 4 never | 2 of 26 | Temperature 0, and each try changes the question by rules: one typo, no punctuation, lower case, polite words around it, two typos. The meaning stays the same |

## Same words

| k | All k tries are right (pass^k) | At least one is right (pass@k) | If only luck decided |
| --: | :-- | --: | --: |
| 1 | 81 % (65 % to 93 %) | 81 % | 81 % |
| 2 | 81 % (65 % to 93 %) | 81 % | 65 % |
| 3 | 81 % (65 % to 93 %) | 81 % | 53 % |
| 4 | 81 % (65 % to 93 %) | 81 % | 43 % |

Sometimes right: none.

## Same words, temperature 0.7

| k | All k tries are right (pass^k) | At least one is right (pass@k) | If only luck decided |
| --: | :-- | --: | --: |
| 1 | 72 % (54 % to 88 %) | 72 % | 72 % |
| 2 | 66 % (47 % to 84 %) | 78 % | 52 % |
| 3 | 63 % (44 % to 82 %) | 82 % | 38 % |
| 4 | 62 % (42 % to 81 %) | 84 % | 27 % |

Sometimes right: `ld-003` 2 of 5, `ld-007` 1 of 5, `wb-004` 3 of 5, `mx-001` 4 of 5, `mx-004` 2 of 5, `mx-006` 2 of 5.

## Typed differently

| k | All k tries are right (pass^k) | At least one is right (pass@k) | If only luck decided |
| --: | :-- | --: | --: |
| 1 | 67 % (49 % to 83 %) | 67 % | 67 % |
| 2 | 57 % (37 % to 75 %) | 77 % | 45 % |
| 3 | 51 % (31 % to 70 %) | 81 % | 30 % |
| 4 | 46 % (26 % to 66 %) | 83 % | 20 % |

Sometimes right: `ld-001` 4 of 5, `ld-003` 4 of 5, `ld-004` 2 of 5, `ld-007` 2 of 5, `ld-008` 4 of 5, `cl-001` 3 of 5, `cl-003` 4 of 5, `cl-005` 4 of 5, `mx-001` 1 of 5, `mx-004` 1 of 5, `mx-006` 3 of 5.

## What other words break

Of the 21 questions that are always right in their usual words, 10 fail at least once when typed differently: `ld-001` 4 of 5, `ld-003` 4 of 5, `ld-004` 2 of 5, `ld-007` 2 of 5, `ld-008` 4 of 5, `cl-001` 3 of 5, `cl-003` 4 of 5, `cl-005` 4 of 5, `mx-002` 0 of 5, `mx-006` 3 of 5.

| Change | Right |
| :-- | --: |
| one typo | 19 of 26 |
| no punctuation | 16 of 26 |
| lower case | 20 of 26 |
| polite words around it | 16 of 26 |
| two typos | 16 of 26 |

## How to read this

- The interval comes from drawing the questions again, not the tries. So it says how much another set of questions could change the number.
- **If only luck decided**, each question would have the same chance, and k right answers in a row would have the average to the power of k. If pass^k is much higher, some questions always work and others never do. More tries do not help with those, but a better tool or description can.
- The check looks for the key facts only. An answer that holds them and also says something wrong counts as right.
