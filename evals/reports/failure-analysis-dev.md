# Why answers of baseline are wrong

65 questions of the `dev` set, 65 of them with a grade. 36 answers are right and 29 are wrong. An answer is right if it is correct, or if it is a refusal where a refusal was expected.

The grades come from an AI judge (`qwen3:4b`), not from a person. The owner has not labelled any of these answers yet, so treat every number here as provisional.

**If you are going to label these answers, do it before you read on.** This report shows only totals and no single grade, but some totals cover only a few answers.

## Causes

Each wrong answer has exactly one cause: the first stage of the pipeline that failed.

| Cause, in the order of the pipeline | Wrong answers | What it means |
|---|---:|---|
| Evidence not indexed | 0 | No passage of the corpus holds the evidence, so the splitting of the documents lost it. |
| No evidence found by the search | 8 | The passages exist, but none of them is in the search result. |
| Only a part of the evidence found by the search | 8 | The question needs several facts, and the search result does not hold all of them. |
| Evidence found, but cut before the model | 4 | The search result holds all evidence, but the relevance threshold removed at least one part. |
| Forbidden passage found | 0 | The user should get a refusal, and the search returned a passage that the user may not read. |
| Model failed | 0 | The language model gave no answer. |
| Model refused although it had the evidence | 0 | All evidence was in the prompt. |
| Model answered wrongly although it had the evidence | 3 | All evidence was in the prompt. |
| Model answered instead of refusing | 6 | The documents do not answer the question, or the user may not read the answer. |
| **All** | **29** | |

In 20 of 29 wrong answers, evidence was missing before the model answered.

## Does the evidence matter?

| Answers | Right |
|---|---:|
| The question has an answer, and the model got all evidence | 21 of 24 |
| The question has an answer, and at least one part of the evidence was missing | 4 of 24 |
| The model got no passage at all, any question | 5 of 19 |

An answer can be right without the marked evidence, because the model may know the fact or another passage may hold it. So a missing passage is the most likely cause, but not a proven one.

If the app always refused when no passage passes the threshold, 8 of these 19 answers would be right instead of 5 (+3). This is a calculation from the saved grades, not a new run.

## How far to trust this

- The saved run holds only the final search result. It cannot show if the first search or the reranker (the model that sorts the found passages again) lost a passage. Both count as "search" here.
- The counts show where answers fail first. Repairing one stage does not make all of its answers right, because a later stage can still fail.
- Evidence is found by comparing text with marked quotes. A passage that says the same in other words does not count.
- The run had no web search. The counts are small, so a difference of a few answers can be chance.
