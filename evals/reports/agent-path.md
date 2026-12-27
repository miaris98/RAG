# The way of the agent

Every tool call of the saved agent runs, graded without a language model: 65 questions on the documents (`dev`) and 26 questions that need a certain tool. What counts as evidence, and which tool a question needs, comes from the question set. An AI wrote and checked it.

## What the calls brought

| Grade of the call | Document questions | Tool questions | What it means |
|---|---:|---:|---|
| Found new evidence, or used a needed tool | 60 (39%) | 33 (63%) | For a question that the documents do not answer, the first search counts here. |
| New passages, but no new evidence in them | 52 (34%) | 4 (8%) | Often the price of trying. The agent cannot know this before it searches. |
| Nothing new | 27 (17%) | 2 (4%) | The search found only passages that the agent already had, or none that was relevant enough. |
| Exactly the same call again | 13 (8%) | 2 (4%) | The app answers it without searching, but it costs one call of the model. |
| Failed | 0 (0%) | 1 (2%) | The tool gave an error. |
| Tool that the question does not need | 3 (2%) | 10 (19%) | By the list of tools in the question set. |
| **All calls** | **155** | **52** | |

A needed tool was missing in 1 of 26 tool questions. One call of the model costs 1,565 tokens on average, because each step sends everything again.

## Does searching again pay off?

The 48 questions that the documents answer:

| Call | Questions that made it | Brought new evidence | Brought the first evidence |
|---:|---:|---:|---:|
| 1 | 48 | 33 (69%) | 33 |
| 2 | 32 | 7 (22%) | 5 |
| 3 | 9 | 3 (33%) | 1 |
| 4 | 1 | 0 (0%) | 0 |

After the first call, 10 of 42 calls brought new evidence. For 6 of 48 questions, the agent found its first evidence only because it searched again. For 9, no call brought any.

## When should the agent stop?

If it had to answer after some calls in a row that brought nothing new (a repeated, a failed or an empty one):

| Idle calls in a row | Questions stopped | Calls saved | Useful calls lost | Questions that lose their first evidence |
|---:|---:|---:|---:|---:|
| 1 | 28 | 42 | 6 | 4 |
| 2 | 7 | 9 | 0 | 0 |
| 3 | 4 | 3 | 0 | 0 |

The app stops after two steps in a row (`MAX_IDLE_STEPS`). The rule was chosen on these same runs, and they were made without it, so they do not prove that it helps with other questions.

## Right and wrong answers to the document questions

The grades of the answers come from an AI judge (`qwen3:4b`), not from a person, so they are provisional.

| Answers | Number | Calls per question | Share of useful calls | Ended at the step limit |
|---|---:|---:|---:|---:|
| Right | 47 | 2.3 | 43% | 3 of 47 |
| Wrong | 18 | 2.5 | 29% | 2 of 18 |

## How far to trust this

- The number of a call and its use are linked in both directions: hard questions need more calls. So the last table does not show that more calls make an answer wrong.
- Evidence means the marked passage of the question set. Another passage may hold the same fact.
- It is one run of each question. How much the way changes from run to run is not measured here.
