# Test Questions Without Users

Measured with `scripts/evaluate.py write`. `qwen3:4b` wrote 80 questions, each from one passage of the documents. 40 of them passed all filters and are in `synthetic/questions.jsonl`. **They are synthetic: no person wrote or read them.** No other report uses them.

## How good are the filters?

They were tried on `dev` questions first. An AI wrote and checked these, so here they count as good. The bad ones are the same questions with a known mistake.

| Questions | Rejected | Rejected most often because |
| :-- | --: | :-- |
| good | 18 of 34 (53 %) | another model finds another answer or none |
| wrong answer | 26 of 34 (76 %) | another model finds another answer or none |
| passage of another question | 34 of 34 (100 %) | another model finds another answer or none |
| points at a text | 34 of 34 (100 %) | it points at a text that the user does not see |
| answer in the question | 34 of 34 (100 %) | it gives the answer away |
| cut off | 33 of 34 (97 %) | another model finds another answer or none |
| copy with typos | 27 of 34 (79 %) | it repeats another question |

So the filters find 188 of 204 (92 %) of the bad questions and wrongly reject 18 of 34 (53 %) of the good ones. `granite4.1:3b` answers each question from the passage, and `qwen3:4b` compares the answers.

The mistakes that rules can see are easy to find. A wrong answer is rejected in 76 % of the cases, and a good question in 53 %, so the models tell these two apart only a little. A person must still read the questions before a decision depends on them.

## What happened to the new questions

| Result | Questions |
| :-- | --: |
| kept | 40 |
| rejected: the quote is not in the passage | 7 |
| rejected: it points at a text that the user does not see | 0 |
| rejected: it gives the answer away | 3 |
| rejected: it repeats another question | 0 |
| rejected: another model finds another answer or none | 30 |

## Can they replace real questions?

Which way to search is best? For each one, the share of questions with the right passage among the first 5:

| Search | `dev` questions with one passage | Synthetic questions |
| :-- | :-- | :-- |
| `dense` | 74 % (58 to 88) | 82 % (70 to 95) |
| `sparse` | 68 % (53 to 82) | 72 % (57 to 85) |
| `hybrid_rrf` | 82 % (69 to 94) | 85 % (75 to 95) |
| `hybrid_graph_rerank` | 76 % (61 to 90) | 78 % (65 to 90) |

Both kinds of questions name `hybrid_rrf` as the best way and `sparse` as the worst.
A synthetic question shares 53 % of its words with its passage, a `dev` question 34 %, because its writer sees the passage. That can make the search look better than it is.

## How far to trust this

- The mistakes of the known bad questions were made by rules. Real mistakes of a model can be less obvious.
- The filters cannot see if a question is useful, or if another document also answers it.
- The same model wrote the questions and compared the answers, so it may miss its own mistakes.
