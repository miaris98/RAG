# Is the Search or the Model to Blame?

Measured with `scripts/evaluate.py claims` on the saved baseline answers of `granite4.1:3b` to the 65 `dev` questions. `qwen3:4b` split 48 reference answers into 81 claims and all answers into 258. Then it checked each claim against each passage of the prompt. **All of this is the work of an AI, not of a person.**

## Is the checker good enough?

It was tested on reference answers, which their passage proves, and on the same answers with one wrong fact.

| The checker | True ones that it finds stated | Wrong ones that it finds stated | Right in all |
| :-- | --: | --: | --: |
| gives only the label | 40 of 48 | 14 of 48 | 77 % |
| gives a reason first (used) | 36 of 48 | 4 of 48 | 83 % |

Splitting kept all key facts in 63 of 66 texts that held them.

## What the answers should say

| Claims of the reference answer | Share, 95 % interval |
| :-- | :-- |
| are in a passage of the prompt (work of the search) | 52 % (38 to 65) |
| are in the answer (work of both) | 46 % (33 to 59) |

| | In the answer | Not in the answer |
| :-- | --: | --: |
| **In a passage of the prompt** | 31 | 10 (the model left it out) |
| **In no passage** | 3 (own knowledge, or a mistake of the checker) | 37 (the search missed it) |

Of 47 missing claims, the search is to blame for 37 and the model for 10.

The marked quotes of the questions can check this without a model. The prompt held of the marked evidence, for the claims that the search missed:

| Nothing (the search missed it for sure) | A part (it may have missed it) | Everything (the checker is wrong) |
| --: | --: | --: |
| 22 | 12 | 3 |

## What the answers do say

The 206 claims in the answers to the 48 questions that the documents answer:

| Where the claim comes from | Same as the reference | Contradicts it | Says more than it |
| :-- | --: | --: | --: |
| A passage with the evidence | 27 | 3 | 47 |
| Only another passage | 5 | 5 | 56 |
| No passage | 7 | 9 | 47 |

| Sensitive to noise | Share, 95 % interval |
| :-- | :-- |
| Claims against the reference that a passage with the evidence states | 2 % (0 to 5) |
| Claims against the reference that only another passage states | 1 % (0 to 2) |
| Claims that no passage states | 36 % (24 to 49) |

For the 17 questions that the app should refuse, the answers still make 52 claims, and no passage states 44 of them.

## How far to trust this

- The reference answers are short. A claim that says more than the reference may be right, so it is not counted as wrong.
- The test of the checker uses whole reference answers. Claims of the app are longer or vaguer, so it probably makes more mistakes with them.
- The single claims are in `ai_grades/claims.jsonl`. If you are going to label these answers, do it before you read them.
