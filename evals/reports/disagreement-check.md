# Does the App Notice That Two Documents Disagree?

The corpus holds old and new versions of the same NIST rules, and some values changed. The check compares sentences of different documents that hold a value with the same unit, and shows the most similar ones to the user.

**The marks come from an AI (Claude Opus 5.6), not from a person.** A script collected 251 pairs of sentences with different values for the same unit, and the AI marked 33 of them as a real disagreement. The rules were chosen with the `dev` pairs. The `test` pairs are about other facts and were used once, at the end.

## Marked pairs, `dev` (118 pairs)

| Steps of the check | Flagged | Right | Precision | Recall | Facts found |
| :-- | --: | --: | --: | --: | --: |
| same unit, no value in common | 108 | 26 | 24% | 100% | 3 of 3 |
| and no other level or limit | 82 | 26 | 32% | 100% | 3 of 3 |
| all steps | 23 | 12 | 52% | 46% | 3 of 3 |
| all steps, and a model for entailment sees a contradiction | 12 | 5 | 42% | 19% | 2 of 3 |

## Marked pairs, `test` (133 pairs)

| Steps of the check | Flagged | Right | Precision | Recall | Facts found |
| :-- | --: | --: | --: | --: | --: |
| same unit, no value in common | 121 | 5 | 4% | 71% | 3 of 3 |
| and no other level or limit | 82 | 4 | 5% | 57% | 3 of 3 |
| all steps | 41 | 3 | 7% | 43% | 2 of 3 |
| all steps, and a model for entailment sees a contradiction | 17 | 2 | 12% | 29% | 2 of 3 |

One fact often stands in several sentences, so a fact counts as found if one of its pairs is flagged.

## Real questions

- The 65 usual `dev` questions: 0 would show a hint. 43 of them got passages from more than one document, but these rarely talk about the same value.
- One new question for each marked fact (6, written by an AI), asked with the real search:

| Fact | Both documents were found | Hints | Hints about this fact |
| :-- | :-- | --: | --: |
| time until a new login | yes | 0 | 0 |
| failed biometric attempts | yes | 1 | 1 |
| codes sent by post | yes | 1 | 1 |
| number of functions | yes | 1 | 1 |
| password length | yes | 0 | 0 |
| codes sent by email | yes | 1 | 0 |

## What this means

- **The rules did not hold on new facts.** 12 of 23 flags were right on `dev`, and 3 of 41 on `test`. 20 of the 26 true `dev` pairs are about one fact (number of functions), so the limit for the similarity fits that fact. It was not changed after this result.
- Most wrong flags compare different things that are counted in the same unit, such as two kinds of timeouts. Similar sentences are not always about the same thing.
- A model for entailment was tried as a last step. It removes many right flags too, so the app does not use it.
- In use, the check only sees the few passages of one question, so it is much quieter than in this table. The 6 questions about marked facts got 4 hints, 3 of them about the fact in the question.
- So the check is off by default (`DISAGREEMENT_CHECK=true` turns it on), it changes no answer, and the note shows both sentences, because only a reader can decide.
