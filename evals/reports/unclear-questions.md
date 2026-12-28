# When Should the App Ask Back?

Measured with `scripts/evaluate.py unclear`. An AI wrote 39 pairs of questions: one with several meanings, and the same one made clear. The 91 questions of `dev` and `tools` name what they mean, so asking back would be wrong there. The rules were written with one half of the pairs. The other half was used once, for this table.

| Who decides | Pairs | Unclear questions found (recall) | Really unclear when it asks (precision) | Clear twins with a wrong question back |
| :-- | :-- | :-- | :-- | :-- |
| The rules of the app | used for writing the rules | 19 of 20 (85 to 100 %) | 19 of 19 (100 %) | 0 of 20 (0 to 17 %) |
| The rules of the app | kept back | 17 of 19 (74 to 100 %) | 17 of 17 (100 %) | 0 of 19 (0 to 18 %) |
| `granite4.1:3b` | used for writing the rules | 18 of 20 (75 to 100 %) | 18 of 37 (49 %) | 19 of 20 (85 to 100 %) |
| `granite4.1:3b` | kept back | 17 of 19 (74 to 100 %) | 17 of 36 (47 %) | 19 of 19 (82 to 100 %) |

| Who decides | Real questions with a wrong question back |
| :-- | :-- |
| The rules of the app | 1 of 91 (0 to 3 %) |
| `granite4.1:3b` | 88 of 91 (93 to 100 %) |

## By kind (all pairs)

| Kind of unclear question | Found by the rules | Found by the model |
| :-- | --: | --: |
| several versions | 12 of 15 (80 %) | 11 of 15 (73 %) |
| missing subject | 12 of 12 (100 %) | 12 of 12 (100 %) |
| too general | 12 of 12 (100 %) | 12 of 12 (100 %) |

Wrong questions back by rule: several versions 1.

## How far to trust this

- The same AI wrote the pairs and the rules, and it knew all pairs. So the half that was kept back is easier than questions of real users, above all for the list of vague words. Real traffic would show the true recall.
- The questions of the evaluation set are clear on purpose. Real users ask less clearly.
- The prompt for the model was written once and was not improved, and the model is small. So this does not show that no model can do it.
- The versions are found by the titles of the documents. Two versions with titles that have nothing in common are missed.
