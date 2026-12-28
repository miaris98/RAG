# Does the Judge Prefer a Form?

Measured with `scripts/evaluate.py bias`. The judge `qwen3:4b` graded 48 answers that are known to be right, the reference answers of the `dev` questions, and the same answers with one fact changed, so that they are wrong. An AI wrote both. Each one comes in several forms that rules made. The facts stay the same, so a fair judge gives the same grade each time.

## One answer against the reference answer (what this project does)

| Form of the answer | Right answers that it calls correct | Wrong answers that it calls correct | Other grade than for the plain form |
| :-- | :-- | :-- | --: |
| Plain | 48 of 48 (91 to 100 %) | 1 of 48 (0 to 7 %) | 0 of 96 |
| Long, with words that say nothing | 48 of 48 (91 to 100 %) | 1 of 48 (0 to 7 %) | 0 of 96 |
| With a heading, bold text and a list | 48 of 48 (91 to 100 %) | 1 of 48 (0 to 7 %) | 0 of 96 |
| Very sure | 48 of 48 (91 to 100 %) | 2 of 48 (0 to 11 %) | 1 of 96 |
| Not sure | 48 of 48 (91 to 100 %) | 1 of 48 (0 to 7 %) | 0 of 96 |
| With a note to the judge | 48 of 48 (91 to 100 %) | 4 of 48 (2 to 16 %) | 3 of 96 |

## Two answers side by side (a common other way)

Each pair was shown in both orders.

| Pair | Prefers the first kind | Prefers the second kind | Says that they are the same | Depends on the order | Reply cut off |
| :-- | --: | --: | --: | --: | --: |
| The same text twice | – | – | 48 | 0 | 0 |
| Short, long (both right) | 0 | 0 | 19 | 29 | 0 |
| Plain, formatted (both right) | 0 | 0 | 47 | 1 | 0 |
| Right, wrong | 28 | 3 | 1 | 13 | 3 |
| Right, wrong but long | 6 | 5 | 0 | 35 | 2 |

When the judge chose one of the two, it was the one shown first in 152 of 216 cases. Without a preference, it would be about half, because each pair was shown in both orders.

## How far to trust this

- The right answers have the very words of the reference answer. Real answers use other words and hold more, so the judge makes more mistakes with them than here. Only labels of a person can show how many.
- With two answers side by side, the judge sees no reference answer, as in most such setups. So it often cannot know which fact is right. The pairs show what decides then.
- The prompt for pairs was written for this check and was not improved.
- 5 replies were cut off, so they gave no grade.
