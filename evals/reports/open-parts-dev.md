# Which Part Do the Documents Not Answer?

Measured with `scripts/evaluate.py parts` and `granite4.1:3b`. Rules joined `dev` questions in pairs, so for each part it is known if the documents answer it. This gives 85 questions: 21 where they know all parts of one real question, 24 where they know both parts, 30 where they know one of two parts, 10 where they know no part.

## Without the check

Does the answer say anywhere that something is missing?

| The documents know | Answers that say so | Right would be |
| :-- | :-- | :-- |
| all parts of one real question | 19 % (6 to 33) | never |
| both parts | 8 % (0 to 21) | never |
| one of two parts | 17 % (3 to 30) | always |
| no part | 20 % (0 to 50) | always |

## With the check

| A part counts as open if | Open parts that it finds | Really open among the flagged ones | Fully known questions with a wrong hint |
| :-- | :-- | :-- | :-- |
| The search finds nothing relevant for the part | 37 of 60 (62 %) | 37 of 83 (45 %) | 36 % (21 to 51) |
| The model says that the passages do not answer the part | 23 of 60 (38 %) | 23 of 83 (28 %) | 60 % (44 to 75) |
| One of the two (what the app does) | 60 of 60 (100 %) | 60 of 166 (36 %) | 87 % (76 to 96) |

If the documents know one of two parts, the check names exactly the open one in 17 % (7 to 27) of the cases.

## Why the hints are wrong

Of 61 parts that the documents answer, the check calls 42 open. The marked quotes of the questions show why:

| Cause | Parts |
| :-- | --: |
| The search finds no relevant passage | 14 |
| The passages do not hold the answer, and the model notices it | 9 |
| The passages hold the answer, and the model does not see it | 19 |

If the model says that a part is answered, it is right in 18 of 19 cases.

## How far to trust this

- **Open** means that the documents do not hold the answer. If the search misses a passage that exists, the check says that it found nothing. This counts as a mistake here, but the sentence for the user is still true.
- Joined questions are unnatural: their parts have nothing to do with each other. The real questions with several parts are the better test for wrong hints.
- Each question that the documents do not answer appears in several pairs. The intervals take this into account.
