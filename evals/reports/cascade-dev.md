# A Small Model First, a Larger One Only if Needed

Measured with `scripts/evaluate.py cascade`: 65 `dev` questions with the search and the prompt of the app. `granite4.1:3b` is the model of the app and the larger one here. An answer is right if it holds all key facts, or if it refuses a question that the documents do not answer. These are rules, not a judge. The cost is the time of the graphics card, from the question to the last word.

| Model alone | Right answers | Seconds for each question |
| :-- | --: | --: |
| `granite4:1b-h` | 29 of 65 | 2.8 |
| `granite4:350m-h` | 22 of 65 | 1.0 |
| `granite4.1:3b` | 33 of 65 | 4.6 |

## `granite4:1b-h` first

Only the small model is right in 6 cases, only the larger one in 10.

| Go to the larger model | Right, by words | Seconds, by words | Right, by search | Seconds, by search | Right, by chance |
| --: | --: | --: | --: | --: | --: |
| 0 % | 45 % | 2.8 | 45 % | 2.8 | 45 % |
| 10 % | 45 % | 3.5 | 42 % | 2.8 | 45 % |
| 20 % | 49 % | 4.0 | 42 % | 2.8 | 46 % |
| 30 % | 51 % | 4.3 | 42 % | 2.9 | 46 % |
| 40 % | 55 % | 4.8 | 38 % | 3.1 | 47 % |
| 50 % | 54 % | 5.3 | 40 % | 3.2 | 48 % |
| 60 % | 54 % | 6.0 | 43 % | 3.5 | 48 % |
| 70 % | 52 % | 6.3 | 45 % | 3.8 | 49 % |
| 80 % | 54 % | 6.7 | 46 % | 4.2 | 50 % |
| 90 % | 54 % | 7.0 | 48 % | 4.4 | 50 % |
| 100 % | 51 % | 7.4 | 51 % | 4.6 | 51 % |

- **words**: How sure the small model was of its own words. Over all thresholds, it gives +3.9 points of right answers compared with chance (+0.5 to +6.8, clearly better). To be as good as the larger model alone, 23 % of the questions must go there. That costs 4.1 s instead of 4.6 s, because an unsure answer is paid twice.
- **search**: How well the best passage fits (known before any model is asked). Over all thresholds, it gives -4.5 points of right answers compared with chance (-8.1 to -1.0, clearly worse). To be as good as the larger model alone, 98 % of the questions must go there. That costs 4.6 s instead of 4.6 s.

## `granite4:350m-h` first

Only the small model is right in 5 cases, only the larger one in 16.

| Go to the larger model | Right, by words | Seconds, by words | Right, by search | Seconds, by search | Right, by chance |
| --: | --: | --: | --: | --: | --: |
| 0 % | 34 % | 1.0 | 34 % | 1.0 | 34 % |
| 10 % | 32 % | 1.4 | 31 % | 1.1 | 36 % |
| 20 % | 35 % | 1.9 | 31 % | 1.3 | 37 % |
| 30 % | 37 % | 2.3 | 31 % | 1.5 | 39 % |
| 40 % | 40 % | 2.6 | 29 % | 1.9 | 41 % |
| 50 % | 43 % | 3.0 | 32 % | 2.2 | 42 % |
| 60 % | 45 % | 3.3 | 35 % | 2.6 | 44 % |
| 70 % | 45 % | 3.8 | 38 % | 3.3 | 46 % |
| 80 % | 46 % | 4.1 | 40 % | 3.9 | 47 % |
| 90 % | 48 % | 4.7 | 43 % | 4.3 | 49 % |
| 100 % | 51 % | 5.6 | 51 % | 4.6 | 51 % |

- **words**: How sure the small model was of its own words. Over all thresholds, it gives -0.7 points of right answers compared with chance (-4.8 to +2.9, not clear). To be as good as the larger model alone, 100 % of the questions must go there. That costs 5.6 s instead of 4.6 s, because an unsure answer is paid twice.
- **search**: How well the best passage fits (known before any model is asked). Over all thresholds, it gives -7.0 points of right answers compared with chance (-10.3 to -3.4, clearly worse). To be as good as the larger model alone, 100 % of the questions must go there. That costs 4.6 s instead of 4.6 s.

## How far to trust this

- The best threshold is read from the same questions on which it would be judged, so with new questions it would do worse.
- With so few questions, one more or less is already 1 to 2 points.
- The time to load a model is not counted. If the card cannot hold both at once, each change of the model costs more than this saves.
- One question ran at a time. On a server that answers many at once, the larger model also makes others wait.
