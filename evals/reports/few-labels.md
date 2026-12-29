# A few grades of a person and many of the judge

The judge graded all 206 different answers of the saved runs, but nobody knows how often it is wrong. A person can grade 50 of them. Together they give one interval: what would the person say on average, if they graded all of them? The method is prediction-powered inference ([code](../../backend/app/evaluation/few_labels.py)).

## Result

The share of answers in which the system did the right thing. An interval is missing if a question type has no label.

| Saved run | Answers | Graded by the majority of three AIs | Only the judge | Labels and judge together | All answers graded |
|---|---:|---:|---:|---:|---:|
| `dev/agent` | 65 | 13 | 0.72 | 0.54 (0.15 to 0.93) | 0.60 |
| `dev/baseline` | 65 | 11 | 0.55 | 0.54 (0.08 to 0.99) | 0.49 |
| `dev/low-threshold` | 65 | 10 | 0.58 | 0.67 (0.03 to 1.00) | 0.49 |
| `tools/agent` | 26 | 13 | 0.85 | 0.80 (0.62 to 0.98) | 0.81 |
| `tools/baseline` | 26 | 10 | 0.38 | 0.50 (0.20 to 0.80) | 0.50 |
| All different answers | 206 | 50 | 0.65 | 0.60 (0.48 to 0.71) | 0.58 |

**A test with real answers:** later, the same model graded all of them, see the last column. The interval from 50 grades holds this value in 6 of 6 rows. The rows share answers, so this is one example and no proof.

**No person graded these answers.** The owner of the project accepted the majority of three AIs instead. So the estimate says what these AIs would say if they graded all answers. If they share a mistake, it is in the result, and the interval does not show it.

## Does the method keep its promise?

**Everything below is simulated.** The truth is then known, so one can count how often it lies in the interval. The promise is 95%. The simulation has as many answers of each question type as the saved runs (10 to 62), picks them for the person in the same way, and repeats this 2,000 times.

- **Good judge:** calls 10% of the wrong answers right, and 5% of the right ones wrong.
- **Lenient judge:** calls 40% of the wrong answers right, and 5% of the right ones wrong.
- **Judge that guesses:** throws a coin.

Each cell shows how often the truth was in the interval, and the average distance from the middle to its end.

| 50 labels | Good judge | Lenient judge | Judge that guesses |
|---|---:|---:|---:|
| Only the judge | 99%, ±0.07 | 7%, ±0.06 | 34%, ±0.07 |
| Only the labels, plain average | 92%, ±0.13 | 92%, ±0.13 | 92%, ±0.13 |
| Only the labels, each type weighted | 96%, ±0.15 | 96%, ±0.15 | 96%, ±0.15 |
| **Labels and judge together** | 99%, ±0.09 | 95%, ±0.13 | 96%, ±0.15 |

- **Only the judge** always looks exact, but its interval knows nothing about its own mistakes. With a good judge that goes well. Without labels, nobody can tell which judge one has.
- **The plain average** holds less often than promised, because each question type gives about the same number of answers to the person. Rare types then count too much.
- **Together** the interval holds, and it is never much wider than without the judge. The better the judge, the narrower it gets.

## How many labels are needed?

The distance from the middle to the end of the interval, again simulated:

| Labels | Without a judge | With the lenient judge | With the good judge |
|---:|---:|---:|---:|
| 50 | ±0.15 | ±0.13 | ±0.09 |
| 100 | ±0.09 | ±0.07 | ±0.05 |
| 150 | ±0.05 | ±0.04 | ±0.03 |

## Limits

- The interval is about these saved answers. Other questions could turn out differently, and that uncertainty is not in it.
- It takes the person as the truth. A person makes mistakes too.
- Two versions share the labels, but each one is estimated alone. With few labels for one version, its interval is wide.
