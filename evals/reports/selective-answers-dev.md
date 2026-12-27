# Holding back uncertain answers of baseline

The grades come from an AI judge (`qwen3:4b`), not from a person. The owner has not labelled any of these answers yet, so treat every number here as provisional.

**If you are going to label these answers, do it before you read on.** This report shows only totals and no single grade, but some totals cover only a few answers.

## What is counted

- 65 questions of the `dev` set. In 13 cases the model refused by itself. A refusal is no answer, so these cases are left out.
- The other 52 texts are answers, and 27 of them are wrong. An answer to a question that should be refused always counts as wrong.
- A held-back answer is neither right nor wrong. The report does not count the loss when a right answer is held back, but coverage shows it.

## Risk and coverage

Coverage is the share of the answers that the app shows. Risk is the share of wrong ones among them. The app would show the most confident answers and hold back the rest. A useful signal has a low risk at low coverage.

- **Best passage**: the highest relevance of a found passage
- **Mean**: the average relevance of the passages in the prompt, 0 if there is none
- **Gap**: the best passage minus the second best

| Coverage | Answers shown | Risk, best | Risk, mean | Risk, gap |
|---:|---:|---:|---:|---:|
| 10% | 6 | 0.00 | 0.17 | 0.00 |
| 20% | 11 | 0.09 | 0.18 | 0.09 |
| 30% | 16 | 0.31 | 0.38 | 0.19 |
| 40% | 21 | 0.43 | 0.43 | 0.19 |
| 50% | 26 | 0.38 | 0.38 | 0.35 |
| 60% | 32 | 0.38 | 0.38 | 0.41 |
| 70% | 37 | 0.38 | 0.38 | 0.43 |
| 80% | 42 | 0.45 | 0.44 | 0.45 |
| 90% | 47 | 0.49 | 0.48 | 0.49 |
| 100% | 52 | 0.52 | 0.52 | 0.52 |

Answers with the same confidence have no order. The table then holds the average of all orders.

**Area under the curve (AURC)**: the mean risk over all coverages. Lower is better. The brackets hold the 95 % interval, which draws whole groups of questions on the same facts.

| Order | AURC | Better than random order by | Clear? |
|---|---|---|---|
| Random | 0.52 | | |
| best | 0.31 (0.18 to 0.51) | +0.21 (+0.09 to +0.28) | **yes** |
| mean | 0.35 (0.20 to 0.57) | +0.17 (+0.03 to +0.26) | **yes** |
| gap | 0.29 (0.16 to 0.47) | +0.23 (+0.12 to +0.30) | **yes** |
| Best possible | 0.17 | +0.35 | |

## A threshold with a guarantee

The goal: among the answers that the app shows, at most a share alpha is wrong. This may fail with a chance of at most 10%. The signal is the best passage, because the app already compares it with a threshold of 0.25. It was chosen for this reason and not because of its result.

The upper limit is exact for counts (Clopper-Pearson): it asks which error rate could still produce so few mistakes by luck. 10 fixed thresholds are tried, so each gets a tenth of the allowed chance of failure (1%, called Bonferroni).

Questions in one group are not independent. So only one answer of each group is used, picked by a fixed random choice. This leaves 44 of 52 answers.

| Best passage at least | Answers shown | Wrong | Share wrong | Upper limit |
|---:|---:|---:|---:|---:|
| 0.0 | 44 | 24 | 0.55 | 0.72 |
| 0.1 | 36 | 18 | 0.50 | 0.70 |
| 0.2 | 32 | 14 | 0.44 | 0.65 |
| 0.3 | 26 | 10 | 0.38 | 0.63 |
| 0.4 | 25 | 10 | 0.40 | 0.65 |
| 0.5 | 21 | 9 | 0.43 | 0.70 |
| 0.6 | 19 | 8 | 0.42 | 0.70 |
| 0.7 | 13 | 6 | 0.46 | 0.79 |
| 0.8 | 7 | 0 | 0.00 | 0.48 |
| 0.9 | 1 | 0 | 0.00 | 0.99 |

| Allowed share of wrong answers | Safe threshold | Shown answers needed if none is wrong | Needed if the share of wrong ones is half the allowed one |
|---:|---|---:|---:|
| 5% | none | 90 | 398 |
| 10% | none | 44 | 197 |
| 20% | none | 21 | 89 |
| 30% | none | 13 | 53 |

**No threshold is safe, not even for 30% wrong answers.** The questions are too few for a useful guarantee. The most promising threshold is 0.8, and only 7 answers reach it, from 57 independent groups of questions. To prove at most 10% wrong answers there, if 5% are truly wrong, about 197 shown answers and so roughly 1605 independent questions would be needed. This is a rough estimate, because the share of answers that reach the threshold is itself uncertain.

At a lower threshold, more questions alone would not help. Among the thresholds that at least 10 answers reach, the lowest share of wrong answers is 38%, and no number of questions can prove a rate below the true one.

### Does the method keep its promise? (simulated data)

The true error rate of real answers is unknown. So the method was also tried on simulated answers with a known rate, for 10% allowed wrong answers and a 10% chance of failure.

| Simulated world | Answers per run | Runs | Found a threshold | Promise broken | Broken without the upper limit |
|---|---:|---:|---:|---:|---:|
| errors fall with confidence | 1000 | 400 | 65.0% | 0.0% | 9.8% |
| always just above the limit | 1000 | 400 | 3.5% | 3.5% | 82.5% |

The last column takes the lowest threshold whose observed share is low enough, without a margin.

## How far to trust this

- The guarantee would only hold for questions of the same kind as these. They were drafted by Claude and are no random sample of real users.
- It would speak about the grades of the AI judge. If the judge is wrong, the guarantee is wrong too.
- Which texts are refusals was also decided by the AI judge.
- Three signals were compared on the same few answers. The best of three looks a little better than it is, and this report does not test the signals against each other.
- Nothing in the app was changed because of this report.
