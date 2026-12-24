# Paired and unpaired comparison of the same answers

Real answers from the saved runs, graded by the LLM judge. No person has checked these grades yet. Each version is compared with `baseline`. A question counts as right if the answer is correct, or if the system refuses where it should.

| Questions | Version | Number | Only baseline right | Only this version right | Difference, paired | Difference, unpaired | McNemar p |
|---|---|---:|---:|---:|---:|---:|---:|
| `dev` | `agent` | 65 | 5 | 16 | +0.17 (+0.03 to +0.30) | +0.17 (+0.01 to +0.33) | 0.027 |
| `dev` | `low-threshold` | 64 | 4 | 6 | +0.03 (-0.07 to +0.13) | +0.03 (-0.14 to +0.20) | 0.754 |
| `tools` | `agent` | 26 | 1 | 13 | +0.46 (+0.26 to +0.67) | +0.46 (+0.22 to +0.70) | 0.002 |

The answers are the same in both columns, and only the method differs. Without pairs, the same precision would need about 1.4 to 3.2 times as many questions.

The paired interval draws groups of questions about the same facts together. McNemar's test treats every question as independent, so the interval decides if the two disagree.
