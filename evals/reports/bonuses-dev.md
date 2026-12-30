# The bonus for new documents and for high version numbers

## What was measured

The app multiplied the joined score of each passage by up to 1.40 for the version number of its document, and by 0.885 to 1.0 for its age. Both rules sounded good, and nobody had tested them alone.

- The rankings come from the real search with the real embedding model. Only the fusion was computed again.
- **Main score:** the share of the evidence in the 15 passages that the reranker gets. **MRR** looks at the exact place of the first passage with evidence in this list.
- **The questions about the newest edition** contain words such as "current" or "latest", and the corpus holds an old edition of the same rules. An AI wrote and checked them, and no person did.
- **The date matters:** the age bonus no longer changes after a year, and all documents are older than that today. So the questions were also asked as if it were 14 August 2025, two weeks after the newest document. This is the best case for the rule.

Rules, written down before the first run: the version bonus goes unless it is clearly better than no bonus on the `dev` questions. The age bonus goes unless it is clearly better than no bonus on the questions about the newest edition, in its best case. "Clearly" means that the whole 95 % interval is above 0.

## The `dev` questions, asked on 2026-12-30

48 questions.

| Way | Evidence in the 15 passages | Against no bonus | Clear? | MRR | Against no bonus | Clear? |
|---|---:|---|---|---:|---|---|
| Both rules | 0.812 | the same for every question | no | 0.630 | +0.000 (-0.003 to +0.003) | no |
| Only the age | 0.812 | the same for every question | no | 0.630 | the same for every question | no |
| Only the version | 0.812 | the same for every question | no | 0.630 | +0.000 (-0.003 to +0.003) | no |
| No bonus | 0.812 |  |  | 0.630 |  |  |

## The `dev` questions, asked on 2025-08-14

48 questions.

| Way | Evidence in the 15 passages | Against no bonus | Clear? | MRR | Against no bonus | Clear? |
|---|---:|---|---|---:|---|---|
| Both rules | 0.802 | -0.010 (-0.035 to +0.000) | no | 0.664 | +0.034 (-0.001 to +0.069) | no |
| Only the age | 0.812 | the same for every question | no | 0.652 | +0.022 (-0.003 to +0.053) | no |
| Only the version | 0.812 | the same for every question | no | 0.630 | +0.000 (-0.003 to +0.003) | no |
| No bonus | 0.812 |  |  | 0.630 |  |  |

## The questions about the newest edition, asked on 2026-12-30

20 questions.

| Way | Evidence in the 15 passages | Against no bonus | Clear? | MRR | Against no bonus | Clear? |
|---|---:|---|---|---:|---|---|
| Both rules | 0.800 | +0.100 (+0.000 to +0.250) | no | 0.323 | +0.010 (+0.001 to +0.021) | **better** |
| Only the age | 0.700 | the same for every question | no | 0.313 | the same for every question | no |
| Only the version | 0.800 | +0.100 (+0.000 to +0.250) | no | 0.323 | +0.010 (+0.001 to +0.021) | **better** |
| No bonus | 0.700 |  |  | 0.313 |  |  |

## The questions about the newest edition, asked on 2025-08-14

20 questions.

| Way | Evidence in the 15 passages | Against no bonus | Clear? | MRR | Against no bonus | Clear? |
|---|---:|---|---|---:|---|---|
| Both rules | 0.800 | +0.100 (+0.000 to +0.250) | no | 0.334 | +0.021 (+0.004 to +0.044) | **better** |
| Only the age | 0.750 | +0.050 (+0.000 to +0.150) | no | 0.328 | +0.015 (+0.000 to +0.036) | no |
| Only the version | 0.800 | +0.100 (+0.000 to +0.250) | no | 0.323 | +0.010 (+0.001 to +0.021) | **better** |
| No bonus | 0.700 |  |  | 0.313 |  |  |
