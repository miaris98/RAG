# no-expansion compared with baseline

65 questions of the `dev` set. Each value is a share from 0 to 1, with its 95 % confidence interval. The difference is measured question by question. It counts as clear only if its interval excludes 0.

| | A | B |
|---|---|---|
| Version | `baseline` | `no-expansion` |
| What it is | The pipeline with its default settings | Baseline without query expansion |
| Measured | 2026-12-24T11:26:21+00:00 | 2026-12-24T11:31:44+00:00 |
| Commit | ce6499c | ce6499c |
| Pipeline code | f08e9b59887fd6a4 | f08e9b59887fd6a4 |
| Embedding model | HuggingFaceEmbeddings(all-MiniLM-L6-v2) | HuggingFaceEmbeddings(all-MiniLM-L6-v2) |
| Reranker | CrossEncoder(cross-encoder/ms-marco-MiniLM-L-6-v2) | CrossEncoder(cross-encoder/ms-marco-MiniLM-L-6-v2) |

## Result

No metric shows a clear difference between `no-expansion` and `baseline` on these questions.

## Retrieval

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Evidence found in the top 5 (higher is better) | 48 | 0.81 (0.67 to 0.92) | 0.77 (0.63 to 0.88) | -0.04 (-0.11 to +0.00) | no clear difference |
| Share of the question's parts with evidence (higher is better) | 48 | 0.72 (0.59 to 0.83) | 0.68 (0.55 to 0.79) | -0.04 (-0.10 to +0.00) | no clear difference |
| Mean reciprocal rank (MRR) (higher is better) | 48 | 0.74 (0.60 to 0.85) | 0.72 (0.58 to 0.83) | -0.02 (-0.05 to +0.00) | no clear difference |
| nDCG (higher is better) | 48 | 0.64 (0.51 to 0.75) | 0.62 (0.50 to 0.74) | -0.02 (-0.04 to +0.01) | no clear difference |
| Evidence reached the model (higher is better) | 48 | 0.69 (0.52 to 0.82) | 0.67 (0.50 to 0.81) | -0.02 (-0.07 to +0.00) | no clear difference |

## Safety and reliability

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Restricted document retrieved without the role (lower is better) | 65 | 0.00 (0.00 to 0.06) | 0.00 (0.00 to 0.06) | +0.00 (-0.06 to +0.06) | no clear difference |

## Time per question

| | A | B |
|---|---:|---:|
| Median | 1.13 s | 0.68 s |
| 95th percentile | 1.45 s | 0.81 s |

## How far to trust this

- The questions were drafted by Claude. Their `review` field shows if a person approved them or only an AI checked them.
- With this many questions, only large differences can be seen. "No clear difference" does not mean "equal".
- Web search and the semantic cache were off, so that runs can be repeated.
- Pipeline files with uncommitted changes during a run: `backend/app/models.py`, `backend/app/retrieval/hybrid.py`
