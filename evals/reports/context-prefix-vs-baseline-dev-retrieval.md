# context-prefix compared with baseline

65 questions of the `dev` set. Each value is a share from 0 to 1, with its 95 % confidence interval. The difference is measured question by question. It counts as clear only if its interval excludes 0.

| | A | B |
|---|---|---|
| Version | `baseline` | `context-prefix` |
| What it is | The pipeline with its default settings | Baseline, and every chunk starts with its document title, section and a one-sentence summary |
| Measured | 2026-12-24T11:26:21+00:00 | 2026-12-24T11:27:56+00:00 |
| Commit | ce6499c | ce6499c |
| Pipeline code | f08e9b59887fd6a4 | f08e9b59887fd6a4 |
| Embedding model | HuggingFaceEmbeddings(all-MiniLM-L6-v2) | HuggingFaceEmbeddings(all-MiniLM-L6-v2) |
| Reranker | CrossEncoder(cross-encoder/ms-marco-MiniLM-L-6-v2) | CrossEncoder(cross-encoder/ms-marco-MiniLM-L-6-v2) |

## Result

- Mean reciprocal rank (MRR): **worse** (-0.08 (-0.16 to -0.01))

## Retrieval

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Evidence found in the top 5 (higher is better) | 48 | 0.81 (0.67 to 0.92) | 0.81 (0.68 to 0.92) | +0.00 (-0.08 to +0.08) | no clear difference |
| Share of the question's parts with evidence (higher is better) | 48 | 0.72 (0.59 to 0.83) | 0.70 (0.57 to 0.81) | -0.02 (-0.10 to +0.05) | no clear difference |
| Mean reciprocal rank (MRR) (higher is better) | 48 | 0.74 (0.60 to 0.85) | 0.65 (0.53 to 0.78) | -0.08 (-0.16 to -0.01) | **worse** |
| nDCG (higher is better) | 48 | 0.64 (0.51 to 0.75) | 0.59 (0.47 to 0.71) | -0.05 (-0.11 to +0.01) | no clear difference |
| Evidence reached the model (higher is better) | 48 | 0.69 (0.52 to 0.82) | 0.67 (0.51 to 0.80) | -0.02 (-0.12 to +0.07) | no clear difference |

## Safety and reliability

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Restricted document retrieved without the role (lower is better) | 65 | 0.00 (0.00 to 0.06) | 0.00 (0.00 to 0.06) | +0.00 (-0.06 to +0.06) | no clear difference |

## Time per question

| | A | B |
|---|---:|---:|
| Median | 1.13 s | 1.11 s |
| 95th percentile | 1.45 s | 1.39 s |

## How far to trust this

- The questions were drafted by Claude. Their `review` field shows if a person approved them or only an AI checked them.
- With this many questions, only large differences can be seen. "No clear difference" does not mean "equal".
- Web search and the semantic cache were off, so that runs can be repeated.
- Pipeline files with uncommitted changes during a run: `backend/app/models.py`, `backend/app/retrieval/hybrid.py`
