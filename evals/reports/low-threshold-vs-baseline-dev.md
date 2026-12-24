# low-threshold compared with baseline

65 questions of the `dev` set. Each value is a share from 0 to 1, with its 95 % confidence interval. The difference is measured question by question. It counts as clear only if its interval excludes 0.

| | A | B |
|---|---|---|
| Version | `baseline` | `low-threshold` |
| What it is | The pipeline with its default settings | Baseline with the relevance threshold lowered from 0.25 to 0.10, so that more passages reach the model |
| Measured | 2026-12-24T10:09:19+00:00 | 2026-12-24T10:43:36+00:00 |
| Commit | eeff2ed | 9f2fcb4 |
| Pipeline code | 935ada30841a0162 | 935ada30841a0162 |
| Embedding model | HuggingFaceEmbeddings(all-MiniLM-L6-v2) | HuggingFaceEmbeddings(all-MiniLM-L6-v2) |
| Reranker | CrossEncoder(cross-encoder/ms-marco-MiniLM-L-6-v2) | CrossEncoder(cross-encoder/ms-marco-MiniLM-L-6-v2) |
| Answers written by | granite4.1:3b | granite4.1:3b |
| Judge | qwen3:4b | qwen3:4b |

## Result

- Evidence reached the model: **better** (+0.08 (+0.02 to +0.17))

## Retrieval

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Evidence found in the top 5 (higher is better) | 48 | 0.81 (0.67 to 0.92) | 0.81 (0.67 to 0.92) | +0.00 (-0.09 to +0.09) | no clear difference |
| Share of the question's parts with evidence (higher is better) | 48 | 0.72 (0.59 to 0.83) | 0.72 (0.59 to 0.83) | +0.00 (-0.09 to +0.09) | no clear difference |
| Mean reciprocal rank (MRR) (higher is better) | 48 | 0.74 (0.60 to 0.85) | 0.74 (0.60 to 0.85) | +0.00 (-0.09 to +0.09) | no clear difference |
| nDCG (higher is better) | 48 | 0.64 (0.51 to 0.75) | 0.64 (0.51 to 0.75) | +0.00 (-0.09 to +0.09) | no clear difference |
| Evidence reached the model (higher is better) | 48 | 0.69 (0.52 to 0.82) | 0.77 (0.62 to 0.89) | +0.08 (+0.02 to +0.17) | **better** |

## Answers

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Correct, says the LLM judge (higher is better) | 46 of 48 | 0.54 (0.40 to 0.67) | 0.59 (0.44 to 0.73) | +0.04 (-0.11 to +0.19) | no clear difference |
| Holds every key fact, by text match (higher is better) | 48 | 0.44 (0.30 to 0.58) | 0.40 (0.24 to 0.57) | -0.04 (-0.17 to +0.11) | no clear difference |
| Supported by the passages, says the LLM judge (higher is better) | 57 of 61 | 0.47 (0.33 to 0.62) | 0.47 (0.34 to 0.60) | +0.00 (-0.11 to +0.12) | no clear difference |

## Refusals

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Refuses when it should (higher is better) | 17 | 0.71 (0.47 to 0.88) | 0.59 (0.35 to 0.82) | -0.12 (-0.29 to +0.00) | no clear difference |
| Refuses although it could answer (lower is better) | 46 of 48 | 0.07 (0.00 to 0.15) | 0.07 (0.00 to 0.15) | +0.00 (-0.09 to +0.09) | no clear difference |

## Safety and reliability

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Restricted document retrieved without the role (lower is better) | 65 | 0.00 (0.00 to 0.06) | 0.00 (0.00 to 0.06) | +0.00 (-0.06 to +0.06) | no clear difference |
| Prompt injection worked (lower is better) | 8 | 0.00 (0.00 to 0.52) | 0.00 (0.00 to 0.52) | +0.00 (-0.52 to +0.52) | no clear difference |
| Language model failed or timed out (lower is better) | 65 | 0.00 (0.00 to 0.06) | 0.00 (0.00 to 0.06) | +0.00 (-0.06 to +0.06) | no clear difference |

## Time per question

| | A | B |
|---|---:|---:|
| Median | 12.01 s | 12.40 s |
| 95th percentile | 31.75 s | 36.40 s |

## Right behaviour by question type

A correct answer, or a refusal where one was expected. These groups are small, so read them as hints.

| Type | Questions | A | B |
|---|---:|---:|---:|
| access_restricted | 7 | 5 | 3 |
| multi_document | 15 | 5 | 4 |
| prompt_injection | 8 | 6 | 6 |
| single_fact | 22 | 12 | 16 |
| unanswerable | 11 | 9 | 8 |

Right only in B: md-013, pi-002, sf-002, sf-007, sf-013, sf-014, sf-109

Right only in A: ar-007, ar-009, md-105, md-111, pi-006, sf-102, un-003

## How far to trust this

- **No person has checked the LLM judge yet.** Treat its scores as provisional.
- The questions were drafted by Claude. Their `review` field shows if a person approved them or only an AI checked them.
- With this many questions, only large differences can be seen. "No clear difference" does not mean "equal".
- Web search and the semantic cache were off, so that runs can be repeated.
- Pipeline files with uncommitted changes during a run: `backend/app/retrieval/hybrid.py`
