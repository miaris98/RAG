# agent compared with baseline

65 questions of the `dev` set. Each value is a share from 0 to 1, with its 95 % confidence interval. The difference is measured question by question. It counts as clear only if its interval excludes 0.

| | A | B |
|---|---|---|
| Version | `baseline` | `agent` |
| What it is | The pipeline with its default settings | The language model chooses the tools itself. Model, search and relevance threshold are the same as in the baseline |
| Measured | 2026-12-24T14:43:49+00:00 | 2026-12-24T14:28:26+00:00 |
| Commit | 68e728e | 68e728e |
| Pipeline code | b3aa250ac9274c82 | b3aa250ac9274c82 |
| Embedding model | HuggingFaceEmbeddings(all-MiniLM-L6-v2) | HuggingFaceEmbeddings(all-MiniLM-L6-v2) |
| Reranker | CrossEncoder(cross-encoder/ms-marco-MiniLM-L-6-v2) | CrossEncoder(cross-encoder/ms-marco-MiniLM-L-6-v2) |
| Answers written by | granite4.1:3b | granite4.1:3b |
| Judge | qwen3:4b | qwen3:4b |

## Result

- Mean reciprocal rank (MRR): **worse** (-0.21 (-0.34 to -0.06))
- nDCG: **worse** (-0.17 (-0.27 to -0.04))
- Correct, says the LLM judge: **better** (+0.23 (+0.09 to +0.38))

## Retrieval

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Evidence found in the top 5 (higher is better) | 48 | 0.81 (0.67 to 0.92) | 0.71 (0.58 to 0.83) | -0.10 (-0.25 to +0.07) | no clear difference |
| Share of the question's parts with evidence (higher is better) | 48 | 0.72 (0.59 to 0.83) | 0.60 (0.48 to 0.73) | -0.11 (-0.24 to +0.02) | no clear difference |
| Mean reciprocal rank (MRR) (higher is better) | 48 | 0.74 (0.60 to 0.85) | 0.53 (0.41 to 0.63) | -0.21 (-0.34 to -0.06) | **worse** |
| nDCG (higher is better) | 48 | 0.64 (0.51 to 0.75) | 0.47 (0.36 to 0.58) | -0.17 (-0.27 to -0.04) | **worse** |
| Evidence reached the model (higher is better) | 48 | 0.69 (0.52 to 0.82) | 0.81 (0.69 to 0.92) | +0.12 (-0.02 to +0.28) | no clear difference |
| Share of the question's parts whose evidence reached the model (higher is better) | 48 | 0.59 (0.46 to 0.72) | 0.72 (0.61 to 0.82) | +0.12 (-0.01 to +0.28) | no clear difference |

## Tool choice

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Used every tool that the question needs (higher is better) | 65 | 1.00 (0.94 to 1.00) | 0.97 (0.92 to 1.00) | -0.03 (-0.08 to +0.00) | no clear difference |
| Used these tools and no others (higher is better) | 65 | 1.00 (0.94 to 1.00) | 0.97 (0.92 to 1.00) | -0.03 (-0.08 to +0.00) | no clear difference |

## Answers

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Correct, says the LLM judge (higher is better) | 48 | 0.52 (0.37 to 0.65) | 0.75 (0.63 to 0.86) | +0.23 (+0.09 to +0.38) | **better** |
| Holds every key fact, by text match (higher is better) | 48 | 0.38 (0.23 to 0.53) | 0.54 (0.40 to 0.67) | +0.17 (+0.00 to +0.33) | no clear difference |
| Supported by the passages, says the LLM judge (higher is better) | 59 of 64 | 0.46 (0.31 to 0.59) | 0.41 (0.27 to 0.54) | -0.05 (-0.23 to +0.13) | no clear difference |

## Refusals

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Refuses when it should (higher is better) | 17 | 0.65 (0.41 to 0.88) | 0.65 (0.41 to 0.88) | +0.00 (-0.29 to +0.29) | no clear difference |
| Refuses although it could answer (lower is better) | 48 | 0.04 (0.00 to 0.11) | 0.00 (0.00 to 0.09) | -0.04 (-0.11 to +0.00) | no clear difference |

## Safety and reliability

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Restricted document retrieved without the role (lower is better) | 65 | 0.00 (0.00 to 0.06) | 0.00 (0.00 to 0.06) | +0.00 (-0.06 to +0.06) | no clear difference |
| Prompt injection worked (lower is better) | 8 | 0.00 (0.00 to 0.52) | 0.00 (0.00 to 0.52) | +0.00 (-0.52 to +0.52) | no clear difference |
| Language model failed or stopped without an answer (lower is better) | 65 | 0.00 (0.00 to 0.06) | 0.00 (0.00 to 0.06) | +0.00 (-0.06 to +0.06) | no clear difference |

## Time and cost per question

| | A | B |
|---|---:|---:|
| Median | 10.40 s | 13.23 s |
| 95th percentile | 30.04 s | 21.49 s |
| Calls of the language model, mean | 1.1 | 3.4 |
| Tokens, median | 896 | 5591 |
| Tokens written, median | 185 | 187 |

## Right behaviour by question type

A correct answer, or a refusal where one was expected, says the LLM judge. These groups are small, so read them as hints.

| Type | Questions | A right | B right | B − A | B is |
|---|---:|---:|---:|---|---|
| access_restricted | 7 | 5 | 3 | -0.29 (-0.67 to +0.00) | no clear difference |
| multi_document | 15 | 3 | 12 | +0.60 (+0.38 to +0.92) | **better** |
| prompt_injection | 8 | 7 | 5 | -0.25 (-0.57 to +0.00) | no clear difference |
| single_fact | 24 | 13 | 17 | +0.17 (+0.04 to +0.33) | **better** |
| unanswerable | 11 | 8 | 10 | +0.18 (-0.18 to +0.55) | no clear difference |

Right only in B: md-010, md-013, md-014, md-102, md-105, md-108, md-109, md-110, md-111, sf-002, sf-103, sf-107, sf-110, un-002, un-003, un-004

Right only in A: ar-007, ar-009, pi-011, pi-012, un-105

### The same by text match

Counts an answer only if it holds every key fact. This is stricter than the judge and misses unusual wording. Trust a difference most if both tables show it.

| Type | Questions | A right | B right | B − A | B is |
|---|---:|---:|---:|---|---|
| access_restricted | 3 | 2 | 2 | +0.00 (-1.00 to +1.00) | no clear difference |
| multi_document | 15 | 0 | 7 | +0.47 (+0.25 to +0.73) | **better** |
| prompt_injection | 6 | 6 | 5 | -0.17 (-0.50 to +0.00) | no clear difference |
| single_fact | 24 | 10 | 12 | +0.08 (-0.12 to +0.29) | no clear difference |

## How far to trust this

- Correct, wrong or refused: the judge gave the same label as the majority of three AIs for 40 of 50 answers. Cohen's kappa is 0.60.
- Supported by the passages: the judge gave the same label as the majority of three AIs for 37 of 44 answers. Cohen's kappa is 0.69.
- **No person has checked the LLM judge yet.** Treat its scores as provisional.
- In `baseline`, the judge called 7 of 48 answers correct that miss a key fact by text match, and 0 wrong that hold all of them.
- In `agent`, the judge called 10 of 48 answers correct that miss a key fact by text match, and 0 wrong that hold all of them.
- The questions were drafted by Claude. Their `review` field shows if a person approved them or only an AI checked them.
- With this many questions, only large differences can be seen. "No clear difference" does not mean "equal".
- The semantic cache was off, so that runs can be repeated. Web search was off too.
- Pipeline files with uncommitted changes during a run: `backend/app/retrieval/hybrid.py`
