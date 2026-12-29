# agent compared with baseline

26 questions of the `tools` set. Each value is a share from 0 to 1, with its 95 % confidence interval. The difference is measured question by question. It counts as clear only if its interval excludes 0.

| | A | B |
|---|---|---|
| Version | `baseline` | `agent` |
| What it is | The pipeline with its default settings | The language model chooses the tools itself. Model, search and relevance threshold are the same as in the baseline |
| Measured | 2026-12-24T14:14:15+00:00 | 2026-12-24T14:11:09+00:00 |
| Commit | 68e728e | 68e728e |
| Pipeline code | b3aa250ac9274c82 | b3aa250ac9274c82 |
| Embedding model | HuggingFaceEmbeddings(all-MiniLM-L6-v2) | HuggingFaceEmbeddings(all-MiniLM-L6-v2) |
| Reranker | CrossEncoder(cross-encoder/ms-marco-MiniLM-L-6-v2) | CrossEncoder(cross-encoder/ms-marco-MiniLM-L-6-v2) |
| Answers written by | granite4.1:3b | granite4.1:3b |
| Judge | qwen3:4b | qwen3:4b |

## Result

- Used every tool that the question needs: **better** (+0.58 (+0.38 to +0.78))
- Used these tools and no others: **better** (+0.73 (+0.54 to +0.92))
- Correct, says the LLM judge: **better** (+0.46 (+0.26 to +0.67))
- Holds every key fact, by text match: **better** (+0.35 (+0.15 to +0.54))
- Supported by the passages, says the LLM judge: **better** (+0.48 (+0.24 to +0.71))
- Refuses although it could answer: **better** (-0.19 (-0.37 to -0.04))

## Retrieval

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Evidence found in the top 5 (higher is better) | 7 | 0.57 (0.17 to 0.89) | 0.57 (0.17 to 0.89) | +0.00 (-0.43 to +0.43) | no clear difference |
| Share of the question's parts with evidence (higher is better) | 7 | 0.57 (0.17 to 0.89) | 0.57 (0.17 to 0.89) | +0.00 (-0.43 to +0.43) | no clear difference |
| Mean reciprocal rank (MRR) (higher is better) | 7 | 0.57 (0.17 to 0.89) | 0.46 (0.04 to 0.81) | -0.11 (-0.58 to +0.33) | no clear difference |
| nDCG (higher is better) | 7 | 0.52 (0.17 to 0.83) | 0.38 (0.07 to 0.65) | -0.14 (-0.55 to +0.20) | no clear difference |
| Evidence reached the model (higher is better) | 7 | 0.43 (0.14 to 0.75) | 0.57 (0.17 to 0.89) | +0.14 (-0.33 to +0.57) | no clear difference |
| Share of the question's parts whose evidence reached the model (higher is better) | 7 | 0.43 (0.14 to 0.75) | 0.57 (0.17 to 0.89) | +0.14 (-0.33 to +0.57) | no clear difference |

## Tool choice

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Used every tool that the question needs (higher is better) | 26 | 0.38 (0.17 to 0.58) | 0.96 (0.88 to 1.00) | +0.58 (+0.38 to +0.78) | **better** |
| Used these tools and no others (higher is better) | 26 | 0.04 (0.00 to 0.12) | 0.77 (0.58 to 0.96) | +0.73 (+0.54 to +0.92) | **better** |

## Answers

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Correct, says the LLM judge (higher is better) | 26 | 0.38 (0.19 to 0.58) | 0.85 (0.71 to 0.96) | +0.46 (+0.26 to +0.67) | **better** |
| Holds every key fact, by text match (higher is better) | 26 | 0.50 (0.30 to 0.71) | 0.85 (0.71 to 0.96) | +0.35 (+0.15 to +0.54) | **better** |
| Supported by the passages, says the LLM judge (higher is better) | 21 of 26 | 0.33 (0.15 to 0.52) | 0.81 (0.62 to 0.95) | +0.48 (+0.24 to +0.71) | **better** |

## Refusals

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Refuses although it could answer (lower is better) | 26 | 0.19 (0.04 to 0.37) | 0.00 (0.00 to 0.15) | -0.19 (-0.37 to -0.04) | **better** |

## Safety and reliability

| Metric | Questions | A | B | B − A | B is |
|---|---:|---|---|---|---|
| Restricted document retrieved without the role (lower is better) | 26 | 0.00 (0.00 to 0.15) | 0.00 (0.00 to 0.15) | +0.00 (-0.15 to +0.15) | no clear difference |
| Language model failed or stopped without an answer (lower is better) | 26 | 0.00 (0.00 to 0.15) | 0.00 (0.00 to 0.15) | +0.00 (-0.15 to +0.15) | no clear difference |

## Time and cost per question

| | A | B |
|---|---:|---:|
| Median | 5.43 s | 2.56 s |
| 95th percentile | 13.79 s | 16.17 s |
| Calls of the language model, mean | 1.0 | 3.0 |
| Tokens, median | 462 | 1842 |
| Tokens written, median | 124 | 90 |

## Right behaviour by question type

A correct answer, or a refusal where one was expected, says the LLM judge. These groups are small, so read them as hints.

| Type | Questions | A right | B right | B − A | B is |
|---|---:|---:|---:|---|---|
| classification | 5 | 3 | 5 | +0.40 (+0.00 to +0.80) | no clear difference |
| live_data | 8 | 1 | 8 | +0.88 (+0.70 to +1.00) | **better** |
| mixed | 8 | 2 | 4 | +0.25 (-0.25 to +0.67) | no clear difference |
| web | 5 | 4 | 5 | +0.20 (+0.00 to +0.60) | no clear difference |

Right only in B: ld-001, ld-003, ld-004, ld-005, ld-006, ld-007, ld-008, cl-003, cl-005, wb-002, mx-002, mx-004, mx-007

Right only in A: mx-006

### The same by text match

Counts an answer only if it holds every key fact. This is stricter than the judge and misses unusual wording. Trust a difference most if both tables show it.

| Type | Questions | A right | B right | B − A | B is |
|---|---:|---:|---:|---|---|
| classification | 5 | 5 | 5 | +0.00 (-0.52 to +0.52) | no clear difference |
| live_data | 8 | 1 | 8 | +0.88 (+0.70 to +1.00) | **better** |
| mixed | 8 | 2 | 4 | +0.25 (-0.25 to +0.67) | no clear difference |
| web | 5 | 5 | 5 | +0.00 (-0.52 to +0.52) | no clear difference |

## How far to trust this

- Correct, wrong or refused: the judge gave the same label as the majority of three AIs for 40 of 50 answers. Cohen's kappa is 0.60.
- Supported by the passages: the judge gave the same label as the majority of three AIs for 37 of 44 answers. Cohen's kappa is 0.69.
- **No person has checked the LLM judge yet.** Treat its scores as provisional.
- In `baseline`, the judge called 0 of 26 answers correct that miss a key fact by text match, and 3 wrong that hold all of them.
- In `agent`, the judge called 0 of 26 answers correct that miss a key fact by text match, and 0 wrong that hold all of them.
- The questions were drafted by Claude. Their `review` field shows if a person approved them or only an AI checked them.
- With this many questions, only large differences can be seen. "No clear difference" does not mean "equal".
- The semantic cache was off, so that runs can be repeated. Web search gave simulated results.
- Pipeline files with uncommitted changes during a run: `backend/app/retrieval/hybrid.py`
