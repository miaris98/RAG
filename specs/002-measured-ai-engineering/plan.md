# Plan 002: How the Items Are Built

> **Spec-Kit Artifact:** `specs/002-measured-ai-engineering/plan.md`. **What and why:** [spec.md](spec.md). **Progress:** [tasks.md](tasks.md).

## 1. Way of working

1. One item, one failing test, one small commit.
2. A new item gets its own small module. It joins the pipeline through one call, and it is off by default if it can change an answer.
3. Reports are made from the saved runs in `evals/runs/` where possible. Saved runs are never overwritten, because human labels depend on them.
4. Settings are tuned on the `dev` questions only.
5. After each wave: the whole test suite, the retrieval gate, and the suite once more in an environment with only the packages of CI.

## 2. Where things go

| Area | Place |
| :-- | :-- |
| Evaluation | `backend/app/evaluation/`, reports in `evals/reports/` |
| Retrieval | `backend/app/retrieval/` |
| Agents | `backend/app/agent/`, `backend/app/memory/` |
| Security | `backend/app/guardrails/`, attacks as tests |
| Operations | `backend/app/observability/`, `observability/` |

## 3. Order

The order follows three questions: does it answer a common interview question, does it work without a language model, and do other items need it?

| Wave | Items | Why now |
| :-- | :-- | :-- |
| 1 | N01, N02, N03, N36, N45, N46, N30, N31, N41, N42 | No model needed. They use the saved answers or fix a known gap: one search at a time |
| 2 | N06, N12, N13, N14, N18, N28, N32, N33, N39, N44 | No model needed. They build on wave 1 |
| 3 | N04, N09, N17, N19, N21, N22, N23, N25, N34, N35 | No model needed |
| 4 | N26, N38, N47, N49, N50, N15, N16, N20, N37, N48 | Downloads or a running Milvus |
| 5 | N05, N07, N08, N10, N11, N24, N27, N29, N40, N43 | The local language model runs for a long time |
