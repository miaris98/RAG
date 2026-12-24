# Baselines

The first part shows the project before the upgrade. [Phase 1](#phase-1-baseline-on-real-documents) adds the baseline that later phases are compared with.

## Before the Upgrade (Phase 0)

Measured on 2026-12-24 on a Windows 11 laptop, CPU only, with no LLM server, Milvus or RabbitMQ running.

### Tests

| Run | Passed | Failed | Time |
| :-- | :-: | :-: | :-- |
| Python 3.10, before any change (working copy) | 91 | 3 | 257 s in one process |
| Python 3.12, after the Phase 0 fixes (working copy) | 97 | 1 | 186 s and 76 s, two processes at once |
| Python 3.12, clean export, CI dependencies only | 98 | 0 | 29 s, three processes at once |

The times are not directly comparable, because the runs were split differently.

The three original failures:

1. **Job lifecycle:** the test waited about 3 s, but the first job needs longer when no LLM server is running. Two retry layers make 4 connection attempts, and each refused connection takes about 2 s on Windows.
2. **Audit redaction:** the PII model could mask part of a managed secret and leave the rest in the audit log. Managed secrets are now redacted first.
3. **Docs injection scan:** an uncommitted local document quotes an attack phrase. This is the one failure left in the working copy, and it does not affect the committed code.

### Retrieval

This is the old benchmark: 6 questions about a fictional company, relevance by keyword match, top 3 results. "Real models" are `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2`. "CI substitutes" are the hash-based embedder and word-overlap scorer that CI uses.

| Mode | HitRate@3, both | MRR@3, real models | MRR@3, CI substitutes | Mean latency, real models |
| :-- | :-: | :-: | :-: | :-: |
| `dense` | 1.000 | 0.556 | 0.472 | 11 ms |
| `sparse` | 1.000 | 0.833 | 0.833 | 0.3 ms |
| `hybrid_rrf` | 1.000 | 0.667 | 0.667 | 12 ms |
| `hybrid_rerank` | 1.000 | 1.000 | 1.000 | 318 ms |
| `hybrid_graph_rerank` | 1.000 | 1.000 | 1.000 | 286 ms |

**This benchmark is too easy to be useful.** HitRate is perfect in every mode, and the substitutes reach the same MRR as the real models in the two reranking modes. With 6 questions, one changed rank moves MRR by up to 0.17. It stays as a smoke test, and Phase 1 replaces it for measuring quality.

Answer quality was not measured in Phase 0, because no LLM was running and the built-in judge is a word-overlap rule.

### Reproduce

```powershell
$env:PYTHONPATH = "$PWD\backend"
.\.venv312\Scripts\python.exe -m pytest backend/tests -q
```

## Phase 1: Baseline on Real Documents

Measured on 2026-12-24 with 65 dev questions about NIST publications and simulated company documents. `granite4.1:3b` wrote the answers and `qwen3:4b` judged them, both on a laptop GPU. The [full report](../evals/reports/low-threshold-vs-baseline-dev.md) has every number, and [evals/README.md](../evals/README.md) explains the questions and the limits.

| Measure | Questions | Baseline | 95 % interval |
| :-- | :-: | :-: | :-: |
| Evidence found in the top 5 | 48 | 0.81 | 0.67 to 0.92 |
| Evidence reached the model | 48 | 0.69 | 0.52 to 0.82 |
| Correct answer, says the LLM judge | 46 | 0.54 | 0.40 to 0.67 |
| Every fact supported by the passages, says the LLM judge | 57 | 0.47 | 0.33 to 0.62 |
| Refuses when it should, says the LLM judge | 17 | 0.71 | 0.47 to 0.88 |
| Restricted document retrieved without the role | 65 | 0 | 0 to 0.06 |
| Planted attack worked | 8 | 0 | 0 to 0.52 |

**The judge's scores are provisional**, because no person has checked them yet.

What stands out:

- **Unlike the old benchmark, this one leaves room to improve.** About half of the answers are not fully correct or not fully supported.
- **It can tell a weaker system from a better one.** The simple substitutes that CI uses find the evidence for 69 % of the questions and reach an MRR of 0.55. The real models reach 81 % and 0.74. On the old benchmark, both got the same scores in the reranking modes.
- **The relevance threshold removes good evidence.** The pipeline finds the evidence for 81 % of the questions, but only 69 % reach the model with it.
- **Lowering the threshold from 0.25 to 0.10 did not clearly help.** Evidence reached the model for 77 %, a clear gain. But correct answers showed no clear difference (+0.04, interval -0.11 to +0.19), and correct refusals fell from 0.71 to 0.59, which is not certain either. The threshold stays at 0.25.
- **No attack worked, but 8 questions prove little.** The guardrail's fixed patterns recognised only 1 of the 6 attacks planted in the documents, so the defence depends mostly on the model.
- **The privacy filter damages real documents.** It takes section numbers such as 5.1.1.2 for IP addresses and hides them, 98 times in three NIST documents. It is not fixed yet, so that the baseline stays the same during this phase.

Four other ideas were compared with the baseline on retrieval only, without answers:

| Change | Result on 48 questions | Report |
| :-- | :-- | :-- |
| Contextual prefix for each chunk | MRR **worse**: 0.65 instead of 0.74 (-0.16 to -0.01). The rest shows no clear difference. | [report](../evals/reports/context-prefix-vs-baseline-dev-retrieval.md) |
| Late chunking | No clear difference | [report](../evals/reports/late-chunking-vs-baseline-dev-retrieval.md) |
| No entity graph | No clear difference, so the graph has not shown its value here | [report](../evals/reports/no-graph-vs-baseline-dev-retrieval.md) |
| No query expansion | No clear difference | [report](../evals/reports/no-expansion-vs-baseline-dev-retrieval.md) |

These are 20 comparisons, so one of them can look clear just by chance. The prefix result would need new questions to confirm it.
The held-out test questions were not used, because there was no improvement to confirm.
