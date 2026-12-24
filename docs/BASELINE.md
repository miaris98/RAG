# Baseline Before the Upgrade

Measured on 2026-12-24 on a Windows 11 laptop, CPU only, with no LLM server, Milvus or RabbitMQ running. Later phases are compared with these numbers.

## Tests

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

## Retrieval

This is the old benchmark: 6 questions about a fictional company, relevance by keyword match, top 3 results. "Real models" are `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2`. "CI substitutes" are the hash-based embedder and word-overlap scorer that CI uses.

| Mode | HitRate@3, both | MRR@3, real models | MRR@3, CI substitutes | Mean latency, real models |
| :-- | :-: | :-: | :-: | :-: |
| `dense` | 1.000 | 0.556 | 0.472 | 11 ms |
| `sparse` | 1.000 | 0.833 | 0.833 | 0.3 ms |
| `hybrid_rrf` | 1.000 | 0.667 | 0.667 | 12 ms |
| `hybrid_rerank` | 1.000 | 1.000 | 1.000 | 318 ms |
| `hybrid_graph_rerank` | 1.000 | 1.000 | 1.000 | 286 ms |

**This benchmark is too easy to be useful.** HitRate is perfect in every mode, and the substitutes reach the same MRR as the real models in the two reranking modes. With 6 questions, one changed rank moves MRR by up to 0.17. It stays as a smoke test, and Phase 1 replaces it for measuring quality.

Answer quality has no baseline yet, because no LLM was running and the built-in judge is a word-overlap rule.

## Reproduce

```powershell
$env:PYTHONPATH = "$PWD\backend"
.\.venv312\Scripts\python.exe -m pytest backend/tests -q
```
