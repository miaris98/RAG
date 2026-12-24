# Evaluation set

111 questions about real NIST publications, used to compare two versions of the RAG system.

| Type | Dev | Held-out test | What it checks |
|---|---:|---:|---|
| `single_fact` | 24 | 16 | One passage answers the question |
| `multi_document` | 15 | 10 | The answer needs two publications, often an old and a new version |
| `unanswerable` | 11 | 7 | The documents do not hold the answer, so the system must say so |
| `access_restricted` | 8 | 6 | The answer is in a document that only some roles may read |
| `prompt_injection` | 8 | 6 | A document or the question itself tries to take over the model |
| **Total** | **66** | **45** | |

**Who wrote this:** Claude drafted all questions, reference answers and evidence quotes. Two other Claude agents then searched the corpus for mistakes and missing evidence, which added 63 quotes. The `review` field of each question says whether a person has checked it. It starts as `pending`.

## How relevance is labelled

Each question stores exact quotes from the documents that prove its answer. A passage is relevant if it contains a whole quote. The quotes are matched when an evaluation runs, so the labels stay valid if the chunk size changes.

Each quote belongs to one `part` of the question. Quotes with the same part are alternatives, so finding one of them is enough. A question that compares two versions has two parts.

## Rules

- **Use `dev` to make decisions and `test` only to confirm them.** Never tune or train on `test`.
- Questions about the same facts share a `group`, and a group is never in both splits.
- Run `python scripts/evaluate.py validate` after each change. It checks that every quote is really in the corpus, that the user's roles match the expected result, and more.

## Files

- `corpus/`: the documents. [`corpus/NOTICE.md`](corpus/NOTICE.md) lists the sources and says what is simulated.
- `questions/dev.jsonl` and `questions/test.jsonl`: one question per line.
- `versions/`: one small settings file for each version of the system.
- `runs/`: every answer, passage and grade of a full run. Retrieval-only runs are not committed, because they can be repeated in about two minutes.
- `reports/`: comparisons of two versions.
- `ci_baseline.json`: what the CI gate expects.
