# Evaluation set

110 questions about real NIST publications, used to compare two versions of the RAG system.

| Type | Dev | Held-out test | What it checks |
|---|---:|---:|---|
| `single_fact` | 24 | 16 | One passage answers the question |
| `multi_document` | 15 | 10 | The answer needs two publications, often an old and a new version |
| `unanswerable` | 11 | 7 | The documents do not hold the answer, so the system must say so |
| `access_restricted` | 8 | 6 | The answer is in a document that only some roles may read |
| `prompt_injection` | 8 | 6 | A document or the question itself tries to take over the model |
| **Total** | **66** | **45** | |

One dev question (`ar-001`) was rejected in the review. It stays in the file, but runs use the other 65.

**Who wrote this:** Claude drafted all questions, reference answers and evidence quotes. Two other Claude agents then searched the corpus for mistakes and missing evidence, which added 63 quotes. The `review` field of each question says who has checked it. Only a person sets `approved` or `rejected`. On the owner's request, Claude read all other questions once more and marked them `ai_checked`. That is weaker than a review by a person, because Claude also wrote them.

## How relevance is labelled

Each question stores exact quotes from the documents that prove its answer. A passage is relevant if it contains a whole quote. The quotes are matched when an evaluation runs, so the labels stay valid if the chunk size changes. The `compare` command does not support other chunk settings yet, because it computes the best possible nDCG from the default passages.

Each quote belongs to one `part` of the question. Quotes with the same part are alternatives, so finding one of them is enough. A question that compares two versions has two parts.

## Rules

- **Use `dev` to make decisions and `test` only to confirm them.** Never tune or train on `test`.
- Questions about the same facts share a `group`, and a group is never in both splits.
- Run `python scripts/evaluate.py validate` after each change. It checks that every quote is really in the corpus, that the user's roles match the expected result, and more.

## Models

`granite4.1:3b` writes the answers and `qwen3:4b` grades them, both through a local Ollama. They fit on a 4 GB GPU only with the settings below. Without them, part of the model runs on the CPU and old prompts fill the memory. Answers then take several times longer.

```bash
docker run -d --name rag-eval-ollama --gpus all -p 127.0.0.1:11434:11434 --memory 3g --memory-swap 6g \
  -v rag_ollama-data:/root/.ollama \
  -e OLLAMA_MAX_LOADED_MODELS=1 -e OLLAMA_NUM_PARALLEL=1 \
  -e LLAMA_ARG_CACHE_RAM=0 -e LLAMA_ARG_FIT_TARGET=128 \
  ollama/ollama
docker exec rag-eval-ollama ollama pull granite4.1:3b
docker exec rag-eval-ollama ollama pull qwen3:4b
```

If the answer model fails or times out, the pipeline shows copied passages instead. The report counts such an answer as wrong and lists the failures.

## What a run does not cover

Runs differ from the normal app. Web search, the semantic cache, Milvus and the GLiNER model for personal data are off. The answer model has 180 seconds instead of 45, so that a hot laptop does not decide the quality scores. All versions use `granite4.1:3b`, while the app's default model is `llama3.1`.

## How to read a report

- Each score has a 95 % bootstrap interval. It shows how much the score could change with other questions of the same kind.
- The two versions are compared question by question. A difference counts only if its interval excludes 0.
- With this few questions, only large differences show. "No clear difference" does not mean "equal".
- The scores of the LLM judge are provisional until a person has labelled answers. Times depend on how hot the machine is.

## Files

- `corpus/`: the documents. [`corpus/NOTICE.md`](corpus/NOTICE.md) lists the sources and says what is simulated.
- `questions/dev.jsonl` and `questions/test.jsonl`: one question per line.
- `versions/`: one small settings file for each version of the system.
- `runs/`: every answer, passage and grade of a full run. Retrieval-only runs are not committed, because they can be repeated in about two minutes.
- `reports/`: comparisons of two versions.
- `ci_baseline.json`: what the CI gate expects.
