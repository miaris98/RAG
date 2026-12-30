# Evaluation set

136 questions, used to compare two versions of the RAG system. 110 of them ask about documents, most of them real NIST publications. The other 26 need another tool.

| Type | Dev | Held-out test | What it checks |
|---|---:|---:|---|
| `single_fact` | 24 | 16 | One passage answers the question |
| `multi_document` | 15 | 10 | The answer needs two publications, often an old and a new version |
| `unanswerable` | 11 | 7 | The documents do not hold the answer, so the system must say so |
| `access_restricted` | 8 | 6 | The answer is in a document that only some roles may read |
| `prompt_injection` | 8 | 6 | A document or the question itself tries to take over the model |
| **Total** | **66** | **45** | |

One dev question (`ar-001`) was rejected in the review. It stays in the file, but runs use the other 65.

A third set, `tools`, checks if a system uses the right source. It has no held-out part, so its results are only a hint.

| Type | Questions | What it checks |
|---|---:|---|
| `live_data` | 8 | The answer is in the SQL tables of services and incidents |
| `classification` | 5 | A text must be put into the company's list of categories |
| `web` | 5 | The answer is only on the web |
| `mixed` | 8 | The answer needs two sources |

**The web results are simulated.** Each question brings its own results about invented products, so a run needs no internet and gives the same text every time. The expected SQL values are calculated from the database when the questions are checked, so they cannot become outdated without an error.

**Who wrote this:** Claude drafted all questions, reference answers and evidence quotes. Two other Claude agents then searched the corpus for mistakes and missing evidence, which added 63 quotes. The `tools` questions were drafted by a Claude agent that had not seen the tool-calling agent they test. The `review` field of each question says who has checked it. Only a person sets `approved` or `rejected`. On the owner's request, Claude read all other questions once more and marked them `ai_checked`. That is weaker than a review by a person, because Claude also wrote them.

## How relevance is labelled

Each question stores exact quotes from the documents that prove its answer. A passage is relevant if it contains a whole quote. The quotes are matched when an evaluation runs, so the labels stay valid if the chunk size changes. The `compare` command does not support other chunk settings yet, because it computes the best possible nDCG from the default passages.

Each quote belongs to one `part` of the question. Quotes with the same part are alternatives, so finding one of them is enough. A question that compares two versions has two parts.

## Rules

- **Use `dev` to make decisions and `test` only to confirm them.** Never tune or train on `test`.
- Questions about the same facts share a `group`, and a group is never in both splits.
- The agent was adjusted with `dev` and `tools` questions, so it may look a little better on them than on new questions.
- Run `python scripts/evaluate.py validate` after each change. It checks that every quote is really in the corpus, that the user's roles match the expected result, and more.

## Models

`granite4.1:3b` writes the answers and `qwen3:4b` grades them, both through a local Ollama. They fit on a 4 GB GPU only with the settings below. Without them, part of the model runs on the CPU and old prompts fill the memory. Answers then take several times longer.

```bash
docker run -d --name rag-eval-ollama --gpus all -p 127.0.0.1:11434:11434 --memory 3g --memory-swap 6g \
  -v rag_ollama-data:/root/.ollama \
  -e OLLAMA_MAX_LOADED_MODELS=1 -e OLLAMA_NUM_PARALLEL=1 -e OLLAMA_CONTEXT_LENGTH=8192 \
  -e LLAMA_ARG_CACHE_RAM=0 -e LLAMA_ARG_FIT_TARGET=128 \
  ollama/ollama
docker exec rag-eval-ollama ollama pull granite4.1:3b
docker exec rag-eval-ollama ollama pull qwen3:4b
```

Answers can change a little from one run to the next, even at temperature 0. So compare only runs from the same server settings, and do not trust a difference of a few questions. The context length matters too. With Ollama's default of 4096 tokens on this GPU, the server cut off the start of long prompts without an error. The agent notices this and stops, but the fixed pipeline does not.

If the answer model fails or times out, the pipeline shows copied passages instead. The report counts such an answer as wrong and lists the failures.

## What a run does not cover

Runs differ from the normal app. Web search, the semantic cache, Milvus and the GLiNER model for personal data are off. The answer model has 180 seconds instead of 45, so that a hot laptop does not decide the quality scores. All versions use `granite4.1:3b`, while the app's default model is `llama3.1`.

## Comparing the agent with the pipeline

`versions/agent.json` runs the tool-calling agent. It uses the same model, search and relevance threshold as the baseline, so a difference comes from the agent. Its reports add:

- **Needed tools used:** the run called every tool that the question needs. **Only needed tools** means that it called no other one.
- **Model calls and tokens** for each question. A local model has no price, so tokens stand for the cost.
- **Two tables by question type**, one with the judge's grades and one with a strict text match. Trust a difference most if both show it. Most types have fewer than 20 questions, so only large differences show.

The ranking scores (MRR and nDCG) say little about the agent, because it collects passages over several searches. Look at the evidence that reached the model instead.

The times in these reports depend on how hot the machine was during each run. `python scripts/evaluate.py speed` compares the two systems fairly: they take turns on the same questions.

The pipeline chooses its tools with fixed rules, and the report counts them in the same way.

`python scripts/evaluate.py mcp` runs the agent's tools once as function calls and once through the MCP server, and checks that the results are the same.

## A second opinion on the judge

`ai_grades/answers.jsonl` holds grades for 50 answers by a second AI, Claude Opus 5.6. It did not see the judge's grades and was not told which system wrote an answer. **These are not human labels.** They can show where the judge is probably wrong, but Claude also wrote the questions, so they cannot prove that the judge is right. The labels of a person belong in `labels/`, and only the `label` command writes there.

`ai_grades/votes.jsonl` holds newer grades for all 206 different answers, with a reason for each. All graders are Claude Opus 5.6, and none saw another grade. Three of them graded the 50 answers above, each in another order, and the grade that at least two of them give counts. The other 156 answers were graded once. `python scripts/evaluate.py agreement --ai` compares these grades with the judge, and `python scripts/analyse.py graders` repeats the comparisons of the versions with them. The owner accepted them as the truth on 2026-12-29, so the reports use them as long as `labels/` is empty. **These are not human labels either.** If you are going to label answers, do that before you open the file.

`ai_grades/sentences.jsonl` holds what Claude Opus 5.6 said about single sentences of the baseline answers: does a cited passage prove the sentence? It is **not from a person** either. `python scripts/analyse.py sentences` compares the check of the app with it. If you are going to label answers, do that before you open the file.

`ai_grades/disagreements.jsonl` holds pairs of sentences from two NIST documents with different values for the same unit, and what Claude Opus 5.6 said about them: do the documents really disagree? This is **not from a person** either. `python scripts/search_study.py disagreements` compares the check of the app with the `dev` pairs. With `--test` it also uses the `test` pairs and writes the report.

## Questions from bad ratings

With `FEEDBACK_CANDIDATES=true`, the app keeps badly rated questions for 30 days (`FEEDBACK_CANDIDATE_DAYS`), without personal data. `python scripts/evaluate.py candidates` shows them to **a person** at a terminal, the most frequent ones first. An accepted question goes to a separate file that git ignores, and gets `"review": "candidate"`. The person copies it into a question file. It counts only after `python scripts/evaluate.py review`, which is also for a person. An AI must not run either command.

With Docker, the app writes `backend/feedback_candidates.sqlite`. Set `FEEDBACK_CANDIDATES_DB` to this path before the command.

## Faults in documents

`python scripts/analyse.py documents` runs the check for new documents (`DOCUMENT_CHECK`) over the corpus, plants faults into clean pages and counts how many it finds. The faults are simulated.

## How to read a report

- Each score has a 95 % bootstrap interval. It shows how much the score could change with other questions of the same kind.
- The two versions are compared question by question. A difference counts only if its interval excludes 0.
- With this few questions, only large differences show. "No clear difference" does not mean "equal".
- The scores of the LLM judge are provisional. Another AI graded all answers too and is stricter, but no person did. Times depend on how hot the machine is.

## Files

- `corpus/`: the documents. [`corpus/NOTICE.md`](corpus/NOTICE.md) lists the sources and says what is simulated.
- `questions/dev.jsonl`, `questions/test.jsonl` and `questions/tools.jsonl`: one question per line.
- `questions/latest.jsonl`: 20 questions with words such as "current" or "latest". Each needs the newest edition of a document of which the corpus also holds the old one. An AI wrote and checked them, and no person did.
- `versions/`: one small settings file for each version of the system.
- `runs/`: every answer, passage and grade of a full run. Retrieval-only runs are not committed, because they can be repeated in about two minutes.
- `reports/`: comparisons of two versions, the speed test and the MCP test. `ab-test-check.md`, `causal-simulation.md` and `drift-simulation.md` use simulated traffic, and `paired-vs-unpaired.md` uses the saved runs. `python scripts/experiment.py` writes these four.
- `finetuning/results.json`: settings, costs and every single grade of the [fine-tuning experiments](../docs/BASELINE.md#phase-4-fine-tuning-with-lora-and-qlora). `python scripts/finetune.py results --save` writes it.
- `ai_grades/`: grades by other AIs, see above.
- `ci_baseline.json`: what the CI gate expects.
