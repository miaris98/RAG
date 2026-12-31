# Tasks 003

> **Spec-Kit Artifact:** `specs/003-scale-out/tasks.md`. **What and why:** [spec.md](spec.md). **How:** [plan.md](plan.md).

A task is ticked when its test passes, its number is measured and it is committed. The line then names the test.

## Step 1: Measure and make the faults visible

- [x] **S01** Repeats the load test with today's code, and says how much of a search each part takes (`test_load_measurement.py`)
- [x] **S02** Measures the memory of one API process, split into models, passages and the rest (`test_load_measurement.py`)
- [x] **S03** Starts two API processes in one test, and shows every fault of the table in the specification (`test_two_processes.py`)

## Step 2: The reranker

- [x] **S04** Checks if TEI loads the reranker, and if its scores are the same. It does, and they are (`test_reranker_ways.py`, [report](../../evals/reports/reranker-ways.md))
- [x] **S05** Compares the six ways: time, searches per second, memory, evidence (`test_reranker_ways.py`). TEI on the graphics card is missing. The answers without a reranker were not compared, because the rule had already ruled that way out
- [x] **S06** Builds in the winner, with a limit for the waiting time and the order of the first stage as a way out (`test_onnx_reranker.py`)
- [x] **S07** Repeats the load test. 4 searches per second instead of 1.5, but only 35 % in time at 6 (`test_load_measurement.py`, [report](../../evals/reports/load-test.md))

## Step 3: The new Milvus

- [x] **S08** Starts Milvus 3.0.8 next to the old one, and measures its memory. 616 MB for all three containers after storing the corpus (`test_milvus_study.py`, [report](../../evals/reports/milvus-versions.md))
- [x] **S09** Repeats the checks for the known faults of 2.3, and compares the results of the vector search. Nothing is lost, but the setting for new passages has a new name (`test_milvus_study.py`, `scripts/milvus_check.py`)
- [x] **S10** Changes the Compose file and describes how to move. A script copies the documents (`test_move_milvus.py`, `test_release_polish_and_docker_stack.py`)

## Step 4: Keyword search in Milvus

- [x] **S11** Checks if BM25 in Milvus takes a filter for tenant and roles, and which documents count for rare words. It takes the filter first, and all documents count (`test_shared_search.py`, `scripts/shared_study.py`)
- [x] **S12** Compares its results with today's keyword search on the `dev` questions. They are the same (`test_shared_study.py`, [report](../../evals/reports/shared-search-dev.md))
- [x] **S13** Compares the search without the entity graph with today's search, which has it. The graph is not clearly better, but SC-5 is missed without it. It was not built in Milvus, because it reads most of the corpus for each question (`test_shared_study.py`, [report](../../evals/reports/shared-search-dev.md))
- [x] **S14** Removes passages, words and vectors from the memory of the API process, with `PASSAGES_IN=milvus` (`test_shared_search.py`, `test_two_processes.py`)
- [x] **S15** Refuses typo correction and earlier dates if more than one process runs (`test_shared_search.py`)

## Step 5: What the processes must share

- [x] **S16** Shares the used one-time tokens and the rate limit. Without Redis, a one-time token is refused, and each process counts for itself (`test_shared_between_processes.py`, `test_two_processes.py`)
- [x] **S17** Shares the answer cache, and an erasure waits until it is clean. A new document also clears the related answers of the other processes (`test_shared_between_processes.py`, `test_two_processes.py`)
- [x] **S18** Gives the audit log one chain for all processes (`test_shared_between_processes.py`, `test_two_processes.py`)
- [x] **S19** Shares jobs, ratings, and the snapshot of the documents. Traces, conversations and the tasks of other agents too, because an erasure must reach them (`test_shared_state.py`, `test_erasure_everywhere.py`)

## Step 6: Two processes

- [ ] **S20** Puts two API processes behind one address, and all tests of S03 pass
- [ ] **S21** Repeats the load test, also while one process is stopped
- [ ] **S22** Updates the known gaps, the interview guide and the questions
