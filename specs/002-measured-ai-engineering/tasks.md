# Tasks 002

> **Spec-Kit Artifact:** `specs/002-measured-ai-engineering/tasks.md`. **What and why:** [spec.md](spec.md). **How:** [plan.md](plan.md).

A task is ticked when its test passes, its number is measured and it is committed. The line then names the test.

## Wave 1

- [x] **N01** Finds the stage at which each wrong answer failed: search, reranker, prompt, model or refusal (`test_failure_analysis.py`). 29 of 65 answers are wrong by the grades of the AI judge, and in 20 of them evidence was missing before the model answered: [report](../../evals/reports/failure-analysis-dev.md)
- [x] **N02** Draws how many answers are right if the app refuses the uncertain ones (risk and coverage) (`test_selective_answers.py`). All three signals beat a random order, by 0.17 to 0.23: [report](../../evals/reports/selective-answers-dev.md)
- [x] **N03** Chooses the refusal threshold with a guarantee on the error rate, or says that the data is too small for one (`test_selective_answers.py`). No threshold is safe, not even for 30 % wrong answers. A proof for 10 % needs about 1,600 questions
- [x] **N36** Checks that every number, date and id in an answer stands in its passages (`test_number_check.py`). No clear use: with a passage in the prompt it flagged 2 of 45 answers. It stays outside the app: [report](../../evals/reports/number-check-dev.md)
- [x] **N45** Loads the API with independent arrivals and finds the point where it breaks (`test_load_measurement.py`). One process takes about 1.5 searches per second in time, and at 2 per second only 41% arrive in time: [report](../../evals/reports/load-test.md)
- [x] **N46** Lets several searches run at the same time (`test_parallel_searches.py`). In time at 1.5 per second: 30% before and 100% after. While a document is added: 7% before and 93% after. The same passages for all 65 questions
- [x] **N30** Attacks the search with poisoned documents and limits their effect (`test_poisoning.py`). 20 copies pushed out the right passage for 80% of 10 invented questions, and for none with the limit. It stops no single false document: [result](../../docs/BASELINE.md#poisoned-documents)
- [x] **N31** Removes links and images from answers that could carry data to a stranger (`test_output_links.py`). Images never stay, and a link stays only if its whole address is in the sources
- [x] **N41** Exports traces with the names of OpenTelemetry for generative AI (`test_otel_export.py`). Jaeger received the traces of the pipeline and the agent with models, tokens and tools, and no text
- [x] **N42** Counts the cost of each question, by tenant and model (`test_cost.py`). Tokens and cost in the trace, the metrics and the web UI. An unknown price is shown as unknown

## Wave 2

- [x] **N06** Scores the way of the agent and not only its answer: needless, repeated, failed and missing tool calls (`test_agent_path.py`). 39% of the calls for document questions brought new evidence. For 6 of 48 questions, only searching again found any: [report](../../evals/reports/agent-path.md)
- [x] **N12** Stores vectors with 8 bits or 1 bit per number and compares the best ones again exactly (`test_vector_size.py`). 8 bits need a quarter of the memory and find 99.8 % of the 10 best. 1 bit finds 47 %, and 96 % if 20 times as many are compared again: [report](../../evals/reports/vector-size-dev.md)
- [x] **N13** Shortens the vectors and measures the loss (`test_vector_size.py`). The first 128 numbers find 51 % of the 10 best, and 128 numbers after a rotation (PCA) 86 %. The model was not trained for shorter vectors: [report](../../evals/reports/vector-size-dev.md)
- [x] **N14** Learns the weights of the three searches with cross-validation (`test_fusion_weights.py`). Evidence recall before the reranker: +0.031 on the questions that it learned from, -0.010 on new ones. The weights stay as they are: [report](../../evals/reports/fusion-weights-dev.md)
- [x] **N18** Explains why a certain passage was not found: rights, rank in each search, reranker, threshold (`test_explain.py`). `POST /retrieve/explain` names one stage for every passage: found by which search, cut before the reranker, below the threshold and so on. A forbidden passage looks like one that does not exist
- [x] **N28** Tests every risk of the OWASP list for agents (ASI01 to ASI10) with real attacks (`test_agent_attacks.py`). The model is scripted and obeys the attacker. They found seven holes, all closed now. The worst one let the model reuse an old approval to delete a document. Still open: container images without a fixed hash, and marks (N32) that are cut in half
- [x] **N32** Hides marks in prompts and restricted documents, and raises an alarm if one appears in an answer (`test_canary.py`). Also found in capital letters, with signs between the letters, backwards and in base64. An alarm replaces the answer, counts and writes to the audit log. Off by default (`CANARY_MARKS`), and its effect on real answers is not measured
- [x] **N33** Tests the access rights with thousands of random tenants, roles and documents (`test_random_access_rights.py`). No forbidden passage in 8,458 random questions, and all 13 mistakes that were planted in the code were found. Writing it showed two more holes: a document added again with fewer readers kept the old ones, and one without readers became public. Both are refused now
- [x] **N39** Keeps prompts in versioned files, with their hash in every trace and run (`test_prompts.py`). Eight prompts, moved without changing one character. Traces, runs and reports name the version and a fingerprint of each
- [x] **N44** Defines service goals with an error budget and alerts on how fast it is used up (`test_service_goals.py`). In the real Prometheus engine, a complete outage raises an alert after 9 minutes, and five days with half of the allowed failures raise none

## Wave 3

- [x] **N04** Combines few human labels with many grades of the judge into one honest interval (prediction-powered inference) (`test_few_labels.py`). In simulations with 50 labels, the interval holds in 95 to 99 % of the runs, and that of the judge alone in 7 % if the judge is lenient. The real result waits for the labels of the owner: [report](../../evals/reports/few-labels.md)
- [x] **N09** Changes questions without changing their meaning (typos, case, word order) and compares what is found (`test_question_stability.py`). One typo replaces 28 % of the passages, but evidence recall stays the same (0.700 instead of 0.698), and so do two typos, capitals and polite words within their uncertainty: [report](../../evals/reports/question-stability-dev.md)
- [x] **N17** Corrects typos with the vocabulary of the documents, and never changes known words or ids (`test_spelling.py`). Built, but off by default (`CORRECT_TYPOS`), because it did not earn its place. It puts 65 % of the single typos right and brings back many of the usual passages, but no gain in evidence is clear. It also does not keep its promise fully: a right word that the documents do not hold can look like a typo, and 11 such words in the questions were changed. It uses only words that the caller may read, and never touches ids
- [x] **N19** Answers questions about an earlier state of the documents ("as of" a date) (`test_document_history.py`). Off by default (`DOCUMENT_HISTORY`). Only `/ingest/cdc` makes versions, because only its `external_id` proves that two texts are the same document. Each date finds its version in all five modes, and 60 old versions change nothing in the results of normal questions. The reader needs the rights for the old and the current version. Erasing a document removes all its versions. The history lies in memory and is gone after a restart, and a search with a date is slower (331 ms instead of 90 ms with 5,000 made-up passages)
- [x] **N21** Removes old tool results from the context of the agent and can fetch them again (`test_agent_context.py`). In a scripted run of ten steps with a limit of 3,000 tokens, the sent messages sum up to 22,000 instead of 36,700 tokens, with the same answer. The saved runs never reach the default limit of 5,000, so it is mainly a protection for long sessions
- [x] **N22** Remembers facts about a user across sessions, with source, expiry date and deletion (`test_user_memory.py`). Off by default. The agent can only keep three kinds of facts with values from a fixed list, and only if a sentence of the user in this question names the value and says that it is for later. 8 of 8 forbidden cases and an order in a web page leave nothing behind. Each fact has a source and ends after 90 or 365 days. Erasing a person removes facts, sessions, conversations and jobs, also if the agent is at work. The audit log keeps who approved what, and pasted text counts as words of the user
- [x] **N23** Notices that the agent goes in circles and stops it (`test_agent_circles.py`). It must answer after two steps in a row that brought nothing new. On the saved runs, this would have saved 9 of 207 calls and lost no evidence. Stopping after one would have lost the first evidence of 4 questions: [report](../../evals/reports/agent-path.md)
- [x] **N25** Continues after a crash without doing an action twice (`test_agent_crash.py`). The program is stopped at each of 38 places while it adds a document, and at 54 while it deletes one. The same approval, sent again, always finishes the work, and the change happened exactly once. The tests also showed that an interrupted erasure could leave a session on the disk that quoted the document. The next start finishes it now. With `AGENT_MCP_URL` one case stays open: a document that somebody erases between the crash and the second approval would be added again
- [x] **N34** Lists all models, data and packages with version, licence and hash in the CycloneDX format (`test_bill_of_materials.py`). 8 models with fixed versions, 7 documents, all packages with their packages, and the containers. The app now loads these versions of its models. The first question to the public database found 55 known weaknesses in 3 packages. After the upgrade one is left, without a repaired version, and the three models compute exactly the same numbers as before
- [x] **N35** Follows where a value comes from, so that text from the web cannot choose the arguments of an action (`test_agent_origin.py`). After the agent has read a web page, a new document may only hold words of the user or of our documents, and only a document that the user named for deletion can be deleted. 8 of 8 attacks are stopped before a person is asked, also with reworded text, and 5 of 5 normal requests pass. The price: the agent cannot save a web page. Orders in our own documents are not covered

## Wave 4

- [x] **N26** Checks the MCP server against the version 2026-07-28 of the protocol (`test_mcp_protocol.py`). [A table](../../docs/MCP_PROTOCOL_2026_07_28.md) goes through all 28 changes: 15 done, 13 not needed, none missing. Tests that send plain HTTP show each one that is done. The check found four weak points, all repaired: a pending confirmation was lost with a restart, the server announced messages that it never sends, its version was empty, and traces ended at its door
- [x] **N38** Notices that two documents state different values and tells the user (`test_disagreement.py`). `DISAGREEMENT_CHECK=true` adds a note with both sentences. It works on `dev` (12 of 23 flags right) but not on new facts (3 of 41), so it is off by default: evals/reports/disagreement-check.md
- [x] **N47** Gives each request a time budget and skips optional steps if it runs out (`test_time_budget.py`). `time_budget_ms` in a question, or `TIME_BUDGET_MS` for all. With a simulated model as slow as the local one, budgets of 2, 5 and 15 s were kept by all 65 answers, and the model wrote 0 %, 14 % and 68 % of them: evals/reports/time-budget-dev.md
- [x] **N49** Turns bad ratings into candidates for test questions that a person accepts or rejects (`test_feedback_candidates.py`). `FEEDBACK_CANDIDATES=true` keeps them, and `scripts/evaluate.py candidates` shows them to a person
- [x] **N50** Checks documents before they enter: near duplicates, broken text, wrong language, empty pages (`test_document_quality.py`). 93 to 100% of the medium and strong planted faults are found, weak ones mostly not, and 5 of 35 clean documents raise a false alarm: evals/reports/document-quality.md
- [ ] **N15** Compares BM25 with a learned sparse model
- [ ] **N16** Compares the reranker with a late-interaction model (ColBERT)
- [ ] **N20** Compares small embedding models on the same questions
- [x] **N37** Checks each sentence against its source with a small model for entailment (`test_sentence_check.py`). `SENTENCE_CHECK=true` adds the sentences without a proof to the trace. On the saved answers with AI labels, 54 % of its flags were right, and it found 5 of 5 bad sentences of a random sample (word rule: 2). With simulated errors: 92 to 100 % found, word rule 0 to 2 %: evals/reports/sentence-check-dev.md
- [ ] **N48** Moves to a new embedding model without a pause, and back

## Wave 5

- [ ] **N05** Asks the agent every question several times and reports `pass^k`, the chance that all k tries succeed
- [ ] **N07** Splits answers into claims and measures claim recall and sensitivity to noise
- [ ] **N08** Adds useless passages and moves the right one, then asks again
- [ ] **N10** Writes new test questions from documents and filters bad ones, marked as synthetic
- [ ] **N11** Checks the judge for preferences: long answers, order, format
- [ ] **N24** Asks a small model first and a larger one only if the small one is unsure
- [ ] **N27** Asks a question back if the question has several meanings
- [ ] **N29** Marks text from documents, so that the model can tell it from instructions (spotlighting)
- [ ] **N40** Says which part of a question the documents do not answer
- [ ] **N43** Measures the time to the first word and the speed after it
