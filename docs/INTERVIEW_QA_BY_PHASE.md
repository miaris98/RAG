# Interview Questions and Answers by Phase

Each section covers one phase of the upgrade. In Phase 1, one step is still open: no person has checked the LLM judge yet. Answers are written to be spoken aloud. The numbers come from [BASELINE.md](BASELINE.md), the linked reports or the linked code. For the wider design, see the [interview guide](INTERVIEW_GUIDE.md).

---

## Phase 0: Baseline and Repairs

### 1. Why can a graceful fallback be dangerous in CI?

**Answer:** "A fallback hides a missing dependency. That can be right in production, but in CI it can mean you test the wrong code. My project had this problem. If LangGraph was not installed, the code quietly used a small StateGraph class that I had written myself. The CI setup did not install LangGraph, so the agent tests there ran against my substitute and not the real library. I removed the substitute, so a missing package now stops the import. I added LangGraph to the CI install step, and I wrote tests that guard both. My rule now is that a fallback must be visible, and CI should fail when an important dependency is missing."

**Evidence:** commit `e892cc3`, [graph.py](../backend/app/agent/graph.py), [test_phase0_baseline_guards.py](../backend/tests/test_phase0_baseline_guards.py), [edd.yml](../.github/workflows/edd.yml)

**Likely follow-up:** *Does CI still use any fallbacks?* Yes. The embedding and reranking packages are not installed there, so CI runs on a hash-based embedder and a word-overlap scorer. It is listed as a known gap, and it means the CI gate tests the pipeline logic, not the quality of the real models.

### 2. Why did the order of the two redaction steps matter?

**Answer:** "The audit log cleans text in two steps. One step replaces managed secrets by exact match. The other uses rules and a model to find personal data. Originally the personal data step ran first. The model could mark only part of a secret and replace that part with a placeholder. The exact match then looked for the full secret, did not find it, and left the rest in the log. I swapped the steps, so the exact match sees the original text. I also added a test with a fake model that always marks half of a secret. The lesson is that when each step changes the text, the step that needs the original text must go first."

**Evidence:** commit `82f1618`, [audit.py](../backend/app/guardrails/audit.py), `test_secret_partly_matched_by_the_pii_model_is_still_fully_redacted` in [test_todo_p4_6_runtime_wiring_and_ops_ui.py](../backend/tests/test_todo_p4_6_runtime_wiring_and_ops_ui.py)

**Likely follow-up:** *What can still leak?* A secret that is not registered and matches no known key format depends on the personal data step to catch it. Also, only the event summary is cleaned, not the metadata, so callers must keep secrets out of metadata.

### 3. What does it tell you when a hash embedder matches a real one on your benchmark?

**Answer:** "It tells me the benchmark is too easy, not that the hash embedder is good. I ran the same six questions with the real models and with the simple substitutes that CI uses. Hit rate at three was perfect in every mode for both. In the two reranking modes, both also had a perfect MRR of one. Dense search alone did show a gap, 0.556 against 0.472, but with six questions one changed rank can move MRR by up to 0.17, so I would not trust that gap either. A benchmark is only useful if a worse system scores worse. I kept this one as a smoke test and built a harder evaluation set in Phase 1."

**Evidence:** [BASELINE.md](BASELINE.md), [benchmark.py](../backend/app/evaluation/benchmark.py), [embeddings.py](../backend/app/retrieval/embeddings.py)

**Likely follow-up:** *How would you make the benchmark harder?* I would use more questions, with wording that differs from the documents and with similar but wrong passages in the corpus. Then I would check that the hash embedder scores clearly worse before trusting any comparison.

### 4. How do two retry layers turn 2 attempts into 4?

**Answer:** "Retries multiply when layers are nested. My answer step wraps the LLM call in a retry helper with a maximum of two attempts. Inside it, the LLM client has its own setting of one retry, which means two tries per call. Two times two is four connection attempts. I found this through a failing test. With no LLM server running, each refused connection took about two seconds on Windows, so the first job needed longer than the three seconds the test allowed. First I made the test wait up to sixty seconds, which only fixed the test. In Phase 2 I fixed the cause: the client's own retries are now zero. By then the same problem had shown up again, because a hanging server could make my agent wait twice as long as its time limit."

**Evidence:** `max_attempts=2` in [nodes.py](../backend/app/agent/nodes.py), `max_retries=0` in [embeddings.py](../backend/app/retrieval/embeddings.py), commit `5b05bfe`, `test_only_one_layer_repeats_a_failed_call` in [test_phase2_agent.py](../backend/tests/test_phase2_agent.py)

**Likely follow-up:** *Why did you keep the outer layer?* It reports to the circuit breaker and records retry counts. With both layers, the breaker counted two failures where four connections were attempted.

### 5. Why measure a baseline before changing anything?

**Answer:** "Without a baseline I cannot tell whether a change helped, did nothing, or broke something. Before the upgrade I ran the tests and the retrieval benchmark and wrote down the setup. That gave me three things. First, three tests were already failing, so I could not blame later work for them. Second, I learned that the benchmark was too easy to measure progress, which is why better evaluation is Phase 1. Third, I got real latency numbers. Reranking took about 318 milliseconds on my laptop, against 12 without it. I also wrote down what I could not measure. Answer quality has no baseline yet, because no LLM was running."

**Evidence:** commit `9229d86`, [BASELINE.md](BASELINE.md)

**Likely follow-up:** *Can you compare the test times in your baseline?* No. The runs were split across different numbers of processes, so the times are not directly comparable. The pass and fail counts are the useful part.

---

## Phase 1: Evals

### 1. How do you label which passages are relevant, so that the labels survive a new chunk size?

**Answer:** "I do not label chunk ids, because they change when the chunking changes. For each question I store exact quotes from the documents that prove the answer. A passage counts as relevant if it contains a whole quote, and this is checked when the evaluation runs. Many facts appear in more than one document, so quotes that prove the same thing share a part number, and finding one of them is enough. A question that compares two versions of a standard has two parts, so it only gets full recall if both are found. A script checks that every quote really exists in the corpus."

**Evidence:** [evals/README.md](../evals/README.md), `score_retrieval` in [scoring.py](../backend/app/evaluation/scoring.py), [test_phase1_eval_dataset.py](../backend/tests/test_phase1_eval_dataset.py)

**Likely follow-up:** *What is the weak point?* A passage that proves the answer with a sentence I did not quote counts as irrelevant. Claude drafted the questions, and two other Claude agents then added 63 missing quotes. So the first labels had gaps, and some may be left. No person has approved the questions yet.

### 2. How can an evaluation give you wrong numbers without any error?

**Answer:** "My own harness did it in several ways, and I found them before I trusted a result. The worst one was about failures. When the language model times out, my pipeline shows copied passages. Those passages often contain the right fact, so a dead model could score as a correct answer. Now a failed call always counts as wrong and is listed in the report. Another one was the text match: the number 60 was found inside 160. And saved results were reused after I had changed the settings file. For each problem I wrote a test that failed first. My lesson is to review the measuring code as strictly as the product, because a wrong number looks just like a right one."

**Evidence:** commits `eeff2ed` and `9f2fcb4`, [experiment.py](../backend/app/evaluation/experiment.py), `test_an_answer_without_the_language_model_never_counts_as_good` in [test_phase1_experiment.py](../backend/tests/test_phase1_experiment.py)

**Likely follow-up:** *Can a good production feature harm an evaluation?* Yes, my circuit breaker did. My laptop's GPU got hot and slow, and two answers took longer than the 45-second limit. The breaker then stopped calling the model for 30 seconds each time, which is right for a live service. But 39 other questions failed without ever reaching the model. Now the breaker is reset before each question, and evaluation runs have a longer time limit, so that heat does not decide the quality scores. I repeated that run instead of using its numbers.

### 3. How do you keep API keys away from AI coding agents?

**Answer:** "I treat a written rule as advice and put real checks behind it. The rules for agents are in one file, AGENTS.md. Then there are four checks that do not depend on the agent. The first three cover Claude Code and its subagents. The settings deny reading secret files. A hook looks at every tool call and blocks it if it touches such a file, and if the hook itself fails, the call is blocked too. Credentials are removed from the environment of the commands that the agent starts. And gitleaks scans each commit once the hook is turned on, and the CI workflow scans the whole history. It is not perfect. An agent that hides a file name inside a script could get past the hook, so I also recommend separate development keys with a spending limit."

**Evidence:** commit `d12725e`, [AGENTS.md](../AGENTS.md), [guard_secrets.py](../.claude/hooks/guard_secrets.py), [test_phase1_secret_guard.py](../backend/tests/test_phase1_secret_guard.py)

**Likely follow-up:** *What do you do if a key was committed?* Revoke it first. Deleting it in a new commit does not help, because it stays in the history and may have been copied already.

### 4. How do you prove that a change to a RAG system helped?

**Answer:** "I compare both versions on the same questions and look at the difference for each question, with a 95 percent bootstrap interval. If the interval includes zero, I do not claim an improvement. For example, my pipeline found the evidence for 81 percent of the questions, but the relevance threshold let it through to the model for only 69 percent. So I lowered the threshold. Evidence now reached the model for 77 percent, and that gain was clear, between 2 and 17 points. But correct answers only went from 54 to 59 percent, with an interval from minus 11 to plus 19, so that is not proof of anything. And the system refused less often when it should have, 59 instead of 71 percent, which is also not certain. I kept the old threshold. A better retrieval number is not the goal, better answers are."

**Evidence:** [low-threshold-vs-baseline-dev.md](../evals/reports/low-threshold-vs-baseline-dev.md), [report.py](../backend/app/evaluation/report.py)

**Likely follow-up:** *Why did you not run it on the held-out test set?* The test set is there to confirm a decision to change something, and there was nothing to confirm. Each look at it makes it a bit less independent, so I saved it for the next real candidate.

### 5. How far can you trust an LLM as a judge?

**Answer:** "Only as far as I have checked it against a person. My judge is a different model family from the one that writes the answers, and it has narrow labels: correct, wrong or refused, and supported or unsupported. I built a small tool that shows a person 50 answers without the judge's grades and then calculates Cohen's kappa, which is agreement beyond chance. Until that is done, my reports say that the judge's scores are provisional. I also learned that small technical details matter. When I cut the judge's explanation short to save time, the same answer changed from supported to unsupported. So the judge now writes its full reason before it gives the label."

**Evidence:** [llm_judge.py](../backend/app/evaluation/llm_judge.py), [labelling.py](../backend/app/evaluation/labelling.py), commit `ce6499c`

**Likely follow-up:** *Do you have any other sign that the judge is reasonable?* Two weak ones. It got 15 of 16 labels right on answers that I made up for a test, and for the baseline it agreed with a simple text match of the key facts in 40 of 47 answers. For 2 of 130 answers it gave no usable grade. None of this replaces a check by a person.

---

## Phase 2: LangGraph Agent

### 1. When is an agent better than a fixed pipeline?

**Answer:** "I measured it for each type of question, with the same model and the same search. The agent was clearly better at two types. For questions that need several documents, 7 of 15 answers held every key fact, and the pipeline had none, because it searches only once with the whole question. For live data, the agent was right 8 times out of 8 and the pipeline once, because the pipeline decides with fixed words when to look into the database. For the other types I found no clear difference. The price is about six times as many tokens on document questions, and three model calls instead of one. Both refuse equally often when they should. So the pipeline stays the default, and a next step could be to send only these two types to the agent."

**Evidence:** [Phase 2 results](BASELINE.md#phase-2-agent-compared-with-the-pipeline), [document questions](../evals/reports/agent-vs-baseline-dev.md), [tool questions](../evals/reports/agent-vs-baseline-tools.md)

**Likely follow-up:** *How sure are you?* For these two types, the judge and a strict text match agree, and the intervals exclude zero. But Claude wrote the questions, no person has checked the judge yet, and I improved the agent with the same questions. The held-out test set is still unused.

### 2. How do you stop a language model from giving itself more rights?

**Answer:** "I assume that the model can be tricked, because it reads documents that other people wrote. So the rights are not in its reach at all. The server reads the user's name and roles from a signed token and passes them next to the graph, as run-time context. They are in no prompt and no tool argument, and a tool call with an extra argument such as user_roles is rejected. When a saved session continues, the roles are checked again, so somebody who lost a role cannot reopen what it showed. One risk was less obvious. The agent can read restricted documents and also search the web, so a planted instruction could make it send a secret out as a search query. Now web search is closed for the rest of the session as soon as the agent has read a document that is not public."

**Evidence:** [tools.py](../backend/app/agent/tools.py), `test_the_model_cannot_choose_its_roles` and `test_the_web_is_closed_after_a_restricted_document_was_read` in [test_phase2_agent.py](../backend/tests/test_phase2_agent.py)

**Likely follow-up:** *Is it safe now?* The agent is, but the token is not. My demo endpoint `/security/token` still signs any role for anybody. A real system needs a login in front of it.

### 3. How does a human approval work in LangGraph, and what can go wrong?

**Answer:** "Before a tool adds or deletes a document, the graph calls interrupt. LangGraph saves the state in SQLite and returns the exact action to the person. When the person decides, I resume the same thread with yes or no. It also works after a restart. There are three traps. First, on resume the node runs again from its first line, not from the interrupt. So nothing before the interrupt may change anything. Second, the approval must belong to exactly the action that was shown, so I check the id of the tool call, and only one change can be approved at a time. Third, two quick clicks must not run the action twice, so approvals are handled one after another."

**Evidence:** `ask_person` and `answer_approval` in [tool_agent.py](../backend/app/agent/tool_agent.py), `test_a_deletion_waits_for_a_person_also_across_a_restart`, `test_two_changes_at_once_are_not_approved_together`

**Likely follow-up:** *What happens to the saved sessions when a document is erased?* They may quote it, so they must go too. I store which session read which document, and erasure deletes those sessions. Sessions that nobody used for 30 days are deleted as well.

### 4. Which limits does an agent need?

**Answer:** "Steps, time and tokens, because each one fails in a different way. A step limit stops loops, a time limit protects the user from a slow server, and a token limit controls the cost. On the last step, my agent gets no tools and is told to answer with what it has. The time that a person needs for an approval does not count. I also learned to check that a limit really works. I had limited the length of a reply, but the LangChain client renames that option, and Ollama ignores the new name without an error. The model wrote 400 tokens instead of 20. And when a prompt is longer than the context, Ollama cuts off its start, which is where my safety rules are. So the agent now compares the reported token count with the length of the prompt, and stops if they do not fit."

**Evidence:** `call_model` in [tool_agent.py](../backend/app/agent/tool_agent.py), `test_the_reply_limit_has_the_name_that_ollama_knows`, `test_a_prompt_that_the_server_cut_is_not_trusted`

**Likely follow-up:** *Why not only LangGraph's `recursion_limit`?* It counts graph steps, and it ends the run with an exception instead of an answer. I set it too, but only as a safety net.

### 5. How do you evaluate an agent, and not only its answers?

**Answer:** "I also check how it got there: did it use every tool that the question needs, did it use others, how many model calls and tokens did it take, and did it stop at a limit. The pipeline is scored in the same way. The hard part is a fair comparison. My first version was wrong twice. The judge saw a database result such as 41.5 without the query that belongs to it, so it called right answers unsupported. After the fix, the supported share for tool questions went from 46 to 65 percent. In the other direction, the pipeline adds the whole table to its answer, so a wrong sentence still contained the right fact. I found both by reading single answers. Speed needed care too: my laptop slows down when it is hot, so both systems now answer the same question one after the other, and they take turns in starting."

**Evidence:** `results_with_queries` and `measure_speed` in [experiment.py](../backend/app/evaluation/experiment.py), [test_phase2_agent_evals.py](../backend/tests/test_phase2_agent_evals.py), [speed report](../evals/reports/agent-speed-dev.md)

**Likely follow-up:** *Which system is faster?* There is no clear difference on my laptop: 7.4 seconds for the pipeline and 8.8 for the agent, on 16 questions. The agent reads six times as many tokens, but both write about the same amount, and writing is the slow part. With a paid API, the extra tokens would cost money.
