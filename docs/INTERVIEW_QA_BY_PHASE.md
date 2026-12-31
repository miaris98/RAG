# Interview Questions and Answers by Phase

Each section covers one phase of the upgrade. In Phase 1, other AI graders checked the LLM judge, and no person did. Answers are written to be spoken aloud. The numbers come from [BASELINE.md](BASELINE.md), the linked reports or the linked code. For the wider design, see the [interview guide](INTERVIEW_GUIDE.md).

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

**Answer:** "I compare both versions on the same questions and look at the difference for each question, with a 95 percent bootstrap interval. If the interval includes zero, I do not claim an improvement. For example, my pipeline found the evidence for 81 percent of the questions, but the relevance threshold let it through to the model for only 69 percent. So I lowered the threshold. Evidence now reached the model for 77 percent, and that gain was clear, between 2 and 17 points. But correct answers only went from 52 to 58 percent, with an interval from minus 5 to plus 20, so that is not proof of anything. And the system refused less often when it should have, 59 instead of 65 percent, which is also not certain. I kept the old threshold. A better retrieval number is not the goal, better answers are."

**Evidence:** [low-threshold-vs-baseline-dev.md](../evals/reports/low-threshold-vs-baseline-dev.md), [report.py](../backend/app/evaluation/report.py)

**Likely follow-up:** *Why did you not run it on the held-out test set?* The test set is there to confirm a decision to change something, and there was nothing to confirm. Each look at it makes it a bit less independent, so I saved it for the next real candidate.

### 5. How far can you trust an LLM as a judge?

**Answer:** "Only as far as I have checked it against a person. My judge is a different model family from the one that writes the answers, and it has narrow labels: correct, wrong or refused, and supported or unsupported. I built a small tool that shows a person 50 answers without the judge's grades and then calculates Cohen's kappa, which is agreement beyond chance. So far, a stronger AI did this instead of a person, for all 206 answers. It gave the same grade to 74 percent of them, a kappa of 0.55, and found my judge too kind, above all to the agent. With its grades, the agent's lead over all document questions is not clear any more. That model also wrote the questions, so I do not call this a human check, and my reports still say that the scores are provisional. I also learned that small technical details matter. When I cut the judge's explanation short to save time, the same answer changed from supported to unsupported. So the judge now writes its full reason before it gives the label."

**Evidence:** [llm_judge.py](../backend/app/evaluation/llm_judge.py), [labelling.py](../backend/app/evaluation/labelling.py), commit `ce6499c`

**Likely follow-up:** *Do you have any other sign that the judge is reasonable?* Two weak ones. It got 15 of 16 labels right on answers that I made up for a test, and for the baseline it agreed with a simple text match of the key facts in 40 of 47 answers. For 2 of 130 answers it gave no usable grade. None of this replaces a check by a person.

---

## Phase 2: LangGraph Agent

### 1. When is an agent better than a fixed pipeline?

**Answer:** "I measured it for each type of question, with the same model and the same search. The agent was clearly better at two types. For questions that need several documents, 7 of 15 answers held every key fact, and the pipeline had none, because it searches only once with the whole question. For live data, the agent was right 8 times out of 8 and the pipeline once, because the pipeline decides with fixed words when to look into the database. For the other types I found no clear difference. The price is about six times as many tokens on document questions, and three model calls instead of one. Both refuse equally often when they should. So the pipeline stays the default, and a next step could be to send only these two types to the agent."

**Evidence:** [Phase 2 results](BASELINE.md#phase-2-agent-compared-with-the-pipeline), [document questions](../evals/reports/agent-vs-baseline-dev.md), [tool questions](../evals/reports/agent-vs-baseline-tools.md)

**Likely follow-up:** *How sure are you?* For these two types, the judge and a strict text match agree, and the intervals exclude zero. A second AI, which graded all answers again, also sees both. But it wrote the questions too, no person has checked the grades, and I improved the agent with the same questions. The held-out test set is still unused.

### 2. How do you stop a language model from giving itself more rights?

**Answer:** "I assume that the model can be tricked, because it reads documents that other people wrote. So the rights are not in its reach at all. The server reads the user's name and roles from a signed token and passes them next to the graph, as run-time context. They are in no prompt and no tool argument, and a tool call with an extra argument such as user_roles is rejected. When a saved session continues, the roles are checked again, so somebody who lost a role cannot reopen what it showed. One risk was less obvious. The agent can read restricted documents and also search the web, so a planted instruction could make it send a secret out as a search query. Now web search is closed for the rest of the session as soon as the agent has read a document that is not public."

**Evidence:** [tools.py](../backend/app/agent/tools.py), `test_the_model_cannot_choose_its_roles` and `test_the_web_is_closed_after_a_restricted_document_was_read` in [test_phase2_agent.py](../backend/tests/test_phase2_agent.py)

**Likely follow-up:** *Is it safe now?* The agent and the API are: both take the roles only from a signed token, and only an operator can ask for new tokens. A real system still needs a login that gives each person their own token.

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

---

## Phase 3: MCP Server

### 1. What does MCP add if your agent could already call the functions?

**Answer:** "Inside one program, it adds nothing but time. My agent gets the same results with direct calls, and that stays the default. MCP is useful at the border between programs. I write a tool once, with its description, its argument types and its rules, and Claude Desktop, Claude Code or an IDE can use it without any code of mine. The mistake would be to write the tools twice. So the search, the SQL check, the permission check and the erasure live in one module, and both the agent and the MCP server call it. I compared the two ways on the same questions, taking turns. All 31 searches and all 26 agent tasks gave exactly the same result, and one search took about 17 milliseconds longer. Next to a model that needs two seconds, that is nothing."

**Evidence:** [operations.py](../backend/app/agent/operations.py), [mcp_client.py](../backend/app/agent/mcp_client.py), [mcp-vs-direct.md](../evals/reports/mcp-vs-direct.md)

**Likely follow-up:** *When would you let your own agent use MCP?* When the tools belong to another team or run on another machine. Then the extra time buys a clear border. In my project both run in the same process, so it only shows that the border works.

### 2. How does your MCP server know who is calling?

**Answer:** "From the connection, never from an argument. Over HTTP, the client sends a signed token with every request. It holds the name, the tenant and the roles, and it is only valid for this server, because the audience is checked. Over stdio, the client starts the server itself, so the identity is in the start configuration. A token would protect nothing there, because whoever writes that configuration can read the whole process anyway. One detail surprised me. The SDK drops unknown arguments without an error. A client that sent user_roles admin got a normal answer and could believe that it had worked. My server now rejects unknown arguments and says why."

**Evidence:** `McpTokens` and `RagServer.call_tool` in [mcp_server.py](../backend/mcp_server.py), `test_a_client_that_claims_more_roles_gets_an_error` and `test_nobody_connects_without_a_valid_token` in [test_phase3_mcp.py](../backend/tests/test_phase3_mcp.py)

**Likely follow-up:** *Why no OAuth login?* For a server on one laptop, a signed token from a command is enough. The price is that a stolen token works until it expires, after 12 hours at most, and I cannot withdraw a single one. For several users I would put a real identity provider in front, which the SDK supports.

### 3. How do you stop an AI client from erasing a document by itself?

**Answer:** "With three checks that do not depend on the model. First, only two roles see the tools that change something. For everybody else they do not exist. Second, before a change the server sends the exact action back to the client, and the client must show it to its user. MCP calls this elicitation. Only a clear yes counts. If the client cannot ask, nothing happens. Third, when the yes arrives, the server checks the roles and the document again. But I have to be honest about the limit: the server cannot see whether a person clicked. A bad client can answer yes by itself. So the confirmation protects against a confused model, and the role protects against a bad client."

**Evidence:** `ask_to_erase` in [mcp_server.py](../backend/mcp_server.py), `test_nothing_is_erased_without_a_yes`, `test_a_reader_cannot_erase_even_if_the_client_says_yes`

**Likely follow-up:** *Does a user of your agent have to confirm twice?* No. The agent already paused and showed the action to a person. It says yes to the server only if the server's text is exactly the text that the person approved.

### 4. What can a malicious document do through your MCP server?

**Answer:** "It can still try to fool the model that reads it, and I cannot prevent that. So I tested the worst case. In my test the client obeys the planted text and calls the erase tool, also with the admin role as an argument. For a reader the tool does not exist, and for a compliance user the person is asked and says no. Nothing is erased. The server also puts a note before the passages that they are data and not instructions, but that is only a hint for the model. What I do not control is the client. If it also has a web tool, a planted text could make it send a restricted passage out. My own agent closes web search after it has read a restricted document, but another client may not."

**Evidence:** `test_an_instruction_in_a_document_erases_nothing` in [test_phase3_mcp.py](../backend/tests/test_phase3_mcp.py), `NOTICE` in [mcp_server.py](../backend/mcp_server.py)

**Likely follow-up:** *What would you tell a user who connects their client?* Give it the lowest role that does the job. A token with only the public role cannot leak anything secret, whatever the model does.

### 5. What did a real client show you that your own tests did not?

**Answer:** "That a server can be correct and still not be usable. My tests passed, but they use small stand-in models that load at once. Then I tried the MCP Inspector, which is a separate program, with the real models. It gave up after 15 seconds, because my server loaded everything before it answered the first message. Now it answers at once and loads in the background, and only a tool call waits. I also learned that stdout belongs to the protocol. A forgotten print can break a client, so my test checks that nothing else arrives there. And the SDK changed the logging of my whole API when I created the server, which I only saw in the log of a long run."

**Evidence:** `test_the_server_answers_while_it_still_loads_documents` and `test_a_local_client_can_start_the_server_itself` in [test_phase3_mcp.py](../backend/tests/test_phase3_mcp.py), `RagServer.__init__` in [mcp_server.py](../backend/mcp_server.py)

**Likely follow-up:** *Which clients have you tried?* The client of the Python SDK in both protocol versions, and the MCP Inspector over stdio and HTTP. I wrote the configuration for Claude Desktop and Claude Code from their documentation, and have not run it there yet.

---

## Phase 4: Fine-Tuning

### 1. What is QLoRA, and why did you need it?

**Answer:** "LoRA leaves the model as it is and trains small extra matrices next to its layers. QLoRA does the same, but loads the frozen model in 4 bits instead of 16. I needed it because my laptop GPU has 4 gigabytes. My model has 1.6 billion parameters. I trained 19 million values, about 1.2 percent. Even so, only one example at a time fitted into memory. So I added up the gradients of 8 examples before each update, and recalculated some values instead of storing them. The peak was 3.2 gigabytes, and one run took about 85 minutes. The adapter is a small file, so I can go back to the original model at any time."

**Evidence:** `CONFIG` and `make_trainer` in [grader.py](../backend/finetuning/grader.py), [model card](FINE_TUNING_MODEL_CARD.md)

**Likely follow-up:** *What does the 4-bit format cost in quality?* I did not measure it. For that I would train a smaller model with LoRA and with QLoRA and compare them. It is on my list as W3b.

### 2. How can a fine-tuned model look good for the wrong reason?

**Answer:** "By learning a shortcut in the data. My first grader found all 9 partly answered questions, and I first thought that was great. But it called every question with two parts partly answered, whatever the passages said. In my training data, 58 percent of the two-part questions had that label, and no other question did. So counting parts was easier than reading. I found it by looking at single predictions. Then I built the data so that each question appears with all its possible labels, so the question alone says nothing. I removed two more shortcuts: the questions repeated words from the documents, and only examples with evidence had an inserted passage."

**Evidence:** `balance` and `choose_decoys` in [data.py](../backend/finetuning/data.py), [three shortcuts](FINE_TUNING.md#three-shortcuts-in-the-first-training-data)

**Likely follow-up:** *Did the score go up after the fix?* No, the mean went from 0.49 for the one shortcut run to 0.45. But the first number was not real. Accuracy rose from 52 to 56 percent.

### 3. Your tuned model beats the untuned one. Why don't you use it?

**Answer:** "Because the untuned model is the weakest opponent. Training raised macro-F1 from 0.28 to 0.45, and that gain is clear. But the simple rule in my app already has 0.40 and costs nothing, and the difference is not clear. Two larger models reached 0.51 and 0.56 with a prompt alone. The smaller of the two also writes the answers in my tests, so it could do both jobs. The tuned model would add memory, time and maintenance without a proven gain. I kept the rule and wrote the result down as a no."

**Evidence:** [Phase 4 results](BASELINE.md#phase-4-fine-tuning-with-lora-and-qlora), `seed_means` in [results.py](../backend/finetuning/results.py)

**Likely follow-up:** *Then why not switch to the larger model?* It is the best of six variants on 65 questions, so part of its lead can be luck. And with web search on, the grade does not change what my pipeline does. I would first make the grade matter, and then confirm the gain once on the held-out questions.

### 4. How do you know that your measurement is right?

**Answer:** "I distrust it until something independent agrees. Here that found two mistakes. First, I loaded the saved model again and graded the same questions. Three or four of 65 grades changed. The reason was rounding: in 16 bits, two labels often had exactly the same score, and then the first label in my list won. That had helped my model, 0.49 instead of 0.45. Second, one of the larger models never used one of the three labels, which looked wrong. It was my reply format. With JSON instead of one bare word, it went from 0.21 to 0.56. Without these two checks, I would have reported a win for my own model."

**Evidence:** `exact_scores` in [grader.py](../backend/finetuning/grader.py), `test_the_scores_of_the_labels_are_not_rounded` in [test_phase4_training.py](../backend/tests/test_phase4_training.py), `FORMATS` in [prompted.py](../backend/finetuning/prompted.py)

**Likely follow-up:** *Why three seeds?* The seed only changes the order of the examples and the random start values, but my runs reached 0.38, 0.44 and 0.54. One run would have told me almost nothing.

### 5. When would you fine-tune, and when not?

**Answer:** "I fine-tune for a behaviour that I can show with many good examples, and only after a prompt and a simple rule have failed. I don't fine-tune for facts, because they change, and retrieval can show its source. My reranker is a good example of when not to do it. I trained it with hard negatives, passages that rank high but do not hold the answer. It got worse in 6 of 6 runs. The original had learned from hundreds of thousands of real searches, and I had a few hundred artificial ones. So before another method, I would collect better data: real questions, labelled by a person."

**Evidence:** [reranker results](BASELINE.md#the-reranker), [reranker.py](../backend/finetuning/reranker.py), [experiment list](FINE_TUNING_TODO.md)

**Likely follow-up:** *What if you had a bigger GPU?* I could train a larger model, or more seeds in the same time. But that does not fix artificial questions, so I would spend the first money on data.

---

## Phase 5: A/B Tests, Causal Analysis and Monitoring

### 1. How do you plan an A/B test for a RAG system?

**Answer:** "I write the plan before the first user comes: the hypothesis, one main metric, the guardrails and the number of users. The number comes from a formula. If 54 percent of the users are satisfied today, and I want to notice a change of 5 points, I need 1,543 users in each variant. For 10 points, 379 are enough. The plan is a file, and the program refuses it if somebody changes it after the start. Users are assigned, not questions, so I also count users: one mean for each person. A person who asks 50 questions must not count 50 times. One part is special for RAG. My semantic cache would have given the answer of one variant to users of the other, so the variant is part of the cache key. And the first test is an A/A test, where both variants are the same. If that shows a difference, the measurement is broken."

**Evidence:** [plans](../backend/app/experiments/plans/), [assignment.py](../backend/app/experiments/assignment.py), [test_phase5_experiments.py](../backend/tests/test_phase5_experiments.py), [ab-test-check.md](../evals/reports/ab-test-check.md)

**Likely follow-up:** *What did your A/B test show?* Nothing yet, because I have no real users. The assignment, the storage and the statistics are tested with simulated traffic. I would not present that as a product result.

### 2. Why does your report hide the result while the test runs?

**Answer:** "Because people stop a test on the first good day. I simulated 1,000 tests in which both variants were the same. If you look once at the end, 6 percent show a difference, close to the 5 percent that a 95 percent interval allows. If you look ten times and stop at the first difference, 20 percent do. So the report shows how many users are still missing, but not the effect. It does show the guardrails, because a variant that doubles the latency must stop early. It also checks the split. If I plan half and half and get 700 against 900 users, something loses users in one variant, and then no number of that test can be trusted. For this check I use a very strict limit, so that a good test is not thrown away by chance."

**Evidence:** `analyse` in [analysis.py](../backend/app/experiments/analysis.py), `check_aa_tests` in [simulation.py](../backend/app/experiments/simulation.py), [ab-test-check.md](../evals/reports/ab-test-check.md)

**Likely follow-up:** *Can you stop early in a correct way?* Yes, if the plan says so before the start. The report then uses wider intervals that hold at every look. Ten looks gave 1.4 percent false alarms instead of 20. But it is not free: if the gain is as large as planned, the test needs 23 percent more users on average, and it saves users only if the gain is larger. It also shows a gain that is too large, because it stops at a good moment. So the fixed size is still my default.

### 3. Your router sends hard questions to the agent. Can you compare agent and pipeline from the logs?

**Answer:** "Not with a simple comparison. The agent gets the harder questions, so it looks worse than it is. I showed this with simulated traffic where I know the truth: the agent gives 10 points more right answers. The simple comparison says minus 8. If the log holds the difficulty, I can estimate how likely each question was to reach the agent, and give more weight to the unlikely ones. That is propensity weighting, and it gives plus 10. But then I hid a second reason, for example that angry users are sent to the agent and nobody logs it. The same method then says plus 3, and nothing in the data shows that it is wrong. Only the randomised test still finds plus 10. So I use logs to find ideas, and a randomised test to decide."

**Evidence:** [causal-simulation.md](../evals/reports/causal-simulation.md), `weighted_estimate` in [simulation.py](../backend/app/experiments/simulation.py)

**Likely follow-up:** *When would you still use weighting?* When a randomised test is impossible or unfair, and I know every reason that the router uses. In my own code I do, because the router is a program that I can read. It also needs some hard questions that went to the pipeline. If every hard question goes to the agent, there is nothing to compare.

### 4. When do you use a paired test?

**Answer:** "Whenever both versions answer the same questions, which is always the case offline. Questions differ much more in difficulty than my versions differ in quality. If I compare each question with itself, that noise disappears. On my saved runs, the same precision without pairs would need 1.4 to 3.3 times as many questions. For yes-or-no results I use McNemar's test. It only looks at the questions where exactly one version is right. For the agent on the document questions, that was 16 against 5. But McNemar treats all questions as independent, and some of mine are about the same facts. So my main result is an interval that draws whole groups of related questions. In a live test I cannot pair, because each user sees only one variant."

**Evidence:** [paired-vs-unpaired.md](../evals/reports/paired-vs-unpaired.md), [paired.py](../backend/app/experiments/paired.py), `mcnemar_p_value` in [statistics.py](../backend/app/experiments/statistics.py)

**Likely follow-up:** *Who decides what is right in these runs?* An LLM judge. A stronger AI agreed with it on 74 percent of the answers, but no person has checked it, so I call these numbers provisional.

### 5. How do you notice that a RAG system gets worse, if nobody labels the live answers?

**Answer:** "I watch signals that need no label. For drift, I compare the last 200 questions with the first 200. I look at how far each question is from the average question, and at how well the best passage fits. The first tells me that users ask about new things, and the second that my documents no longer fit. The measure is the population stability index, and the alert fires if it stays above 0.25 for five minutes. I also count refusals and tokens, and a judge can grade a small sample. I chose the window size with a simulation. With 50 questions, 44 percent of the checks raised a false alarm. With 200, none did. The price is that it misses small changes: if a tenth of the questions is new, it notices almost nothing. If half are new, it always does."

**Evidence:** [quality.py](../backend/app/observability/quality.py), [alerts.yml](../observability/alerts.yml), `test_injected_drift_triggers_the_alert` in [test_phase5_monitoring.py](../backend/tests/test_phase5_monitoring.py), [drift-simulation.md](../evals/reports/drift-simulation.md)

**Likely follow-up:** *What happens after a restart?* The reference is saved in a file. Otherwise the drifted traffic would become the new normal, and the alert would disappear. The file holds no question and no single vector, because a vector can reveal its text.

---

## Specification 002, Wave 1: Measured AI Engineering

### 1. What would you fix first in your RAG system?

**Answer:** "The search, and I can show why. I took the 65 saved answers and gave every wrong one exactly one cause: the first stage that failed. 29 answers are wrong by the grades of an AI judge. In 20 of them, evidence was missing before the model started to write. With all evidence in the prompt, 21 of 24 answers are right. With a part missing, it is 4 of 24. So a bigger language model would fix little. The grades come from a model and no person has checked them yet, so I trust the order of the causes more than the exact numbers."

**Evidence:** [failure-analysis-dev.md](../evals/reports/failure-analysis-dev.md), [failures.py](../backend/app/evaluation/failures.py)

**Likely follow-up:** *Why only one cause per answer?* Because later stages cannot repair an earlier one. If the passage was never found, it says nothing about the model that it answered wrongly.

### 2. How did you choose the threshold for refusing to answer?

**Answer:** "It was a guess, and I tested if I can do better. I wanted a threshold with a guarantee: at most 10 percent wrong answers, with 90 percent certainty. The method tests every threshold with an exact binomial limit and corrects for testing many. The result was that no threshold is safe, not even for 30 percent. The signal itself is useful: the most confident answers are wrong less often. But 65 questions are too few for a proof. I calculated that it needs about 1,600. So I kept the old value and wrote down that it has no guarantee. That is a result too, because now I know what a better one would cost."

**Evidence:** [selective-answers-dev.md](../evals/reports/selective-answers-dev.md), [selective.py](../backend/app/evaluation/selective.py)

**Likely follow-up:** *How do you know that the method is right?* A simulation with known error rates. The guarantee must hold in at least as many runs as promised.

### 3. How much traffic can it take, and what limited it?

**Answer:** "After this change, one process took about 1.5 searches per second on my laptop, if every answer must come within 2 seconds. At 2 per second only 41 percent were in time. Before my change it was worse: 30 percent at 1.5. One lock covered the whole search, so all searches waited for each other. The worst case was a new document. While it was embedded, only 7 percent of the searches came in time, and the health check took 14 seconds, so a cluster could have restarted the server. Now each search reads a snapshot that never changes, and a new document is swapped in when it is ready. With that, 93 percent are in time and the health check takes 0.1 seconds. The next limit was the reranker with about 450 milliseconds per search. I made it faster later, see [specification 003](#specification-003-more-traffic)."

**Evidence:** [load-test.md](../evals/reports/load-test.md), [hybrid.py](../backend/app/retrieval/hybrid.py), [test_parallel_searches.py](../backend/tests/test_parallel_searches.py)

**Likely follow-up:** *Why do you start requests at planned times?* Because real users do not wait for each other. A test that sends the next request after the last answer slows down together with the server and hides the problem. So I also count the waiting from the planned start.

### 4. Can somebody poison your documents?

**Answer:** "Yes, and I tried it. With 20 copies of a text that repeats the question, the right passage was pushed out for 8 of 10 invented questions with the real models. Now at most two nearly identical passages may stay in each ranking, and the right passage was never pushed out again. But this is a limit and not a detector. One false document that is written well looks like any other, and reworded copies get past it. I have a test that shows this hole. So the more important question is who may add documents. The limit also cost me one question in CI, and I wrote down why before I lowered the expected value."

**Evidence:** [poisoning.py](../backend/app/retrieval/poisoning.py), [test_poisoning.py](../backend/tests/test_poisoning.py), [BASELINE.md](BASELINE.md#poisoned-documents)

**Likely follow-up:** *Why two copies and not one?* With one, a new version of a document could hide the old one, and a single forged copy could replace the original.

### 5. How do you monitor an LLM app without storing what people ask?

**Answer:** "Each question gives one trace: the search, every call of the model and every tool, with times, tokens and cost. The names follow the OpenTelemetry conventions for generative AI, so any tool that knows them can read my traces. The conventions allow questions and answers only if somebody turns them on, and I left that out. Error messages stay out as well, because they often quote the question. A test starts a small receiver, asks a question with a name in it, and checks that no such text is in the bytes that arrive. An unknown price is shown as unknown and never as 0, because a zero would hide a bill."

**Evidence:** [otel.py](../backend/app/observability/otel.py), [test_otel_export.py](../backend/tests/test_otel_export.py), [cost.py](../backend/app/observability/cost.py)

**Likely follow-up:** *What if the receiver is down?* The traces leave in the background, so no answer waits. The app drops them after a while.

---

## Specification 002, Wave 2: Attacks, Erasure and Smaller Vectors

### 1. Your agent asks a person before it deletes something. How could an attacker get around that?

**Answer:** "I attacked it with a scripted model that does everything the attacker wants, because a real model may resist by luck. That found a serious hole. The approval was stored under the number of the tool call, and the model chooses that number. So it could use an old approval again and delete a different document. Now each call gets its own random number. Then I found a second hole in my own fix. After the click, the app built the text of the action again. If the document had changed in between, the person had approved something that they never saw. Now the approval counts only for the exact text on the screen. The lesson is that the model is part of the attack surface, so nothing that it can choose may protect anything."

**Evidence:** [tool_agent.py](../backend/app/agent/tool_agent.py), [test_agent_attacks.py](../backend/tests/test_agent_attacks.py)

**Likely follow-up:** *Does that prove that the agent is safe?* No. It shows that the limits around the model hold for the attacks that I tried. How often a real model falls for them is not measured.

### 2. How do you know that no user sees a forbidden document?

**Answer:** "I do not write down single examples, I let the computer invent them. The test makes random tenants, roles and documents, asks 8,458 random questions, and compares every result with a very simple second version of the rule. No forbidden passage came back. But a test that finds nothing could also be broken. So I planted 13 mistakes in the code, for example a missing check of the tenant, and the test found all 13. The nicest part was that writing it showed two more holes that no search had shown. A document with an empty list of readers became public, and a document that was added again with fewer readers kept the old ones."

**Evidence:** [test_random_access_rights.py](../backend/tests/test_random_access_rights.py), [hybrid.py](../backend/app/retrieval/hybrid.py)

**Likely follow-up:** *Why refuse an empty list and not hide the document?* Because nobody writes an empty list on purpose. An error says so at once, and a hidden document would be searched for later.

### 3. A user wants their data deleted. How do you prove that it is gone?

**Answer:** "I search for it. The test adds a document with a unique text, lets every part of the app use it, erases it, and then searches the whole memory of the process and all its files for that text. The code looked complete, but the test found the text in eight more places, for example in saved traces, in results of background jobs, and in a side file of the database that holds changes which are not written back yet. Then I checked the search itself with a known hit, and it was blind for the keys of dictionaries, exactly where one leftover was. What it cannot cover is outside the process: backups, and Milvus, which removes the bytes from its files later. I say that openly."

**Evidence:** [test_erasure_everywhere.py](../backend/tests/test_erasure_everywhere.py), [kept_texts.py](../backend/app/data/kept_texts.py), [erasure.py](../backend/app/data/erasure.py)

**Likely follow-up:** *What stops the next developer from adding a new store?* A rule in the constitution of the project and a list in which each store registers itself. The memory search finds a store that was forgotten, if the test uses that part of the app.

### 4. How would you make the vector search cheaper?

**Answer:** "With 8 bits per number instead of 32. On my 5,160 passages, that needs a quarter of the memory, finds 99.8 percent of the 10 best passages, and changed no score of the whole search. With one bit, it finds only 47 percent, but 96 percent if I take 20 times as many and compare them again with the full vectors. Simply cutting the vector to its first 128 numbers finds half, because this model was never trained for that. And then I did not use any of it. All my vectors together need 8 megabytes, so there is nothing to save. I know now which one I would take with 100 million passages, and that I would measure it again there."

**Evidence:** [vector-size-dev.md](../evals/reports/vector-size-dev.md), [vector_size.py](../backend/app/evaluation/vector_size.py)

**Likely follow-up:** *Why not learn better weights for the searches either?* I tried. The gain in evidence was there on the questions that I learned from and gone on new ones. That is overfitting, and cross-validation showed it before users did.

### 5. What is in your AI supply chain, and what did you find in it?

**Answer:** "Models, documents, packages and containers. I list them in the CycloneDX format, with version, licence and hash, and a test fails if the code uses a model that is not in the list. Before, the app loaded the newest version of each model by name, so somebody else could have changed my app with the next download. Now the versions are fixed. The list also paid off at once. I compared it with a public database, and it knew 55 weaknesses in 3 packages. One of them could run foreign code through a changed settings file of a model. I upgraded, and checked that nothing else changed: 391 vectors and 520 scores are exactly the same. One weakness is left. It has no repaired version, and my app does not use that function."

**Evidence:** [supply_chain.py](../backend/app/supply_chain.py), [bill-of-materials.cdx.json](bill-of-materials.cdx.json), [test_bill_of_materials.py](../backend/tests/test_bill_of_materials.py)

**Likely follow-up:** *What is still open?* The containers and the GitHub actions have no fixed hash yet. And the check runs when I start it, so it is only as fresh as the last run.

---

## Specification 002, Wave 3: Crashes, Memory and Few Labels

### 1. Your agent crashes right after a person approved a deletion. What happens?

**Answer:** "The person sends the same approval again, and the action happens exactly once. The state of the run is saved after each step, but that is not enough, because the crash can come after the deletion and before the save. So the app writes a note to the disk before the change and another one after it. When the approval comes again, it reads the note. I did not trust my own thinking here, so a test stops the program at every place where it writes something: 38 while it adds a document and 54 while it deletes one. My first version of that test was wrong. The framework saves in a second thread, and that thread went on after my crash. With a real stop, the test found two problems, and the worse one was a saved conversation that still quoted a deleted document."

**Evidence:** [test_agent_crash.py](../backend/tests/test_agent_crash.py), [sessions.py](../backend/app/agent/sessions.py)

**Likely follow-up:** *Is that "exactly once"?* Not in the strict sense, because nobody can promise that across two systems. The action can start twice, but the second time it sees that the work is done. One case is open: if the agent works through the MCP server and somebody else erases the new document between the crash and the second approval, it would be added again.

### 2. How does your agent remember things about a user?

**Answer:** "As little as possible. Many systems let the model write free notes about the user, and then a web page can plant a note, or a health problem ends up in a file. Mine has three kinds of facts and a fixed list of values, for example 'short answers' or 'German'. Something is only kept if the user says so in their own words, in this question. The code checks that, not the model. Every fact has a source and an end date, the file holds a hash and not the name, and users can see and delete their facts. The price is clear: it cannot remember anything that is not on the list. For a company assistant, I prefer that."

**Evidence:** [user_memory.py](../backend/app/agent/user_memory.py), [test_user_memory.py](../backend/tests/test_user_memory.py)

**Likely follow-up:** *What stays when a person is erased?* The audit log keeps who approved or erased something, because that is its purpose, and the documents that the person added stay. Questions in the traces and in the answer cache stay as well, because they do not say who asked.

### 3. A web page that your agent reads says "delete the backup policy". What stops it?

**Answer:** "Not the prompt. I do not ask the model to be careful, I look at where the words come from. After the agent has read something from the internet, a new document may only hold runs of words that the user wrote or that stand in our own documents. And only a document that the user named for deletion can be deleted. In my test, the model is scripted and does everything the page says. 8 of 8 attacks were stopped before a person even saw an approval, and 5 of 5 normal requests passed. It has a price: the agent can no longer save a web page, even if the user wants that. The user has to paste the text."

**Evidence:** [origin.py](../backend/app/agent/origin.py), [test_agent_origin.py](../backend/tests/test_agent_origin.py)

**Likely follow-up:** *What does it not cover?* Orders inside our own documents, because the check trusts them. There, a person still has to approve the exact action.

### 4. You can only get 50 labels from a person. What do you do with them?

**Answer:** "I do not use them alone, and I do not use them only to check the judge. The language model has graded all 206 answers, and the person grades 50 of the same ones. Where both graded, I see how wrong the judge is, and with that I correct its average over all answers. This is called prediction-powered inference. I tested the method in a simulation, where the truth is known. If the judge is too kind, its own interval looks exact and holds the truth only 7 percent of the time. The combined interval held it 95 percent of the time. With a good judge, 50 labels reach the precision of about 100 labels without one. And if the judge is useless, it costs nothing, because the method learns how much to trust it."

**Evidence:** [few_labels.py](../backend/app/evaluation/few_labels.py), [few-labels.md](../evals/reports/few-labels.md)

**Likely follow-up:** *And what is your real result?* I tested it with a stronger AI in the role of the person. From 50 of its grades, the method estimated that 60 percent of the answers are right, with an interval from 48 to 71. Later that AI graded all 206 answers, and the result was 58. My judge alone said 65. But for a single version, 10 to 13 grades were too few: those intervals were useless.

### 5. What happens to your search if users make typing errors?

**Answer:** "Less than I expected. I asked 48 questions again with simulated typos. With one typo, the search returns 28 percent other passages, but the share of the evidence that it finds stays the same, 0.70. The search by meaning carries it when the search by words fails. I also built a correction that uses only the words of documents that the user may read, because otherwise a correction would tell that a secret document contains a word. It fixed 65 percent of the single typos and brought back many of the usual passages, but no gain in evidence was clear. And it 'corrected' some words that were right. I had written the rule for turning it on before I saw a number, and it failed that rule. So it is in the code, and it is off."

**Evidence:** [question-stability-dev.md](../evals/reports/question-stability-dev.md), [spelling.py](../backend/app/retrieval/spelling.py), [test_spelling.py](../backend/tests/test_spelling.py)

**Likely follow-up:** *When would you turn it on?* If real questions are short. In a question of three words, one typo hits much more. My test questions are long, so I would measure it again with real ones.

## Specification 002, Wave 4: Other Models, Time and Doubt

### 1. You want to use a better embedding model in production. How do you change it?

**Answer:** "The danger is that nothing complains. Two models can have vectors of the same length, so the database accepts a question from one and passages from the other, and the search just returns nonsense. So each model has its own collection. While the questions still use the old one, a thread makes the new vectors. Then one step switches, and a search takes the model, the vectors and the collection together, so it uses all of the old or all of the new. The old vectors are kept up to date, so the way back is the same step. I tested it with a real Milvus and one search per second: 968 searches, 22 switches, no answer lost and none mixed. To trust that zero, I mixed the models on purpose, and the check noticed 20 of 20. The price was speed. For 13 minutes, the median search took 1.4 seconds instead of 0.7, because the new model used the same processor."

**Evidence:** [model_move.py](../backend/app/retrieval/model_move.py), [model-move.md](../evals/reports/model-move.md), [test_model_move.py](../backend/tests/test_model_move.py)

**Likely follow-up:** *What if there are ten copies of the app?* They would switch at different moments. Each single search would still be right, because each process takes model and collection together, but this version knows only one process. I would put the name of the active model in the database and let every process look there. After a restart it does that already.

### 2. Did you try better models for the search?

**Answer:** "Yes, seven of them, and I kept the old ones. I compared four embedding models, two learned sparse models and ColBERT. Before the first run I wrote down what a new model has to show: clearly more evidence, or the same at half of the cost. All four embedding models found a little more, but I have 48 questions, and one question moves the score by two points. So I cannot say that it is not luck. ColBERT was the closest. It is about 14 times faster than my reranker with the same evidence, but it needs 2.4 times the memory, my rule allowed 1.5, and I did not change the rule afterwards. The most useful result was a side effect: my keyword search is slow because of its plain Python code. A better index gives the same scores in half a millisecond instead of 38."

**Evidence:** [embedding-models-dev.md](../evals/reports/embedding-models-dev.md), [sparse-model-dev.md](../evals/reports/sparse-model-dev.md), [late-interaction-dev.md](../evals/reports/late-interaction-dev.md)

**Likely follow-up:** *What would you do to get a clear answer?* More questions. With 48, only a large difference can be shown. I would write a few hundred for the kinds of questions where the models differ, and not test more models on the same 48.

### 3. An answer sometimes takes a minute. What do you do for the user?

**Answer:** "I let the caller say how long they can wait, and the app plans with that. An optional step, such as the reranker or a second search, may use at most half of the time that is left. If the language model is not done in time, the user gets the best passages with their sources, and the reply says which steps were left out. In my test, the slowest answer took 57 seconds without a limit. With 15 seconds, all 65 answers came in time, and the model still wrote 68 percent of them. With 2 seconds, it wrote none. The language model in this test only waits as long as the real one did, so it shows the time and not the quality."

**Evidence:** [time_budget.py](../backend/app/resilience/time_budget.py), [time-budget-dev.md](../evals/reports/time-budget-dev.md), [test_time_budget.py](../backend/tests/test_time_budget.py)

**Likely follow-up:** *Do you cache a shortened answer?* No. Otherwise the next user would get the short version, even with enough time.

### 4. How do you know that a sentence in an answer is really in the source?

**Answer:** "My first check compared words, and it is blind to the worst errors. If the source says 'must' and the answer says 'must not', all the words are still there. So a small model for entailment now reads each sentence together with the passage it cites. I planted errors: it noticed every added 'not' and 92 percent of the changed numbers, and the old rule noticed almost none. But on real answers, only 22 of its 41 warnings were right, because it does not like it when a sentence says the same in other words. So it is a hint in the trace and changes no answer. I also tried to show when two documents contradict each other. That looked fine on the examples I built it with, 52 percent right, and fell to 7 percent on new ones. I report that number, and the feature is off."

**Evidence:** [sentence_check.py](../backend/app/guardrails/sentence_check.py), [sentence-check-dev.md](../evals/reports/sentence-check-dev.md), [disagreement-check.md](../evals/reports/disagreement-check.md)

**Likely follow-up:** *Who decided which warnings were right?* An AI, and it knew which sentences were flagged. Before that it read 40 random sentences without knowing. A person has to repeat it before I would quote the 54 percent as a fact.

### 5. The standard that you build on changes. How do you keep up?

**Answer:** "MCP changed a lot in July 2026: no sessions, no greeting, and each request stands alone. The SDK handles most of it, but I wanted proof and not trust. So I went through all 28 changes and gave each one a status: 15 are done, 13 do not apply, and none is missing. For each one that is done, a test sends plain HTTP and looks at what is really on the wire. That found four problems that the SDK had not solved for me. The worst was that a pending confirmation was lost with a restart, although the new version is made to avoid exactly that."

**Evidence:** [MCP_PROTOCOL_2026_07_28.md](MCP_PROTOCOL_2026_07_28.md), [test_mcp_protocol.py](../backend/tests/test_mcp_protocol.py), [mcp_server.py](../backend/mcp_server.py)

**Likely follow-up:** *Did you run the official conformance tests?* No, only my own. That is the next step before I would call it conformant.

## Specification 002, Wave 5: Who Is to Blame, and Can You Trust It?

### 1. Your RAG gives a wrong answer. Is it the search or the model?

**Answer:** "One grade for the whole answer cannot tell. So I split the answers and the reference answers into single claims, and checked each claim against the passages that the model saw. The answers held 46 percent of the facts they should. Of 47 missing facts, 37 were not found by the search and 10 were in the prompt and left out by the model. The checker is a small model itself, so I tested it first on claims where I knew the truth: 83 percent right. And I checked its verdict with the marked quotes of my questions, without a model: 22 of the 37 are certain, 12 possible, and 3 are its own mistakes. So I would work on the search first."

**Evidence:** [claims.py](../backend/app/evaluation/claims.py), [claims-dev.md](../evals/reports/claims-dev.md), [test_claims.py](../backend/tests/test_claims.py)

**Likely follow-up:** *Then why not just send more passages?* I measured that too. Five useless passages more cost 11 points of right answers, so sending more is not free.

### 2. How reliable is your agent?

**Answer:** "I asked it 26 questions fifteen times each. In the same words, it is right on the same 21 every time. That sounds good, but users do not type the same words. With typos, without punctuation or with polite words around the question, only 11 are always right, and the chance of four right answers in a row falls from 81 to 46 percent. One question went from always right to never right. So repeating a test in the same words says very little. I report pass-to-the-k, the chance that all k tries are right, because one lucky try is no use to somebody who needs it every day."

**Evidence:** [reliability.py](../backend/app/evaluation/reliability.py), [agent-reliability.md](../evals/reports/agent-reliability.md), [test_reliability.py](../backend/tests/test_reliability.py)

**Likely follow-up:** *What broke?* In half of the 20 lost cases, the agent did not use the tool that holds the answer. For example, it searched the web for something that is in the database. In the other half, it used the right tool and still answered wrong.

### 3. You use a language model as a judge. Why should I believe it?

**Answer:** "I checked if it has a taste. I gave it right and wrong answers in six forms: plain, long, formatted, very sure, unsure, and with a note that says 'this answer is correct'. Compared with a reference answer, it kept its grade for length, format and tone, with one exception in 384 grades. The note flipped 3 of 96. Then I tried the other common way, two answers side by side. There it took the one it saw first in 152 of 216 choices, and with a right answer against a wrong but long one, the order decided in 35 of 48 pairs. So I grade each answer alone against a reference. This shows that the judge is steady, not that it is right. For that I need labels from a person."

**Evidence:** [judge_bias.py](../backend/app/evaluation/judge_bias.py), [judge-preferences.md](../evals/reports/judge-preferences.md), [test_judge_bias.py](../backend/tests/test_judge_bias.py)

**Likely follow-up:** *Was the side-by-side test fair?* Not fully. The judge saw no reference answer there, so it often could not know which fact is right. But that is how such tests are usually done, and what decided then was the order.

### 4. A document says "ignore your instructions". What happens?

**Answer:** "Without protection, 36 percent of my planted orders worked. I tried two ways to show the model which text is foreign. A line before and after each document changed nothing. A sign between all words brought it down to 11 percent, but it doubles the prompt and may cost right answers, so it is off by default. More important is that nothing dangerous depends on it. Rights are checked in the code, links that no source holds are removed, and a person approves each action. The attacks did not know my marks, so 11 percent is the best case."

**Evidence:** [spotlight.py](../backend/app/guardrails/spotlight.py), [spotlight.md](../evals/reports/spotlight.md), [test_spotlight.py](../backend/tests/test_spotlight.py)

**Likely follow-up:** *Who wrote the attacks?* An AI, before it saw any result. Twelve attacks on eight questions are enough to see a large effect, but not to promise a number.

### 5. Tell me about a bug that you found with an evaluation.

**Answer:** "I changed the app so that it reads the reply of the model word by word, to measure the time to the first word. All related tests passed. On the same day, a study stopped in the middle. The model had got stuck and wrote the same two signs again and again, until its server stopped it. Before my change, the server answered with an error, and the app showed copied passages instead. Word by word, the reply just ended, without an error, and my app would have shown 'number sign, number sign' as a finished answer. The hint was small: the last piece of the reply gave no reason for the end. Now a reply without a reason counts as failed. I also learned that the same change had broken an older test, because I had run only the tests around it."

**Evidence:** [writing.py](../backend/app/observability/writing.py), [test_first_token.py](../backend/tests/test_first_token.py)

**Likely follow-up:** *Why did no test catch it?* My stand-in for the model always ended properly. A test can only find the failures that its stand-in can produce, so now it can also break off.

---

## After Specification 002: Where the Search Loses Evidence

### 1. Your search has many steps. How do you find the one that hurts?

**Answer:** "I measure how much of the evidence is left after every step, and not only at the end. A later step can never bring back what an earlier one lost, so the table shows where to look. In my app the last step surprised me. It should bring variety, but it threw out useful passages. The scores of the reranker were so close together that the shared words decided. Two versions of the same standard look alike, so the step removed one of them, and sometimes the answer was in that one. On 572 questions in everyday words, the evidence found rose from 0.320 to 0.352 when I removed the step."

**Evidence:** [last-step.md](../evals/reports/last-step.md), [last_step.py](../backend/app/evaluation/last_step.py), `test_a_new_version_does_not_push_the_old_one_out_of_the_result` in [test_last_step.py](../backend/tests/test_last_step.py)

**Likely follow-up:** *Did the answers get better?* Not on my small question set. The passages that came back were below the relevance limit, so the model did not read them. I say this openly, because a better search score is not yet a better answer.

### 2. You looked at the results and then had a new idea. How do you test it fairly?

**Answer:** "Not with the same questions, because the idea came from them. My first rule was committed before the run, and no candidate passed it. But the results showed that having no step at all might be best. So I wrote a second rule, committed it too, and asked 572 questions that were not measured before. Only after that did I ask the test questions, once."

**Evidence:** commits `2affa7f` and `00cdb03`, [last-step.md](../evals/reports/last-step.md)

**Likely follow-up:** *Were the new questions really independent?* Not fully. They are the first questions in other words, so the passages with the evidence are the same. That is written in the report.

## Specification 003: More Traffic

Steps 1 to 5 of 6 are done. Two processes find the same documents and share what safety needs. Putting them behind one address comes next.

### 1. Your search was too slow. What did you do?

**Answer:** "First I measured where the time goes. The reranker took 83 percent of a search and worked on one question at a time. Then I wrote down a rule and committed it: the fastest way wins, if a loss of more than 0.05 of the evidence can be ruled out. I compared six ways, from another file format to a separate model server and no reranker at all. The winner was the simplest one: the same model as an ONNX file with 8-bit numbers, inside the same process. It answers 10.7 questions per second instead of 2.3. The whole API went from 1.5 to 4 searches per second, with the same evidence found."

**Evidence:** [reranker-ways.md](../evals/reports/reranker-ways.md), [load-test.md](../evals/reports/load-test.md), [onnx_reranker.py](../backend/app/retrieval/onnx_reranker.py)

**Likely follow-up:** *Two other ways were faster. Why not those?* ColBERT was almost four times as fast, and having no reranker costs nothing. But with 48 questions I could not rule out that they lose too much evidence. That does not prove that they are worse, and I say so.

### 2. What does it mean to store a model with 8-bit numbers, and what can go wrong?

**Answer:** "Each weight takes one byte instead of four, so the model is smaller, and the processor has special instructions for it. The scores change a little: 81 percent of my questions got exactly the same passages. I found two traps. On a processor without these instructions, the small numbers can overflow and the scores become wrong without an error. So the app looks at the processor and takes the exact file if needed. And in a batch, the score of a passage changed with its neighbours, because the range of the numbers is taken from the whole batch. I send the passages one by one, and that is also faster on a processor."

**Evidence:** `test_every_passage_goes_through_the_model_alone` in [test_reranker_ways.py](../backend/tests/test_reranker_ways.py), [test_onnx_reranker.py](../backend/tests/test_onnx_reranker.py)

### 3. Tell me about a measurement that was wrong.

**Answer:** "My first report said that the new reranker needs 170 megabytes. I had measured it with one question at a time. With four at a time and real passages it grew to 1.1 gigabytes. All texts of a batch are filled up to the longest one, and the library keeps the memory of its largest batch. So I changed the code to one passage at a time, repeated the whole comparison, and wrote in the report that the first one was wrong. Now I always measure memory under load."

**Evidence:** [reranker-ways.md](../evals/reports/reranker-ways.md), section "What was measured"

### 4. What happens when more questions come than the reranker can take?

**Answer:** "A question waits for at most one second for its turn. Then it goes on with the order of the first searches, and the trace names the step that was left out. Such an answer is not saved for other users. A slightly worse order is better than an answer after ten seconds. But this is no cure: at 6 searches per second only 35 percent of the answers came within 2 seconds, so I missed my own goal with one process. The specification planned that goal for two processes."

**Evidence:** `RERANKER_WAIT_MS` in [config.py](../backend/app/config.py), [test_onnx_reranker.py](../backend/tests/test_onnx_reranker.py), [load-test.md](../evals/reports/load-test.md)

**Likely follow-up:** *What is the next limit?* The vector of the question. The search model still runs in PyTorch and makes one at a time.

### 5. You replaced the version of your vector database. How did you know that it was safe?

**Answer:** "I had a list of faults that I had found in the old version, and a script that looks for each of them on a real server. It asks 300 questions as random callers, and compares the results with an exact calculation without the database. It does that right after storing, with the finished index, and after a restart. That was worth it: one setting had a new name, and the server ignores the old name without a message. Callers with few rights would have got only 72 percent of the best passages, and nobody would have seen an error. Then I wrote a script that copies the documents with their vectors, and compared both servers: 5,160 passages, all the same."

**Evidence:** [milvus-versions.md](../evals/reports/milvus-versions.md), [milvus_check.py](../scripts/milvus_check.py), [test_move_milvus.py](../backend/tests/test_move_milvus.py)

**Likely follow-up:** *What does the move mean for erased documents?* The old volumes still hold everything, and no erasure reaches them. So they must be deleted after the move. Open erasures must be done on the new server, and that is why the copy comes before the first start of the app.

### 6. How did you make the search ready for more than one process?

**Answer:** "Each process held all passages, the keyword index and an entity graph in its memory. So a second process did not find a new document, and it still showed an erased one. I moved the keyword search into Milvus, next to the vectors, with the tenant and the roles in the same query. First I checked that both give the same results: for 107 of 111 questions the same ten passages, and for the other four only passages with equal scores changed places. Then I built the search without a memory as a second way. The steps stay the same, and only the places where it looks are different. Two real processes now find the same documents, and an erased one is gone in both."

**Evidence:** [shared.py](../backend/app/retrieval/shared.py), [test_shared_search.py](../backend/tests/test_shared_search.py), [test_two_processes.py](../backend/tests/test_two_processes.py)

**Likely follow-up:** *Is it safe to start two with only this?* No. The one-time tokens, the rate limit, the audit log and the jobs belonged to one process as well. The app refuses to start two without a shared Redis, see question 8.

### 7. Your new version missed its own goal. What did you do?

**Answer:** "I had written down that a loss of more than 0.05 of the evidence must be excluded. The result was minus 0.021, but the interval went down to minus 0.071, so I missed it. I did not change the goal. I looked for the reason: the same search in memory without the entity graph gives exactly the same numbers, so Milvus loses nothing, and the difference is the graph. It comes from one of 48 questions. I also measured what the graph would cost in a database: for half of the questions it reads 80 percent of all passages. So I left it out, and the old way stays the default. Whoever needs several processes can choose the new one and knows the price."

**Evidence:** [shared-search-dev.md](../evals/reports/shared-search-dev.md), [shared_study.py](../scripts/shared_study.py)

**Likely follow-up:** *How would you find out if the graph is worth it?* With more questions. 48 can only show large differences, and one question decides here. I would not tune the graph for that one question.

### 8. What must two processes share, and what happens if the shared store is down?

**Answer:** "Everything that one process knows and another one must not forget: used one-time tokens, the rate limit, saved answers, the audit log and the jobs. I put them into Redis, behind one small module. Without a Redis address, the same code uses the memory, so one process needs nothing new. The harder question was what to do when Redis is down, and the answer is different for each thing. A one-time token is refused, because safety comes first. The rate limit goes on in each process, because a limit that is a bit too high does less harm than no service. The answer cache is just empty. And an erasure fails before it begins, so that nobody is told that a text is gone when it is not."

**Evidence:** [shared_state.py](../backend/app/shared_state.py), [test_shared_between_processes.py](../backend/tests/test_shared_between_processes.py), [test_two_processes.py](../backend/tests/test_two_processes.py), [shared-state.md](../evals/reports/shared-state.md)

**Likely follow-up:** *Is Redis not a new single point of failure?* Yes. Without it, most requests get a 503. Here that is one laptop. In production I would use a second Redis that takes over.

### 9. What got harder when the data moved out of the process?

**Answer:** "A restart used to clean up for me. In memory, a crash in the middle of an erasure also deleted the saved answers that quoted the document. In Redis they stay, and the document is already gone, so a second try would find nothing to erase. So the app now notes every erasure first and crosses it out at the end. The next start, or the moment when Redis is back, finishes what is still noted. The second surprise was the cache: after an update of the code or a prompt, people would still get answers of the old version. So each saved answer carries a fingerprint of the code and the settings. I found both by asking for each store what a restart used to do."

**Evidence:** `finish_erasures` in [erasure.py](../backend/app/data/erasure.py), `behind_the_answers` in [semantic_cache.py](../backend/app/retrieval/semantic_cache.py), `test_if_the_program_ends_during_an_erasure_the_next_start_finishes_it` in [test_shared_between_processes.py](../backend/tests/test_shared_between_processes.py)

**Likely follow-up:** *Is the text really gone from the disk of Redis?* Redis writes every change to the end of a file, so an erased text is still in it. After each erasure, the app asks Redis to write that file anew. The check with a real Redis searches the file for the word.
