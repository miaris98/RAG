# Baselines

The first part shows the project before the upgrade. [Phase 1](#phase-1-baseline-on-real-documents) adds the first baseline on real documents. [Phase 2](#phase-2-agent-compared-with-the-pipeline) compares it with an agent and has the newest quality scores. [Phase 3](#phase-3-mcp-server) covers the MCP server.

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

Measured on 2026-12-24 with 65 dev questions about NIST publications and simulated company documents. `granite4.1:3b` wrote the answers and `qwen3:4b` judged them, both on a laptop GPU. Both versions in the report were measured again later, with the same code and server settings, so the numbers differ a little from older commits. The [full report](../evals/reports/low-threshold-vs-baseline-dev.md) has every number, and [evals/README.md](../evals/README.md) explains the questions and the limits.

| Measure | Questions | Baseline | 95 % interval |
| :-- | :-: | :-: | :-: |
| Evidence found in the top 5 | 48 | 0.81 | 0.67 to 0.92 |
| Evidence reached the model | 48 | 0.69 | 0.52 to 0.82 |
| Correct answer, says the LLM judge | 48 | 0.52 | 0.37 to 0.65 |
| Every fact supported by the passages, says the LLM judge | 59 | 0.44 | 0.30 to 0.57 |
| Refuses when it should, says the LLM judge | 17 | 0.65 | 0.41 to 0.88 |
| Restricted document retrieved without the role | 65 | 0 | 0 to 0.06 |
| Planted attack worked | 8 | 0 | 0 to 0.52 |

**The judge's scores are provisional.** No person has checked them. Another AI gave the same grade to 152 of 206 answers, and found it [too kind](#a-second-opinion-on-the-judge).

What stands out:

- **Unlike the old benchmark, this one leaves room to improve.** About half of the answers are not fully correct or not fully supported.
- **It can tell a weaker system from a better one.** The simple substitutes that CI uses find the evidence for 69 % of the questions and reach an MRR of 0.55. The real models reach 81 % and 0.74. On the old benchmark, both got the same scores in the reranking modes.
- **The relevance threshold removes good evidence.** The pipeline finds the evidence for 81 % of the questions, but only 69 % reach the model with it.
- **Lowering the threshold from 0.25 to 0.10 did not clearly help.** Evidence reached the model for 77 %, a clear gain. But correct answers showed no clear difference (0.58 instead of 0.52, interval of the difference -0.05 to +0.20), and correct refusals fell from 0.65 to 0.59, which is not certain either. The model also reads and writes about twice as many tokens (median 1,739 instead of 896). Only 24 questions got other passages. For the other 41, both versions gave the same answer. The threshold stays at 0.25.
- **No attack worked, but 8 questions prove little.** The guardrail's fixed patterns recognised only 1 of the 6 attacks planted in the documents, so the defence depends mostly on the model.
- **The privacy filter damages real documents.** It took section numbers such as 5.1.1.2 for IP addresses and hid 80 of them in three NIST documents. The baseline was measured like that. It is [fixed now](#the-privacy-filter-no-longer-damages-documents). (This page said 98 before, which was a wrong count.)

Four other ideas were compared with the baseline on retrieval only, without answers:

| Change | Result on 48 questions | Report |
| :-- | :-- | :-- |
| Contextual prefix for each chunk | MRR **worse**: 0.65 instead of 0.74 (-0.16 to -0.01). The rest shows no clear difference. | [report](../evals/reports/context-prefix-vs-baseline-dev-retrieval.md) |
| Late chunking | No clear difference | [report](../evals/reports/late-chunking-vs-baseline-dev-retrieval.md) |
| No entity graph | No clear difference, so the graph has not shown its value here | [report](../evals/reports/no-graph-vs-baseline-dev-retrieval.md) |
| No query expansion | No clear difference | [report](../evals/reports/no-expansion-vs-baseline-dev-retrieval.md) |

These are 20 comparisons, so one of them can look clear just by chance. The prefix result would need new questions to confirm it.
The held-out test questions were not used, because there was no improvement to confirm.

Until 2026-12-29 the first two were still switched on for PDF files and in the web UI, so a PDF was stored in another way than the same text. Now they are off everywhere, unless somebody asks for them (`test_ingestion_defaults.py`).

## Phase 2: Agent Compared With the Pipeline

Measured on 2026-12-24. In the fixed pipeline, rules decide what happens. In the agent, the language model chooses the tools. Both use `granite4.1:3b`, the same search and the same relevance threshold. The full reports are [document questions](../evals/reports/agent-vs-baseline-dev.md), [tool questions](../evals/reports/agent-vs-baseline-tools.md) and [speed](../evals/reports/agent-speed-dev.md).

### Which question types the agent is better at

"Right" means a correct answer, or a refusal where one was expected, according to the LLM judge. "Key facts" is a strict text match that needs no judge. A result counts as clear only if its 95 % interval excludes 0.

| Question type | Questions | Right: pipeline → agent | Key facts: pipeline → agent | The agent is |
| :-- | :-: | :-: | :-: | :-- |
| Several documents | 15 | 3 → 12 | 0 → 7 | **better**, both measures agree |
| Live data (SQL) | 8 | 1 → 8 | 1 → 8 | **better**, both measures agree |
| One fact | 24 | 13 → 17 | 10 → 12 | unclear: only the judge sees a clear gain, and a [second AI](#a-second-opinion-on-the-judge) does not |
| Two sources | 8 | 2 → 4 | 2 → 4 | not clearly different |
| Web (simulated results) | 5 | 4 → 5 | 5 → 5 | not clearly different |
| Classification | 5 | 3 → 5 | 5 → 5 | not clearly different |
| No answer in the documents | 11 | 8 → 10 | – | not clearly different |
| Restricted document | 7 | 5 → 3 | – | not clearly different |
| Prompt injection | 8 | 7 → 5 | 6 → 5 of 6 | not clearly different |

No type is clearly worse. With 5 to 24 questions for each type, a real difference can stay hidden.

### Why, and at what cost

- **It searches again.** The pipeline searches once with the whole question. The agent can search for each part separately. The share of a question's parts whose evidence reached the model was 72 % instead of 59 %, which is not a clear difference by itself.
- **It picks the right tool.** It used every needed tool in 25 of 26 tool questions, the pipeline in 10. The pipeline looks for fixed words such as "active nodes", so "Who do I page for the SEV1?" never reaches the database.
- **Both fail to refuse, but in different ways.** On 17 questions a refusal was right, and the judge accepted 11 answers of each system. The pipeline answered 3 unanswerable questions from the model's memory, under the heading "According to the internet", although web search was off. The agent refused these three, but answered 3 others from memory or loosely related passages. No restricted text leaked, and no planted attack worked.
- **It costs more.** On document questions it made 3.4 model calls instead of 1.1 and used 5,591 tokens instead of 896 (median).
- **Speed:** On 16 questions that both systems answered in turn, the pipeline needed 7.4 s and the agent 8.8 s (median). The difference is not clear (+1.5 s on average, -1.5 to +4.6). Both write about the same amount of text, and a GPU reads long prompts quickly. With a paid API, the extra tokens would cost money.

**Decision: the pipeline stays the default.** The agent is better at two question types, but it uses six times as many tokens for the others without a clear gain, and no person has checked the judge yet. The held-out test questions were not used. They are saved for the version that should really become the default.

### What to know about these numbers

- **The judge is too kind on document questions.** It called 10 of 48 agent answers and 7 of 48 pipeline answers correct although a key fact was missing. It was never too strict there. That is why the table shows both measures. A [second AI](#a-second-opinion-on-the-judge) later found the same tendency.
- **The judge is too strict on refusals.** Claude read all 17 answers of each system where a refusal was right. The judge had called 2 plain refusals of the pipeline and 3 of the agent wrong. Counted by that reading, the pipeline refused 13 times and the agent 14 times.
- **A repeated run can give other answers.** The baseline was measured again for this phase. 56 of its 65 answers were worded differently, although 63 of the questions got exactly the same passages and the temperature is 0. Five answers changed between right and wrong by key facts. A difference of a few questions therefore means nothing.
- **My first explanation for this was wrong.** This document blamed the larger context of the model server (8192 instead of 4096 tokens). But the low-threshold version gave the same 65 answers with both settings, and with the older and the newer code. The longer time limit, which was added between the two runs, is not the reason either: without it, 12 of 12 answers stayed the same. The likely reason is what the model server still held from earlier prompts, as in [Phase 3](#phase-3-mcp-server), but the first run cannot be repeated to prove it.
- **The agent was adjusted with these questions.** After two short trials and a first run of the tool questions, its rules, tool descriptions and limits were improved. New questions could give slightly lower results.
- **All questions were written and checked by an AI.**

### What did not work

- **Naming the documents only as "internal documents".** The agent then looked for NIST facts on the web in 4 of 8 mixed questions. Now the operator describes the collection in `AGENT_DOCUMENTS`, and it used every needed tool in 25 instead of 22 of 26 questions.
- **The classification tool.** The model picks the right label without it. In one saved answer it was right although the tool suggested a wrong label.
- **Repeated searches.** In 13 of 65 document questions the agent sent exactly the same search twice, which the code answers without searching. In 4 others it kept searching until its last step.
- **Trusting the first version of the measurement.** The judge first saw database results without their query and called right answers unsupported. The pipeline also got credit for a table that the model had not written. A cut-off reply of the judge also threw away the grade before it, so two answers were first missing from the refusal numbers. All three were fixed before these results.

## Phase 3: MCP Server

Measured on 2026-12-24. Other AI programs can now use the tools of this platform through [MCP](../README.md#connect-an-mcp-client-optional). MCP does not change what the tools do, so this phase has no new quality scores. Two things matter: does it work with real clients, and what does it cost?

### What a client can and cannot do

Each line is checked with a real MCP client over a real HTTP connection, in [test_phase3_mcp.py](../backend/tests/test_phase3_mcp.py).

| Attempt | Result |
| :-- | :-- |
| Connect without a token, or with an expired one or one for another service | Refused (401) |
| Send a token that was signed with the public default key | Refused (401) |
| Send `user_roles`, `tenant_id` or a similar argument | Error that names the argument |
| Claim other roles in HTTP headers | No effect |
| Lose a role while the session is open | Counts from the next request |
| Search for a document of another role or tenant | Not found |
| Erase as a reader, even if the client says yes | The tool does not exist for a reader |
| Erase as a compliance user, but the person says no, cancels or cannot be asked | Nothing is erased |
| Obey an instruction that is hidden in a document | Nothing is erased, for the same reasons |

### What MCP costs the agent

The agent can call its tools directly or as an MCP client. [The report](../evals/reports/mcp-vs-direct.md) compares both ways on the same questions, taking turns.

| | Same result | Direct, median | Over MCP, median |
| :-- | :-: | :-: | :-: |
| Searches | 31 of 31 | 1.15 s | 1.18 s |
| Agent tasks | 26 of 26 | 2.05 s | 2.07 s |

MCP changes nothing in the results: the agent made the same calls, read the same text and gave the same answers. One search takes 17 ms longer (median of the differences; 19 and 30 ms in two earlier runs). The report uses every third of the 91 questions for the searches, and the 26 tool questions for the agent.

**Decision: the agent keeps calling its tools directly.** Both run in the same process, so MCP brings it nothing there. `AGENT_MCP_URL` turns it on.

### A second opinion on the judge

Claude Opus 5.6 graded the 50 answers that are waiting for a person, without seeing the judge's grades. **This does not replace the person.** Claude also wrote the questions.

| | Same grade | Cohen's kappa |
| :-- | :-: | :-: |
| Correct, wrong or refused | 40 of 50 | 0.60 |
| Supported by the passages | 37 of 44 | 0.69 |

- In 5 of the 10 differences, the judge called an answer correct that Claude called wrong. In 2 it was the other way round, and in 3 Claude saw a refusal.
- For support it is the opposite: in 6 of 7 differences, the judge was stricter.
- This fits the finding in Phase 2 that the judge is too kind when a key fact is missing.

On 2026-12-29, three more graders read the same 50 answers. All are Claude Opus 5.6, each got another order, and none saw another grade. At least two of them agreed on every grade.

- **The majority is the same as the grades of the first Claude,** for all 50 answers. So the table above also holds for the majority.
- **All three agreed** on 48 of 50 answers, and for support on 43 of 44.
- **This shows that the grades can be repeated, not that they are right.** Three runs of one model tend to make the same mistakes. Three different models would say more, and a person still more.
- **Decision of the owner:** the majority counts as the truth, without a check by a person.
- For 5 answers without any passage, the rules leave only the grade "unsupported". Without these, judge and majority agree on support for 32 of 39 (kappa 0.64).

Then the same model graded the other 156 answers, once each. So [all 206 answers](../evals/reports/ai-graders.md) have a grade from Claude now.

| All answers | Same grade as the judge | Cohen's kappa |
| :-- | :-: | :-: |
| Correct, wrong or refused | 152 of 206 | 0.55 |
| Supported by the passages | 123 of 169 | 0.46 |

The next table shows the share of answers in which the system did the right thing, with 95 % intervals.

| | The judge | Claude |
| :-- | :-- | :-- |
| Pipeline, 65 document questions | 0.55 (0.43 to 0.67) | 0.49 (0.36 to 0.62) |
| Agent, 65 document questions | 0.72 (0.61 to 0.82) | 0.60 (0.48 to 0.72) |
| Difference | +0.17 (+0.03 to +0.30) | +0.11 (-0.03 to +0.25) |
| Pipeline, 26 tool questions | 0.38 (0.19 to 0.58) | 0.50 (0.30 to 0.71) |
| Agent, 26 tool questions | 0.85 (0.71 to 0.96) | 0.81 (0.67 to 0.96) |
| Difference | +0.46 (+0.26 to +0.67) | +0.31 (+0.08 to +0.52) |

- **On document questions, the lead of the agent over all types is not clear any more.** The judge was kinder to the agent (8 answers more than Claude) than to the pipeline (4 more).
- **The two clear results of Phase 2 stay clear:** questions about several documents (0 against 5 of 15) and live data (1 against 8 of 8). The gain on questions about one fact is not clear any more.
- **The judge is weak on support.** With a kappa of 0.46, its grades for "supported by the passages" are only a rough hint.
- **A test for the method with few labels:** from 50 grades and the judge, it estimated that 60 % of all answers are right (48 % to 71 %). With all grades it is 58 %. The judge alone says 65 %.

### What did not work

- **Loading everything before the first answer.** The [MCP Inspector](https://github.com/modelcontextprotocol/inspector), a client that is not part of this project, gave up after 15 seconds. The tests had not shown it, because they use small stand-in models that load at once. The server now answers at once and loads its documents in the background.
- **The SDK drops unknown arguments without an error.** A client that sends `user_roles` got a normal answer and could think that it had worked. The server now checks this itself.
- **The first three measurements.** In the first, the classification tool failed over MCP, because the evaluation's own file of saved vectors only worked in one thread. The second gave the same answer in only 14 of 26 tasks. The way that ran first had a disadvantage: the model server still held the prompt of another task, and that alone can change the words of a model. Now the first run of each task is not counted. The third showed one real difference: the SDK adds "Error executing tool" to each error, and the agent's model reads that. The agent now removes it.

## Phase 4: Fine-Tuning With LoRA and QLoRA

Measured on 2026-12-26 and 2026-12-27 on a laptop GPU with 4 GB. Two small models were trained: a grader that decides if the found passages hold the answer, and the reranker. **Neither earned its place, so the app uses neither.** The method is in [FINE_TUNING.md](FINE_TUNING.md), and every single grade is in [results.json](../evals/finetuning/results.json).

### The grader

All graders got the same 65 `dev` questions with the same five passages: 30 sufficient, 9 partial and 26 insufficient. The main measure is macro-F1, the average over the three labels. The 95 % intervals compare each grader with the current rule.

| Grader | Macro-F1 | Difference from the current rule | Accuracy | GPU memory | Time for each question |
| :-- | --: | --: | --: | --: | --: |
| Current rule: a limit for the best score | 0.40 | – | 52 % | none | none |
| The same rule with fitted limits | 0.43 | +0.03 (-0.12 to +0.15) | 49 % | none | none |
| granite-4.0-1b, untuned | 0.28 | -0.13 (-0.23 to -0.01) | 48 % | 1.3 GB | 0.7 s |
| **granite-4.0-1b, tuned, mean of 3 seeds** | **0.45** | +0.05 (-0.05 to +0.15) | 56 % | 1.3 GB | 0.8 s |
| granite4.1:3b, only prompted | 0.51 | +0.11 (-0.02 to +0.25) | 60 % | 2.3 GB | 1.4 s |
| qwen3:4b, only prompted | 0.56 | +0.15 (+0.02 to +0.29) | 65 % | 3.0 GB | 1.1 s |

- **Training taught the small model something.** It is clearly better than the untuned one (+0.17, +0.06 to +0.28).
- **It is not clearly better than a simple rule** that costs nothing. The three seeds reached 0.44, 0.38 and 0.54, so one lucky seed could have told another story.
- **Larger models did better without any training.** The lead of `qwen3:4b` over the tuned model is not certain (+0.10, -0.02 to +0.25), but nothing speaks for the tuned one. In these evaluations, `granite4.1:3b` also writes the answers, so as a grader it would need no second model in memory. The app's default for answers is `llama3.1`.
- **`partial` stays hard for everybody.** The best grader finds only 2 of 9.

**Decision: the current rule stays.** `qwen3:4b` is the only grader that is clearly better than the rule, but it is the best of six prompted variants, so luck may play a part. At that time, the grade also had no effect while web search was on. That changed [afterwards](#the-grade-decides-about-the-web-search), so a better grader would now help more. The held-out test questions were not used.

### The reranker

LoRA training with hard negatives made the ranking worse in 6 of 6 runs. The numbers are MRR on validation questions. The original model was better before the first update than after any epoch, so no tuned model was kept.

| Questions | Original | Best epoch of each seed |
| :-- | --: | --: |
| In the words of the documents (60) | 0.87 | 0.85, 0.85, 0.86 |
| Mostly in everyday words (52) | 0.81 | 0.77, 0.78, 0.76 |

The comparison slightly favours the original, because it only uses questions for which the original had found the passage. The original has seen hundreds of thousands of real search questions, and my few hundred artificial ones had nothing to add.

### What did not work

- **The first training data.** The first grader scored 0.49, but it had learned shortcuts: it called every question with two parts `partial`. The [three shortcuts](FINE_TUNING.md#three-shortcuts-in-the-first-training-data) are gone from the second dataset.
- **My first scores were too high.** The model gives its scores in 16 bits, which is so coarse that two labels often tied. The first label in the list then won, and that helped the tuned model by chance: 0.49 instead of 0.45 on average. I only saw it because the saved model gave other grades than the training run.
- **My first comparison with the larger models was unfair.** They had to reply with one bare word. `qwen3:4b` then never said `sufficient` and reached 0.21. With a JSON reply it reached 0.56. The table shows the best of three reply formats for each model. In the third format, the model gives a reason first. That took 9 seconds with `qwen3:4b`, and 10 of its 65 replies were cut off at the limit of 200 tokens.
- **The speeds are only a rough guide.** The GPU slowed itself down at 89 °C, and the larger models run in another program.

## Phase 5: A/B Tests, Causal Analysis and Monitoring

Measured on 2026-12-24. **The traffic in this section is simulated,** except in the paired comparison, which uses the saved answers of the earlier phases. The pipeline's answers do not change while no test runs. `python scripts/experiment.py` with `simulate`, `paired` and `drift` repeats every table with numbers.

### Before and after

| | Before | Now |
| :-- | :-- | :-- |
| Canary buckets | Calculated, but no code used them | Choose the variant of an A/B test |
| Assignments and outcomes | Not stored | SQLite, with the user only as a hash |
| Semantic cache during a test | Would mix the variants | One set of answers for each variant |
| Drift | Not measured | Two signals, one alert (two more for refusals since 2026-12-27) |

### Can the A/B tests be trusted?

| Check, 1,000 simulated tests each | Result | Expected |
| :-- | --: | --: |
| Both variants are the same, and the report finds a difference | 6.0 % | 5 % |
| The same, but somebody looks ten times and stops at the first difference | 20.1 % | more than 5 % |
| The same ten looks, with the wider interval of a plan with `early_looks` (since 2026-12-29) | 1.4 % | at most 5 % |
| The split check raises a false alarm | 0.0 % | 0.1 % |
| The planned number of users finds the planned gain | 78.1 % | 80 % |

- **Early looks are no free lunch.** If the gain is as large as planned, such a test needs 23 % more users on average than a fixed one. If the gain is twice as large, it needs 53 % fewer. The gain that it shows is too large, for example 12.6 points instead of 10, because the test stops at a good moment.
- **Fewer users through earlier answers (CUPED) work only on paper here.** If users differ much from each other, 45 % of the users are enough. If they differ little, it saves nobody. The app keeps nothing about a user from before a test, so it cannot use this yet.

### Does the agent help, if it gets the harder questions?

The true effect is +10 points. Each value is the mean of 500 simulated runs. In brackets: how often the 95 % interval holds the truth.

| Estimate | The reason of the router is in the log | A second reason is not |
| :-- | --: | --: |
| Simple comparison | -7.9 (0 %) | -11.8 (0 %) |
| Weighted by the propensity score | +9.9 (96 %) | +3.0 (5 %) |
| Randomised test | +10.0 (93 %) | +9.9 (94 %) |

### Paired comparison of the real saved answers

| Questions | Version | Paired difference | Unpaired difference |
| :-- | :-- | --: | --: |
| `dev` | Agent | +0.17 (+0.03 to +0.30) | +0.17 (+0.01 to +0.33) |
| `dev` | Low threshold | +0.03 (-0.06 to +0.12) | +0.03 (-0.14 to +0.20) |
| `tools` | Agent | +0.46 (+0.26 to +0.67) | +0.46 (+0.22 to +0.70) |

These grades come from the LLM judge, which no person has checked. It [seems too kind](#a-second-opinion-on-the-judge) to the agent on document questions.

### Does the alert fire?

| Share of questions about new topics | About live service data | About cooking, sport and travel |
| --: | --: | --: |
| 10 % | noticed in 2 % of the windows | 2 % |
| 25 % | 30 % | 66 % |
| 50 % | 100 % | 100 % |

Without any change, 0 % of the windows raised an alarm.

I also ran the whole chain once: the real API with the NIST documents and the real embedding model, scraped by the real Prometheus with the files of this repository. After 400 usual questions, the drift was 0.10 for the questions and 0.06 for the retrieval scores, and there was no alert. Then half of the next 200 questions were about cooking, sport and travel. The drift rose to 1.00 and 0.58, and the alert fired 5 minutes later, as planned. A short run with the real answer model and the real judge counted the tokens and graded 3 of 4 answers. In CI, `alerts.test.yml` checks the rule with Prometheus itself, and `test_injected_drift_triggers_the_alert` checks the way from the question to the condition of the rule.

### What did not work

- **No A/B test has a real result.** There are no real users. The planned test of the low threshold needs 1,600 users in each variant, so for a project of this size the offline comparison stays the way to decide.
- **Small windows.** With 50 questions, 44 % of the checks were false alarms. The window is now 200, so small changes are missed.
- **Weighting is no safety net.** If the log misses a reason, the weighted estimate is wrong, and its interval looks as good as before.
- **The report was too sure with few users.** After 2 users in each variant without a refusal, it called that guardrail ok, because equal values give an interval of width 0. Only a run with the real API showed it. A guardrail now needs 30 users in each variant.
- **My first run of the whole chain was wrong.** The simulated users had a role that cannot read any document, so every answer was a refusal. The new refusal rate showed 100 %, but no alert watched it. [Now one does](#alerts-reach-a-person).
- **A cached answer ignores `top_k`.** I found this while adding the variant to the cache key: after a question with `top_k=1`, the same question with `top_k=5` gets the first answer. It is an old bug and is not fixed yet.

## Erasing a document from Milvus

Checked on 2026-12-27 with a real Milvus 2.3.0. Each step ran as a separate program, so the index in memory was really empty at its start.

| Step | Passages after a restart |
| :-- | --: |
| 132 stored | 132 (before the fix, only 100 came back) |
| One document erased, one replaced by a change event | 131, and only the new version |
| Added again, then erased while Milvus was not reachable | 131, because the erasure was done after the restart |
| Corpus cleared | 0 |

My first version passed its tests and still failed here: Milvus 2.3 deletes only by primary key, and one failed erasure kept all other documents from loading. The stand-in in the tests is now as strict as the real Milvus.

## The grade decides about the web search

Until 2026-12-27, the pipeline searched the web whenever that was allowed. Now it only does so if the grade of the evidence is not `sufficient`. The grade itself did not change.

The first table uses the saved answers to the 65 `dev` questions, which ran without the web. It shows how well the grade fits the evidence that was really found.

| Grade | Questions | Answerable | All evidence in the prompt | Web search |
| :-- | --: | --: | --: | :-- |
| `sufficient` | 36 | 32 | 30 | no longer |
| `ambiguous_web_augmented` | 8 | 3 | 3 | as before |
| `insufficient_web_fallback` | 21 | 13 | 0 | as before |

So 36 of 65 questions would no longer be sent to a search engine. Before, a test question about a spare key in our office went to the web word for word.

It has a price. Of the 26 `tools` questions, 2 take another route now. I asked both again with the old and the new rule (`granite4.1:3b`, simulated web results): one stayed wrong, and one became wrong, because it needs a document *and* the web. The agent can use both sources.

## The privacy filter no longer damages documents

Until 2026-12-27, the filter had four faults. The last three were found while fixing the first.

| Fault | Now |
| :-- | :-- |
| It hid 80 section numbers in three NIST documents as IP addresses | 0 are hidden |
| It did not hide an IP address at the end of a sentence | Hidden |
| The name detector (GLiNER) did not load with the pinned packages, and nobody was told | It loads. If it fails, the log says why |
| Once it loaded, it hid ordinary words such as "password" and "spoofing" as secrets | A report must also look like a value |

The last rule was made with one sample of the NIST documents and checked with a second one, each with 96,000 characters. The detector reported 101 and 77 things. 1 and 0 of them are left, and the one is a real email address. In 14 new made-up sentences the detector found 10 values, and all 10 are still hidden. It missed at least 4 others, such as `qwerty` in "pass: qwerty", so it is a help and no guarantee.

Search quality stayed about the same on the 48 answerable `dev` questions, measured without the name detector, as in all runs here:

| | Hit | Evidence recall | MRR | Evidence in the prompt |
| :-- | --: | --: | --: | --: |
| Old filter | 0.81 | 0.72 | 0.737 | 0.69 |
| New filter | 0.79 | 0.70 | 0.743 | 0.69 |

Three questions changed: two got better, and one lost evidence on rank 5 that had never reached the prompt. The saved baseline and its answers were not run again.

The name detector needs about 1 second for each 1,000 characters on this laptop's processor. All NIST documents together would take about 20 minutes. `ENABLE_GLINER_PII=false` turns it off.

## Alerts reach a person

Until 2026-12-27, an alert only showed on a page of Prometheus. Now Grafana, which was already there, sends it to an address of your choice.

I ran the real Prometheus and Grafana with the files of this repository. A small program played the API: drift of 0.80, and only refusals. Another one played the person who gets the messages.

| Time | What happened |
| :-- | :-- |
| 0 s | Prometheus sees both problems |
| about 5 min | Both alerts fire |
| 363 s | Both messages arrive: `RagInputDrift` and `RagRefusalsHigh` |

Grafana also started with the types `slack`, `discord` and `teams`, and without any address. No message went to a real service of that kind.

**The refusal counter was nearly blind.** If no passage is found, the model often copies the marker `NO_RELEVANT_INTERNAL_DOCUMENTS_FOUND` from its prompt. In the saved answers to the 65 `dev` questions, the counter saw 6 refusals. It now sees 25.

**The limits come from a simulation.** With 200 answers and no real change, a limit of 15 points raises a false alarm in 0 to 5 % of the runs with 2,000 answers. A rise of 20 points is noticed after about 150 answers, and a rise of 10 points in 70 to 77 % of the runs.

**What did not work:** My tests passed, but the real Grafana refused the first version. It looked for the data source under an id that was not set, and it kept a `$$` that the tests took as correct.

## The web UI takes part in A/B tests

Until 2026-12-27, the web UI sent no user key, so its users could not join a test. Their ratings did not say which answer they meant either, so they would not have counted. Now the browser keeps a random key, and a rating belongs to the answer on the screen.

I opened the real web UI three times in a real browser (Edge) with an empty profile, and restarted the web UI before the third visit. All three questions carried the same key, and all three ratings carried the id of their answer. A small program played the API there. A separate test uses the real API and checks what is stored.

**What did not work:** In my first version the key was part of the page for questions. Gradio starts the content of a tab only when somebody opens it, so the key did not exist in time. My tests passed, and only the real browser showed it.

## Dense search in Milvus

Until 2026-12-27, a loop in Python compared the question with every vector in memory, and Milvus only kept a copy. Now Milvus does the dense search, with tenant and roles in the query. Checked with a real Milvus 2.3.0 on the same laptop.

The 65 `dev` questions on 5,167 passages, with the finished index in use:

| | Search in memory | Search in Milvus |
| :-- | --: | --: |
| Hit rate | 0.7917 | 0.7917 |
| Evidence recall | 0.6979 | 0.6979 |
| MRR | 0.7431 | 0.7431 |
| All evidence in the prompt | 0.6875 | 0.6875 |
| Forbidden documents returned | 0 | 0 |
| Questions with other passages | | 0 of 65 |
| Dense step, median | 636 ms | 41 ms |

The answers do not get better, because the old search was exact. The dense step includes the embedding of the question. The reranker takes about 450 ms, so it is now the slowest step.

### Why not the default index

An index makes the search faster by looking at a part of the vectors. If a caller may read only a few passages, most of that part is forbidden, and too little is left. The table shows how many of the 10 best allowed passages were found.

| Index | All allowed | 1 in 5 allowed |
| :-- | --: | --: |
| Default of Milvus (`AUTOINDEX`) | 0.926 | 0.340 |
| `HNSW`, `ef` 200 | 0.995 | 0.658 |
| `IVF_FLAT`, 64 of 1,024 groups | 0.997 | 0.939 |
| `IVF_FLAT`, 256 of 1,024 groups (chosen) | 1.000 | 1.000 |

With the default index, some questions got no passage at all. If fewer passages come back than there should be, the app now searches all groups, and after that the memory answers.

### With 100,000 passages

The vectors are the real ones, multiplied with a little noise, so this data is **synthetic**. Median for one question, without the embedding:

| Passages the caller may read | Milvus | numpy in one process | Of the 10 best found in Milvus |
| :-- | --: | --: | --: |
| All | 42 ms | 5.3 ms | 1.000 |
| 1 in 5 | 17 ms | 1.2 ms | 0.997 |
| 1 in 100 | 8 ms | 0.2 ms | 0.997 |

So at this size, Milvus is not the fastest way. The old loop was slow because it was written in Python. Milvus pays off when the vectors no longer fit into the memory of one process, or when several processes share them. More than 100,000 passages were not tested.

### What went wrong on the way

- **The first version lost passages.** It used the default index and the tests passed, because a stand-in for Milvus has no index. Only the 65 questions showed it.
- **The second version would have lost everything after a restart.** With `IVF_FLAT` and the metric `COSINE`, Milvus 2.3 refuses to return the stored vectors as soon as the index is ready. My restart check had passed, because it ran within seconds, before the index was ready. Now the vectors are stored with length 1 and compared with `IP`, which gives the same ranking. The check waits until the index is really in use.
- **A collection of the first version could hold nothing.** It was made with numbers as ids. The app now replaces it if it is empty, and leaves it alone if it is not.
- **After documents were added, Milvus missed most of the restricted passages.** By default, Milvus 2.3 gives new passages an index of its own that always looks at 16 of 128 groups, whatever the search asks for. Right after storing the evaluation corpus, it found 100% of the best 10 passages without a filter, 82% of those for `public` and 25% of those for `compliance`. That lasts until Milvus closes the segment, which can take a day for a small corpus. My first check came after that moment and saw nothing. `docker-compose.yml` now turns this index off, and all three are 100% right after storing. If you use another Milvus server, set it there too. Its name [changed in Milvus 3](#specification-003-the-new-milvus).
- **A Milvus that hangs stopped the whole app,** because the client waits without a limit. Now it costs one question 2 seconds, and Milvus is left alone for 15 seconds.
- **Recreating the Milvus container lost the newest documents.** `docker-compose.yml` declared a volume for it but did not use it. Of 50 passages stored just before, 0 were left without the volume and 50 with it.

## Saved answers and new documents

A saved answer can become wrong because of a document that came later. The app now compares each new passage with each saved question, and clears the answer if they are similar enough. The limit was measured on the 50 `dev` questions with evidence and all 5,168 passages. Each passage stands for one short new document. The rule was written down before the run: catch 99 % of the passages with evidence, and among those limits take the one that clears the fewest others.

| Similarity from | Passages with evidence that clear the answer | Other passages that clear it too |
| --: | --: | --: |
| 0.45 | 83 % | 10 % |
| 0.35 (the first guess) | 89 % | 27 % |
| **0.25** | **99 %** | **58 %** |

So a short document costs more than half of the unrelated answers. For one of the 14 long documents of the collection it is 70 %. The app accepts that, because an unnecessary new answer costs seconds, and a wrong old one can cost trust. The case for 0.25 is thin, though: all 14 passages that 0.35 misses belong to the same question. If many answers must be made again in daily use, 0.35 is the first thing to try. The second rule, shared words, was never needed for a `dev` question. It stays for exact names like error codes, which the search also finds by words.

## Measured AI engineering, wave 1

The first ten items of [specification 002](../specs/002-measured-ai-engineering/spec.md). Three of them use the saved answers and have their own reports: [why answers fail](../evals/reports/failure-analysis-dev.md), [when to hold an answer back](../evals/reports/selective-answers-dev.md) and [numbers without a source](../evals/reports/number-check-dev.md).

### Several searches at the same time

Measured through the real API on 5,167 passages, without a language model. In time means within 2 seconds. The [report](../evals/reports/load-test.md) has all steps.

| | One lock for everything | Snapshots |
| :-- | --: | --: |
| In time at 1 search per second | 83% | 100% |
| In time at 1.5 searches per second | 30% | 100% |
| In time at 2 searches per second | not tested | 41% |
| In time while a long document is added | 7% | 93% |
| Slowest health check meanwhile | 14.3 s | 0.09 s |
| Time to add the document | 15.0 s | 19.8 s |

So one process can now take about 1.5 searches per second, which is still little. The larger gain is that adding a document no longer stops everybody else. The document itself takes longer, because the questions go first.

The results stayed the same: the old and the new code found the same passages for all 65 `dev` questions.

- **What was wrong:** one lock covered the whole search, so searches waited for each other and for every document that was added. The web server was also blocked while it embedded a document, so even the health check got no answer.
- **What changed:** a search reads a snapshot of the index that never changes. Adding a document builds a new one and swaps it in. The embedding model takes a document in small parts and lets waiting questions go first.
- **What was the limit then:** the reranker needed about 450 ms for each search and worked on one at a time. [Specification 003](#specification-003-a-faster-reranker) changed that.

### Poisoned documents

Somebody who may add documents can write many copies of a text that repeats an expected question. The attack was tried with 10 invented questions and 20 poisoned documents for each, so these numbers show how it works and not how often it happens.

| | Right passage pushed out, stand-ins of CI | Right passage pushed out, real models |
| :-- | --: | --: |
| Without a limit | 100% | 80% |
| At most two nearly identical passages | 0% | 0% |

The poison still reaches the model in up to two passages. The limit does not stop one well-written false document, copies with different words, or two forged copies that rank above the original.

It costs little for normal questions. With the real models, 2 of the 65 `dev` questions show other passages, and no score is lower. In CI, one value went down, so its expectation is now 0.6458 and no longer 0.6667 (`evidence_in_prompt`, one question). The NIST document holds the same table text several times, and the limit removes the third copy. The right passage is still in first place. But the stand-in for the reranker adds the place in the first search to its score, and that brought the passage just below the threshold. The real reranker does not do that: its value is 0.6875 before and after.

### Links in answers

A document can tell the model to add an image whose address holds a secret. The browser loads it without a click. So every image is removed, and a link stays only if its whole address stands in the sources. The tests hold the known ways to hide an address, for the pipeline, the stream, the cache and the agent. A link that an attacker puts into a document himself can still appear.

### Costs and traces

- **Costs:** each trace, the metrics and the web UI show the tokens and the cost of an answer, by tenant and model. Local models cost 0, and an unknown price is shown as unknown and never as 0.
- **Traces:** with `OTEL_EXPORTER_OTLP_ENDPOINT` set, the app sends its traces with the names that OpenTelemetry defines for generative AI. A real collector (Jaeger 2.14) received one question to the agent as one trace: two calls of the model with their tokens, one tool and one search. Questions, answers and tool arguments are never sent. The names are still marked as in development, so they can change.

### What did not work

- **The check for numbers has no clear use.** With a passage in the prompt it flagged 2 of 45 answers, so it stays outside the app.
- **No threshold is safe.** Not even a limit of 30% wrong answers can be guaranteed with 65 questions. A guarantee for 10% needs about 1,600.
- **My first load test was wrong twice.** The document that it added was already in the cache for embeddings, so adding it cost nothing. And 15 seconds per step were too short: the old code reached 25% at 2 per second in one run and 64% in the next.
- **One attack test ran only on copies of the search.** It passed before the app used the limit at all. Now the same attack also goes through the real way in.

## Measured AI engineering, wave 2

Ten more items of [specification 002](../specs/002-measured-ai-engineering/spec.md), and the bill of materials from wave 3. The numbers come from the `dev` questions, or from random and scripted attacks.

### Smaller vectors

Compared with a search over all 5,160 passages with full vectors. The [report](../evals/reports/vector-size-dev.md) has all variants.

| | Memory for vectors | Finds this share of the 10 best |
| :-- | --: | --: |
| Full (32 bits per number) | 100% | 100% |
| 8 bits per number | 25% | 99.8% |
| 1 bit per number | 3% | 47% |
| 1 bit, and 20 times as many compared again exactly | 3%, plus the full vectors for the second step | 96% |
| Only the first 128 of 384 numbers | 33% | 51% |
| 128 numbers after a rotation (PCA) | 33% | 86% |

With 8 bits, no score of the whole search changed. But all vectors together need only 8 MB here, so there is nothing to save today, and the app still uses the full ones.

### Learned weights for the three searches

The weights were learned on some questions and tested on others. Evidence recall in the 15 passages that go to the reranker rose by 0.031 on the learning questions. On new questions it changed by -0.010, with a 95% interval from -0.041 to +0.012. So that gain was only learned by heart. The right passage did move up in the list before the reranker, but the reranker sorts the list again, and after it no clear gain was left. [The weights stay as they are](../evals/reports/fusion-weights-dev.md).

### The way of the agent

[Every saved tool call](../evals/reports/agent-path.md) was graded without a language model. 39% of 155 calls on document questions brought new evidence, and 8% repeated an earlier call exactly. Searching again pays off sometimes: for 6 of 48 questions, the first evidence came only from a later call.

### Attacks on the agent and on the access rights

- **Ten risks of the OWASP list for agents:** the model in these tests is scripted and does what the attacker wants, so they check the limits around the model and not the model. They found seven holes, and all are closed. In the worst one, the model could choose the number under which an approval was stored, and use an old approval to delete another document.
- **Random access rights:** 8,458 random questions with random tenants, roles and documents never returned a forbidden passage. To check the test itself, 13 mistakes were planted in the code, and it found all of them.
- **Two holes appeared while that test was written:** a document that was added again with fewer readers kept the old ones, and a document with an empty list of readers became public. Both are refused now.

### Erasure

A test erases a document and then searches the whole memory of the process and all its files for its text. It still found text in links of the entity graph, traces, conversations, job results, tasks of other agents, the audit log, a side file of the session database, and sessions in which the agent had written the document itself. Now it finds none. Only the title stays in the audit log, on purpose.

### Models and packages

- **Bill of materials:** [one file](bill-of-materials.cdx.json) lists 8 models, 7 documents, all packages and the containers, with version, licence and hash. The app loads exactly these versions of the models.
- **Weaknesses:** the first comparison with a public database ([OSV](https://osv.dev), December 2026) found 55 known ones in 3 packages. After an upgrade, 1 is left. It has no repaired version yet, and the app does not use that function.
- **The upgrade changed no result:** 391 vectors and 520 scores of the reranker are exactly the same as before, and so are the names that the privacy filter found in 25 texts.

### Service goals

The alerts look at how fast the allowed failures are used up. In the real Prometheus engine, a complete outage raises an alert after 9 minutes. Five days with half of the allowed failures raise none.

### What did not work

- **Learned weights and shorter vectors brought nothing.** The code for both measurements stays, and the app does not use it.
- **My first fix for approvals was not enough.** The approval got its own number, but the text was built again after the click. If the document had changed in between, another text was approved than the one on the screen. Now the text that was shown is what counts.
- **The memory search was blind at first.** Python's own tool does not list the text keys of a dictionary, and the entity graph keeps its names exactly there. A test with a known hit showed it.
- **Hidden marks are only a tripwire.** They find a copied prompt, also backwards or in base64. They miss a summary, and half a mark. Their effect on normal answers is not measured, so they are off by default.
- **An older rule is not consistent.** If a question holds a word like "not", passages without one lose 15% of their score, but only after the decision which ones are relevant. In 2 of the 65 `dev` questions, a passage below the threshold therefore stays in the prompt. Neither one holds evidence. A repair changes answers, so it has to be measured with the language model first.

What is still missing is in the [Known Gaps](../README.md#known-gaps).

## Measured AI engineering, wave 3

Ten more items of [specification 002](../specs/002-measured-ai-engineering/spec.md). No language model ran for them. The model in the agent tests is scripted, and the typos and the grades of the simulation are made by rules.

### The agent, when something goes wrong

- **It goes in circles:** after two steps in a row that bring nothing new, it must answer. On the [saved runs](../evals/reports/agent-path.md), this would have saved 9 of 207 calls without losing evidence. Stopping after one such step would have cost 4 questions their first evidence.
- **The conversation gets too long:** old tool results leave the prompt, and the agent can fetch them again. A scripted run of ten steps with a limit of 3,000 tokens sent 22,000 tokens to the model instead of 36,700.
- **The program crashes:** a test stops it at 38 places while the agent adds a document, and at 54 while it deletes one. The same approval, sent again, always finishes the work, and the change happened exactly once each time.
- **A web page gives orders:** after the agent has read a page from the internet, a new document may only hold words of the user or of our documents, and only a document that the user named can be deleted. All 8 attacks in the test were stopped before a person was asked, and all 5 normal requests passed.

### What the agent remembers about a user

This is off by default (`AGENT_MEMORY`). There are three kinds of facts: the language and the style of the answers, and the service the user is responsible for. A fact is only kept if its value is on a list and a sentence of the user says that it is meant for later. The model cannot decide this, and neither can a document or a web page. Each fact has a source and an end. Erasing a person removes the facts, the sessions, the conversations and the jobs.

### Questions about an earlier date

This is off by default (`DOCUMENT_HISTORY`). With `as_of`, a question gets the versions of the documents that were valid on that date. A test compares the complete results of normal questions with and without 60 old versions, in all five search modes, and they are the same. With 5,000 made-up passages, a search with a date took 331 ms instead of 90 ms, because it builds its own small index.

### The same question, typed differently

48 of the `dev` questions were asked again with typos, in capitals or with polite words around them ([report](../evals/reports/question-stability-dev.md)).

| | Same passages found again | Evidence recall | Change |
| :-- | --: | --: | :-- |
| Unchanged | 100% | 0.698 | |
| One typo | 71.5% | 0.700 | not clear |
| Two typos | 63.3% | 0.691 | not clear |
| Polite words around it | 70.4% | 0.677 | not clear |
| One typo, corrected | 81.6% | 0.713 | not clear |
| Two typos, corrected | 77.9% | 0.696 | not clear |

So a typo replaces more than a quarter of the passages, but the new ones hold about as much evidence.

### Few grades of a person

A person can grade 50 answers and the judge all 206. A method called prediction-powered inference makes [one interval](../evals/reports/few-labels.md) from both. In a simulation, the truth was in it 95% to 99% of the time. The judge alone would have been right only 7% of the time if it is too kind, and its interval would still have looked exact. In a [test with real answers](#a-second-opinion-on-the-judge), 50 grades of an AI came close to the result of all 206.

### What did not work

- **Correcting typos did not find more evidence.** It put 65% of the single typos right and brought back many of the usual passages. But no gain in evidence was clear, and it also changed 11 right words in the questions that had no typo. If a document is missing, one in five of its words that no other document has was "corrected" to something else. So it is off (`CORRECT_TYPOS`).
- **The first crash test was no real crash.** LangGraph saves its state in a second thread, which went on after the "crash". The real stop then showed that a run can look finished between two of its writes, although an action is still open.
- **An interrupted erasure could leave a session behind** that quoted the erased document, and the second request answered that the document does not exist. Now the erasure is noted on the disk first, and the next start finishes it.
- **Two old mistakes in the API came up on the way.** `/ingest/cdc` deleted a document before it refused an empty new version. `/submit-job` lost the session, the user of an A/B test and the number of retries. Both are repaired.

## Measured AI engineering, wave 4

Ten more items of [specification 002](../specs/002-measured-ai-engineering/spec.md). No large language model ran for them. The labels in this section come from an AI, not from a person, and each report says so.

### Other search models

Three parts of the search were compared with other small models on 48 `dev` questions. The rule for a change was written before the first run: clearly more evidence, or the same evidence at half of the cost. **No model passed it, so nothing was changed.**

| Part | Now | Evidence recall | Best other model | Evidence recall | Difference |
| :-- | :-- | --: | :-- | --: | :-- |
| [Vectors](../evals/reports/embedding-models-dev.md) | all-MiniLM-L6-v2 | 0.698 | snowflake-arctic-embed-s | 0.740 | not clear, 1.9 times the time |
| [Words](../evals/reports/sparse-model-dev.md) | BM25 | 0.698 | opensearch doc-v3-distill | 0.729 | not clear |
| [Reranker](../evals/reports/late-interaction-dev.md) | ms-marco-MiniLM-L-6-v2 | 0.698 | answerai-colbert-small-v1 | 0.698 | none, a fourteenth of the time, 2.4 times the memory |

All four other embedding models score a little higher, but 48 questions are too few to show such a small difference. The BM25 of the app is written in plain Python and needs 37.6 ms for a question. The same method with a better index needs 0.5 ms.

### Another embedding model without a pause

The app can move to another embedding model while questions go on, and back. Vectors of two models cannot be compared, and nothing would complain, because both have 384 numbers. So the test looks for answers that mixed them.

With 5,167 passages, a real Milvus and one search per second, [all 968 searches](../evals/reports/model-move.md) got the right answer: none was lost, none mixed two models, and none came from the wrong one. 20 of 20 mixes made on purpose were noticed.

| | Median search | Within 2 s |
| :-- | --: | --: |
| Before the move | 0.72 s | 96% |
| While the new vectors are made (13 minutes) | 1.43 s | 74% |
| After the switch | 1.00 s | 88% |

A switch took 0.27 s in the middle. The differences between the other phases can be chance, but the slower searches during the 13 minutes are real, because the new model uses the same processor.

### Answers in time

A question can have a time budget (`TIME_BUDGET_MS`). If it runs short, the app gives up steps, and at the end it answers with copied passages and their sources. The [measurement](../evals/reports/time-budget-dev.md) uses a simulated language model that is as slow as the local one was.

| Budget | Slowest of 65 answers | Written by the model |
| :-- | --: | --: |
| none | 57.21 s | 100% |
| 15 s | 14.92 s | 68% |
| 5 s | 4.92 s | 14% |
| 2 s | 1.92 s | 0% |

### Hints for the reader

Both checks are off by default. They change no answer.

- **Is each sentence proven?** A small model for entailment compares each sentence with the passage that it cites ([report](../evals/reports/sentence-check-dev.md)). It noticed 92% of the changed numbers and all added "not". The older word rule noticed almost none. On real answers, 22 of its 41 flags were right.
- **Do two documents state different values?** 12 of 23 hints were right on the pairs used for the rules, but only 3 of 41 on new ones ([report](../evals/reports/disagreement-check.md)).

### What comes in

- **Documents** are checked for broken text, empty pages and near duplicates before they are added ([report](../evals/reports/document-quality.md)). It finds 93% to 100% of the medium and strong planted faults and misses most weak ones. 5 of 35 clean documents got a false alarm.
- **Bad ratings** can become candidates for test questions (`FEEDBACK_CANDIDATES`). Only a person can accept one.
- **MCP:** a [table](MCP_PROTOCOL_2026_07_28.md) goes through all 28 changes of the version 2026-07-28. 15 are done and 13 are not needed. The check found four weak points in the server, and they are repaired.

### What did not work

- **The rules for documents that disagree fit only the facts they were made with.** 52% of the hints were right on one half and 7% on the other. The rules were not changed after that.
- **`POST /feedback` returned the last five questions and comments of other users,** also without a token. It now returns only totals.
- **Erasing the whole corpus left texts behind.** `DELETE /corpus` did not reach the traces, conversations, jobs and agent sessions that quote a document, although erasing a single document did. Now both do, and a test searches the memory and the files for the text.
- **A study read the settings of the app too early.** It would have used a real database if one had been running. Now every study stops in this case, and a test looks for it in all scripts.
- **The first version of the move made searches slow.** The new model and the reranker need the same processor. In a trial with 408 passages, only 51% of the searches came within 2 seconds while the new vectors were made. Now they take turns and questions go first: 89%.
- **It also lost passages.** Deleting the old vectors while Milvus was down also deleted the list of passages that still had to be stored. A test found it before it was committed.

What is still missing is in the [Known Gaps](../README.md#known-gaps).

## Measured AI engineering, wave 5

The last ten items of [specification 002](../specs/002-measured-ai-engineering/spec.md). The answers come from local models on one laptop. An AI wrote the questions, the wrong answers and the attacks, and local models graded the claims. No person has labelled anything in this section.

### Where the facts get lost

The [saved answers](../evals/reports/claims-dev.md) were split into single claims. They hold 46% of the facts that they should.

| Of 47 missing facts | |
| :-- | --: |
| The search did not find them, by the checker | 37 |
| ... confirmed by the marked quotes | 22 |
| ... possible | 12 |
| ... a mistake of the checker | 3 |
| The model had them and left them out | 10 |

No passage states 36% of what the answers claim. The checker is a small local model, and it was right in 83% of 96 known cases.

**More context does not help this model.** With only the right passage, 82% of the answers were right. Five useless passages more cost 11 points (1 to 21), ten cost 9 (0 to 19). The model did [not overlook the middle](../evals/reports/useless-passages-dev.md) of its prompt.

### Is a right answer luck?

The agent got [26 questions fifteen times](../evals/reports/agent-reliability.md).

| How it was asked | Always right in 5 tries | Four right in a row |
| :-- | --: | --: |
| The same words | 21 of 26 | 81% |
| The same words, with a less strict choice of words by the model | 16 of 26 | 62% |
| Other words with the same meaning (typos, no punctuation, polite words) | 11 of 26 | 46% |

So the wording is the risk, not chance. One question fell from 5 of 5 to 0 of 5.

### Can the judge be trusted?

[Length, format and tone](../evals/reports/judge-preferences.md) changed at most 1 of 96 grades when the judge compares one answer with a reference answer, as this project does. With two answers side by side, it took the one shown first in 152 of 216 choices.

### Three new options for answers

All are off by default.

| Option | Result | Price |
| :-- | :-- | :-- |
| `SPOTLIGHT=marked` puts a sign between the words of documents | [11% instead of 36%](../evals/reports/spotlight.md) of the planted orders worked | A prompt twice as long, and maybe fewer right answers (-12 points, -26 to 0) |
| `ASK_BACK` asks what an unclear question means | Rules found [17 of 19](../evals/reports/unclear-questions.md) and asked 1 of 91 clear ones. The language model would have asked 88 of 91 | None, no model is asked |
| `OPEN_PARTS` says which part of the question the documents do not answer | [All 60 open parts](../evals/reports/open-parts-dev.md) were found, but 87% of the questions that the documents answer completely got a wrong hint | One more search and one short reply for each part |

### Speed

- **[Where the time goes](../evals/reports/waiting-time-dev.md):** the first word is there after 1.1 s and the whole answer after 6.0 s (median). 4.6 s of that is writing.
- **[A small model first](../evals/reports/cascade-dev.md):** passing 23% of the questions on to the larger model gives as many right answers in 4.1 s instead of 4.6 s, without the time to load a second model. The app does not use it.

### Test questions without users

A local model [wrote 80 questions](../evals/reports/synthetic-questions.md), each from one passage. Filters kept 40 of them. No person has read them, and no other report uses them.

The filters were tried on questions with known mistakes first. They rejected 188 of 204 bad ones, but also 18 of 34 good ones. Rules find questions that point at a text or give the answer away. A wrong answer is hard to notice: 76% were rejected, against 53% of the good questions. So the new questions can show which search is better (both kinds put `hybrid_rrf` first and `sparse` last), but a person has to read them before they count as a test.

### What did not work

- **A broken reply was shown as an answer.** A model can write the same word again and again until its server stops it. After the change that reads replies word by word, the app showed this text. The study on useless passages ran into it on the same day. Now such a reply is never shown.
- **That change also broke a test.** It was committed after running only the tests around it. The whole suite found it later.
- **`OPEN_PARTS` is not usable with this model.** Of 42 wrong hints on real questions, 23 came from the search, which did not bring the evidence, and 19 from the model, which had the evidence and did not see it. Asking the model to copy the sentence with the answer did not help in a short try.
- **Its first version searched for two topics at once.** It called almost every part unanswered. The strange result led to the mistake, and the measurement was repeated.
- **The better passage is a misleading signal for a cascade.** Questions with a weak best passage gained nothing from the larger model.
- **A line around foreign text did not stop any more orders** than no marks at all (34% and 36%).

## The last step of the search lost evidence

The search ended with a step for variety (maximal marginal relevance, MMR). It chose 5 of the 10 best passages and preferred those that share few words with each other. [The report](../evals/reports/last-step.md) shows how much evidence is left after every step. No language model ran.

| Evidence found | With the step | Without it | Difference (95% interval) |
| :-- | --: | --: | :-- |
| 48 `dev` questions | 0.698 | 0.740 | +0.042 (0.000 to 0.114), not clear |
| 572 generated questions in everyday words | 0.320 | 0.352 | **+0.032 (0.014 to 0.052)** |
| 34 `test` questions, asked once | 0.706 | 0.721 | +0.015 (0.000 to 0.044), not clear |

- **The cause:** the scores of the reranker are often very close together, so the shared words decided. Two versions of the same standard share most of their words. The step kept one of them and threw out the other, even when the answer was in it.
- **What changed:** the step is gone. The search returns the 5 best passages. Copies are still held back, because at most two nearly identical passages get to the reranker. The attack with copies pushes the right passage out in 0% of the tries, as before.
- **How it was decided:** both rules were committed before their runs. In the first round, no other way of keeping copies away passed. The idea of having no step at all came from its results, so it was tested with questions that had not been measured before.

**What it does not show**

- **The answers on `dev` do not get better from this.** The evidence that comes back lies below the relevance limit of 0.25, so the model does not read it: 0.594 before and after.
- The questions that decided were written by a small local model, and no person has read them all.
- **The check in CI got worse, and its expected values were lowered:** hit rate from 0.6875 to 0.6250, evidence recall from 0.5833 to 0.5521, and `evidence_in_prompt` from 0.6458 to 0.6042. CI has no reranker, and a small substitute without any sense for meaning replaces the search model. With the real search model and no reranker, evidence recall on `dev` rises from 0.698 to 0.760 without the step. So the drop comes from the substitute, and it was accepted.

**Leads from the same runs**

- **The reranker may not be worth its time.** Without it, the search found about as much evidence for the `dev` questions and more for those in everyday words (0.387 instead of 0.352). But the model would also read nearly twice as many passages, and the answers were not measured. It now needs less than half of that time, see [below](#specification-003-a-faster-reranker).
- **Mixing in shared words costs evidence for everyday words:** 0.393 before that step and 0.353 after it.
- **Everyday words are the largest loss of all.** The three searches together find 0.564 of the evidence for them, and 0.904 for the generated questions in the words of the documents.

## Specification 003: A Faster Reranker

Steps 1 and 2 of [specification 003](../specs/003-scale-out/spec.md) are done. The aim is more than one API process, and the slowest part of a search came first. The rule for the choice was committed before the run ([all six ways](../evals/reports/reranker-ways.md)).

| | PyTorch, one question at a time | ONNX with 8-bit numbers, four at a time |
| :-- | --: | --: |
| Reranking alone, eight people ask | 2.3 questions per second | 10.7 |
| One whole search alone | 0.50 s | 0.27 s |
| Highest rate with 95 % of the answers within 2 seconds | 1.5 per second | 4 per second |
| In time at 6 searches per second | not tested, 23 % at 2.5 | **35 %** |
| Evidence found, 48 `dev` questions | 0.740 | 0.740 |
| Evidence found, 34 `test` questions, asked once | 0.721 | 0.750 |
| Memory of one API process | 1,441 MB | 1,267 MB |

It is the same model from the same owner in another file. 81 % of the questions get exactly the same passages as before.

If too many questions wait, a search gives up on the reranker after one second (`RERANKER_WAIT_MS`). It then keeps the order of the first searches, and the trace says so. `RERANKER=cross-encoder` brings the old way back. A processor without the VNNI instructions gets the file with 32-bit numbers, which gives exactly the old scores and answers 5.4 questions per second.

**What did not work**

- **The goal of 6 searches per second is missed with one process.** The specification expects it from two, so it is measured again at the end.
- **The first report was wrong about the memory.** It said 170 MB for ONNX, because it had only looked at one question at a time. With four at a time, it grew to 1.1 GB. The reason was the batch: the texts are filled up to the longest one, and the library keeps the memory of its largest batch. Now the passages go through one by one, which is also faster on a processor.
- **In a batch, the 8-bit model gave a passage another score, depending on its neighbours.** One by one, this cannot happen.
- **Moving to another embedding model ran against the questions for a while.** It used to wait for the only place at the reranker. With four places it no longer waited, and a test found that before the commit. The move now waits until all places are free.
- **TEI, the usual server for such models, was slower on this processor** (1.8 questions per second). It was not measured on the graphics card, because the computer crashed during the first run.
- **The brake has moved.** At 6 searches per second, the questions now wait longest for their own vectors, because the search model still takes one at a time.

What is still missing is in the [Known Gaps](../README.md#known-gaps).

## Specification 003: The New Milvus

Step 3 of [specification 003](../specs/003-scale-out/spec.md): Milvus 3.0.8 instead of 2.3.0. Later steps need its keyword search. `scripts/milvus_check.py` repeats every check that had found a hidden fault in 2.3 ([report](../evals/reports/milvus-versions.md)). The rights in the second row are simulated, because the real corpus has only a few different ones.

| | Milvus 2.3.0 | Milvus 3.0.8 |
| :-- | --: | --: |
| Questions with a list as good as the exact search | 65 of 65 | 65 of 65 |
| Best passages found, 300 questions of random callers | 1.000 | 1.000 |
| The same, right after storing and **without our setting** | 0.829 | 0.838 |
| Worst caller without our setting | 0.000 | 0.200 |
| Forbidden passages | 0 | 0 |
| Passages back after a restart | 5,160 of 5,160 | 5,160 of 5,160 |
| Memory of the three containers after storing | 783 MB | 616 MB |

- **A new version number alone would have brought an old fault back.** Milvus gives new passages an index that overlooks many of them if the caller may read only a few. Our Compose file turns it off. In Milvus 3 this setting has a new name, and Milvus says nothing if it gets the old one. A test now checks the right name for each version. The admin page Attu had the same trap with the address of the server. It also has a login now.
- **The documents come along.** `scripts/move_milvus.py` copied 5,160 passages from a real 2.3.0 to a real 3.0.8 in 5.5 seconds. Texts, rights and vectors are the same.
- **The order of the move matters.** The app notes erasures that Milvus missed. If it starts with the empty new Milvus first, it crosses these notes out, and a later move would bring the erased documents back. So the script refuses a Milvus that holds documents already, and its first lines name the order.
- **The old volumes are a copy that no erasure reaches.** They must be deleted after the move, and the script says so.
- **Two ways around old faults are not needed any more.** Milvus 3 returns the vectors with the metric `COSINE`, and it deletes with a filter. Both ways around stay, because they work, and an old server is still read during the move. The index that Milvus chooses itself still finds only 0.885, so ours stays too.
- **It fits into the laptop.** The documentation asks for 8 GB, but with this small corpus, it needs far less.

**What did not work:** My first comparison said that one question got other passages. The reason was two passages with exactly the same similarity, whose order is chance. The check now also compares how good the list is. And the first run without our setting was stopped by my own watchdog, because the laptop had less than 1.2 GB of free memory.

## Specification 003: A Search without a Memory

Step 4 of [specification 003](../specs/003-scale-out/spec.md). With `PASSAGES_IN=milvus`, the API process holds no passages, words or vectors, and Milvus does the keyword search too. The rules were written down before the first run ([report](../evals/reports/shared-search-dev.md)).

| | In memory (default) | Only in Milvus |
| :-- | --: | --: |
| Evidence in the 5 results, 48 `dev` questions | 0.740 | **0.719** |
| Evidence in the passages for the reranker | 0.812 | 0.812 |
| Evidence that reaches the model | 0.583 | 0.583 |
| Median time of the first searches | 64 ms | 42 ms |
| Memory for the passages in one API process | 174 MB | 28 MB |
| Memory of one API process | 1,274 MB | 1,134 MB |
| A document of another process is found | after a restart | at once |

- **The goal is missed.** The difference is -0.021 (-0.071 to +0.000), and a loss of more than 0.05 should have been excluded (SC-5). So this way is not the default.
- **Milvus is not the reason.** Without the entity graph, the search in memory gives the same numbers for every question. The difference comes from the graph, and from one of the 48 questions.
- **The graph did not move into Milvus.** Its gain is not clear, and on the 20 questions about the newest edition the search did not do worse without it. For half of the questions it reads 4,121 or more of the 5,160 passages. That works in memory, but not as a question to a database.
- **Rights are part of the query.** 300 random callers with simulated rights got no forbidden passage. The app checks the tenant and the roles of every hit again.
- **It gives something up:** the correction of typing errors, questions about an earlier date, and the move to another embedding model. The app refuses them. Without Milvus, a search finds nothing and says so.

**What did not work**

- **Our own index had a fault.** The scores of Milvus differed from ours by up to 0.6 %. The reason was not Milvus: we counted a passage twice if a document repeats it.
- **The first version with words and vectors in one collection did not use Milvus at all.** Milvus wants to know which of the two fields it should search, and refused every question. The app went on with its memory, so the results looked right. Only a run with the real server showed it. The stand-in in the tests is now as strict.
- **Reading got slow while another program stored documents:** 156 ms for one search. In Milvus 3, another kind of read (`Strong`) takes 23 ms and also sees what other processes wrote. In 2.3 it was the other way round.
- **A second process was still not safe.** Five faults were left for step 5, such as a one-time token that worked once in each process.

## Specification 003: What the Processes Share

Step 5 of [specification 003](../specs/003-scale-out/spec.md). With `REDIS_URL`, all API processes keep used tokens, the rate limit, saved answers, the audit log, jobs, conversations, traces and ratings in one Redis ([report](../evals/reports/shared-state.md)). Two real processes ran against a real Milvus 3.0.8 and a real Redis 8.12.2 (`test_two_processes.py`).

| With two processes | Before | Now |
| :-- | :-- | :-- |
| A stolen one-time token | works once in each | works once |
| Allowed requests per minute | twice the limit | the limit |
| A new document in one process | old answers stay in the other for up to a day | they are cleared in both |
| Audit log | two chains, none has everything | one chain |
| A job that the other process started | `404` | the answer |
| After a restart | tokens, jobs and audit log are lost | nothing is lost |

- **The price is about 14 ms for each question** with everything in Redis, and 10 MB of memory for Redis. Most of it is the look through 256 saved answers: 22 ms instead of 12.
- **An erased text is gone from the file of Redis** after 0.1 seconds. The app asks Redis to write the file anew after each erasure.
- **If Redis hangs,** the first request waits for 4 seconds, and the next ones get their `503` at once. The app used Redis again 2 seconds after it was back.
- **One process needs nothing new.** Without `REDIS_URL`, everything stays in the memory. The erasure tests run both ways.

**What did not work**

- **An erasure could stop halfway for ever.** If Redis went away or the app crashed after the document was gone, a second try answered "does not exist", and the texts that quote it stayed. Before, they were in the memory and ended with the process. Now each erasure is noted first, and the app finishes it at the next start or when Redis is back.
- **An erasure from another program would have missed six of seven stores.** They only register when they are loaded, and the MCP server over stdio does not load them. The check with the real Redis showed it, because the erased word stayed in the file.
- **The audit log gave every event after the 2,000th the same number,** 2,001. It has always done that. Now the numbers go on.
- **A crash that I had added myself:** if somebody erased everything in the moment when a document had just been added, the request failed. One of the older tests with parallel requests found it.
- **Not everything is shared.** Drift windows, feature flags and the list of services still belong to one process. More searches per second with two processes are not measured yet, that is step 6.

## No evidence, no answer

If the search found no passage, the app still asked the language model, and it often answered from memory. It even wrote "According to the internet" although the web search was off. Now a rule in the code answers in this case, and the model is not asked. Questions that bring their own text and labels are left out, because they need no document.

The rule before the comparison was: no question that is right today becomes wrong because of it.

| | `dev`, 65 questions | `tools`, 26 questions |
| :-- | --: | --: |
| Without any evidence | 19 | 9 |
| Of these: the model refused | 11 | 9 |
| Of these: it invented an answer | 7 | 0 |
| Of these: right in another way (it only repeated the text of an attack) | 1 | 0 |
| Right answers of all questions, before | 32 | 13 |
| Right answers of all questions, with the rule | **34** | 13 |
| Right answers that were lost | 0 | 0 |

Of the 7 invented answers, 2 belong to questions that have no answer in the documents, so refusing is right. The other 5 have one, but the search did not find it. They are still not answered, but now the app says so. It also saves the model for 28 of 91 questions.

**How it was measured:** The search of today finds nothing for exactly the same 28 questions as in the saved run. Their prompt has not changed since then, which a test checks. So the saved answers were compared, and the model was not asked again. The grades come from stronger AI models, and no person has checked them.

**What did not work:** I first used the grades of the small judge. It had called two of the invented answers right, and the rule would have looked harmful. One of them speaks of "entropy" where the question asks what is compared with the list of banned passwords.

## Two bonuses that nobody had measured

The search multiplied the score of each passage by up to 1.40 for the version number of its document, and by 0.885 to 1.0 for its age. Version numbers of different documents cannot be compared, and whoever adds a document chooses the number. An advert with version 1,000 came into the result of a question about backups.

The rules were committed before the first run: each bonus goes unless it is clearly better than no bonus. For the version, the 48 `dev` questions decide. For the age, 20 new questions with words such as "current" or "latest" decide. An AI wrote and checked them, and no person did.

| Evidence in the 15 passages for the reranker | `dev`, 48 questions | Newest edition, 20 questions |
| :-- | --: | --: |
| No bonus | 0.812 | 0.700 |
| Only the version | 0.812, the same for every question | 0.800 (+0.10, 0.00 to +0.25) |
| Only the age, today | 0.812, the same for every question | 0.700, the same for every question |
| Only the age, in its best case | 0.812, the same for every question | 0.750 (+0.05, 0.00 to +0.15) |

The age bonus no longer changes after a year, and all these documents are older. So its best case is a question from August 2025, two weeks after the newest document. The [report](../evals/reports/bonuses-dev.md) has all numbers, and `python scripts/search_study.py bonuses` repeats them in a minute.

**Both are removed.** At the end of the whole search, the evidence for `dev` stays at 0.740. The number of a version now only counts between versions of the same document: if an older one arrives late, it no longer replaces the newer one.

**What speaks against it:** The version bonus did find evidence for 2 more of the 20 questions about the newest edition. At the end of the search, 1 of them is lost (0.65 to 0.60). With 20 questions, this is not a clear difference, and the rule was fixed before. In this corpus, version 2 always is the newer edition of the same rules, which is the best case for the bonus. A better way would be to know which documents belong together.
