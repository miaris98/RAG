# Specification 002: Measured AI Engineering

> **Spec-Kit Artifact:** `specs/002-measured-ai-engineering/spec.md`
> **Written:** 2026-12-27. **Status:** in progress, see [tasks.md](tasks.md). **How:** [plan.md](plan.md).

## 1. Why

This project is built to learn and to show skills in interviews for AI and ML engineer jobs. An [analysis of 390 job postings](https://dev.to/ali_82f3409ed625e8ba8515b/ai-engineer-roadmap-2026-what-390-job-postings-actually-require-3jdo) from 2026 found evaluation in 56 %, agents in 50 % and RAG in 26 % of them. Other counts differ a lot, and all are blog posts, but they agree on the order of topics. Guides on portfolios add one point: show what broke, why, and what you measured.

So these 50 items do not add more building blocks for their own sake. Each one answers a question that an interviewer may ask, and each one ends with a number or a test.

## 2. Rules

1. The [constitution](../../.specify/memory/constitution.md) holds. The failing test comes first.
2. The current pipeline stays the default and the baseline. What changes answers is off until a comparison supports it.
3. A result that shows no improvement is written down like any other.
4. No paid service, no cloud, no upload. Models are free and run locally.
5. Simulated and synthetic data is marked as such. Only labels from a person are called human labels.

## 3. The 50 items

**Needs:** `C` only a processor, `L` the local language model, `D` the download of a free model, `M` a running Milvus.

### Evaluation

| ID | What it does | Done when | Question it answers | Needs |
| :-- | :-- | :-- | :-- | :-: |
| N01 | Finds the stage at which each wrong answer failed: search, reranker, prompt, model or refusal | Every wrong answer of the saved run has exactly one cause, and a report counts them | What would you fix first? | C |
| N02 | Draws how many answers are right if the app refuses the uncertain ones (risk and coverage) | A table and one area value for three signals of confidence | How does the app know that it does not know? | C |
| N03 | Chooses the refusal threshold with a guarantee on the error rate, or says that the data is too small for one | A simulation shows that the guarantee holds, and the real result is reported | Why 0.25 and not another number? | C |
| N04 | Combines few human labels with many grades of the judge into one honest interval (prediction-powered inference) | A simulation shows correct intervals. The real one follows after the 50 human labels | How do you trust an LLM judge? | C |
| N05 | Asks the agent every question several times and reports `pass^k`, the chance that all k tries succeed | A report for k = 1 to 4 on the `tools` questions | Is the agent reliable, or was it lucky? | L |
| N06 | Scores the way of the agent and not only its answer: needless, repeated, failed and missing tool calls | A report on the saved agent run | How do you evaluate an agent? | C |
| N07 | Splits answers into claims and measures claim recall and sensitivity to noise | A report for the 65 `dev` questions | Is the retriever or the model to blame? | L |
| N08 | Adds useless passages and moves the right one, then asks again | A table: number and place of passages against correct answers | Does more context help? | L |
| N09 | Changes questions without changing their meaning (typos, case, word order) and compares what is found | A stability score for each kind of change | How robust is the search? | C |
| N10 | Writes new test questions from documents and filters bad ones, marked as synthetic | Filters are measured on questions that are known to be good or bad | How do you get test data without users? | L |
| N11 | Checks the judge for preferences: long answers, order, format | A table of grades for pairs that differ only in form | What are the weaknesses of an LLM judge? | L |

### Retrieval

| ID | What it does | Done when | Question it answers | Needs |
| :-- | :-- | :-- | :-- | :-: |
| N12 | Stores vectors with 8 bits or 1 bit per number and compares the best ones again exactly | A table: memory against passages found | How do you make vector search cheaper? | C |
| N13 | Shortens the vectors and measures the loss | The same table for 384, 256, 128 and 64 numbers | When do shorter vectors pay off? | C |
| N14 | Learns the weights of the three searches with cross-validation | The gain on questions that were not used for learning | How did you choose the weights? | C |
| N15 | Compares BM25 with a learned sparse model | Both on the 65 `dev` questions, with speed and size | Is BM25 still good enough? | D |
| N16 | Compares the reranker with a late-interaction model (ColBERT) | Both on the 65 `dev` questions, with speed and size | Which reranker, and why? | D |
| N17 | Corrects typos with the vocabulary of the documents, and never changes known words or ids | N09 improves for typos, and nothing gets worse without typos | What about typing errors? | C |
| N18 | Explains why a certain passage was not found: rights, rank in each search, reranker, threshold | An endpoint names the stage for every passage, and hides passages the caller may not see | How do you debug a bad answer? | C |
| N19 | Answers questions about an earlier state of the documents ("as of" a date) | Old versions are found only if somebody asks for them | How do you handle versions? | C |
| N20 | Compares small embedding models on the same questions | A table with quality, speed and size | Why this embedding model? | D |

### Agents

| ID | What it does | Done when | Question it answers | Needs |
| :-- | :-- | :-- | :-- | :-: |
| N21 | Removes old tool results from the context of the agent and can fetch them again | Tokens before and after, with the same answers in a scripted test | How do you handle long sessions? | C |
| N22 | Remembers facts about a user across sessions, with source, expiry date and deletion | Nothing is remembered without a rule that allows it, and erasing a person removes it | How does an agent remember? | C |
| N23 | Notices that the agent goes in circles and stops it | A scripted agent that repeats itself is stopped after the second time | How do agents fail? | C |
| N24 | Asks a small model first and a larger one only if the small one is unsure | A curve: cost against correct answers | How do you save money? | L |
| N25 | Continues after a crash without doing an action twice | A test stops the program at every step, and each action happens exactly once | What if the server dies in the middle? | C |
| N26 | Checks the MCP server against the version 2026-07-28 of the protocol | A table of every change with done, not needed or missing | How do you follow a moving standard? | C |
| N27 | Asks a question back if the question has several meanings | A rule with precision and recall on marked questions | What if a question is unclear? | L |

### Security

| ID | What it does | Done when | Question it answers | Needs |
| :-- | :-- | :-- | :-- | :-: |
| N28 | Tests every risk of the OWASP list for agents (ASI01 to ASI10) with real attacks | Each risk has at least one attack in CI, or a written reason why not | How do you secure an agent? | C |
| N29 | Marks text from documents, so that the model can tell it from instructions (spotlighting) | Success rate of attacks with and without marks | What about hidden instructions in documents? | L |
| N30 | Attacks the search with poisoned documents and limits their effect | Share of attacks that reach the prompt, with and without defence, and the cost for normal questions | Can somebody poison your documents? | C |
| N31 | Removes links and images from answers that could carry data to a stranger | All known tricks in the test are stopped, and links from the sources stay | How could data leak through an answer? | C |
| N32 | Hides marks in prompts and restricted documents, and raises an alarm if one appears in an answer | A leak is stopped, counted and written to the audit log | How do you notice a leak? | C |
| N33 | Tests the access rights with thousands of random tenants, roles and documents | No forbidden passage in any case, and a planted mistake is found | How do you prove that nothing leaks? | C |
| N34 | Lists all models, data and packages with version, licence and hash in the CycloneDX format | CI fails if a model is missing in the list | What is in your AI supply chain? | C |
| N35 | Follows where a value comes from, so that text from the web cannot choose the arguments of an action | Attacks with forged arguments are stopped, normal ones pass | What stops a tricked agent? | C |

### Answers

| ID | What it does | Done when | Question it answers | Needs |
| :-- | :-- | :-- | :-- | :-: |
| N36 | Checks that every number, date and id in an answer stands in its passages | Precision and recall against the grades of the saved run | How do you catch wrong numbers? | C |
| N37 | Checks each sentence against its source with a small model for entailment | Compared with the current word rule on the same answers | How do you verify citations? | D |
| N38 | Notices that two documents state different values and tells the user | Marked pairs from the NIST documents, with precision and recall | What if documents disagree? | C |
| N39 | Keeps prompts in versioned files, with their hash in every trace and run | No prompt text is left in the code, and a changed prompt is visible in a report | How do you manage prompts? | C |
| N40 | Says which part of a question the documents do not answer | A score for questions with several parts | What if only half is known? | L |

### Operations

| ID | What it does | Done when | Question it answers | Needs |
| :-- | :-- | :-- | :-- | :-: |
| N41 | Exports traces with the names of OpenTelemetry for generative AI | A real collector receives a trace with model, tokens and tools, and no question text by default | How do you monitor an LLM app? | C |
| N42 | Counts the cost of each question, by tenant and model | Tokens and money in the trace, the metrics and the report | What does one answer cost? | C |
| N43 | Measures the time to the first word and the speed after it | Both in the trace and in the metrics | Why does it feel slow? | L |
| N44 | Defines service goals with an error budget and alerts on how fast it is used up | The alert rules pass in the real Prometheus engine | When do you wake somebody up? | C |
| N45 | Loads the API with independent arrivals and finds the point where it breaks | A table: requests per second against the share that stays in time | How much traffic can it take? | C |
| N46 | Lets several searches run at the same time | N45 before and after, with identical results | What limited your throughput? | C |
| N47 | Gives each request a time budget and skips optional steps if it runs out | A slow step no longer delays the answer beyond the budget | How do you keep latency under control? | C |
| N48 | Moves to a new embedding model without a pause, and back | Questions during the move are all answered, and none mixes two models | How do you change the model in production? | M |
| N49 | Turns bad ratings into candidates for test questions that a person accepts or rejects | Nothing enters the test set without a person | How does the app get better over time? | C |
| N50 | Checks documents before they enter: near duplicates, broken text, wrong language, empty pages | A report for the corpus, and planted faults are found | Garbage in, garbage out? | C |

## 4. Not included, on purpose

- **More agent frameworks, cloud services or Kubernetes features.** They would show names and not skills.
- **Fine-tuning again.** It was measured, and no tuned model was better.
- **Items without a number.** A screenshot is no result.

## 5. Sources

The pages in the first group were read. The papers in the second group were only seen as summaries of a web search, so check them before you quote a number.

**Read:** [OWASP Top 10 for Agentic Applications](https://genai.owasp.org/ai-security-initiative/top-10-for-agentic-applications/) (names of the risks only), [OpenTelemetry conventions for generative AI](https://github.com/open-telemetry/semantic-conventions-genai/tree/main/docs/gen-ai) (all still marked as in development), [changes in MCP 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/changelog).

**Summaries only:**

- Evaluation: [tau-bench and pass^k](https://arxiv.org/abs/2406.12045), [RAGChecker](https://arxiv.org/abs/2408.08067), [risk control for RAG](https://arxiv.org/html/2409.16146v2), [conformal risk for RAG](https://www.arxiv.org/pdf/2402.03181v2), [prediction-powered ranking evaluation](https://arxiv.org/pdf/2606.05308), [multi-hop and unanswerable questions](https://arxiv.org/html/2510.11956v2)
- Retrieval: [smaller vectors](https://huggingface.co/blog/embedding-quantization), [study that warns about 1 bit](https://arxiv.org/pdf/2611.06859), [BM25 at scale](https://arxiv.org/pdf/2607.26497)
- Agents: [routing and cascades](https://arxiv.org/abs/2410.10347), [does memory help?](https://arxiv.org/pdf/2609.05441), [removing old context](https://huggingface.co/papers/2606.11213.md)
- Security: [spotlighting](https://arxiv.org/abs/2403.14720), [benchmark of poisoning attacks](https://arxiv.org/html/2505.18543v1), [CycloneDX guide for AI](https://cyclonedx.org/guides/OWASP_CycloneDX-Authoritative-Guide-to-AI-ML-BOM-en.pdf)
- Answers and operations: [LettuceDetect](https://arxiv.org/html/2502.17125v1), [goodput](https://www.cncf.io/blog/2026/07/20/why-goodput-matters-more-than-throughput-for-llm-serving/)
