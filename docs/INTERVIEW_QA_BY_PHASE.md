# Interview Questions and Answers by Phase

Each section covers one finished phase of the upgrade. Answers are written to be spoken aloud. The numbers come from [BASELINE.md](BASELINE.md) or from the linked code. For the wider design, see the [interview guide](INTERVIEW_GUIDE.md).

---

## Phase 0: Baseline and Repairs

### 1. Why can a graceful fallback be dangerous in CI?

**Answer:** "A fallback hides a missing dependency. That can be right in production, but in CI it can mean you test the wrong code. My project had this problem. If LangGraph was not installed, the code quietly used a small StateGraph class that I had written myself. CI never installed LangGraph, so the agent tests passed against my substitute and not the real library. I removed the substitute, so a missing package now stops the import. I added LangGraph to the CI install step, and I wrote tests that guard both. My rule now is that a fallback must be visible, and CI should fail when an important dependency is missing."

**Evidence:** commit `e892cc3`, [graph.py](../backend/app/agent/graph.py), [test_phase0_baseline_guards.py](../backend/tests/test_phase0_baseline_guards.py), [edd.yml](../.github/workflows/edd.yml)

**Likely follow-up:** *Does CI still use any fallbacks?* Yes. The embedding and reranking packages are not installed there, so CI runs on a hash-based embedder and a word-overlap scorer. It is listed as a known gap, and it means the CI gate tests the pipeline logic, not the quality of the real models.

### 2. Why did the order of the two redaction steps matter?

**Answer:** "The audit log cleans text in two steps. One step replaces managed secrets by exact match. The other uses rules and a model to find personal data. Originally the personal data step ran first. The model could mark only part of a secret and replace that part with a placeholder. The exact match then looked for the full secret, did not find it, and left the rest in the log. I swapped the steps, so the exact match sees the original text. I also added a test with a fake model that always marks half of a secret. The lesson is that when each step changes the text, the step that needs the original text must go first."

**Evidence:** commit `82f1618`, [audit.py](../backend/app/guardrails/audit.py), `test_secret_partly_matched_by_the_pii_model_is_still_fully_redacted` in [test_todo_p4_6_runtime_wiring_and_ops_ui.py](../backend/tests/test_todo_p4_6_runtime_wiring_and_ops_ui.py)

**Likely follow-up:** *What can still leak?* A secret that is not registered and matches no known key format depends on the personal data step to catch it. Also, only the event summary is cleaned, not the metadata, so callers must keep secrets out of metadata.

### 3. What does it tell you when a hash embedder matches a real one on your benchmark?

**Answer:** "It tells me the benchmark is too easy, not that the hash embedder is good. I ran the same six questions with the real models and with the simple substitutes that CI uses. Hit rate at three was perfect in every mode for both. In the two reranking modes, both also had a perfect MRR of one. Dense search alone did show a gap, 0.556 against 0.472, but with six questions one changed rank can move MRR by up to 0.17, so I would not trust that gap either. A benchmark is only useful if a worse system scores worse. I kept this one as a smoke test, and a harder evaluation set is planned for Phase 1."

**Evidence:** [BASELINE.md](BASELINE.md), [benchmark.py](../backend/app/evaluation/benchmark.py), [embeddings.py](../backend/app/retrieval/embeddings.py)

**Likely follow-up:** *How would you make the benchmark harder?* I would use more questions, with wording that differs from the documents and with similar but wrong passages in the corpus. Then I would check that the hash embedder scores clearly worse before trusting any comparison.

### 4. How do two retry layers turn 2 attempts into 4?

**Answer:** "Retries multiply when layers are nested. My answer step wraps the LLM call in a retry helper with a maximum of two attempts. Inside it, the LLM client has its own setting of one retry, which means two tries per call. Two times two is four connection attempts. I found this through a failing test. With no LLM server running, each refused connection took about two seconds on Windows, so the first job needed longer than the three seconds the test allowed. I made the test wait up to sixty seconds. That fixed the test, but both retry layers are still there. The cleaner design is to retry in one layer only."

**Evidence:** `max_attempts=2` in [nodes.py](../backend/app/agent/nodes.py), `max_retries=1` in [embeddings.py](../backend/app/retrieval/embeddings.py), commit `5b05bfe`, [BASELINE.md](BASELINE.md)

**Likely follow-up:** *Which layer would you keep?* The outer one, because it reports to the circuit breaker and records retry counts. I would set the client's own retries to zero, since the breaker currently counts two failures where four connections were attempted.

### 5. Why measure a baseline before changing anything?

**Answer:** "Without a baseline I cannot tell whether a change helped, did nothing, or broke something. Before the upgrade I ran the tests and the retrieval benchmark and wrote down the setup. That gave me three things. First, three tests were already failing, so I could not blame later work for them. Second, I learned that the benchmark was too easy to measure progress, which is why better evaluation is Phase 1. Third, I got real latency numbers. Reranking took about 318 milliseconds on my laptop, against 12 without it. I also wrote down what I could not measure. Answer quality has no baseline yet, because no LLM was running."

**Evidence:** commit `9229d86`, [BASELINE.md](BASELINE.md)

**Likely follow-up:** *Can you compare the test times in your baseline?* No. The runs were split across different numbers of processes, so the times are not directly comparable. The pass and fail counts are the useful part.
