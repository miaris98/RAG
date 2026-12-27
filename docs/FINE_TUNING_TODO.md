# Fine-Tuning Experiments TODO

**Status: Stage A is done (2026-12-27). Neither tuned model earned its place.** The [results](BASELINE.md#phase-4-fine-tuning-with-lora-and-qlora) are in the baseline document. Stages B and C have not been run. This file lists the fine-tuning techniques to test in this repository, what each test should answer, and which ones cannot run on the available GPU.

- **Hardware:** one laptop GPU with 4 GB of memory (RTX 3050).
- **API facts checked on 2026-12-24** against TRL 1.20.0, PEFT 0.22.0 and bitsandbytes 0.51.0. TRL and PEFT need Python 3.11 or newer. Check again before running, because TRL moves trainers between its stable and experimental modules.
- **Memory figures marked "estimate"** are arithmetic from parameter counts, not measurements.

## The shared task

Every language-model experiment trains the same thing: the **evidence grader** in `grade_retrieval_crag`. Given a question and the retrieved chunks, it answers `sufficient`, `partial` or `insufficient`. One task, one dataset and one metric make the techniques comparable.

The reranker (`ms-marco-MiniLM-L6-v2`, 22.7M parameters) is the second test bed. It is small enough to fully fine-tune on 4 GB.

## Order of work

- [x] **Stage A, core:** pre-flight checks, then W2, W3 and O1. These are the LoRA and QLoRA deliverables. One check is still open: silent regression.
- [ ] **Stage B, cheap extras:** W1, W4 and W6. They reuse the Stage A data and scripts.
- [ ] **Stage C, optional:** everything else. Start only if Stage A shows that a tuned grader beats the current threshold. If it does not, better data matters more than another technique. **It did not**, so the next step would be better data, above all real questions.

## Rules for every experiment

1. Write down the hypothesis and the main metric before training. The main metric is macro-F1 on the grader labels.
2. Start with a 20-step trial. Record peak GPU memory, seconds per step and disk used, and work out the full run time from that. "Does not fit" is a valid result.
3. Train on the training set and choose settings on the dev set. Use the held-out test set once, for the finalists only.
4. Use 3 seeds. Report every seed and a bootstrap 95% confidence interval on the paired difference from the baseline.
5. Save the config, seed, data version and a short model card.
6. Record results that show no improvement. With this many variants, one can look best by chance.

## 0. Pre-flight checks

Write these as tests that fail first. They cover the most common ways fine-tuning goes wrong.

- [x] **CUDA:** PyTorch sees the GPU and a 4-bit model loads. The app's environment has a CPU-only PyTorch build, so training has its own.
- [x] **Chat template:** one example produces identical token ids in training and in serving.
- [x] **Data leakage:** no held-out question, paraphrase or labelled chunk appears in the training data.
- [x] **Overfitting:** validation loss is measured every epoch and training stops when it rises.
- [ ] **Silent regression:** a small fixed set of general instructions is scored before and after tuning.

## 1. Weight-update methods

| ID | Technique | How to run it | Fits 4 GB? | Question the test answers |
| :-- | :-- | :-- | :-- | :-- |
| W1 | Full fine-tuning | Reranker with all parameters trainable | Yes for the reranker (estimate: 0.4 GB for weights, gradients and Adam states). No for a 0.5B model in fp32 (estimate: 7.9 GB) | Does LoRA lose quality against updating every weight? |
| W2 | LoRA | `LoraConfig` on the reranker or embedding model, with hard negatives | Yes | Does adapting retrieval to the corpus improve MRR and NDCG? |
| W3 | QLoRA | 4-bit NF4, double quantization, on a 1 to 1.5B model | Expected; the trial run decides | Does a tuned small grader beat the threshold, the untuned model and a larger prompted model? |
| W4 | DoRA | W3 with `use_dora=True` | Expected; the trial run decides | Is the gain over LoRA larger than the spread between seeds, and worth the slower training? |
| W5 | GaLore | `optim="galore_adamw_8bit"` on a 0.5B model | Unknown; the trial run decides | Does it beat LoRA on the same 0.5B model? |
| W6 | Head-only and bias-only (BitFit) | Freeze the reranker except its classifier, then its classifier and biases | Yes | How much of the LoRA gain does the cheapest baseline already get? |

- [ ] W1 Full fine-tuning
- [x] W2 LoRA, on the reranker: worse in 6 of 6 runs
- [x] W3 QLoRA, on the grader: better than untuned, not clearly better than the rule
- [ ] W3b The same 0.5B model with LoRA and with QLoRA, to isolate the cost of 4-bit quantization
- [ ] W4 DoRA
- [ ] W5 GaLore
- [ ] W6 Head-only and bias-only

Notes:

- **GaLore is not an adapter.** It trains all parameters and saves memory by projecting gradients into a low-rank space. Its fair comparison is LoRA on the same model, not QLoRA on a larger one. The `galore-torch` package was last released in March 2024.
- **DoRA is slower at inference** unless the adapter is merged into the base model. Measure latency after merging.
- **ReLoRA is not planned.** It repeatedly merges and restarts LoRA to approximate full-rank training, mainly for pretraining, and the PEFT 0.22.0 docs have no page for it.

## 2. Training objectives

| ID | Objective | TRL 1.20.0 | Data it needs | Question the test answers |
| :-- | :-- | :-- | :-- | :-- |
| O1 | SFT | `SFTTrainer`, stable | Prompt and correct label | The baseline for every other objective |
| O2 | DPO | `DPOTrainer`, stable | Correct answer (chosen) and the SFT model's own wrong answer (rejected) | Does preference training fix errors that SFT leaves? |
| O3 | IPO | `DPOConfig(loss_type="ipo")` | Same pairs as O2 | Does it overfit less than DPO on a small set? |
| O4 | ORPO | `trl.experimental.orpo`, experimental | Same pairs as O2 | Can one stage match SFT followed by DPO? |
| O5 | KTO | `KTOTrainer`, stable | Single answers marked good or bad | Is good/bad feedback enough without pairs? |
| O6 | GRPO | `GRPOTrainer`, stable | Prompts and a reward function | Does a checkable reward (label matches) beat SFT? |
| O7 | Knowledge distillation | `DistillationTrainer`, stable | Prompts and a teacher model | Can a 0.5B student keep the 1.5B teacher's quality at lower latency? |

- [x] O1 SFT, with W3
- [ ] O2 DPO
- [ ] O3 IPO
- [ ] O4 ORPO
- [ ] O5 KTO
- [ ] O6 GRPO
- [ ] O7 Knowledge distillation

Notes:

- **Expect small gains from O2 to O5.** The grader has one correct label per example, which SFT already uses directly. Preference methods suit outputs where "better" is a judgement, such as tone. A null result here is likely and still worth reporting.
- **KTO's default loss needs a batch size above 1,** which may be the limit on 4 GB.
- **GRPO generates several answers per prompt,** so it is the slowest objective here. Start with a 0.5B model.
- **PPO is not planned.** TRL 1.20.0 no longer includes a PPO trainer, and PPO needs a reward model as well as the policy. GRPO covers the reinforcement-learning case.
- **Hosted reinforcement fine-tuning (RFT) is not planned.** It costs money and sends data to a provider.
- **Check the teacher's licence before O7.** For example, the Meta Llama 3 licence forbids using its outputs to improve other language models. Prefer an Apache-2.0 teacher.

## 3. Common claims to test

| Claim | Test | What would disprove it |
| :-- | :-- | :-- |
| SFT with QLoRA is enough for a narrow task on a small GPU | W3 against a larger prompted model | The larger model is clearly better, at acceptable latency |
| DPO or ORPO improves on SFT | O2 and O4 against O1 | The confidence interval of the difference includes zero |
| Reinforcement learning suits checkable tasks | O6 against O1 | No gain, or a gain too small for the extra training time |
| Facts belong in retrieval, not in weights | Tune on corpus text, then compare closed-book answers with RAG on the same dev questions | The tuned model matches RAG without retrieval |

**First result:** the claim that QLoRA is enough was not confirmed. The larger prompted models scored higher, although the difference is not certain.

- [ ] C1 Run the "facts belong in retrieval" test. The other three claims reuse results from sections 1 and 2.

## 4. Tooling

- **TRL and PEFT** are the main stack.
- [ ] **Unsloth:** repeat W3 with the same data and settings, and compare speed, peak memory and macro-F1.
- **Axolotl and torchtune are not planned.** They would repeat the same training through another interface. Axolotl needs Python 3.12 or newer, and torchtune's last release was in April 2025.

## 5. Results

Fill this in with measured numbers only.

| ID | Base model | Macro-F1 (95% CI) | Difference from baseline (95% CI) | Peak GPU memory | Training time | Latency p50 | Keep? |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| Current threshold | none | 0.40 (0.32 to 0.48) | – | none | none | none | **Yes** |
| Fitted threshold | none | 0.43 (0.28 to 0.53) | +0.03 (-0.12 to +0.15) | none | seconds | none | No |
| Untuned small model | granite-4.0-1b | 0.28 (0.20 to 0.36) | -0.13 (-0.23 to -0.01) | 1.3 GB | none | 0.7 s | No |
| W3 and O1, seed 0 | granite-4.0-1b | 0.44 (0.35 to 0.52) | +0.03 (-0.06 to +0.14) | 3.2 GB in training, 1.3 GB in use | 1 h 25 min | 0.8 s | No |
| W3 and O1, seed 1 | granite-4.0-1b | 0.38 (0.28 to 0.47) | -0.02 (-0.15 to +0.10) | the same | 1 h 26 min | 0.8 s | No |
| W3 and O1, seed 2 | granite-4.0-1b | 0.54 (0.40 to 0.66) | +0.13 (-0.02 to +0.29) | the same | 1 h 23 min | 0.8 s | No |
| Larger prompted model | granite4.1:3b | 0.51 (0.41 to 0.63) | +0.11 (-0.02 to +0.25) | 2.3 GB | none | 1.4 s | Not now |
| Larger prompted model | qwen3:4b | 0.56 (0.44 to 0.67) | +0.15 (+0.02 to +0.29) | 3.0 GB | none | 1.1 s | Not now |

W2 is measured with MRR and has its own [table](BASELINE.md#the-reranker).
