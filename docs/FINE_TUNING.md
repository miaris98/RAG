# Fine-Tuning: How It Works Here

Two small models are trained on one laptop GPU with 4 GB of memory:

| Model | Job in the pipeline | Method |
| :-- | :-- | :-- |
| `ibm-granite/granite-4.0-1b` (Apache-2.0, 1.6B parameters) | Evidence grader for `grade_retrieval_crag`: are the found passages `sufficient`, `partial` or `insufficient`? | QLoRA: the model is loaded in 4 bits, and only small added matrices are trained |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` (Apache-2.0, 22.7M parameters) | Reranker | LoRA with hard negatives: passages that the search ranks high although they do not contain the answer |

**Neither model is used by the app, because neither earned its place.** The tuned grader was not clearly better than the current rule, larger models did better without training, and the tuned reranker was worse than the original. See the [results](BASELINE.md#phase-4-fine-tuning-with-lora-and-qlora) and the [model card](FINE_TUNING_MODEL_CARD.md). Further experiments are listed in [FINE_TUNING_TODO.md](FINE_TUNING_TODO.md).

## Where everything is stored

Models, data, checkpoints and logs go into one folder outside the repository. The variable `FINETUNE_HOME` names it, and the commands stop if it is not set. Plan about 10 GB.

| Folder | Content |
| :-- | :-- |
| `data/` | Passages, written questions, and the training, validation and dev examples |
| `runs/<run>/` | One folder per run: settings, logs, checkpoints and the trained adapter |
| `hf/`, `tmp/` | Downloaded models and temporary files |

## Two Python environments

The app and the training need different versions of the same libraries, so each has its own environment. Both use Python 3.12.

| Environment | Packages | Commands |
| :-- | :-- | :-- |
| App | `backend/requirements.txt` | `sources`, `questions`, `rewrite`, `search`, `examples`, `rule`, `prompted`, `results`, `reranker-dev`, `monitor`, `pause` |
| Training | PyTorch with CUDA and `backend/finetuning/requirements.txt` | `check`, `grader`, `regrade`, `reranker` |

## Steps

```
python scripts/finetune.py questions               # Ollama must run with the model qwen3:4b
python scripts/finetune.py rewrite --limit 600     # everyday words; needs the model granite4.1:3b
python scripts/finetune.py search                  # finds passages; may run while the questions are written
python scripts/finetune.py examples                # labels the passages, checks for leaks
python scripts/finetune.py check                   # trains two steps on the longest examples
python scripts/finetune.py reranker lora --seed 0
python scripts/finetune.py reranker-dev            # the original reranker in the real pipeline
python scripts/finetune.py reranker-dev --model RUN
python scripts/finetune.py grader trial --seed 0
python scripts/finetune.py pause                   # saves a checkpoint and stops
python scripts/finetune.py grader --resume RUN     # continues with the same settings and data
python scripts/finetune.py regrade RUN             # loads the saved models again and grades with them
python scripts/finetune.py rule                    # the current rule, and the same rule with fitted limits
python scripts/finetune.py prompted qwen3:4b --reply object   # a larger model that is only prompted
python scripts/finetune.py results                 # compares all of them
```

## Where the labels come from

A local model reads one or two passages of the corpus. It writes a question and copies the sentences that answer it. The sentences must appear word for word in the passage, or the question is thrown away.

The search of the app then finds passages for the question, and the label follows from the quotes:

- All parts of the question have their quote in the found passages: `sufficient`.
- Some parts: `partial`.
- None: `insufficient`.

Two-part questions are the only source of `partial`. If the search missed the passage that a part was written about, the passage is inserted at a random place, and the example is marked with `inserted`. Where the missing part is left out, an unrelated passage of the same document is inserted instead, so an inserted passage says nothing about the label. Without the inserted sources, half of these questions could not be used. The `dev` questions have no inserted passages.

## Three shortcuts in the first training data

The first trial (2026-12-26) scored well on `partial`, but for the wrong reason. The causes were in the training data:

1. **Counting parts.** 58% of the two-part training questions were `partial`, and none of the others. The model called all 15 two-part `dev` questions `partial`, whatever the passages said. Now each question is chosen with all its labels: three for a two-part question, two for the others. The question alone no longer says anything about the label.
2. **Comparing words.** The training questions repeated the words of the documents. The `dev` questions are written the way people talk, and the model missed 22 of 27 one-part questions whose answer was there. Now a second local model says most questions in everyday words. A rewritten question is thrown away if it is almost unchanged, uses the words of the proof, names another publication, or holds a new number. One question in five keeps the words of the document.
3. **Spotting the inserted passage.** Only examples with evidence had an inserted passage. Now examples without evidence get one too, from the same document but without the answer.

## Labels made by a program

**These labels are made by a program from questions that a model wrote. They are not human-labelled.** The tuned models are judged on the `dev` questions, which have verified quotes and are never used for training.

## What keeps the evaluation honest

- **No leaks:** passages that prove an evaluation question are never used for writing. Before training, a check looks for evaluation questions, close paraphrases and proof sentences in the training data, and stops if it finds any.
- **Same input in training and in use:** training stops if the tokens of an example differ from the tokens that the grader sees later.
- **Nothing is cut off:** training stops if an example is longer than the limit.
- **Epoch 0 is the untuned model**, measured with the same code. The best epoch is chosen on the validation examples, not on `dev`.
- **All seeds count.** A training is judged by the mean of its three runs, not by the best one.
- **The saved model is graded, not the one in training.** `regrade` loads it again, as the app would.
- **Exact scores.** The last layer is calculated in 32 bits. In 16 bits, two labels often tied, and the first one in the list won.
- **The opponents get a fair chance.** The rule gets fitted limits, and each larger model gets the best of three reply formats.
- **The held-out `test` questions are used once**, for a model that is left at the end. No model was, so they are still unused.

## Telemetry

The log files are the source of truth. They are complete even if Prometheus or Grafana do not run.

| File in the run folder | Content |
| :-- | :-- |
| `manifest.json` | Settings, seed, hashes of the data, package versions, Git commit, GPU, status and result |
| `steps.jsonl` | One line per update: loss, gradient size, learning rate, time and peak GPU memory |
| `system.jsonl` | Every 5 seconds: GPU temperature, clock, load, power and memory, free RAM and disk space |
| `evaluations.jsonl`, `predictions.jsonl` | Scores after each epoch, and every single prediction |
| `events.jsonl`, `console.log` | Start, checkpoints, errors, and everything that was printed |

`monitor` serves the state of the newest run at port 9109. Prometheus reads it, the dashboard "RAG Fine-Tuning" in Grafana shows it, and six alerts watch it: stalled, crashed, failed, broken loss, GPU slowed down by heat, and little disk space. If Prometheus runs in Docker, it reaches the monitor through `host.docker.internal`.

## Limits of this setup

- Only one example at a time fits into 4 GB, so 8 examples are collected for each update.
- The GPU slows itself down at about 88 °C. The time per step then says more about cooling than about the model, so the clock speed is logged next to it.
