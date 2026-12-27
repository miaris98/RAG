# Model Card: Evidence Grader (QLoRA Adapter)

**Status: an experiment. The app does not use this model, and the adapter is not published.** A larger model that is only prompted did better ([results](BASELINE.md#phase-4-fine-tuning-with-lora-and-qlora)).

| | |
| :-- | :-- |
| **Base model** | `ibm-granite/granite-4.0-1b`, revision `6a7381ba1f54d684ff508d991aeb7dc580157103`, Apache-2.0 |
| **Task** | Decide if up to five passages hold the answer to a question: `sufficient`, `partial` or `insufficient` |
| **Method** | QLoRA: base model in 4 bits (NF4, double quantization), LoRA with rank 16, alpha 32 and dropout 0.05 on all linear layers. 19.0 million trained values, about 1.2 % of the model |
| **Training** | 2 epochs, learning rate 0.0002, 8 examples for each update, seeds 0, 1 and 2. The epoch with the best validation score is kept |
| **Cost** | About 1 hour 25 minutes for each seed on an RTX 3050 Laptop, 3,227 MiB of GPU memory at the peak |
| **In use** | 1,131 MiB when loaded, 1,346 MiB at the peak, about 0.8 seconds for each question |
| **Data version** | train `683ea8f291b5c9eb`, dev `88566cc8b0528367` |

All settings, package versions and single grades are in [results.json](../evals/finetuning/results.json).

## Training data

740 training and 150 validation examples about public NIST documents. **No person labelled them.**

- `qwen3:4b` wrote the questions and copied the sentences that answer them.
- `granite4.1:3b` said most questions again in everyday words.
- A program derived the labels from the copied sentences.

[How the data is made](FINE_TUNING.md#where-the-labels-come-from), and which shortcuts were removed from it.

## Results

Macro-F1 on 65 `dev` questions, which were written and checked by an AI:

| Seed | Kept epoch | Macro-F1 | Accuracy | Right: sufficient (30) | Right: partial (9) | Right: insufficient (26) |
| :-: | :-: | --: | --: | --: | --: | --: |
| 0 | 2 | 0.44 | 62 % | 15 | 0 | 25 |
| 1 | 1 | 0.38 | 43 % | 1 | 9 | 18 |
| 2 | 2 | 0.54 | 63 % | 14 | 2 | 25 |

## Known weaknesses

- **The seeds differ a lot.** Only the order of the examples and the random start values changed between the runs, but the score moved from 0.38 to 0.54.
- **`partial` is not solved.** One seed never finds it, and another one uses it far too often.
- **It learned from artificial questions.** Many two-part questions sound clumsy, and real users ask differently.
- **It only knows NIST documents.** It was not tested on other topics or languages.
- **It was not tested for attacks.** A passage that tells the grader what to answer could work.
- **The first epoch of seeds 0 and 2 is gone.** For them, the choice of the epoch could not be repeated after the [rounding error](BASELINE.md#phase-4-fine-tuning-with-lora-and-qlora) was fixed. The second epoch had led by 0.06 or more.
