# Numbers without a source in the answers of baseline

65 answers to questions of the `dev` set. The check looks for numbers, dates, percentages and identifiers (such as SP 800-61) in the text that the model wrote. It reports a value if it stands neither in the passages of the prompt nor in the question. It uses no model.

The grades come from an AI judge (`qwen3:4b`), not from a person. The owner has not labelled any of these answers yet, so treat every number here as provisional.

**If you are going to label these answers, do it before you read on.** This report shows only totals and no single grade, but some totals cover only a few answers.

## What was found

Each value counts once per answer.

| Kind | Values in the answers | Without a source |
|---|---:|---:|
| number | 107 | 11 |
| date | 0 | 0 |
| percentage | 1 | 0 |
| identifier | 139 | 12 |

8 of 65 answers hold at least one value without a source. They are "flagged".

## Does a flag predict a bad grade?

Precision is the share of flagged answers that are bad. Recall is the share of bad answers that are flagged. A flag is only useful if its precision is clearly higher than the share of bad answers among all answers. The brackets hold the 95 % interval of the precision, which draws whole groups of questions on the same facts.

| Bad means | Answers | Graded | Bad | Flagged | Flagged and bad | Bad among all | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Not supported by the passages | all | 61 | 34 | 8 | 7 | 0.56 | 0.88 (0.62 to 1.00) | 0.21 |
| Not supported by the passages | with a passage in the prompt | 45 | 18 | 2 | 1 | 0.40 | 0.50 (0.00 to 1.00) | 0.06 |
| Not right | all | 65 | 29 | 8 | 5 | 0.45 | 0.62 (0.25 to 1.00) | 0.17 |
| Not right | with a passage in the prompt | 46 | 15 | 2 | 1 | 0.33 | 0.50 (0.00 to 1.00) | 0.07 |

- Not supported by the passages, with a passage in the prompt: the check flagged 2 of 45 answers. It does not show a clear use.
- Not right, with a passage in the prompt: the check flagged 2 of 46 answers. It does not show a clear use.

Without any passage in the prompt, every value that is not in the question is flagged. The rows "with a passage in the prompt" show what the check adds beyond noticing an empty prompt.

## How far to trust this

- A flag means that the value is not in the prompt. It does not mean that the value is false: the model may know it.
- The check compares values, not meaning. A wrong number passes if it stands in the prompt for another reason, and small numbers nearly always do.
- Most bad answers can be bad without a wrong number, so a low recall is expected.
- The judge read the passages too, but it can overlook a number. The labels of the owner will show how often.
- The rules were tried on the same answers while they were written, so the result may be a little too good.
- The check is not connected to the app. It changes no answer.
