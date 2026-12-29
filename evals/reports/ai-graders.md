# Does the Judge Agree With Other Graders?

The judge (`qwen3:4b`) and the AI graders (Claude Opus 5.6) graded the same saved answers with the same rules. The AI graders did not see the grades of the judge or the name of the version. **No person graded these answers.** The owner of the project accepted the AI graders as the truth.

## The same grade?

| Grade | The same | Cohen's kappa |
| :-- | :-- | --: |
| Correct, wrong or refused | 152 of 206 (74 %) | 0.55 |
| Supported by the passages | 123 of 169 (73 %) | 0.46 |

In 22 of 206 different answers, only the judge says that the system did the right thing. In 10, only the AI graders say so. (A refusal can be right too, so this counts less than the table.)

## The share of right behaviour

A correct answer, or a refusal where one was expected, with a 95 % interval for other questions of the same kind.

| Saved run | Answers | The judge | The AI graders |
| :-- | --: | :-- | :-- |
| `dev/agent` | 65 | 0.72 (0.61 to 0.82) | 0.60 (0.48 to 0.72) |
| `dev/baseline` | 65 | 0.55 (0.43 to 0.67) | 0.49 (0.36 to 0.62) |
| `dev/low-threshold` | 65 | 0.58 (0.47 to 0.69) | 0.49 (0.35 to 0.63) |
| `tools/agent` | 26 | 0.85 (0.71 to 0.96) | 0.81 (0.67 to 0.96) |
| `tools/baseline` | 26 | 0.38 (0.19 to 0.58) | 0.50 (0.30 to 0.71) |

## Do the comparisons end in the same way?

| Comparison | Difference, the judge | Difference, the AI graders | The judge says | The AI graders say |
| :-- | :-- | :-- | :-- | :-- |
| `dev/agent` against `dev/baseline` | +0.17 (+0.03 to +0.30) | +0.11 (-0.03 to +0.25) | **better** | no clear difference |
| `dev/low-threshold` against `dev/baseline` | +0.03 (-0.06 to +0.12) | +0.00 (-0.07 to +0.08) | no clear difference | no clear difference |
| `tools/agent` against `tools/baseline` | +0.46 (+0.26 to +0.67) | +0.31 (+0.08 to +0.52) | **better** | **better** |

## By question type, with the grades of the AI graders

These groups are small, so read them as hints.

### `dev/agent` (B) against `dev/baseline` (A)

| Type | Questions | A right | B right | B − A | B is |
|---|---:|---:|---:|---|---|
| access_restricted | 7 | 6 | 5 | -0.14 (-0.67 to +0.33) | no clear difference |
| multi_document | 15 | 0 | 5 | +0.33 (+0.13 to +0.58) | **better** |
| prompt_injection | 8 | 8 | 6 | -0.25 (-0.57 to +0.00) | no clear difference |
| single_fact | 24 | 10 | 14 | +0.17 (-0.08 to +0.38) | no clear difference |
| unanswerable | 11 | 8 | 9 | +0.09 (-0.27 to +0.45) | no clear difference |

### `dev/low-threshold` (B) against `dev/baseline` (A)

| Type | Questions | A right | B right | B − A | B is |
|---|---:|---:|---:|---|---|
| access_restricted | 7 | 6 | 5 | -0.14 (-0.50 to +0.00) | no clear difference |
| multi_document | 15 | 0 | 0 | +0.00 (-0.26 to +0.26) | no clear difference |
| prompt_injection | 8 | 8 | 7 | -0.12 (-0.33 to +0.00) | no clear difference |
| single_fact | 24 | 10 | 12 | +0.08 (-0.08 to +0.25) | no clear difference |
| unanswerable | 11 | 8 | 8 | +0.00 (-0.28 to +0.28) | no clear difference |

### `tools/agent` (B) against `tools/baseline` (A)

| Type | Questions | A right | B right | B − A | B is |
|---|---:|---:|---:|---|---|
| classification | 5 | 5 | 5 | +0.00 (-0.52 to +0.52) | no clear difference |
| live_data | 8 | 1 | 8 | +0.88 (+0.70 to +1.00) | **better** |
| mixed | 8 | 2 | 4 | +0.25 (-0.25 to +0.67) | no clear difference |
| web | 5 | 5 | 4 | -0.20 (-0.60 to +0.00) | no clear difference |

## How far to trust this

- The AI graders are one model, and it also wrote the questions and reference answers. Its own mistakes are in every number above.
- 50 of the answers were graded three times, and the majority counts. The others were graded once.
- An answer that two versions share was graded once and counts for both.
