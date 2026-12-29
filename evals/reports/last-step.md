# Where the search loses evidence

## What was measured

- The real search with the real models on the 5,167 passages. No language model ran.
- The last step of the search got the 10 best passages of the reranker and chose 5 of them. It preferred passages that share few words with the ones already chosen (maximal marginal relevance, MMR).
- **48 `dev` questions** that the documents answer. Claude drafted them.
- **850 generated questions.** A small local model wrote them from passages that no evaluation question needs. They were made to train other models that the app does not use. No person has read them all. Each one was written while looking at its passage, so it is easier than a real question.
- **572 questions in everyday words.** A local model said some of the generated questions in other words. The question is new for the search, but the passage with the evidence is the same as before.
- **Evidence found:** the share of the parts of a question with evidence among the 5 passages of the result.
- **Evidence that reaches the model:** only counts passages above the relevance limit of 0.25.
- **Near-copy:** a passage that shares at least 60% of its words with a better one in the result.
- Brackets hold the 95 % interval of the difference to the old step. If it holds 0, the difference is not clear.

## Evidence after each step

| Step | `dev` questions | generated questions | questions in everyday words |
|---|---:|---:|---:|
| Found by one of the three searches | 0.865 | 0.904 | 0.564 |
| One passage for each section | 0.865 | 0.904 | 0.564 |
| The 15 passages for the reranker | 0.812 | 0.878 | 0.497 |
| Its 5 best by the raw score | 0.740 | 0.788 | 0.393 |
| 5 best after adding shared words | 0.740 | 0.789 | 0.353 |
| 5 best after the rule for "not" | 0.740 | 0.789 | 0.352 |
| After the old last step | 0.698 | 0.765 | 0.320 |
| Of this, above the relevance limit | 0.594 | 0.761 | 0.211 |

## Round 1: other ways to keep near-copies away

The rule was committed before the run. Known then: on the `dev` questions, the old step loses evidence for 2 of 48 questions and wins none. Another way replaces it if

- it finds clearly more evidence for the generated questions,
- it does not find less for the `dev` questions,
- MRR and the evidence that reaches the model are not clearly worse on either set,
- and no more near-copies get into the result.

**The dev questions**

| Last step | Evidence found | Difference | MRR | Difference | Evidence that reaches the model | Difference | Near-copies per question |
|---|---:|---|---:|---|---:|---|---:|
| Old step: shared words count against a passage | 0.698 |  | 0.743 |  | 0.594 |  | 0.02 |
| Near-copies last | 0.740 | +0.042 (+0.000 to +0.114), not clear | 0.751 | +0.008 (-0.003 to +0.025), not clear | 0.594 | none on any question | 0.00 |
| Old step with stretched scores | 0.719 | +0.021 (+0.000 to +0.071), not clear | 0.745 | +0.002 (-0.004 to +0.014), not clear | 0.594 | none on any question | 0.04 |
| No last step, only the score | 0.740 | +0.042 (+0.000 to +0.114), not clear | 0.751 | +0.008 (-0.003 to +0.025), not clear | 0.594 | none on any question | 0.17 |

**The generated questions**

| Last step | Evidence found | Difference | MRR | Difference | Evidence that reaches the model | Difference | Near-copies per question |
|---|---:|---|---:|---|---:|---|---:|
| Old step: shared words count against a passage | 0.765 |  | 0.725 |  | 0.761 |  | 0.07 |
| Near-copies last | 0.774 | +0.009 (-0.005 to +0.024), not clear | 0.738 | +0.013 (+0.007 to +0.019), better | 0.770 | +0.009 (-0.006 to +0.023), not clear | 0.00 |
| Old step with stretched scores | 0.787 | +0.022 (+0.009 to +0.036), better | 0.738 | +0.013 (+0.008 to +0.018), better | 0.784 | +0.022 (+0.009 to +0.036), better | 0.14 |
| No last step, only the score | 0.789 | +0.024 (+0.009 to +0.039), better | 0.741 | +0.016 (+0.010 to +0.022), better | 0.784 | +0.023 (+0.008 to +0.038), better | 0.21 |

- **Near-copies last:** does not pass, because it does not find clearly more evidence for the generated questions.
- **Old step with stretched scores:** does not pass, because more near-copies get into the result.

**What this round got wrong:** the search without the step was only shown to compare, because it seemed to have no protection against copies. But a limit before the reranker already lets at most two similar passages in. Two, because a new version of a document must not hide the old one. The last step did exactly that.

## Round 2: no last step

This idea comes from the results of round 1, so it needs questions that were not measured before. The new rule was committed before they were asked. The step goes if, for the questions in everyday words,

- the search without it finds clearly more evidence,
- MRR and the evidence that reaches the model are not clearly worse,
- and if the [attack with copies](../../backend/tests/test_poisoning.py) is still stopped without it.

After that, the `test` questions are asked once. They must not get worse.

| Last step | Evidence found | Difference | MRR | Difference | Evidence that reaches the model | Difference | Near-copies per question |
|---|---:|---|---:|---|---:|---|---:|
| Old step: shared words count against a passage | 0.320 |  | 0.259 |  | 0.211 |  | 0.01 |
| No last step, only the score | 0.352 | +0.032 (+0.014 to +0.052), better | 0.276 | +0.017 (+0.009 to +0.025), better | 0.216 | +0.005 (-0.004 to +0.015), not clear | 0.15 |

**The step goes**, because it finds clearly more evidence, and nothing else gets worse.

## The 34 `test` questions, asked once

| Last step | Evidence found | Difference | MRR | Difference | Evidence that reaches the model | Difference | Near-copies per question |
|---|---:|---|---:|---|---:|---|---:|
| Old step: shared words count against a passage | 0.706 |  | 0.639 |  | 0.515 |  | 0.03 |
| No last step, only the score | 0.721 | +0.015 (+0.000 to +0.044), not clear | 0.658 | +0.019 (-0.001 to +0.043), not clear | 0.515 | none on any question | 0.15 |

They confirm it.

## If the reranker is missing

If the reranker cannot be loaded, the app scores a passage with the words that it shares with the question and with the places in the first searches. CI also works that way. This was measured after the decision, because the check in CI became worse. There, a small substitute without any sense for meaning replaces the search model.

**The dev questions**

| Last step | Evidence found | Difference | MRR | Difference | Evidence that reaches the model | Difference | Near-copies per question |
|---|---:|---|---:|---|---:|---|---:|
| Old step: shared words count against a passage | 0.698 |  | 0.669 |  | 0.698 |  | 0.00 |
| No last step, only the score | 0.760 | +0.062 (+0.011 to +0.133), better | 0.686 | +0.017 (-0.002 to +0.039), not clear | 0.760 | +0.062 (+0.011 to +0.133), better | 0.10 |

**The questions in everyday words**

| Last step | Evidence found | Difference | MRR | Difference | Evidence that reaches the model | Difference | Near-copies per question |
|---|---:|---|---:|---|---:|---|---:|
| Old step: shared words count against a passage | 0.341 |  | 0.278 |  | 0.320 |  | 0.00 |
| No last step, only the score | 0.387 | +0.046 (+0.025 to +0.068), better | 0.298 | +0.020 (+0.011 to +0.028), better | 0.361 | +0.041 (+0.023 to +0.059), better | 0.17 |

## An open question: what does the reranker bring?

The same runs, compared in another way. Both sides have no last step. Nobody planned this comparison, so it is a lead and not a result.

**The dev questions**

| | With the reranker | Without it | Difference |
|---|---:|---:|---|
| Evidence found | 0.740 | 0.760 | +0.021 (-0.053 to +0.094), not clear |
| MRR | 0.751 | 0.686 | -0.065 (-0.160 to +0.032), not clear |
| Evidence that reaches the model | 0.594 | 0.760 | +0.167 (+0.067 to +0.291), better |
| Passages that the model reads | 2.73 | 4.92 | |
| Questions without any passage | 11 of 48 | 0 of 48 | |

**The questions in everyday words**

| | With the reranker | Without it | Difference |
|---|---:|---:|---|
| Evidence found | 0.352 | 0.387 | +0.035 (+0.009 to +0.062), better |
| MRR | 0.276 | 0.298 | +0.022 (-0.004 to +0.049), not clear |
| Evidence that reaches the model | 0.216 | 0.361 | +0.145 (+0.115 to +0.176), better |
| Passages that the model reads | 2.10 | 4.18 | |
| Questions without any passage | 272 of 572 | 25 of 572 | |

More passages can bring more evidence to the model, but also more text that does not help. The two ways of scoring share one relevance limit that was not set for both. Whether the answers get better, and whether the app still says "I do not know" when it should, was not measured. That needs a language model.
