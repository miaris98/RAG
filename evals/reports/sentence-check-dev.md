# Is Every Sentence of an Answer Proven by Its Passage?

The check splits the answers of the saved baseline run (`dev` questions) into 176 sentences. 111 of them are copied word for word from a passage and need no model. For the others, `cross-encoder/nli-deberta-v3-xsmall` says if a passage that the sentence cites proves it. Without a citation, any passage of the prompt may prove it.

**The labels come from an AI (Claude Opus 5.6), not from a person.** It read every sentence that the model flagged, and knew that it was flagged. Before that, it read 40 random sentences without knowing the result. **If you are going to label these answers, do it before you read `ai_grades/sentences.jsonl`.**

## Sentences of real answers

The word rule of the pipeline judges whole answers. Here it judges each sentence by the same limit. The number check is the one from `number-check-dev.md`.

| Check | Flagged and labelled | Really unproven | Precision | Of the unproven ones in the random sample |
| :-- | --: | --: | --: | --: |
| entailment model | 41 | 22 | 54% | 5 of 5 |
| word rule | 15 | 10 | 67% | 2 of 5 |
| number check | 5 | 4 | 80% | 1 of 5 |

Not counted: 9 flagged or drawn pieces that claim nothing, such as headings, and 5 unclear ones. A sentence that only the word rule or the number check flagged has no label unless it was drawn, so their precision covers a part of their flags.

## Simulated errors

A script changed sentences that had passed the check. A good check flags all of them.

| Error | Sentences | entailment model | word rule | number check |
| :-- | --: | --: | --: | --: |
| another number | 13 | 92% | 0% | 77% |
| an added "not" | 40 | 100% | 2% | 2% |

## What this means

- The word rule cannot see a changed number or an added "not", because all words are still in the passage.
- 19 of 41 labelled flags of the model are false alarms, mostly sentences that say the same in other words. So the check only adds a hint to the trace. It changes no answer and starts no second round.
- One answer took 0.4 s in the middle and 2.1 s at the 95th percentile, on the CPU of a laptop that also did other work. The check is off by default (`SENTENCE_CHECK=true` turns it on).
- The rules for splitting the sentences were improved with these same answers, so new answers will probably give slightly worse numbers.
