# Six Ways to Rerank

Step 2 of [specification 003](../../specs/003-scale-out/plan.md). The rule was committed before the run, and it stands at the top of [`reranker_ways.py`](../../backend/app/evaluation/reranker_ways.py).

## What was measured

- The 48 `dev` questions that the documents answer, each with the 15 passages that the search hands to the reranker.
- Speed: the reranking alone, without the rest of the search. Eight callers send the next question as soon as they have an answer. The median of three rounds of 5 seconds.
- One laptop with 4 cores (8 threads) and a small graphics card (RTX 3050 with 4 GB).
- PyTorch and ColBERT take one question at a time, because their tokenizer does not allow more. The app does the same.
- ONNX takes 4 questions at a time, and one passage after the other. The app does the same.
- The memory of a service is that of its whole container. PyTorch itself is not counted, because the search model needs it too. That of ONNX was read after eight callers had used it for 3 seconds.
- **This is the second run, and the first one chose the same way.** It gave ONNX all 15 passages of a question at once. With 8 bits it answered 6.2 questions per second, and four questions at a time let its memory grow to 1,116 MB. The first report said 170 MB, because it had only looked at one question at a time.
- ColBERT has the vectors of all passages ready. Its scores were moved to the range of the old ones.
- **TEI on the processor was only in the first run.** It answered 1.8 questions per second with the scores of PyTorch. Docker and the study together need too much memory for this laptop.
- **TEI on the graphics card is missing.** The computer crashed during the first run of this comparison. The likely trigger was a mistake in the study, which used up the memory. It is repaired, but the card was left out to be careful. The language model needs it anyway.

| Way | Questions per second, 8 people ask | One question alone | More memory | Other parts | Same passages as today | Largest difference of a score |
| :-- | --: | --: | --: | --: | --: | --: |
| PyTorch (today) | 2.3 | 416 ms | 93 MB | 0 | 100% | - |
| ONNX, 32 bits | 5.4 | 328 ms | 143 MB | 0 | 100% | 0.000 |
| ONNX, 8 bits | 10.7 | 170 ms | 101 MB | 0 | 81% | 0.768 |
| ColBERT | 39.8 | 28 ms | 219 MB | 0 | 27% | - |
| No reranker | no limit | 0 ms | 0 MB | 0 | 8% | - |

## The evidence

| Way | Evidence recall, `dev` | Difference to today |
| :-- | --: | :-- |
| PyTorch (today) | 0.740 |  |
| ONNX, 32 bits | 0.740 | none on any question |
| ONNX, 8 bits | 0.740 | +0.000 (-0.032 to +0.032), not clear |
| ColBERT | 0.729 | -0.010 (-0.082 to +0.050), not clear |
| No reranker | 0.760 | +0.021 (-0.053 to +0.094), not clear |

## Decision

The app uses **ONNX, 8 bits**.

- **ColBERT:** a loss of more than 0.05 of the evidence is possible.
- **No reranker:** a loss of more than 0.05 of the evidence is possible.
- **PyTorch (today):** it is more than 20 % slower than ONNX, 8 bits.
- **ONNX, 32 bits:** it is more than 20 % slower than ONNX, 8 bits.
- **ONNX, 8 bits:** it is the fastest.

## Once more with the test questions

The 34 `test` questions that the documents answer had no part in the decision, and they were asked once. Evidence recall is 0.721 for PyTorch and 0.750 for ONNX, 8 bits (+0.029, 95 % interval +0.000 to +0.094). They confirm the decision.
