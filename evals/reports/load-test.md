# How Much Traffic the Search Can Take

Measured with `scripts/load_test.py` on a laptop with 8 processor threads and 5,167 passages, through the real HTTP API, without a language model. The requests arrive independently of each other. An answer is in time if it comes within 2 seconds after the planned start. It counts as failed if it holds other passages than without load. After the first rate at which fewer than half of the answers are in time, the test stops. The numbers of one short run vary, so only large differences mean something.

| Version | Requests per second | Sent | Failed | In time | Good answers per second | Median | 95 % within |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| before | 1 | 24 | 0 | 83% | 0.7 | 1.27 s | 2.41 s |
| before | 1.5 | 33 | 0 | 30% | 0.3 | 2.42 s | 3.87 s |
| after | 1 | 24 | 0 | 100% | 0.8 | 0.53 s | 0.88 s |
| after | 1.5 | 33 | 0 | 100% | 1.1 | 0.84 s | 1.66 s |
| after | 2 | 59 | 0 | 41% | 0.8 | 3.80 s | 7.82 s |
| now | 1 | 24 | 0 | 100% | 0.8 | 0.52 s | 0.74 s |
| now | 1.5 | 33 | 0 | 100% | 1.1 | 0.76 s | 1.51 s |
| now | 2 | 59 | 0 | 51% | 1.0 | 1.97 s | 5.19 s |
| now | 2.5 | 86 | 0 | 23% | 0.7 | 6.94 s | 11.51 s |
| onnx | 1 | 24 | 0 | 100% | 0.8 | 0.26 s | 0.47 s |
| onnx | 1.5 | 33 | 0 | 100% | 1.1 | 0.31 s | 0.58 s |
| onnx | 2 | 59 | 0 | 100% | 2.0 | 0.31 s | 0.58 s |
| onnx | 2.5 | 86 | 0 | 100% | 2.9 | 0.34 s | 0.60 s |
| onnx | 3 | 80 | 0 | 100% | 2.7 | 0.32 s | 0.68 s |
| onnx | 4 | 121 | 0 | 100% | 4.0 | 0.41 s | 0.70 s |
| onnx | 6 | 202 | 0 | 35% | 2.3 | 2.69 s | 6.89 s |

The names of the versions:

- before: one lock for the whole search
- after: every search reads a snapshot of the index
- now: the same way, measured again before specification 003
- onnx: the reranker in the ONNX format, with four questions at a time (specification 003, step 2)

The highest rate at which 95 % of the answers came in time:

- before: none of the tested rates
- after: 1.5 per second
- now: 1.5 per second
- onnx: 4 per second

## While a long document is added

One search per second, and one new document with several hundred passages.

| Version | Adding took | Searches in time | Search, 95 % within | Slowest search | Slowest health check |
| :-- | --: | --: | --: | --: | --: |
| before | 15.0 s | 7% | 12.63 s | 14.77 s | 14.30 s |
| after | 19.8 s | 93% | 2.40 s | 2.50 s | 0.09 s |
| now | 17.9 s | 93% | 2.07 s | 2.13 s | 0.14 s |
| onnx | 17.8 s | 100% | 0.83 s | 0.94 s | 0.17 s |

## Where the time goes (now)

The mean of 20 searches, one after the other.

| Part of a search | Time | Share |
| :-- | --: | --: |
| Reranker | 412 ms | 83% |
| Search for names (entity graph) | 20 ms | 4% |
| Search by meaning, with the vector of the question | 20 ms | 4% |
| Search for words | 19 ms | 4% |
| Everything else, also the network | 17 ms | 3% |
| Checking the rights | 5 ms | 1% |
| Joining the three searches | 2 ms | 0% |

## The memory of one API process (now)

What each step of the start adds to the memory that only this process uses. The privacy filter is off.

| Step | Adds |
| :-- | --: |
| Python and the app | 339 MB |
| Search model | 688 MB |
| Reranker | 93 MB |
| Passages, vectors, keyword search and entity graph | 149 MB |
| The first 20 searches | 172 MB |
| Together | 1,441 MB |

## Where the time goes (onnx)

The mean of 20 searches, one after the other.

| Part of a search | Time | Share |
| :-- | --: | --: |
| Reranker | 183 ms | 69% |
| Search by meaning, with the vector of the question | 26 ms | 10% |
| Search for words | 23 ms | 9% |
| Search for names (entity graph) | 22 ms | 8% |
| Checking the rights | 5 ms | 2% |
| Everything else, also the network | 5 ms | 2% |
| Joining the three searches | 3 ms | 1% |

## The memory of one API process (onnx)

What each step of the start adds to the memory that only this process uses. The privacy filter is off.

| Step | Adds |
| :-- | --: |
| Python and the app | 339 MB |
| Search model | 687 MB |
| Reranker | 50 MB |
| Passages, vectors, keyword search and entity graph | 146 MB |
| The first 20 searches | 46 MB |
| Together | 1,267 MB |
