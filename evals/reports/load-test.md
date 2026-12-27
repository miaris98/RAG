# How Much Traffic the Search Can Take

Measured with `scripts/load_test.py` on a laptop with 8 processor threads and 5,167 passages, through the real HTTP API, without a language model. The requests arrive independently of each other. An answer is in time if it comes within 2 seconds after the planned start. It counts as failed if it holds other passages than without load. After the first rate at which fewer than half of the answers are in time, the test stops. The numbers of one short run vary, so only large differences mean something.

| Version | Requests per second | Sent | Failed | In time | Good answers per second | Median | 95 % within |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| before | 1 | 24 | 0 | 83% | 0.7 | 1.27 s | 2.41 s |
| before | 1.5 | 33 | 0 | 30% | 0.3 | 2.42 s | 3.87 s |
| after | 1 | 24 | 0 | 100% | 0.8 | 0.53 s | 0.88 s |
| after | 1.5 | 33 | 0 | 100% | 1.1 | 0.84 s | 1.66 s |
| after | 2 | 59 | 0 | 41% | 0.8 | 3.80 s | 7.82 s |

The highest rate at which 95 % of the answers came in time:

- before: none of the tested rates
- after: 1.5 per second

## While a long document is added

One search per second, and one new document with several hundred passages.

| Version | Adding took | Searches in time | Search, 95 % within | Slowest search | Slowest health check |
| :-- | --: | --: | --: | --: | --: |
| before | 15.0 s | 7% | 12.63 s | 14.77 s | 14.30 s |
| after | 19.8 s | 93% | 2.40 s | 2.50 s | 0.09 s |
