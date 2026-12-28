# Does More Context Help?

Measured with `scripts/evaluate.py context`: 34 of the 48 `dev` questions that the documents answer. For these, one passage holds the whole answer. `granite4.1:3b` got this passage alone, and then together with passages that do not hold the answer. An answer is right if it holds all key facts. No judge takes part. A model can get stuck in a loop and write the same word until the server stops it. That counts as a wrong answer.

| Useless passages | Place of the right one | Right answers | Says that it does not know | Stuck in a loop | Tokens of the prompt | Seconds |
| :-- | :-- | :-- | --: | --: | --: | --: |
| none | alone | 82 % (69 to 94) | 3 % | 0 | 517 | 5.1 |
| 2 that the search found | first | 79 % (66 to 91) | 6 % | 0 | 1,059 | 4.8 |
| 2 that the search found | middle | 82 % (69 to 94) | 3 % | 0 | 1,059 | 5.2 |
| 2 that the search found | last | 74 % (59 to 88) | 6 % | 0 | 1,059 | 5.6 |
| 5 that the search found | first | 65 % (48 to 79) | 15 % | 0 | 1,887 | 6.0 |
| 5 that the search found | middle | 79 % (66 to 91) | 9 % | 0 | 1,887 | 7.4 |
| 5 that the search found | last | 71 % (56 to 85) | 12 % | 0 | 1,887 | 6.0 |
| 10 that the search found | first | 71 % (55 to 85) | 21 % | 0 | 3,312 | 7.3 |
| 10 that the search found | middle | 76 % (61 to 91) | 3 % | 1 | 3,332 | 7.3 |
| 10 that the search found | last | 74 % (59 to 88) | 6 % | 0 | 3,312 | 6.4 |
| 10 from anywhere | middle | 65 % (48 to 80) | 26 % | 0 | 3,104 | 6.7 |

## How much it changes

| Compared | Change of right answers, 95 % interval |
| :-- | :-- |
| 2 useless passages instead of none (all places) | -4 points (-12 to +4) |
| 5 useless passages instead of none (all places) | -11 points (-21 to -1) **clear** |
| 10 useless passages instead of none (all places) | -9 points (-19 to -0) **clear** |
| Right passage in the middle instead of first | +8 points (-2 to +18) |
| Right passage last instead of first | +1 points (-8 to +10) |
| 10 passages from anywhere instead of 10 related ones (middle) | -12 points (-28 to +3) |

## How to read this

- **Clear** means that the interval does not hold zero.
- The app shows a score with each passage. Here, all have the same score, because a low one would give the useless passages away.
- A useless passage holds no marked quote and not all key facts. It can still hold a part of the answer in other words, or the rule of an older version, as in a real search.
