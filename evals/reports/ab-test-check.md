# Can the A/B tests be trusted?

**All users and results here are simulated.** Only the assignment is real: it uses the buckets of the app. 1000 tests for each line.

| Check | Result | Expected |
|---|---:|---:|
| A/A test (800 users, both variants the same) finds a difference | 6.0% | 5 % |
| The same A/A test, but somebody looks 10 times and stops at the first difference | 20.1% | more than 5 % |
| Ten looks at the same A/A test, with the wider interval for early looks | 1.4% | at most 5 % |
| The split check raises an alarm for a correct split | 0.0% | 0.1 % |
| A test of the planned size finds a real gain from 54 % to 64 % (379 users for each variant) | 78.1% | 80 % |

The second line is why the analysis hides the effect until the planned number of users is reached.

## Looking early

A plan with `early_looks` may be read at any time. Its interval is wider, so the test may need more users in the end: at most 1,452 instead of 758. But it can stop as soon as the effect is clear. Here somebody looks ten times. The test was planned to see 10 points.

| Real gain | Found | Users on average, both variants | Compared with the fixed 758 | Gain that is shown |
|---:|---:|---:|---:|---:|
| +5 points | 19.2% | 1,362 | +80% | +11.5 points |
| +10 points | 86.1% | 933 | +23% | +12.6 points |
| +15 points | 100.0% | 533 | -30% | +16.8 points |
| +20 points | 100.0% | 353 | -53% | +21.8 points |

**Early looks save users only if the effect is larger than planned.** And whoever stops at the first clear look sees a gain that is too large, because the test stops at a good moment.

## Using what is known from before the test (CUPED)

800 users, five rated answers of each before the test and five during it, and a real gain of 5 points. The adjustment removes what the earlier answers already say about a user.

| How much users differ | Correlation of before and during | Width of the interval | Users needed | Gain found without | Gain found with | False alarms |
|---:|---:|---:|---:|---:|---:|---:|
| 5 points | 0.05 | 100% | 100% | 87.4% | 87.5% | 4.6% |
| 15 points | 0.33 | 94% | 89% | 80.8% | 84.0% | 4.6% |
| 30 points | 0.74 | 67% | 45% | 54.8% | 86.5% | 5.1% |

**It helps only if users differ much from each other.** The app cannot use it yet: it stores a hash that differs for each test, so it knows nothing about a user from before. That protects the user, and it would have to change first.
