# Can the A/B tests be trusted?

**All users and results here are simulated.** Only the assignment is real: it uses the buckets of the app. 1000 tests for each line.

| Check | Result | Expected |
|---|---:|---:|
| A/A test (800 users, both variants the same) finds a difference | 6.0% | 5 % |
| The same A/A test, but somebody looks 10 times and stops at the first difference | 20.1% | more than 5 % |
| The split check raises an alarm for a correct split | 0.0% | 0.1 % |
| A test of the planned size finds a real gain from 54 % to 64 % (379 users for each variant) | 78.1% | 80 % |

The second line is why the analysis hides the effect until the planned number of users is reached.
