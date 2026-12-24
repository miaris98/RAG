# Does the agent help, if it gets the harder questions?

**The traffic is simulated,** so the truth is known: the agent gives **+10 points** more right answers for every question. 500 runs with 4000 questions each. All numbers are points of 100.

## The log holds the reason of the router

The router sends hard questions to the agent more often, and the difficulty is logged.

| Estimate | One run, 95 % interval | Mean of all runs | Interval holds the truth |
|---|---|---:|---:|
| Simple comparison of the log | -7.5 (-10.5 to -4.5) | -7.9 | 0% |
| Log, weighted by the propensity score | +10.9 (+7.2 to +14.5) | +9.9 | 96% |
| Randomised A/B test | +10.2 (+7.2 to +13.2) | +10.0 | 93% |

The simple comparison says that the agent hurts, because it compares hard questions with easy ones. Weighting repairs this, but its interval is wider than the one of a randomised test with the same number of questions.

## The router also uses a reason that nobody logged

For example, angry users are sent to the agent, and their questions fail more often.

| Estimate | One run, 95 % interval | Mean of all runs | Interval holds the truth |
|---|---|---:|---:|
| Simple comparison of the log | -10.6 (-13.6 to -7.5) | -11.8 | 0% |
| Log, weighted by the propensity score | +3.0 (-0.9 to +6.8) | +3.0 | 5% |
| Randomised A/B test | +12.2 (+9.1 to +15.2) | +9.9 | 94% |

Now the weighted estimate is wrong too, and nothing in the log shows it. Only the randomised test is still right.
