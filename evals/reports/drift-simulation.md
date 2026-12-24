# How much drift does the monitor notice?

**The traffic is simulated:** questions are drawn at random from small lists, 200 times for each value. The vectors come from the real embedding model. An alarm means PSI above 0.25 for `query_embedding`.

| Share of new questions in a window of 200 | About live service data | About cooking, sport and travel |
|---:|---:|---:|
| 10% | 2% | 2% |
| 25% | 30% | 66% |
| 50% | 100% | 100% |

| Window size | False alarms, nothing changed |
|---:|---:|
| 50 | 44% |
| 100 | 6% |
| 200 | 0% |

The monitor is quiet if nothing changes, and it notices a large change. It misses a small one. Real traffic changes with the time of day and the season, so expect more false alarms than here.
