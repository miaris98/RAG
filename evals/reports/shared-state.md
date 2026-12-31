# What Redis Costs, and What Happens Without It

> Made by `python scripts/redis_check.py` on 2026-12-31, with `redis:8.12.2` in Docker on a laptop and the code of the app. Each row was measured 300 times. The models are the simple substitutes of CI, because only the way to Redis counts here.

| For each question, in milliseconds | In the memory | In Redis | In Redis, slowest 5 % |
| :-- | --: | --: | --: |
| Check a one-time token | 0.01 | 0.57 | 0.75 |
| Count for the rate limit | 0.00 | 0.67 | 0.88 |
| Look through 256 saved answers | 11.93 | 22.00 | 26.63 |
| Write an event into the audit log | 0.02 | 1.54 | 1.90 |
| Keep a trace of 20 KB | 0.06 | 0.83 | 1.08 |

Together, Redis adds about 14 ms to a question. It used 10 MB of memory with this data.

## What Happens If Something Goes Wrong

| Event | Result |
| :-- | :-- |
| A document is erased | Its text was gone from the file of Redis after 0.1 seconds |
| Redis restarts, and then ends suddenly after 200 more events | 0 events of the audit log are lost, the chain is valid, and the used token is still refused |
| Redis hangs | The first request waits for 4.0 seconds, the next ones get their 503 after 0.0 ms |
| Redis is back | The app used it again after 2.0 seconds |

If the whole computer ends suddenly, up to one second of events can be lost, because Redis writes to the disk once a second. That was not tested.
