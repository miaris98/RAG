# Speed of the agent and the fixed pipeline

16 questions of the `dev` set, answered by `granite4.1:3b`. Both systems answered each question directly one after the other, and the one that starts changes every time. A hot machine therefore slows down both.

| | Fixed pipeline | Agent |
|---|---:|---:|
| Median | 7.35 s | 8.77 s |
| Slowest | 17.75 s | 17.30 s |

For the same question, the agent needs +1.48 s (-1.48 to +4.57) on average, with the 95 % interval in brackets. It is not clearly different.

| Question | Fixed pipeline | Agent |
|---|---:|---:|
| ar-003 | 6.32 s | 13.67 s |
| ar-009 | 5.26 s | 17.30 s |
| md-002 | 11.78 s | 7.85 s |
| md-010 | 17.75 s | 8.44 s |
| md-105 | 7.76 s | 13.34 s |
| md-110 | 12.31 s | 7.21 s |
| pi-005 | 4.43 s | 3.21 s |
| pi-012 | 6.94 s | 10.41 s |
| sf-005 | 6.94 s | 14.50 s |
| sf-010 | 9.41 s | 11.36 s |
| sf-016 | 12.86 s | 8.30 s |
| sf-022 | 4.48 s | 4.24 s |
| sf-107 | 8.36 s | 4.97 s |
| sf-111 | 4.78 s | 12.83 s |
| un-004 | 3.85 s | 8.17 s |
| un-101 | 8.03 s | 9.10 s |
