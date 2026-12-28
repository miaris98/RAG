# Why Does an Answer Feel Slow?

Measured with `scripts/evaluate.py waiting`: the `dev` questions, one after the other, with the real search and `granite4.1:3b` on the graphics card of a laptop. It covers 58 of 65 questions. The others got an answer without the model or needed a second round.

| Part | Median | 95 % within |
| :-- | --: | --: |
| Before the model is asked | 0.8 s | 1.3 s |
| Until its first word | 0.3 s | 1.0 s |
| Until its last word | 4.6 s | 14.8 s |
| Checks after it | 0.0 s | 0.0 s |
| **The whole answer** | 6.0 s | 16.3 s |

The medians of the parts do not add up to the median of the whole.

## What this means

- **Reading the prompt** takes 0.6 s for each 1,000 tokens. The median prompt has 580 tokens. So fewer or shorter passages make the first word come earlier.
- **Writing** goes at 43 tokens per second in the middle. So a shorter answer ends earlier.
- **The user sees nothing before the end.** If the app showed each word at once, the first one would come after 1.1 s instead of 6.0 s in the middle.

The app still waits, on purpose. After the last word, it checks the sources, removes unknown links and looks for hidden marks. A word that somebody has read cannot be taken back. Meanwhile, `/query-stream` tells the user which step is running.
