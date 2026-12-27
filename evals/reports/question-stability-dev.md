# The same question in another form

## What was measured

Real users make typing errors, write everything in capitals or say please. The meaning stays the same, so the search should find the same passages.

- 48 of the 65 `dev` questions count, from 41 groups on the same facts. The other questions have no passage to find.
- The whole search ran with the real embedding model and the real reranker. No language model ran.
- **Stability:** the share of the 5 sections for the unchanged question that are found again. 1 means all of them. The order does not count.
- **Evidence recall** and **MRR** say if the right passages are among the 5. They matter more: a search may find other passages that are as good.
- **Typos** are simulated by rules, with 5 random versions of each question: two letters swapped, one left out, one typed twice, or the key next to it. They hit words of at least 5 letters, and never an id or a word with a digit.
- **Other word order** only moves a part such as "According to X" to the other end of the sentence. Questions without such a part are left out, and the gains compare the same questions.
- The gains are differences for each question, with 95 % intervals that draw whole groups of questions.

## How stable is the search today?

| Change | Questions | Stability | 95 % interval | Evidence recall | Gain | MRR | Gain |
|---|---:|---:|---|---:|---|---:|---|
| unchanged | 48 | 1.000 |  | 0.698 |  | 0.743 |  |
| one typo | 48 | 0.715 | 0.683 to 0.744 | 0.700 | +0.002 (-0.037 to +0.042), not clear | 0.711 | -0.032 (-0.079 to +0.018), not clear |
| two typos | 47 | 0.633 | 0.596 to 0.673 | 0.691 | +0.000 (-0.051 to +0.052), not clear | 0.684 | -0.053 (-0.115 to +0.005), not clear |
| upper case | 48 | 0.938 | 0.898 to 0.972 | 0.698 | no question changed | 0.733 | -0.010 (-0.035 to +0.000), not clear |
| lower case | 48 | 1.000 | 0.914 to 1.000 | 0.698 | no question changed | 0.743 | no question changed |
| no punctuation | 48 | 0.892 | 0.855 to 0.929 | 0.719 | +0.021 (+0.000 to +0.070), not clear | 0.740 | -0.003 (-0.058 to +0.067), not clear |
| polite words around it | 48 | 0.704 | 0.637 to 0.765 | 0.677 | -0.021 (-0.108 to +0.060), not clear | 0.703 | -0.040 (-0.109 to +0.023), not clear |
| other word order | 7 | 0.743 | 0.571 to 0.886 | 0.429 | no question changed | 0.429 | no question changed |

## With corrected typos

The app can correct typos with the words of the passages that the caller may read (`backend/app/retrieval/spelling.py`).

### Added, the reranker reads the original

| Change | Stability | Evidence recall | Gain over no correction | MRR | Gain over no correction |
|---|---:|---:|---|---:|---|
| unchanged | 0.975 | 0.698 | no question changed | 0.743 | no question changed |
| one typo | 0.741 | 0.708 | +0.008 (-0.009 to +0.028), not clear | 0.727 | +0.016 (-0.009 to +0.039), not clear |
| two typos | 0.677 | 0.687 | -0.004 (-0.038 to +0.024), not clear | 0.705 | +0.021 (-0.008 to +0.053), not clear |
| upper case | 0.917 | 0.677 | -0.021 (-0.068 to +0.000), not clear | 0.712 | -0.021 (-0.068 to +0.000), not clear |
| lower case | 0.975 | 0.698 | no question changed | 0.743 | no question changed |
| no punctuation | 0.888 | 0.719 | no question changed | 0.740 | no question changed |
| polite words around it | 0.696 | 0.698 | +0.021 (+0.000 to +0.068), not clear | 0.707 | +0.004 (+0.000 to +0.014), not clear |
| other word order | 0.714 | 0.429 | no question changed | 0.429 | no question changed |

### Added, the reranker reads the corrected question

| Change | Stability | Evidence recall | Gain over no correction | MRR | Gain over no correction |
|---|---:|---:|---|---:|---|
| unchanged | 0.963 | 0.698 | no question changed | 0.729 | -0.014 (-0.047 to +0.000), not clear |
| one typo | 0.816 | 0.713 | +0.012 (-0.014 to +0.038), not clear | 0.729 | +0.018 (-0.034 to +0.062), not clear |
| two typos | 0.779 | 0.696 | +0.004 (-0.038 to +0.044), not clear | 0.707 | +0.023 (-0.031 to +0.074), not clear |
| upper case | 0.912 | 0.677 | -0.021 (-0.068 to +0.000), not clear | 0.698 | -0.035 (-0.091 to +0.000), not clear |
| lower case | 0.963 | 0.698 | no question changed | 0.729 | -0.014 (-0.047 to +0.000), not clear |
| no punctuation | 0.892 | 0.698 | -0.021 (-0.070 to +0.000), not clear | 0.704 | -0.036 (-0.101 to +0.000), not clear |
| polite words around it | 0.692 | 0.698 | +0.021 (+0.000 to +0.068), not clear | 0.707 | +0.004 (+0.000 to +0.014), not clear |
| other word order | 0.714 | 0.429 | no question changed | 0.429 | no question changed |

### Instead of the original

| Change | Stability | Evidence recall | Gain over no correction | MRR | Gain over no correction |
|---|---:|---:|---|---:|---|
| unchanged | 0.954 | 0.698 | no question changed | 0.729 | -0.014 (-0.047 to +0.000), not clear |
| one typo | 0.895 | 0.698 | -0.002 (-0.033 to +0.029), not clear | 0.723 | +0.012 (-0.043 to +0.059), not clear |
| two typos | 0.877 | 0.696 | +0.004 (-0.040 to +0.044), not clear | 0.711 | +0.027 (-0.035 to +0.085), not clear |
| upper case | 0.904 | 0.677 | -0.021 (-0.068 to +0.000), not clear | 0.698 | -0.035 (-0.091 to +0.000), not clear |
| lower case | 0.954 | 0.698 | no question changed | 0.729 | -0.014 (-0.047 to +0.000), not clear |
| no punctuation | 0.883 | 0.698 | -0.021 (-0.070 to +0.000), not clear | 0.704 | -0.036 (-0.101 to +0.000), not clear |
| polite words around it | 0.700 | 0.698 | +0.021 (-0.033 to +0.095), not clear | 0.695 | -0.008 (-0.038 to +0.017), not clear |
| other word order | 0.743 | 0.429 | no question changed | 0.429 | no question changed |

What happened to the words. It is the same for every way of using them:

| Change | Typos | Right word | Wrong word | Not corrected | Right words that were changed |
|---|---:|---:|---:|---:|---:|
| unchanged | 0 | 0 | 0 | 0 | 11 |
| one typo | 240 | 155 | 9 | 76 | 50 |
| two typos | 470 | 326 | 19 | 125 | 44 |
| upper case | 0 | 0 | 0 | 0 | 11 |
| lower case | 0 | 0 | 0 | 0 | 11 |
| no punctuation | 0 | 0 | 0 | 0 | 11 |
| polite words around it | 0 | 0 | 0 | 0 | 59 |
| other word order | 0 | 0 | 0 | 0 | 2 |

## Harm to right words that the documents do not hold

Each of the 14 documents was taken out once, and its words were corrected with the words of the others. 2046 of its 14786 different words of at least 5 letters are not in the others. Of these, 417 (20.4%) were changed although they are taken as right. This is what happens to a question about something that the documents do not cover.

Examples: completing -> computing, enumerating -> enumeration, subjective -> objective, raise -> arise, coming -> coping, resent -> present, unchanged -> changed, lynes -> lines.

## Time

The 5167 passages hold 5791 different words. Correcting one question took 1.9 ms in the middle and 4.2 ms at the 95th percentile. The first question after a change of the documents also makes the list of words, which took 300 ms.

## What it means

- **One typo:** 29% of the passages are replaced by others, but evidence recall changes only by +0.002. 65% of the typos got the right word. This brings stability from 0.715 to 0.816, and evidence recall changes by +0.012.
- **Two typos:** 37% of the passages are replaced by others, but evidence recall changes only by +0.000. 69% of the typos got the right word. This brings stability from 0.633 to 0.779, and evidence recall changes by +0.004.
- **Right words that were changed in the unchanged questions:** apart -> part, authorised -> authorized, batch -> match, centre -> center, factory -> factor, recognising -> recognizing, risky -> risk, seven -> even, suffering -> offering, synchronised -> synchronized, tying -> typing.
- **With polite words around it, also:** thanks -> thinks.
- The ways of using the corrections differ by less than their uncertainty, so "best" means little here.

## Decision

Rule, fixed before the first real run: the way with the highest evidence recall for typos is the best one. It is only on by default if evidence recall gets clearly better for both kinds of typos, and if no question without a typo returns anything else than before.

- Best way: **added, the reranker reads the corrected question**.
- Against it: the search changed for the kind "unchanged". Evidence recall: no question changed.
- Against it: for one typo, the gain in evidence recall is not clear.
- Against it: for two typos, the gain in evidence recall is not clear.
- Against it: the search changed for the kind "upper case". Evidence recall: -0.021 (-0.068 to +0.000), not clear.
- Against it: the search changed for the kind "lower case". Evidence recall: no question changed.
- Against it: the search changed for the kind "no punctuation". Evidence recall: -0.021 (-0.070 to +0.000), not clear.
- Against it: the search changed for the kind "polite words around it". Evidence recall: +0.021 (+0.000 to +0.068), not clear.
- Against it: the search changed for the kind "other word order". Evidence recall: no question changed.
- So it stays **off by default** (`CORRECT_TYPOS=false`).

## How far to trust this

- 48 questions are few. One question more or less changes a score by about 0.021.
- The typos are simulated. Real ones are different: people also confuse words that sound the same, and phones correct typos into other right words.
- The typos were made with the same four kinds of mistakes that the corrector looks for. This helps it.
- The questions were drafted by Claude and are long. In a short question, one typo hits a larger part.
- Many intervals were computed. With this many, about one in twenty is "clear" by luck.
