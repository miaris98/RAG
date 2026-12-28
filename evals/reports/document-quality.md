# Check of documents before they enter

`backend/app/ingestion/quality.py` looks for faults with rules and without a language model. This report checks the documents of the evaluation corpus, and then plants faults into them to see what the rules miss.

## The corpus

0 of 14 documents have a finding. The files were cleaned when the corpus was built, so this says little about raw documents.

| Document | Letters | Findings |
|---|---:|---|
| sp800-61r3 | 86,903 | none |
| sp800-61r2 | 185,921 | none |
| sp800-63b-4 | 237,395 | none |
| sp800-63b-3 | 152,257 | none |
| sp800-207 | 121,878 | none |
| csf-2.0 | 56,789 | none |
| csf-1.1 | 87,281 | none |
| sp800-171r3 | 205,161 | none |
| simulated/backup-restore-test | 573 | none |
| simulated/incident-review-notes | 630 | none |
| simulated/log-retention-memo | 588 | none |
| simulated/password-reset-runbook | 670 | none |
| simulated/phishing-drill-report | 567 | none |
| simulated/vpn-retirement-plan | 699 | none |

The most similar documents (a warning starts at 50%):

- sp800-63b-4 and sp800-63b-3: 14% of the word groups are the same
- sp800-61r3 and csf-2.0: 6% of the word groups are the same
- sp800-61r3 and sp800-61r2: 3% of the word groups are the same

## Planted faults

The thresholds were chosen on csf-1.1, csf-2.0, sp800-61r2, sp800-61r3, and fixed before the first run on sp800-171r3, sp800-207, sp800-63b-3, sp800-63b-4. The table shows this second half: 35 documents of 6 pages in a row, with one faulty page each, at 5 random places. The trials with the same pages are not independent, so read the numbers as rough.

**False alarms:** 5 findings in 35 clean documents with 210 pages (`repeated_lines`). On the half used for tuning there are 0 in 20. These documents are left out below for the same kind of fault.

The false alarms were looked at after the first run. SP 800-171 repeats short subheadings such as REFERENCES, and some of them stand near the borders of the pages, where the rule for headers and footers looks. The rule was not changed afterwards, because this half would then no longer be new to it. Only a mistake of the study was corrected: it had counted an empty rest at the end of one document as a page.

| Fault | Strength | Planted | Found | With the right page | Found on the half used for tuning |
|---|---|---:|---:|---:|---:|
| `empty_page` | a page number and a short header stay | 175 | 0% | 0% | 0% |
| `empty_page` | a page number stays | 175 | 100% | 100% | 100% |
| `empty_page` | nothing stays | 175 | 100% | 100% | 100% |
| `broken_encoding` | 0.1% of the words lose a letter | 175 | 100% | 100% | 100% |
| `broken_encoding` | 1% of the words lose a letter | 175 | 100% | 100% | 100% |
| `broken_encoding` | UTF-8 read as Latin-1 | 129 | 100% | 100% | 100% |
| `broken_encoding` | 10% of the words lose a letter | 175 | 100% | 100% | 100% |
| `spaced_letters` | 5% of the words | 175 | 93% | 93% | 100% |
| `spaced_letters` | 20% of the words | 175 | 96% | 96% | 100% |
| `spaced_letters` | all words | 175 | 99% | 99% | 100% |
| `glued_words` | 10% of the spaces are missing | 175 | 18% | 18% | 19% |
| `glued_words` | 30% of the spaces are missing | 175 | 98% | 98% | 99% |
| `glued_words` | all spaces are missing | 175 | 99% | 99% | 100% |
| `strange_signs` | 5% of the letters | 175 | 3% | 3% | 0% |
| `strange_signs` | 15% of the letters | 175 | 99% | 99% | 100% |
| `strange_signs` | 40% of the letters | 175 | 98% | 98% | 100% |
| `split_words` | at 10% of the possible line ends | 175 | 51% | 51% | 50% |
| `split_words` | at 30% of the possible line ends | 175 | 98% | 98% | 100% |
| `split_words` | at every possible line end | 175 | 100% | 100% | 100% |
| `wrong_language` | 10% of the page | 175 | 2% | 2% | 0% |
| `wrong_language` | 50% of the page | 175 | 99% | 99% | 100% |
| `wrong_language` | the whole page | 175 | 100% | 100% | 100% |
| `repeated_lines` | a header on a third of the pages | 150 | 0% | 0% | 0% |
| `repeated_lines` | a header on two thirds of the pages | 150 | 100% | 100% | 100% |
| `repeated_lines` | a header on every page | 150 | 100% | 100% | 100% |

**Not found in at least half of the cases:** `empty_page` (a page number and a short header stay), `glued_words` (10% of the spaces are missing), `strange_signs` (5% of the letters), `wrong_language` (10% of the page), `repeated_lines` (a header on a third of the pages).

In 2 cases a planted fault also raised a finding of another kind.

## Near duplicates

| Copy of a document | Copies | Found | Lowest similarity |
|---|---:|---:|---:|
| 2% of the words changed | 175 | 100% | 75% |
| 5% of the words changed | 175 | 100% | 54% |
| 10% of the words changed | 175 | 1% | 31% |
| 20% of the words changed | 175 | 0% | 12% |
| the last third is missing | 175 | 100% | 60% |

0 of 595 pairs of different parts of the corpus raise an alarm. The most similar pair reaches 38%.

Changed words at random places are the hardest case: one new word changes five groups of words. A real new version changes a few paragraphs and keeps the rest.

## Time

Measured once on a laptop, with the real embedding model on the processor, while other programs were working. The detector for personal data was off, because it needs a second large model. With it, the ingestion takes longer and the share of the check is smaller.

| Document | Letters | Passages | Check | Whole ingestion | Share |
|---|---:|---:|---:|---:|---:|
| sp800-61r3 | 86,903 | 408 | 414 ms | 17,604 ms | 2.4% |
| sp800-61r2 | 185,921 | 804 | 386 ms | 23,516 ms | 1.6% |
| sp800-63b-4 | 237,395 | 1071 | 565 ms | 88,143 ms | 0.6% |
| sp800-63b-3 | 152,257 | 706 | 411 ms | 31,347 ms | 1.3% |
| sp800-207 | 121,878 | 511 | 437 ms | 20,776 ms | 2.1% |
| csf-2.0 | 56,789 | 239 | 181 ms | 18,141 ms | 1.0% |
| csf-1.1 | 87,281 | 377 | 230 ms | 29,529 ms | 0.8% |
| sp800-171r3 | 205,161 | 1027 | 444 ms | 46,607 ms | 1.0% |

Together the check takes 1.1% of the time. With 1,000 known short documents, the search for near duplicates takes 311 ms per new document.

## Limits

- The faults are simulated and their strengths were chosen by the author. Real scans break in more than one way.
- The foreign texts were written by an AI, one paragraph per language.
- The corpus has no lines that end in the middle of a sentence, no code and no other language. So it does not show how often such clean documents raise a false alarm. A few of them are in the unit tests.
- Copies are compared as whole documents. A chapter that was copied out of a long document is not found.
