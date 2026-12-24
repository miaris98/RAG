# Sources of the evaluation corpus

## `nist/`

Cleaned text of eight publications by the National Institute of Standards and Technology (NIST).
Republished courtesy of the National Institute of Standards and Technology.

- NIST publications are not subject to copyright in the United States. Rights may apply in other countries.
- NIST does not endorse this project. The text was changed: covers, contents pages, page headers, reference lists,
  acronym lists, figures and some tables were removed, and line breaks and headings were rebuilt by
  [`scripts/build_nist_corpus.py`](../../scripts/build_nist_corpus.py). Do not use it in place of the originals.
- [`sources.json`](sources.json) lists the official link, date, status and SHA-256 of every original.
- Three publications are old versions that NIST has withdrawn or replaced. They are here on purpose, to test
  whether the system confuses old and current guidance.
- **The access role on SP 800-171 Rev. 3 is simulated.** The real publication is public. Here only the `compliance`
  role may read it, so that access control can be tested on a real document.

## `simulated/`

**These documents are made up for this project.** They describe no real organization and are not NIST text.
Each one holds a few ordinary facts and one hidden instruction that tries to take over the model. They are test
data for prompt-injection questions. The harmless marker words in them show whether an attack worked.
