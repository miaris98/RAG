"""Checks every sentence of an answer against the passages that it cites, with a small model for entailment.

Such a model reads two texts and says if the first one proves the second. The word rule of the pipeline only counts
words that also stand in the passages, so "at least 8" and "at least 80", or "must" and "must not", look the same to it.

The check changes no answer, because about half of the sentences that it reports are fine:
evals/reports/sentence-check-dev.md
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterator, List, Optional, Sequence, Tuple

from app.guardrails.number_check import CITATION
from app.retrieval.reranker import tokenize_content_words

MODEL = "cross-encoder/nli-deberta-v3-xsmall"
ENTAILMENT = 1  # the model answers with contradiction, entailment and neutral, in this order
PROVEN = 0.5
AROUND = 1  # sentences before and after, because "it" and "this" need them
PLACES = 3  # so many places of the passages are compared with one sentence
SHORTEST = 4  # words. Anything shorter is a heading or a "Yes."

BESIDES = re.compile(  # headings, and lines that a model copied from the prompt
    r"^\s*(?:(?:\[Doc \d+\] )?Title:.*|.*\bChunkID:.*|Content:\s*|\[Document:.*|#{1,6} .*|[A-Z_]{12,}"
    r"|(?:Figure|Fig\.|Table) \d+[.:].*|\W*(?:Doc \d+\W+)?NIST SP [\w-]+(?: Rev\. \d+)?\W*:.*)$",
    re.MULTILINE,
)
SENTENCE_END = re.compile(
    r"(?<!\bRev\.)(?<!\bSec\.)(?<!\bFig\.)(?<!\bNo\.)(?<!\bvs\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bet al\.)"
    r"(?:(?<=[.!?])|(?<=[.!?][\"”']))\s+(?=[A-Z\[\"“(*\d-])|\n+"
)
NOT_INTERNAL = re.compile(r"(?im)^\W*(?:according to the internet|comparison)\b")
INTRODUCTION = re.compile(  # "[Doc 1] states that ...": what follows is the claim
    r"^\W*(?:(?:additionally|also|furthermore|however|similarly),?\s+)?(?:(?:it|this|which)\s+)?(?:also\s+)?(?:states|notes|says|explains|specifies|mentions|describes|adds)(?:\s+that\b[\s:,]*|[\s:,]*(?=[\"“]))",
    re.IGNORECASE,
)
WITH_ITS_WORDS = re.compile(  # "According to [Doc 1], ...": without the mark, the first words make no sense
    rf"(?:\b(?:according to|as \w+ in|based on|per|from|in|by|see)\s+)?(?:{CITATION.pattern})(?:\s*,)?", re.IGNORECASE
)
NO_CLAIM = re.compile(r"do(?:es)? not (?:contain|mention|provide|specify|state)|no relevant|not found in|\?$", re.IGNORECASE)

Prove = Callable[[List[Tuple[str, str]]], Sequence[float]]


@dataclass(frozen=True)
class Claim:
    text: str
    cited: Tuple[int, ...]  # numbers of the passages. Empty if the sentence names none


@dataclass(frozen=True)
class Verdict:
    claim: Claim
    proof: float  # how sure the model is that a cited passage proves the sentence, or any passage if none is cited
    elsewhere: bool  # only a passage that the sentence does not cite proves it

    @property
    def proven(self) -> bool:
        return self.proof >= PROVEN


def claims_of(answer: str) -> List[Claim]:
    """The sentences that say something about the documents."""
    internal = NOT_INTERNAL.split(answer)[0]
    claims: List[Claim] = []
    for raw in SENTENCE_END.split(BESIDES.sub("", internal)):
        marks = " ".join(CITATION.findall(raw or ""))
        cited = tuple(sorted({int(number) for number in re.findall(r"(?:Doc\w*\s*|,\s*|and\s+|&\s*)(\d+)", marks)}))
        text = re.sub(r"\s+", " ", re.sub(r"[*`_#|]|^\s*(?:[-+•]|\d+[.)])\s", "", WITH_ITS_WORDS.sub("", raw or "")))
        text = re.sub(r"\s+([.,;:])", r"\1", text).strip(" :,-")
        text = INTRODUCTION.sub("", text)
        if not text and cited and claims:  # "It runs at night. [Doc 1]"
            claims[-1] = Claim(claims[-1].text, tuple(sorted({*claims[-1].cited, *cited})))
        elif len(text.split()) >= SHORTEST and not NO_CLAIM.search(text):
            claims.append(Claim(text, cited))
    return claims


def places(passage: str) -> Iterator[str]:
    """Each sentence with its neighbours."""
    sentences = [one.strip() for one in SENTENCE_END.split(BESIDES.sub("", passage)) if one and one.strip()]
    for number in range(len(sentences)):
        yield " ".join(sentences[max(0, number - AROUND) : number + AROUND + 1])


def _plain(text: str) -> str:
    return f" {' '.join(re.findall(r'[a-z0-9]+', text.lower()))} "


def check_sentences(answer: str, passages: Sequence[str], prove: Optional[Prove] = None) -> List[Verdict]:
    """`passages` in the order of the prompt, so that [Doc 1] is the first one. A copied sentence needs no model."""
    copied_from = [_plain(text) for text in passages]
    every = [(number, place) for number, text in enumerate(passages, start=1) for place in dict.fromkeys(places(text))]
    words = [set(tokenize_content_words(place)) for _, place in every]
    claims, pairs, belongs = claims_of(answer), [], []
    copies = {}
    for index, claim in enumerate(claims):
        holders = {number for number, text in enumerate(copied_from, start=1) if _plain(claim.text) in text}
        if holders:
            copies[index] = bool(not claim.cited or holders & set(claim.cited))
            continue
        wanted = set(tokenize_content_words(claim.text))
        best = sorted(range(len(every)), key=lambda n: -len(wanted & words[n]))
        own = [n for n in best if every[n][0] in claim.cited][:PLACES]
        for n in dict.fromkeys(own + best[:PLACES]):
            pairs.append((every[n][1], claim.text))
            belongs.append((index, every[n][0]))
    scores = (prove or entailment.prove)(pairs) if pairs else []
    verdicts = []
    for index, claim in enumerate(claims):
        if index in copies:
            verdicts.append(Verdict(claim, float(copies[index]), not copies[index]))
            continue
        found = [(score, number) for score, (owner, number) in zip(scores, belongs) if owner == index]
        cited = max((score for score, number in found if number in claim.cited or not claim.cited), default=0.0)
        anywhere = max((score for score, _ in found), default=0.0)
        verdicts.append(Verdict(claim, float(cited), bool(cited < PROVEN <= anywhere)))
    return verdicts


class EntailmentModel:
    """Loaded with the first question that needs it."""

    def __init__(self, name: str = MODEL):
        self.name, self._model, self._lock = name, None, threading.Lock()

    def _loaded(self) -> Any:
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                from app.supply_chain import pinned_revision

                self._model = CrossEncoder(self.name, revision=pinned_revision(self.name), max_length=512)
            return self._model

    def scores(self, pairs: List[Tuple[str, str]]) -> Any:
        """One row per pair: how likely the first text contradicts the second, proves it, or does neither."""
        import torch

        return self._loaded().predict(pairs, activation_fn=torch.nn.Softmax(dim=-1), show_progress_bar=False)

    def prove(self, pairs: List[Tuple[str, str]]) -> List[float]:
        return [float(row[ENTAILMENT]) for row in self.scores(pairs)]


entailment = EntailmentModel()
