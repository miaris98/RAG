"""Asks the same question in another form, and measures if the search still finds the same passages.

Every change keeps the meaning: a person would give the same answer. All changes are made by rules with a fixed seed,
so nobody has to trust a language model for that. The passages, the evidence and the questions stay the same.

`measure` gets the search as a function, so that the tests need no models.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from app.evaluation.scoring import Estimate, bootstrap_difference, bootstrap_mean

SHORTEST = 5  # typos are only made in words with at least so many letters
SEEDS = 5
NEIGHBOURS = {
    "q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij", "i": "uok", "o": "ipl",
    "p": "ol", "a": "qsz", "s": "awdx", "d": "sefc", "f": "drgv", "g": "fthb", "h": "gyjn", "j": "hukm", "k": "jil",
    "l": "kop", "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn", "n": "bhjm", "m": "njk",
}  # fmt: skip
LEADING_RE = re.compile(
    r"(?P<part>(?:According to|In|Under|Per|Going by|For|With) [^,?]+), "
    r"(?P<rest>(?:what|which|how|where|when|who|why|is|are|can|does|do|should|must) [^,?]+)\?",
    re.IGNORECASE,
)
TRAILING_RE = re.compile(
    r"(?P<rest>(?:What|Which|How|Where|When|Who|Why|Is|Are|Can|Does|Do|Should|Must) [^,?]+), "
    r"(?P<part>(?:according to|in|under|per|going by) [^,?]+)\?"
)


class Changed(NamedTuple):
    text: str
    typos: Dict[str, str]  # the right word and the typed one, in small letters


class Found(NamedTuple):
    passages: Tuple[str, ...]
    recall: float
    mrr: float
    corrections: Dict[str, str]  # typed word and the word that the search used as well


# --- the changes ---


def _mistype(word: str, rng: random.Random) -> str:
    """One mistake: two letters swapped, one letter left out, typed twice, or replaced by the key next to it."""
    while True:
        place, kind = rng.randrange(len(word)), rng.choice(("swap", "drop", "double", "replace"))
        letter = word[place]
        if kind == "swap":
            typed = word[:place] + word[place + 1:place + 2] + letter + word[place + 2:]
        elif kind == "drop":
            typed = word[:place] + word[place + 1:]
        elif kind == "double":
            typed = word[:place] + letter + word[place:]
        else:
            other = rng.choice(NEIGHBOURS[letter.lower()])
            typed = word[:place] + (other.upper() if letter.isupper() else other) + word[place + 1:]
        if typed.lower() != word.lower():
            return typed


def typos(question: str, count: int, rng: random.Random) -> Optional[Changed]:
    """Mistakes in `count` different words. None if the question has too few long words."""
    places = {}
    for token in re.finditer(r"\S+", question):
        if not re.search(r"[\d_]", token[0]):  # no ids and no numbers
            for word in re.finditer(r"[A-Za-z]+", token[0]):
                if len(word[0]) >= SHORTEST:
                    places.setdefault(word[0].lower(), (token.start() + word.start(), word[0]))
    if len(places) < count:
        return None
    made = {}
    for start, word in sorted(rng.sample(list(places.values()), count), reverse=True):
        typed = _mistype(word, rng)
        question = question[:start] + typed + question[start + len(word):]
        made[word.lower()] = typed.lower()
    return Changed(question, made)


def other_order(question: str) -> Optional[str]:
    """Moves a part such as "According to X" from the start of a question to its end, or back. None if it is not safe:
    with more commas in the sentence, the part could then belong to another clause."""
    sentences = re.split(r"(?<=[.?!])\s+(?=[A-Z])", question)
    for number, sentence in enumerate(sentences):
        if found := LEADING_RE.fullmatch(sentence):
            part, rest = found["part"], found["rest"]
            sentences[number] = f"{rest[0].upper()}{rest[1:]}, {part[0].lower()}{part[1:]}?"
        elif found := TRAILING_RE.fullmatch(sentence):
            part, rest = found["part"], found["rest"]
            sentences[number] = f"{part[0].upper()}{part[1:]}, {rest[0].lower()}{rest[1:]}?"
        else:
            continue
        return " ".join(sentences)
    return None


def _no_punctuation(question: str) -> str:
    return re.sub(r"[?!,;:\"](?=\s|$)|\.(?=\s|$)|(?<=\s)\"", "", question)


KINDS: Dict[str, Callable[[str, random.Random], Any]] = {
    "one typo": lambda question, rng: typos(question, 1, rng),
    "two typos": lambda question, rng: typos(question, 2, rng),
    "upper case": lambda question, rng: question.upper(),
    "lower case": lambda question, rng: question.lower(),
    "no punctuation": lambda question, rng: _no_punctuation(question),
    "polite words around it": lambda question, rng: f"Hi, could you tell me: {question} Thanks!",
    "other word order": lambda question, rng: other_order(question),
}
TYPOS = ("one typo", "two typos")


def change_question(kind: str, question: str, seed: int) -> Optional[Changed]:
    """None if this kind of change is not possible for the question."""
    changed = KINDS[kind](question, random.Random(f"{seed} {question}"))
    return Changed(changed, {}) if isinstance(changed, str) else changed


def judge_corrections(made: Dict[str, str], corrections: Dict[str, str]) -> Dict[str, int]:
    """How many typos got the right word, a wrong one or none, and how many right words were changed."""
    used = {right: corrections.get(typed) for right, typed in made.items()}
    return {
        "right": sum(word == right for right, word in used.items()),
        "wrong": sum(word is not None and word != right for right, word in used.items()),
        "left": sum(word is None for word in used.values()),
        "harmed": len(corrections.keys() - set(made.values())),
    }


# --- the measurement ---


@dataclass
class Scores:
    """The scores of one kind of change. With several seeds, each question counts with its mean."""

    groups: Dict[str, str]
    same: Dict[str, float] = field(default_factory=dict)  # share of the usual passages that are found again
    recall: Dict[str, float] = field(default_factory=dict)
    mrr: Dict[str, float] = field(default_factory=dict)
    corrections: Dict[str, int] = field(default_factory=dict)
    harmed: Dict[str, str] = field(default_factory=dict)  # right words and what they were changed to
    different: int = 0  # searches that returned other passages, or another order, than the unchanged question

    def score(self, name: str) -> Estimate:
        return bootstrap_mean(getattr(self, name), self.groups)

    def gain(self, before: "Scores", name: str) -> Optional[Estimate]:
        """None if no question changed."""
        old, new = getattr(before, name), getattr(self, name)
        if all(abs(new[key] - old[key]) < 1e-9 for key in new):
            return None
        return bootstrap_difference({key: old[key] for key in new}, new, self.groups)


Search = Callable[[Any, str, str], Found]
Result = Dict[str, Dict[str, Scores]]


def _same(usual: Sequence[str], now: Sequence[str]) -> float:
    return len(set(usual) & set(now)) / len(set(usual)) if usual else float(not now)


def measure(questions: Sequence[Any], search: Search, ways: Sequence[str], seeds: int = SEEDS) -> Result:
    """`search` gets a question, its changed text and the way to search. The first way is the usual one, and all others
    are compared with what it finds for the unchanged question."""
    usual = {question.id: search(question, question.question, ways[0]) for question in questions}
    result: Result = {}
    for way in ways:
        kinds = {"unchanged": Scores({q.id: q.group for q in questions})}
        for kind in ("unchanged", *KINDS):
            scores = Scores({q.id: q.group for q in questions})
            for question in questions:
                _add(scores, question, kind, usual[question.id], search, way, seeds if kind in TYPOS else 1)
            if scores.same:
                kinds[kind] = scores
        result[way] = kinds
    return result


def _add(scores: Scores, question: Any, kind: str, usual: Found, search: Search, way: str, seeds: int) -> None:
    if kind == "unchanged":
        versions = [Changed(question.question, {})]
    else:
        versions = [change_question(kind, question.question, seed) for seed in range(seeds)]
    if None in versions:
        return
    found = [search(question, changed.text, way) for changed in versions]
    scores.same[question.id] = sum(_same(usual.passages, one.passages) for one in found) / len(found)
    scores.recall[question.id] = sum(one.recall for one in found) / len(found)
    scores.mrr[question.id] = sum(one.mrr for one in found) / len(found)
    scores.different += sum(one.passages != usual.passages for one in found)
    for changed, one in zip(versions, found):
        for name, count in judge_corrections(changed.typos, one.corrections).items():
            scores.corrections[name] = scores.corrections.get(name, 0) + count
        typed = set(changed.typos.values())
        scores.harmed.update({word: other for word, other in one.corrections.items() if word not in typed})


def decide(result: Result) -> Tuple[str, List[str]]:
    """The best way to use the corrections, and what speaks against turning it on. Fixed before the first real run:

    - The best way has the highest evidence recall over both kinds of typos. MRR decides between equal ones.
    - It is only turned on if evidence recall gets clearly better for both kinds of typos (the interval is above 0), and
      if no question without a typo returns other passages than before.
    """
    usual, *others = result

    def quality(way: str) -> Tuple[float, float]:
        means = [[result[way][kind].score(name).mean for kind in TYPOS] for name in ("recall", "mrr")]
        return round(sum(means[0]), 9), round(sum(means[1]), 9)

    best = max(others, key=quality)
    against = []
    for kind, scores in result[best].items():
        before = result[usual][kind]
        gain = scores.gain(before, "recall")
        if kind in TYPOS:
            if gain is None or gain.low <= 0:
                against.append(kind)
        elif scores.different != before.different or any(
            scores.gain(before, name) is not None for name in ("same", "recall", "mrr")
        ):
            against.append(kind)
    return best, against


def words_of_new_documents(
    documents: Dict[str, List[str]], vocabulary_of: Callable[[List[str]], Any], tokens: Callable[[str], List[str]]
) -> Dict[str, Any]:
    """Harm to right words: takes each document out, and corrects its words with the words of the others.

    `documents` holds the passages of each one. All words of a published text are taken as right.
    """
    texts = {name: [tokens(passage) for passage in passages] for name, passages in documents.items()}
    words = unknown = changed = 0
    examples: List[Tuple[str, str]] = []
    for name, own in texts.items():
        others = [passage for other, passages in texts.items() if other != name for passage in passages]
        vocabulary = vocabulary_of(others)
        readable = range(len(others))
        for word in sorted({word for passage in own for word in passage if word.isalpha() and len(word) >= SHORTEST}):
            words += 1
            if vocabulary.knows(word, readable):
                continue
            unknown += 1
            if other := vocabulary.corrections([word], readable).get(word):
                changed += 1
                examples.append((word, other))
    step = max(1, len(examples) // 8)
    return {
        "documents": len(texts), "words": words, "unknown": unknown, "changed": changed,
        "examples": examples[::step][:8],
    }


# --- report ----------------------------------------------------------------------------------------------------------

SCORES = {"recall": "Evidence recall", "mrr": "MRR"}


def _gain_text(gain: Optional[Estimate]) -> str:
    if gain is None:
        return "no question changed"
    clear = "**better**" if gain.low > 0 else "**worse**" if gain.high < 0 else "not clear"
    return f"{gain.mean:+.3f} ({gain.low:+.3f} to {gain.high:+.3f}), {clear}"


def _stability_table(kinds: Dict[str, Scores]) -> List[str]:
    lines = [
        "| Change | Questions | Stability | 95 % interval | Evidence recall | Gain | MRR | Gain |",
        "|---|---:|---:|---|---:|---|---:|---|",
    ]
    for kind, scores in kinds.items():
        same = scores.score("same")
        cells = []
        for name in SCORES:
            gain = "" if kind == "unchanged" else _gain_text(scores.gain(kinds["unchanged"], name))
            cells.append(f"{scores.score(name).mean:.3f} | {gain}")
        interval = "" if kind == "unchanged" else f"{same.low:.3f} to {same.high:.3f}"
        lines.append(f"| {kind} | {same.n} | {same.mean:.3f} | {interval} | {' | '.join(cells)} |")
    return [*lines, ""]


def _correction_tables(result: Result) -> List[str]:
    usual, *others = result
    lines = []
    for way in others:
        lines += [
            f"### {way[0].upper()}{way[1:]}",
            "",
            "| Change | Stability | Evidence recall | Gain over no correction | MRR | Gain over no correction |",
            "|---|---:|---:|---|---:|---|",
        ]
        for kind, scores in result[way].items():
            cells = " | ".join(
                f"{scores.score(name).mean:.3f} | {_gain_text(scores.gain(result[usual][kind], name))}"
                for name in SCORES
            )
            lines.append(f"| {kind} | {scores.score('same').mean:.3f} | {cells} |")
        lines.append("")
    lines += [
        "What happened to the words. It is the same for every way of using them:",
        "",
        "| Change | Typos | Right word | Wrong word | Not corrected | Right words that were changed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for kind, scores in result[others[0]].items():
        counts = scores.corrections
        made = counts["right"] + counts["wrong"] + counts["left"]
        lines.append(
            f"| {kind} | {made} | {counts['right']} | {counts['wrong']} | {counts['left']} | {counts['harmed']} |"
        )
    return [*lines, ""]


def _decision(result: Result) -> List[str]:
    best, against = decide(result)
    usual = next(iter(result))
    lines = [
        "## Decision",
        "",
        "Rule, fixed before the first real run: the way with the highest evidence recall for typos is the best "
        "one. It is "
        "only on by default if evidence recall gets clearly better for both kinds of typos, and if no question "
        "without a "
        "typo returns anything else than before.",
        "",
        f"- Best way: **{best}**.",
    ]
    if not against:
        return [*lines, "- Nothing speaks against it, so it can be on by default.", ""]
    for kind in against:
        if kind in TYPOS:
            lines.append(f"- Against it: for {kind}, the gain in evidence recall is not clear.")
        else:
            gain = _gain_text(result[best][kind].gain(result[usual][kind], "recall"))
            lines.append(f"- Against it: the search changed for the kind \"{kind}\". Evidence recall: {gain}.")
    return [*lines, "- So it stays **off by default** (`CORRECT_TYPOS=false`).", ""]


def _pairs(words: Dict[str, str]) -> str:
    return ", ".join(f"{word} -> {other}" for word, other in sorted(words.items())) or "none"


def _meaning(result: Result) -> List[str]:
    best, _ = decide(result)
    usual = result[next(iter(result))]
    lines = ["## What it means", ""]
    for kind in TYPOS:
        before, after = usual[kind], result[best][kind]
        counts = after.corrections
        made = counts["right"] + counts["wrong"] + counts["left"]
        lines.append(
            f"- **{kind[0].upper()}{kind[1:]}:** {1 - before.score('same').mean:.0%} of the passages are replaced by "
            f"others, but evidence recall changes only by {_mean_gain(before, usual['unchanged']):+.3f}. "
            f"{counts['right'] / made:.0%} of the typos got the right word. This brings stability from "
            f"{before.score('same').mean:.3f} to {after.score('same').mean:.3f}, and evidence recall changes by "
            f"{_mean_gain(after, before):+.3f}."
        )
    polite = result[best].get("polite words around it")
    lines += [
        f"- **Right words that were changed in the unchanged questions:** {_pairs(result[best]['unchanged'].harmed)}.",
        *([f"- **With polite words around it, also:** {_pairs(_new_harm(polite, result[best]['unchanged']))}."]
          if polite else []),
        "- The ways of using the corrections differ by less than their uncertainty, so \"best\" means little here.",
        "",
    ]
    return lines


def _mean_gain(after: Scores, before: Scores) -> float:
    gain = after.gain(before, "recall")
    return gain.mean if gain else 0.0


def _new_harm(scores: Scores, known: Scores) -> Dict[str, str]:
    return {word: other for word, other in scores.harmed.items() if word not in known.harmed}


def stability_report(result: Result, asked: int, seeds: int, extra: Dict[str, Any]) -> str:
    """`extra` holds the size of the vocabulary, the times and the result of `words_of_new_documents`."""
    usual = next(iter(result))
    kinds, new = result[usual], extra["held_out"]
    count = len(kinds["unchanged"].same)
    times = sorted(extra["ms"])
    lines = [
        "# The same question in another form",
        "",
        "## What was measured",
        "",
        "Real users make typing errors, write everything in capitals or say please. The meaning stays the same, so the "
        "search should find the same passages.",
        "",
        f"- {count} of the {asked} `dev` questions count, from {len(set(kinds['unchanged'].groups.values()))} "
        "groups on "
        "the same facts. The other questions have no passage to find.",
        "- The whole search ran with the real embedding model and the real reranker. No language model ran.",
        "- **Stability:** the share of the 5 sections for the unchanged question that are found again. 1 means all of "
        "them. The order does not count.",
        "- **Evidence recall** and **MRR** say if the right passages are among the 5. They matter more: a search "
        "may find "
        "other passages that are as good.",
        f"- **Typos** are simulated by rules, with {seeds} random versions of each question: two letters swapped, one "
        "left out, one typed twice, or the key next to it. They hit words of at least 5 letters, and never an id or a "
        "word with a digit.",
        "- **Other word order** only moves a part such as \"According to X\" to the other end of the sentence. "
        "Questions "
        "without such a part are left out, and the gains compare the same questions.",
        "- The gains are differences for each question, with 95 % intervals that draw whole groups of questions.",
        "",
        "## How stable is the search today?",
        "",
        *_stability_table(kinds),
        "## With corrected typos",
        "",
        "The app can correct typos with the words of the passages that the caller may read "
        "(`backend/app/retrieval/spelling.py`).",
        "",
        *_correction_tables(result),
        "## Harm to right words that the documents do not hold",
        "",
        f"Each of the {new['documents']} documents was taken out once, and its words were corrected with the "
        "words of the "
        f"others. {new['unknown']} of its {new['words']} different words of at least 5 letters are not in the "
        "others. Of "
        f"these, {new['changed']} ({new['changed'] / max(1, new['unknown']):.1%}) were changed although they are taken "
        "as right. This is what happens to a question about something that the documents do not cover.",
        "",
        "Examples: " + ", ".join(f"{word} -> {other}" for word, other in new["examples"]) + ".",
        "",
        "## Time",
        "",
        f"The {extra['passages']} passages hold {extra['words']} different words. Correcting one question took "
        f"{times[len(times) // 2]:.1f} ms in the middle and {times[int(0.95 * len(times))]:.1f} ms at the 95th "
        "percentile. "
        f"The first question after a change of the documents also makes the list of words, which took "
        f"{extra['build_ms']:.0f} ms.",
        "",
        *_meaning(result),
        *_decision(result),
        "## How far to trust this",
        "",
        f"- {count} questions are few. One question more or less changes a score by about {1 / count:.3f}.",
        "- The typos are simulated. Real ones are different: people also confuse words that sound the same, and phones "
        "correct typos into other right words.",
        "- The typos were made with the same four kinds of mistakes that the corrector looks for. This helps it.",
        "- The questions were drafted by Claude and are long. In a short question, one typo hits a larger part.",
        "- Many intervals were computed. With this many, about one in twenty is \"clear\" by luck.",
        "",
    ]
    return "\n".join(lines)
