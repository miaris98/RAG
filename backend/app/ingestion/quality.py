"""Looks for faults in a text before it enters: garbage in, garbage out. Only rules, no language model.

A text is checked in parts of about one page, because one bad section in a long document would disappear in an average.
Each rule gives a share for every part, and a part is faulty from `warn_from` on. A document is only called useless
("refuse") if the average over all of its parts reaches `refuse_from`.

The reasons never quote the text. They are kept in jobs and logs, where no erasure would look for a quote.

What it does not find:
- False or outdated statements in good English.
- Languages with Latin letters that are not in FUNCTION_WORDS, if the text is short.
- Copies of one chapter of a long document, because `similarity` compares whole documents.
"""

from __future__ import annotations

import hashlib
import heapq
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, NamedTuple, Optional, Sequence, Tuple

from app.retrieval.poisoning import HEADER_RE

PART_LETTERS = 1500
FEW_LETTERS = 100  # below this, a share says nothing
PAGE_LETTERS = 20  # a page with fewer is empty: a page number or the dirt of a scan
FEW_WORDS = 5
SAME_FROM = 0.5
SKETCH_SIZE = 256
WORDS_PER_PIECE = 5

CODE_RE = re.compile(r"^(```|~~~).*?^\1[^\n]*$", re.S | re.M)
LETTER_RE = re.compile(r"[^\W\d_]")
WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
SPACED_RE = re.compile(r"(?<!\S)(?:[^\W\d_][ \t]{1,3}){5,}[^\W\d_](?!\S)")
SPLIT_RE = re.compile(r"[^\W\d_]-[ \t]*\n[ \t]*[^\W\d_A-Z]")
CONTROL_RE = re.compile(r"[\x00-\x08\x0e-\x1f\x7f\ufffd]")
NOT_ASCII_RE = re.compile(r"[^\x00-\x7f]{2,}")

# Common short words that hardly occur in the other languages. "die" and "in" are missing because English has them too.
FUNCTION_WORDS: Dict[str, FrozenSet[str]] = {
    name: frozenset(words.split())
    for name, words in {
        "English": "the of and to in is that for with are be this by or as on not must from it at which should",
        "German": "der das und ist nicht mit von den dem ein eine zu auf für werden wird im des sind oder sich auch bei",
        "French": "le la les des et est une dans pour que qui pas du sur par au avec sont ou ne cette aux",
        "Spanish": "el los las y que una por con para del se es no su como más pero sus al esta la en de",
        "Italian": "il di che e la per una con non sono della nel gli dei più come alla è le da si",
        "Dutch": "het een van en is dat op te met voor niet zijn aan door worden ook bij wordt de",
        "Portuguese": "o os as e que não uma para com do da em por mais dos das ao na no são de",
    }.items()
}


@dataclass(frozen=True)
class Finding:
    kind: str
    severity: str  # "warn", or "refuse" if the text is useless
    place: str  # a line, a page or the id of another document
    reason: str

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Part(NamedTuple):
    place: str
    text: str


class Rule(NamedTuple):
    kind: str
    share: Callable[[str], float]
    warn_from: float
    refuse_from: Optional[float]
    says: str


def _letters(text: str) -> int:
    return len(LETTER_RE.findall(text))


def _original_byte(sign: str) -> bytes:
    try:
        return sign.encode("cp1252")
    except UnicodeEncodeError:
        return sign.encode("latin-1", errors="replace")


def _is_garbled(signs: str) -> bool:
    """True if these signs are UTF-8 that was read as Windows-1252 or Latin-1, such as Ã¼ for ü."""
    if all(ord(sign) > 0xFF for sign in signs):
        return False  # real UTF-8 always starts with a letter such as Ã or â
    try:
        original = b"".join(map(_original_byte, signs)).decode("utf-8")
    except UnicodeDecodeError:
        return False
    # A French capital before a quotation mark (É») also gives a letter, but of no alphabet that is common here
    return all(sign < "\u0100" or "\u2010" <= sign <= "\u2122" for sign in original) or len(original) > 1


def _damaged(text: str) -> float:
    damaged = len(CONTROL_RE.findall(text)) + sum(_is_garbled(run) for run in NOT_ASCII_RE.findall(text))
    return damaged / max(1, len(text.split()))


def _spaced(text: str) -> float:
    return sum(_letters(run) for run in SPACED_RE.findall(text)) / max(1, _letters(text))


def _glued(text: str) -> float:
    words = WORD_RE.findall(text)
    return sum(len(word) for word in words if len(word) > 20) / max(1, sum(map(len, words)))


def _strange(text: str) -> float:
    text = re.sub(r"([^\w\s])\1+", r"\1", text)  # rulers and the dots in a table of contents
    signs = [sign for sign in text if not sign.isspace()]
    return sum(not sign.isalnum() for sign in signs) / max(1, len(signs))


def _split(text: str) -> float:
    found = len(SPLIT_RE.findall(text))
    return found / max(1, text.count("\n")) if found > 1 else 0.0


def language_of(text: str) -> Optional[str]:
    """The language if it is not English, or None. Lists and names without short words count as English."""
    letters = LETTER_RE.findall(text)
    if len(letters) >= FEW_LETTERS and sum(letter > "\u024f" for letter in letters) > len(letters) / 2:
        return "a language with another alphabet"
    words = [word.lower() for word in WORD_RE.findall(text)]
    if len(words) < 15:
        return None
    counts = Counter(words)
    shares = {name: sum(counts[w] for w in known) / len(words) for name, known in FUNCTION_WORDS.items()}
    best = max(shares, key=lambda name: shares[name])
    if best != "English" and shares[best] >= 0.15 and shares[best] > 1.5 * shares["English"]:
        return best
    if len(words) >= 40 and shares["English"] < 0.03:
        return "not English"
    return None


# The numbers were chosen on one half of the corpus and measured on the other, see evals/reports/document-quality.md
RULES = (
    Rule("spaced_letters", _spaced, 0.04, 0.5, "{share} of the letters stand alone, with spaces between them"),
    Rule("glued_words", _glued, 0.04, 0.5, "{share} of the letters are in words that are too long, so spaces are missing"),
    Rule("strange_signs", _strange, 0.15, 0.25, "{share} of the signs are neither letters nor digits"),
)
ENCODING = Rule("broken_encoding", _damaged, 0.002, 0.1, "{share} of the words hold letters that were read with the wrong encoding")
SPLIT = Rule("split_words", _split, 0.05, None, "{share} of the lines end in the middle of a word")


def _prose(text: str) -> str:
    """Without code and tables, which look like faults. The lines stay, so that their numbers are right."""
    text = CODE_RE.sub(lambda block: "\n" * block.group().count("\n"), text)
    return "\n".join("" if line.lstrip().startswith("|") else line for line in text.split("\n"))


def _parts(text: str, page: str = "") -> List[Part]:
    """`page` is the place if it is known. Otherwise the place is the first line of the part."""
    parts: List[Part] = []
    lines: List[str] = []
    size, start = 0, 1
    for number, line in enumerate(text.split("\n"), start=1):
        for piece in [line[at:at + PART_LETTERS] for at in range(0, len(line), PART_LETTERS)] or [""]:
            if not lines:
                start = number
            lines.append(piece)
            size += len(piece)
            if size >= PART_LETTERS:
                parts.append(Part(page or f"line {start}", "\n".join(lines)))
                lines, size = [], 0
    if parts and size < PART_LETTERS / 3:
        last = parts.pop()
        return [*parts, Part(last.place, "\n".join([last.text, *lines]))]
    return [*parts, Part(page or f"line {start}", "\n".join(lines))] if lines else parts


def _finding(rule: Rule, shares: Sequence[Tuple[Part, float]]) -> Optional[Finding]:
    bad = [(part, share) for part, share in shares if share >= rule.warn_from]
    if not bad:
        return None
    average = sum(share for _, share in shares) / len(shares)
    useless = rule.refuse_from is not None and average >= rule.refuse_from
    worst = f"{max(share for _, share in bad):.1%}"
    reason = f"{rule.says.format(share=worst)} (in {len(bad)} of {len(shares)} parts of the text; this is the worst one)."
    return Finding(rule.kind, "refuse" if useless else "warn", bad[0][0].place, reason[0].upper() + reason[1:])


def _check_parts(parts: Sequence[Part]) -> List[Finding]:
    long_enough = [part for part in parts if _letters(part.text) >= FEW_LETTERS]
    if not long_enough:
        return []
    found: List[Optional[Finding]] = []
    broken = set()  # a broken text has no short words, and would look like a foreign language
    for rule in RULES:
        shares = [(part, rule.share(part.text)) for part in long_enough]
        broken |= {part.text for part, share in shares if share >= rule.warn_from}
        found.append(_finding(rule, shares))
    found.append(_finding(SPLIT, [(part, _split(part.text)) for part in long_enough]))
    foreign = [
        (part, language) for part in long_enough if part.text not in broken and (language := language_of(part.text))
    ]
    if foreign:
        names = Counter(language for _, language in foreign)
        reason = (
            f"{len(foreign)} of {len(long_enough)} parts of the text are not in English, but in: "
            f"{', '.join(name if name != 'not English' else 'an unknown language' for name in sorted(names))}. "
            "The search model only knows English."
        )
        found.append(Finding("wrong_language", "warn", foreign[0][0].place, reason))
    return [one for one in found if one]


def _check_encoding(parts: Sequence[Part]) -> List[Finding]:
    """The caller gives it the text with code and tables, because a wrong encoding is a fault there too."""
    damaged = _finding(ENCODING, [(part, _damaged(part.text)) for part in parts])
    return [damaged] if damaged else []


def _nearly_empty(text: str, place: str) -> List[Finding]:
    words = len(re.findall(r"\w*[^\W\d_]\w*", text))
    if words >= FEW_WORDS or _letters(text) >= FEW_LETTERS:
        return []
    severity = "warn" if words else "refuse"
    return [Finding("empty_document", severity, place, f"The document has only {words} words, so there is nothing to find.")]


def check_text(text: str) -> List[Finding]:
    if empty := _nearly_empty(text, "line 1"):
        return empty
    return _check_encoding(_parts(text)) + _check_parts(_parts(_prose(text)))


def _repeated_lines(pages: Sequence[str]) -> List[Finding]:
    """The same first or last lines on most pages: headers and footers. They land in the middle of the sentences."""
    if len(pages) < 3:
        return []
    seen: Counter = Counter()
    for page in pages:
        lines = [re.sub(r"\d+", "0", " ".join(line.split())) for line in page.splitlines() if LETTER_RE.search(line)]
        seen.update(set(lines[:2] + lines[-2:]))
    repeated = [count for count in seen.values() if count >= max(3, 0.6 * len(pages))]
    if not repeated:
        return []
    reason = f"The same header or footer stands on {max(repeated)} of {len(pages)} pages, in the middle of the text."
    return [Finding("repeated_lines", "warn", "page 1", reason)]


def check_pages(pages: Sequence[str]) -> List[Finding]:
    """For a document whose pages are known, such as a PDF. An empty page is often a scan without text."""
    text = "\n".join(pages)
    if empty := _nearly_empty(text, "page 1"):
        return empty
    found = []
    blank = [number for number, page in enumerate(pages, start=1) if _letters(page) < PAGE_LETTERS]
    if blank:
        reason = f"{len(blank)} of {len(pages)} pages have no text. Pages that were scanned need text recognition first."
        found.append(Finding("empty_page", "warn", f"page {blank[0]}", reason))
    numbered = [(f"page {number}", page) for number, page in enumerate(pages, start=1)]
    found += _check_encoding([part for place, page in numbered for part in _parts(page, place)])
    found += _check_parts([part for place, page in numbered for part in _parts(_prose(page), place)])
    return found + _repeated_lines(pages)


# --- near duplicates ---


def sketch(texts: Iterable[str]) -> FrozenSet[int]:
    """The 256 smallest hashes of all groups of five words (MinHash). Enough to compare documents of any length."""
    pieces = set()
    for text in texts:
        words = re.findall(r"\w+", HEADER_RE.sub("", text).lower())
        pieces.update(" ".join(words[at:at + WORDS_PER_PIECE]) for at in range(len(words) - WORDS_PER_PIECE + 1))
    hashes = {int.from_bytes(hashlib.blake2b(piece.encode("utf-8"), digest_size=8).digest(), "big") for piece in pieces}
    return frozenset(heapq.nsmallest(SKETCH_SIZE, hashes))


def similarity(a: FrozenSet[int], b: FrozenSet[int], at_least: float = 0.0) -> float:
    """About which share of all groups of five words stands in both texts, from 0 to 1. The error is about 0.03.

    A result below `at_least` may come back as 0. That is faster, and most documents have nothing in common.
    """
    if not a or not b or len(a & b) < at_least * min(SKETCH_SIZE, max(len(a), len(b))):
        return 0.0
    smallest = heapq.nsmallest(SKETCH_SIZE, a | b)
    return sum(one in a and one in b for one in smallest) / len(smallest)
