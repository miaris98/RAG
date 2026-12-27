"""Finds numbers, dates, percentages and identifiers in an answer that do not stand in its sources.

The check compares values and not their meaning: a number that stands in the sources for another reason counts as
supported. It needs no model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import FrozenSet, Iterable, List, Set, Tuple

_UNITS = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
WORDS = {word: value for value, word in enumerate(_UNITS)}
WORDS.update({word: 10 * value for value, word in enumerate(_TENS, start=2)})
WORDS.update({f"{ten}-{unit}": WORDS[ten] + WORDS[unit] for ten in _TENS for unit in _UNITS[1:10]})
SCALES = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
MONTHS = {name: i for i, name in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), start=1)}

_WORD = rf"(?:{'|'.join(sorted(WORDS, key=len, reverse=True))})"
_DIGITS = r"(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?"
_NUMBER = rf"(?:(?<![\w.]){_DIGITS}|\b{_WORD}\b)(?:\s+(?:thousand|million|billion)\b)?"
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?"
    r"|Nov(?:ember)?|Dec(?:ember)?)\b\.?"
)
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_YEAR = r"[12]\d{3}\b"

URL = re.compile(r"https?://[^\s|)>\]]+")
DATES = [
    re.compile(r"(?<![\w-])(?P<y>[12]\d{3})-(?P<m>0[1-9]|1[0-2])-(?P<d>0[1-9]|[12]\d|3[01])(?![\w-])"),
    re.compile(r"(?<![\w/])(?P<a>\d{1,2})/(?P<b>\d{1,2})/(?P<y>[12]\d{3})(?![\w/])"),
    re.compile(rf"\b(?P<d>{_DAY})\s+(?:of\s+)?(?P<m>{_MONTH})(?:,?\s+(?P<y>{_YEAR}))?"),
    re.compile(rf"\b(?P<m>{_MONTH})\s+(?P<d>{_DAY})\b(?!,\d)(?:,?\s+(?P<y>{_YEAR}))?"),
    re.compile(rf"\b(?P<m>{_MONTH}),?\s+(?P<y>{_YEAR})"),
]
PERCENTAGE = re.compile(rf"(?:(?P<low>{_NUMBER})\s*(?:-|to)\s*)?(?P<n>{_NUMBER})\s*(?:%|per\s?cent\b)", re.IGNORECASE)
PUBLICATION = re.compile(r"(?:\bSP[\s.-]*|(?<![\w-]))(?P<id>(?:800|1800)-\d{1,3}(?:[A-Z]\b)?(?:-\d\b)?)", re.IGNORECASE)
REVISION = re.compile(r"(?:\bRev(?:ision|\.)?\s*|(?<=\d)r|(?<=\d[A-Z])r)(?P<n>\d{1,2})\b", re.IGNORECASE)
SECTION = re.compile(r"(?<![\w.])\d+(?:\.\d+){2,}(?!\w)")
WITH_UNIT = re.compile(rf"(?<![\w.])(?P<n>{_DIGITS})(?:st|nd|rd|th|ms|s|min|h|hrs?|d|[KMGT]i?B|[kmc]?m|bits?)\b")
IDENTIFIER = re.compile(r"(?<!\w)(?:[A-Za-z]\w*(?:[./:-]\w+)*|\d+[A-Za-z]\w*(?:[./:-]\w+)*)")
NUMBER = re.compile(rf"{_NUMBER}(?!\w)", re.IGNORECASE)

CITATION = re.compile(
    r"\[Doc(?:ument)?s?\s*\d[^\]\n]*\]|\bDoc(?:ument)?s?\s*\d+(?:\s*(?:,|and|&)\s*(?:Doc(?:ument)?\s*)?\d+\b)*",
    re.IGNORECASE,
)
LIST_NUMBER = re.compile(r"^[ \t]*(?:[-+#>]+[ \t]*)*\(?\d{1,2}[.)](?=\s)|(?<=[;:,.]\s)\d{1,2}\)(?=\s)", re.MULTILINE)

Key = Tuple


@dataclass(frozen=True)
class Value:
    kind: str  # number, date, percentage or identifier
    text: str
    keys: FrozenSet[Key]  # one of them must stand in the sources


def _clean(text: str) -> str:
    text = re.sub(r"(?<=\d)[\u00a0\u202f\u2009](?=\d{3}\b)", "", text)  # 10 000 with a space that does not break
    text = text.translate(str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2212"}))
    return re.sub(r"[*`]", "", text)


def _amount(text: str) -> Decimal:
    number, _, scale = text.lower().partition(" ")
    scale = scale.strip()
    value = Decimal(WORDS[number]) if number in WORDS else Decimal(number.replace(",", ""))
    return (value * SCALES.get(scale, 1)).normalize()


def _number_of(text: str) -> Key:
    return ("number", _amount(" ".join(text.split())))


def _date_keys(match: re.Match) -> FrozenSet[Key]:
    parts = match.groupdict()
    year = int(parts.get("y") or 0)
    if "a" in parts:  # 08/01/2025 is August in the US and January elsewhere, so both count
        pairs = [(int(parts["a"]), int(parts["b"])), (int(parts["b"]), int(parts["a"]))]
        return frozenset(("date", year, month, day) for month, day in pairs if 1 <= month <= 12 and 1 <= day <= 31)
    month = int(parts["m"]) if parts["m"].isdigit() else MONTHS[parts["m"][:3].lower()]
    day = int(re.sub(r"\D", "", parts.get("d") or "0"))
    return frozenset({("date", year, month, day)})


def _scan(text: str) -> List[Tuple[int, Value]]:
    """All values with their place. Every pattern removes what it found, so that no digit is read twice."""
    found: List[Tuple[int, Value]] = []

    def take(pattern: re.Pattern, kind: str, keys_of) -> None:
        nonlocal text

        def note(match: re.Match) -> str:
            keys = keys_of(match)
            if not keys:
                return match.group()
            found.append((match.start(), Value(kind, match.group().strip(), frozenset(keys))))
            return "\0" * len(match.group())

        text = pattern.sub(note, text)

    def identifier(match: re.Match):
        return {("identifier", match.group())} if re.search(r"\d", match.group()) else ()

    take(URL, "identifier", identifier)
    for pattern in DATES:
        take(pattern, "date", _date_keys)
    # The lower end of "10 to 15 percent" is a percentage too.
    for match in PERCENTAGE.finditer(text):
        if match["low"]:
            key = ("percentage", _number_of(match["low"])[1])
            found.append((match.start(), Value("percentage", match["low"], frozenset({key}))))
    take(PERCENTAGE, "percentage", lambda m: {("percentage", _number_of(m["n"])[1])})
    take(PUBLICATION, "identifier", lambda m: {("identifier", m["id"])})
    take(REVISION, "identifier", lambda m: {("revision", int(m["n"]))})
    take(SECTION, "identifier", identifier)
    take(WITH_UNIT, "number", lambda m: {_number_of(m["n"])})
    take(re.compile(rf"(?<!\w)[vV](?P<n>{_DIGITS})(?![\w.]*\w)"), "number", lambda m: {_number_of(m["n"])})
    take(IDENTIFIER, "identifier", identifier)
    take(NUMBER, "number", lambda m: {_number_of(m.group())})
    return sorted(found, key=lambda item: item[0])


def find_values(answer: str) -> List[Value]:
    """The values that the answer claims. Citation marks and list numbers are no claims, and "one" rarely is."""
    text = LIST_NUMBER.sub("", CITATION.sub("", _clean(answer)))
    return [value for _, value in _scan(text) if value.text.lower() != "one"]


def _source_keys(text: str) -> Set[Key]:
    keys = {key for _, value in _scan(text) for key in value.keys}
    for key in list(keys):
        if key[0] == "date":
            _, year, month, day = key
            keys |= {("date", year, month, 0), ("date", 0, month, day)}
            if year:
                keys.add(("number", Decimal(year).normalize()))
        elif key[0] == "percentage":
            keys.add(("number", key[1]))
    return keys


def _stands_in(identifier: str, text: str) -> bool:
    """Ignores case, zeros at the start of a number, and which sign separates the parts: AC-2 is also AC-02 or AC 2."""
    if identifier.startswith("http"):
        return identifier.rstrip(".,;:") in text
    parts = re.findall(r"[A-Za-z]+|\d+", identifier)
    # A single letter needs a sign, or A.5 would be found in "a 5 day limit".
    gap = r"[-./:_()]{0,3}" if len(parts[0]) == 1 else r"[-./:_()\s]{0,3}"
    middle = gap.join(f"0*{part.lstrip('0') or '0'}" if part.isdigit() else part for part in parts)
    end = r"(?=r\d|[^A-Za-z0-9]|$)"  # 800-61 is also in sp800-61r2
    before = r"(?<!\d)" if parts[0].isdigit() else r"(?<![A-Za-z0-9])"
    return re.search(before + middle + end, text, re.IGNORECASE) is not None


def unsupported_values(answer: str, sources: Iterable[str]) -> List[Value]:
    """The values of the answer that stand in no source, each one once.

    `answer` is only the part that the model wrote. `sources` are the passages of the prompt and the question.
    """
    text = _clean("\n\n".join(sources))
    known = _source_keys(text)
    missing = {}
    for value in find_values(answer):
        in_text = any(key[0] == "identifier" and _stands_in(key[1], text) for key in value.keys)
        if not in_text and not value.keys & known:
            missing.setdefault(value.keys, value)
    return list(missing.values())
