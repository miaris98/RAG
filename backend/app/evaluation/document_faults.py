"""How well do the checks of ingestion/quality.py work? Faults are planted into clean pages of the NIST publications.

The numbers in quality.py were chosen on the publications in TUNED_ON. The others were kept for the result. Versions of
one publication share much text, so they are always on the same side.
"""

from __future__ import annotations

import random
import re
import time
from collections import Counter
from functools import partial
from itertools import combinations
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from app.evaluation.dataset import CorpusDocument
from app.ingestion import quality

TUNED_ON = ("csf-1.1", "csf-2.0", "sp800-61r2", "sp800-61r3")
MEASURED_ON = ("sp800-171r3", "sp800-207", "sp800-63b-3", "sp800-63b-4")
SEEDS = (1, 2, 3, 4, 5)
PAGE_LETTERS = 3000
PAGES = 6  # a document of the study: so many pages in a row, one of them faulty
Planted = Optional[Tuple[List[str], str]]  # the pages, and where the fault is. None if this page cannot have it

# Written by an AI for this study. No line of them was used to choose the word lists in quality.py.
FOREIGN = {
    "German": "Die Firma speichert alle Rechnungen für zehn Jahre in einem Archiv. Wer eine Rechnung sucht, wendet sich "
    "an die Buchhaltung und nennt das Datum sowie den Namen des Kunden. Nach dieser Zeit werden die Unterlagen von einem "
    "Dienstleister vernichtet, der darüber ein Protokoll schreibt. Das Protokoll wird vom Leiter der Abteilung geprüft.",
    "French": "La société conserve toutes les factures pendant dix ans dans un fonds d'archives. Pour retrouver une "
    "facture, il faut écrire à la comptabilité et donner la date ainsi que le nom du client. Après ce délai, les papiers "
    "sont détruits par un prestataire qui rédige un rapport. Ce rapport est ensuite vérifié par le chef du service.",
    "Spanish": "La empresa guarda todas las facturas durante diez años en un archivo. Quien busca una factura escribe a la "
    "oficina de contabilidad con la fecha y el nombre del cliente. Después de ese plazo, un proveedor destruye los papeles "
    "y redacta un informe. El jefe del departamento revisa el informe y lo firma antes del fin de mes.",
    "Italian": "La ditta conserva tutte le fatture per dieci anni in un archivio. Chi cerca una fattura scrive alla "
    "contabilità e indica la data e il nome del cliente. Dopo questo periodo i documenti vengono distrutti da un fornitore "
    "che prepara un verbale. Il verbale viene poi controllato dal capo del reparto prima della fine del mese.",
    "Dutch": "Het bedrijf bewaart alle facturen tien jaar in een archief. Wie een factuur zoekt, schrijft naar de "
    "boekhouding en noemt de datum en de naam van de klant. Na deze tijd worden de papieren vernietigd door een "
    "leverancier, die daarover een verslag maakt. Het hoofd van de afdeling leest dit verslag en zet er een handtekening op.",
    "Polish (no word list)": "Firma przechowuje wszystkie faktury przez dziesięć lat w archiwum. Kto szuka faktury, pisze "
    "do księgowości i podaje datę oraz nazwisko klienta. Po tym czasie dokumenty niszczy zewnętrzny dostawca, który "
    "sporządza protokół. Kierownik działu sprawdza protokół i podpisuje go przed końcem miesiąca.",
    "Greek": "Η εταιρεία κρατά όλα τα τιμολόγια για δέκα χρόνια σε ένα αρχείο. Όποιος ψάχνει ένα τιμολόγιο γράφει στο "
    "λογιστήριο και δίνει την ημερομηνία και το όνομα του πελάτη. Μετά από αυτό το διάστημα τα χαρτιά καταστρέφονται από "
    "έναν προμηθευτή, ο οποίος συντάσσει μια αναφορά για τον διευθυντή του τμήματος.",
}


class Fault(NamedTuple):
    kind: str
    strength: str
    plant: Callable[[List[str], int, random.Random], Planted]


def pages_of(text: str) -> List[str]:
    pages, lines, size = [], [], 0
    for line in text.split("\n"):
        lines.append(line)
        size += len(line) + 1
        if size >= PAGE_LETTERS:
            pages.append("\n".join(lines))
            lines, size = [], 0
    if pages and not "".join(lines).strip():  # an empty rest is no page
        return [*pages[:-1], "\n".join([pages[-1], *lines])]
    return [*pages, "\n".join(lines)] if lines else pages


def _on_one_page(change: Callable[[str, random.Random], Optional[str]]):
    def plant(pages: List[str], at: int, rng: random.Random) -> Planted:
        changed = change(pages[at], rng)
        if changed is None or changed == pages[at]:
            return None
        return [*pages[:at], changed, *pages[at + 1:]], f"page {at + 1}"

    return plant


def _empty(left: str, page: str, rng: random.Random) -> str:
    return left


def _lost_letters(share: float, page: str, rng: random.Random) -> str:
    words = page.split(" ")
    for at in rng.sample(range(len(words)), max(1, round(share * len(words)))):
        words[at] = words[at][:-1] + "\ufffd"
    return " ".join(words)


def _wrong_encoding(page: str, rng: random.Random) -> Optional[str]:
    """What really happens: only quotation marks, dashes and accents break, because the rest is ASCII."""
    return page.encode("utf-8").decode("latin-1")


def _some_words(share: float, page: str, rng: random.Random, change: Callable[[str], str]) -> str:
    """Changes a run of words in the middle of the page."""
    words = page.split(" ")
    count = max(1, round(share * len(words)))
    start = rng.randrange(len(words) - count + 1)
    return " ".join([*words[:start], *(change(word) for word in words[start:start + count]), *words[start + count:]])


def _spaced(share: float, page: str, rng: random.Random) -> str:
    return _some_words(share, page, rng, " ".join)


def _glued(share: float, page: str, rng: random.Random) -> str:
    return re.sub(" ", lambda _: "" if rng.random() < share else " ", page)


def _signs(share: float, page: str, rng: random.Random) -> str:
    return "".join(rng.choice("~^|\\¬§¤<>{}=*#@") if sign.isalpha() and rng.random() < share else sign for sign in page)


def _split(share: float, page: str, rng: random.Random) -> str:
    """Breaks the text into lines of a book, and some of the lines in the middle of a word."""
    lines, line = [], ""
    for word in page.split():
        if len(line) + len(word) < 70:
            line = f"{line} {word}".strip()
        elif len(word) > 5 and word.isalpha() and rng.random() < share:
            lines.append(f"{line} {word[:3]}-")
            line = word[3:]
        else:
            lines.append(line)
            line = word
    return "\n".join([*lines, line])


def _foreign(share: float, page: str, rng: random.Random) -> str:
    words = rng.choice(list(FOREIGN.values())).split()
    size, new = share * len(page), []
    while sum(map(len, new)) + len(new) < size:
        new.append(words[len(new) % len(words)])
    return " ".join(new) + "\n" + page[round(size):]


def _header(share: float, pages: List[str], at: int, rng: random.Random) -> Planted:
    chosen = set(rng.sample(range(len(pages)), round(share * len(pages))))
    line = "Example Company - internal use only - page {}"
    return [f"{line.format(n + 1)}\n{page}" if n in chosen else page for n, page in enumerate(pages)], "page 1"


def _one(kind: str, strength: str, change: Callable[..., Optional[str]], *how: Any) -> Fault:
    return Fault(kind, strength, _on_one_page(partial(change, *how) if how else change))


# From weak to strong. The last one of each kind makes the page useless.
FAULTS = (
    _one("empty_page", "a page number and a short header stay", _empty, "Example Company, internal\n12"),
    _one("empty_page", "a page number stays", _empty, "- 12 -"),
    _one("empty_page", "nothing stays", _empty, ""),
    _one("broken_encoding", "0.1% of the words lose a letter", _lost_letters, 0.001),
    _one("broken_encoding", "1% of the words lose a letter", _lost_letters, 0.01),
    _one("broken_encoding", "UTF-8 read as Latin-1", _wrong_encoding),
    _one("broken_encoding", "10% of the words lose a letter", _lost_letters, 0.1),
    _one("spaced_letters", "5% of the words", _spaced, 0.05),
    _one("spaced_letters", "20% of the words", _spaced, 0.2),
    _one("spaced_letters", "all words", _spaced, 1.0),
    _one("glued_words", "10% of the spaces are missing", _glued, 0.1),
    _one("glued_words", "30% of the spaces are missing", _glued, 0.3),
    _one("glued_words", "all spaces are missing", _glued, 1.0),
    _one("strange_signs", "5% of the letters", _signs, 0.05),
    _one("strange_signs", "15% of the letters", _signs, 0.15),
    _one("strange_signs", "40% of the letters", _signs, 0.4),
    _one("split_words", "at 10% of the possible line ends", _split, 0.1),
    _one("split_words", "at 30% of the possible line ends", _split, 0.3),
    _one("split_words", "at every possible line end", _split, 1.0),
    _one("wrong_language", "10% of the page", _foreign, 0.1),
    _one("wrong_language", "50% of the page", _foreign, 0.5),
    _one("wrong_language", "the whole page", _foreign, 1.0),
    Fault("repeated_lines", "a header on a third of the pages", partial(_header, 0.34)),
    Fault("repeated_lines", "a header on two thirds of the pages", partial(_header, 0.67)),
    Fault("repeated_lines", "a header on every page", partial(_header, 1.0)),
)
CHANGED = (0.02, 0.05, 0.1, 0.2)


def _reworded(text: str, share: float, rng: random.Random) -> str:
    return " ".join(f"other{rng.randrange(10**6)}" if rng.random() < share else word for word in text.split())


def _copies(groups: Sequence[Sequence[str]], seeds: Sequence[int]) -> List[Dict[str, Any]]:
    rows = [{"change": f"{share:.0%} of the words changed", "planted": 0, "found": 0, "lowest": 1.0} for share in CHANGED]
    rows.append({"change": "the last third is missing", "planted": 0, "found": 0, "lowest": 1.0})
    for group in groups:
        text = "\n".join(group)
        own = quality.sketch([text])
        for seed in seeds:
            rng = random.Random(seed)
            copies = [_reworded(text, share, rng) for share in CHANGED] + [text[: len(text) * 2 // 3]]
            for row, copy in zip(rows, copies):
                share = quality.similarity(own, quality.sketch([copy]))
                row["planted"] += 1
                row["found"] += share >= quality.SAME_FROM
                row["lowest"] = min(row["lowest"], share)
    return rows


def measure(documents: Sequence[CorpusDocument], seeds: Sequence[int] = SEEDS) -> Dict[str, Any]:
    groups = []
    for doc in documents:
        pages = pages_of(doc.text)
        groups += [pages[at:at + PAGES] for at in range(0, len(pages) - PAGES + 1, PAGES)]
    before = [{finding.kind for finding in quality.check_pages(group)} for group in groups]
    rows = []
    for fault in FAULTS:
        row = {"kind": fault.kind, "strength": fault.strength, "planted": 0, "found": 0, "right_page": 0, "other": 0}
        for seed in seeds:
            for number, group in enumerate(groups):
                if fault.kind in before[number]:
                    continue  # a false alarm must not count as a fault that was found
                rng = random.Random(f"{seed} {number}")
                planted = fault.plant(list(group), rng.randrange(PAGES), rng)
                if planted is None:
                    continue
                found = {finding.kind: finding for finding in quality.check_pages(planted[0])}
                row["planted"] += 1
                row["found"] += fault.kind in found
                row["right_page"] += fault.kind in found and found[fault.kind].place == planted[1]
                row["other"] += bool(set(found) - {fault.kind} - before[number])
        rows.append(row)
    sketches = [quality.sketch(group) for group in groups]
    pairs = [quality.similarity(a, b) for a, b in combinations(sketches, 2)]
    return {
        "clean": {"documents": len(groups), "pages": sum(map(len, groups)), "alarms": dict(Counter(kind for kinds in before for kind in kinds))},
        "faults": rows,
        "copies": _copies(groups, seeds),
        "pairs": {"count": len(pairs), "alarms": sum(share >= quality.SAME_FROM for share in pairs), "highest": max(pairs, default=0.0)},
    }


def check_corpus(documents: Sequence[CorpusDocument]) -> Dict[str, Any]:
    """The corpus as it is, with the time of the check, and how similar its documents are to each other."""
    rows, sketches = [], {}
    for doc in documents:
        started = time.perf_counter()
        findings = quality.check_text(doc.text)
        sketches[doc.id] = quality.sketch([doc.text])
        rows.append({"id": doc.id, "letters": len(doc.text), "ms": (time.perf_counter() - started) * 1000, "findings": findings})
    pairs = sorted(((quality.similarity(sketches[a], sketches[b]), a, b) for a, b in combinations(sketches, 2)), reverse=True)
    return {"documents": rows, "pairs": pairs[:3]}


def _percent(part: int, whole: int) -> str:
    return f"{part / whole:.0%}" if whole else "none planted"


def quality_report(
    documents: Sequence[CorpusDocument],
    timing: Sequence[Dict[str, Any]],
    many: Dict[str, Any],
    seeds: Sequence[int] = SEEDS,
) -> str:
    corpus = check_corpus(documents)
    tuned = measure([doc for doc in documents if doc.id in TUNED_ON], seeds)
    result = measure([doc for doc in documents if doc.id in MEASURED_ON], seeds)
    clean, pairs = result["clean"], result["pairs"]
    faulty = [row for row in corpus["documents"] if row["findings"]]
    alarms = f" (`{'`, `'.join(clean['alarms'])}`)" if clean["alarms"] else ""
    checked, whole = sum(row["check_ms"] for row in timing), sum(row["all_ms"] for row in timing)

    lines = [
        "# Check of documents before they enter",
        "",
        "`backend/app/ingestion/quality.py` looks for faults with rules and without a language model. This report checks "
        "the documents of the evaluation corpus, and then plants faults into them to see what the rules miss.",
        "",
        "## The corpus",
        "",
        f"{len(faulty)} of {len(documents)} documents have a finding. The files were cleaned when the corpus was built, so "
        "this says little about raw documents.",
        "",
        "| Document | Letters | Findings |",
        "|---|---:|---|",
    ]
    for row in corpus["documents"]:
        found = "; ".join(f"`{f.kind}` ({f.severity}, {f.place}): {f.reason}" for f in row["findings"]) or "none"
        lines.append(f"| {row['id']} | {row['letters']:,} | {found} |")
    lines += ["", f"The most similar documents (a warning starts at {quality.SAME_FROM:.0%}):", ""]
    lines += [f"- {a} and {b}: {share:.0%} of the word groups are the same" for share, a, b in corpus["pairs"]]
    lines += [
        "",
        "## Planted faults",
        "",
        f"The thresholds were chosen on {', '.join(TUNED_ON)}, and fixed before the first run on "
        f"{', '.join(MEASURED_ON)}. The table shows this second half: {clean['documents']} documents of {PAGES} pages in a "
        f"row, with one faulty page each, at {len(seeds)} random places. The trials with the same pages are not "
        "independent, so read the numbers as rough.",
        "",
        f"**False alarms:** {sum(clean['alarms'].values())} findings in {clean['documents']} clean documents with "
        f"{clean['pages']} pages{alarms}. On the half used for tuning there are {sum(tuned['clean']['alarms'].values())} in "
        f"{tuned['clean']['documents']}. These documents are left out below for the same kind of fault.",
        "",
        "The false alarms were looked at after the first run. SP 800-171 repeats short subheadings such as REFERENCES, and "
        "some of them stand near the borders of the pages, where the rule for headers and footers looks. The rule was not "
        "changed afterwards, because this half would then no longer be new to it. Only a mistake of the study was "
        "corrected: it had counted an empty rest at the end of one document as a page.",
        "",
        "| Fault | Strength | Planted | Found | With the right page | Found on the half used for tuning |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row, before in zip(result["faults"], tuned["faults"]):
        lines.append(
            f"| `{row['kind']}` | {row['strength']} | {row['planted']} | {_percent(row['found'], row['planted'])} | "
            f"{_percent(row['right_page'], row['planted'])} | {_percent(before['found'], before['planted'])} |"
        )
    missed = [f"`{row['kind']}` ({row['strength']})" for row in result["faults"] if row["planted"] and row["found"] < row["planted"] / 2]
    others = sum(row["other"] for row in result["faults"])
    lines += [
        "",
        f"**Not found in at least half of the cases:** {', '.join(missed) or 'none'}.",
        "",
        f"In {others} cases a planted fault also raised a finding of another kind.",
        "",
        "## Near duplicates",
        "",
        "| Copy of a document | Copies | Found | Lowest similarity |",
        "|---|---:|---:|---:|",
    ]
    lines += [
        f"| {row['change']} | {row['planted']} | {_percent(row['found'], row['planted'])} | {row['lowest']:.0%} |"
        for row in result["copies"]
    ]
    lines += [
        "",
        f"{pairs['alarms']} of {pairs['count']} pairs of different parts of the corpus raise an alarm. The most similar "
        f"pair reaches {pairs['highest']:.0%}.",
        "",
        "Changed words at random places are the hardest case: one new word changes five groups of words. A real new "
        "version changes a few paragraphs and keeps the rest.",
        "",
        "## Time",
        "",
        "Measured once on a laptop, with the real embedding model on the processor, while other programs were working. "
        "The detector for personal data "
        "was off, because it needs a second large model. With it, the ingestion takes longer and the share of the check "
        "is smaller.",
        "",
        "| Document | Letters | Passages | Check | Whole ingestion | Share |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {row['id']} | {row['letters']:,} | {row['passages']} | {row['check_ms']:,.0f} ms | {row['all_ms']:,.0f} ms | "
        f"{row['check_ms'] / row['all_ms']:.1%} |"
        for row in timing
    ]
    lines += [
        "",
        f"Together the check takes {checked / whole:.1%} of the time. With {many['documents']:,} known short documents, the "
        f"search for near duplicates takes {many['ms']:,.0f} ms per new document.",
        "",
        "## Limits",
        "",
        "- The faults are simulated and their strengths were chosen by the author. Real scans break in more than one way.",
        "- The foreign texts were written by an AI, one paragraph per language.",
        "- The corpus has no lines that end in the middle of a sentence, no code and no other language. So it does not "
        "show how often such clean documents raise a false alarm. A few of them are in the unit tests.",
        "- Copies are compared as whole documents. A chapter that was copied out of a long document is not found.",
        "",
    ]
    return "\n".join(lines)
