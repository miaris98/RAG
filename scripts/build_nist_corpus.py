"""Builds the cleaned NIST evaluation corpus from the official publications.

The cleaned Markdown in evals/corpus/nist/ is committed, because the evaluation labels
point at chunks whose ids are hashes of that text. This script shows how the text was
made and can rebuild it:

    python scripts/build_nist_corpus.py --source-dir DOWNLOADS   # use files already on disk
    python scripts/build_nist_corpus.py --source-dir DOWNLOADS --check

A missing file is downloaded from nist.gov. Every file must match the SHA-256 in
evals/corpus/sources.json, so a changed publication stops the build.
"""

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[1] / "evals" / "corpus"
SOURCES_FILE = CORPUS_DIR / "sources.json"

BULLET_CHARS = "•▪\uf0b7\uf03c\uf0a7\uf0d8\uf02d"
BULLET_RE = re.compile(rf"^(?:[{BULLET_CHARS}]|[–-](?=\s)|o(?=\s))\s*")
DOT_LEADER_RE = re.compile(r"^(?P<title>.+?)\s*\.(?:\s?\.){3,}\s*[ivxlc\d]+\s*$")
PAGE_NUMBER_RE = re.compile(r"^(?:\d{1,3}|[ivxlc]{1,7})$")
# Subsections that the printed contents page leaves out, such as "2.3.4.2 Law Enforcement".
UNLISTED_HEADING_RE = re.compile(
    r"^(?:\d+\.[1-9]\d*(?:\.\d+)* [A-Z][^.:;]{2,70}(?<![,\-])|Appendix [A-Z] ?[—:.] ?[A-Z][^.;]{2,70})$"
)
FOOTNOTE_RE = re.compile(r"^(\d{1,3})\s+(\S.*)$")
PAGE_BREAK = "\f"


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u00ad", "").replace("\u200b", "")).strip()


def join_hyphens(text: str) -> str:
    """Repairs words such as "response- related" that were split at the end of a line."""
    return re.sub(r"(?<=\w)- (?=[a-z])", "-", text)


def repair_split_words(text: str) -> str:
    """Repairs "T echnology" and "ID .IM-01" in a PDF whose letter spacing confuses the reader.

    Two pieces are joined only when they form a word that the same document uses elsewhere.
    """
    text = re.sub(r"\b(G ?V|I ?D|P ?R|D ?E|R ?S|R ?C) ?\. ?(?=[A-Z]{2}-\d\d\b)", lambda m: m[0].replace(" ", ""), text)
    words = Counter(re.findall(r"[a-z]+", text.lower()))

    def join(match) -> str:
        first, second = match.group(1), match.group(2)
        is_piece = first not in ("a", "I") and words[first.lower()] <= 6 or words[second] == 1
        return first + second if is_piece and words[(first + second).lower()] else match.group(0)

    text = re.sub(r"(?<![\w'’.\-/])([A-Za-z]{1,3}) ([a-z]+)(?![A-Za-z])", join, text)
    # Each Function starts its own paragraph.
    functions = "GOVERN|IDENTIFY|PROTECT|DETECT|RESPOND|RECOVER"
    return re.sub(rf"\s+(?=(?:{functions}) \([A-Z]{{2}}\): )", "\n\n", text)


def heading_key(text: str) -> str:
    """Compares headings without regard to spacing, dashes, case or a dot after the number."""
    text = squash(text).lower().replace("—", "-").replace("–", "-").replace("’", "'")
    text = re.sub(r"^([a-z]?\.?\d[\d.]*)\.(?=\s)", r"\1", text)
    return re.sub(r"[\s:.]+", " ", text).strip()


def heading_level(title: str) -> int:
    """Section 1 becomes ##, 1.1 becomes ### and anything deeper ####."""
    match = re.match(r"^(?:[A-Z]\.)?\d+(?:\.\d+)*", title)
    if not match:
        return 2
    depth = re.sub(r"\.0$", "", match.group(0)).count(".") + 1
    return min(4, depth + 1)


# --- PDF -----------------------------------------------------------------------------


def read_pdf(path: Path):
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "").splitlines() for page in reader.pages]

    def outline(items):
        for item in items:
            if isinstance(item, list):
                yield from outline(item)
            else:
                yield squash(item.title)

    titles = list(outline(reader.outline))
    if not titles:  # older publications have no outline, so read the printed contents
        titles = contents_page_titles(pages[:12])
    return pages, titles


def contents_page_titles(pages) -> list[str]:
    titles, pending = [], ""
    for lines in pages:
        for line in map(squash, lines):
            match = DOT_LEADER_RE.match(line)
            if match:
                titles.append(squash(f"{pending} {match.group('title')}"))
                pending = ""
            else:
                starts_entry = re.match(r"^(?:\d+(?:\.\d+)*|Appendix [A-Z])", line)
                pending = line if starts_entry and len(line) > 40 else ""
    return [t for t in titles if not re.match(r"^(?:Figure|Table)\b", t)]


def running_lines(pages) -> set[str]:
    """Finds headers and footers: lines near a page edge that repeat on many pages."""
    counts = Counter()
    for lines in pages:
        kept = [squash(line) for line in lines if squash(line)]
        counts.update({re.sub(r"\d+", "#", line) for line in kept[:5] + kept[-4:]})
    limit = max(4, len(pages) // 4)
    return {line for line, count in counts.items() if count >= limit}


def clean_pages(pages) -> list[str]:
    """Returns the lines of all pages without headers, footers and page numbers."""
    repeated = running_lines(pages)
    output, last_footnote = [], 0
    for lines in pages:
        kept = [squash(line) for line in lines]
        kept = [line for line in kept if line and not DOT_LEADER_RE.match(line)]
        edge = set(range(5)) | set(range(len(kept) - 4, len(kept)))
        body = [
            line
            for i, line in enumerate(kept)
            if not (i in edge and (re.sub(r"\d+", "#", line) in repeated or PAGE_NUMBER_RE.match(line)))
            and "available free of charge from" not in line
        ]
        # Footnotes sit at the bottom and are numbered in order through the document.
        for i, line in enumerate(body):
            match = FOOTNOTE_RE.match(line)
            if match and i >= len(body) // 3 and int(match.group(1)) == last_footnote + 1:
                notes = body[i:]
                last_footnote += sum(
                    1 for n in range(1, 40) if any(x.startswith(f"{last_footnote + n} ") for x in notes)
                )
                body = body[:i]
                break
        output.extend(body)
        output.append(PAGE_BREAK)
    return output


def is_unlisted_heading(line: str, section: str) -> bool:
    """Accepts 2.3.4.2 inside section 2.3.4, but not step 1.1 of a checklist in section 3.5."""
    if not UNLISTED_HEADING_RE.match(line):
        return False
    if line.startswith("Appendix"):
        return True
    parent = line.split()[0].rpartition(".")[0]
    current = re.sub(r"\.0$", "", (section.split() or [""])[0].rstrip("."))
    return current == parent or current.startswith(f"{parent}.")


def pdf_blocks(pages, titles, profile_table: str = ""):
    """Yields ("heading", level, text) and ("text", text) blocks in reading order."""
    lines = clean_pages(pages)
    keys = {heading_key(t): t for t in titles}
    widths = sorted(len(line) for line in lines if len(line) > 20)
    full_width = widths[int(len(widths) * 0.8)] if widths else 80
    paragraph: list[str] = []
    table: list[str] = []
    in_table = False
    section = ""

    def flush():
        if paragraph:
            text = " ".join(paragraph)
            paragraph.clear()
            yield ("text", join_hyphens(text))

    i = 0
    while i < len(lines):
        found = None
        for span in (3, 2, 1):
            joined = [line for line in lines[i : i + span] if line != PAGE_BREAK]
            if len(joined) == span and heading_key(" ".join(joined)) in keys:
                found = (span, keys[heading_key(" ".join(joined))])
                break
        if not found and not in_table and is_unlisted_heading(lines[i], section):
            found = (1, lines[i])
        if found:
            yield from flush()
            if table:
                yield from TABLE_PARSERS[profile_table](table)
                table = []
            in_table = False
            section = found[1]
            yield ("heading", heading_level(found[1]), found[1])
            i += found[0]
            continue
        line = lines[i]
        i += 1
        if profile_table and not in_table and TABLE_STARTS[profile_table].match(line):
            yield from flush()
            in_table = True
        if in_table:
            table.append(line)
            continue
        if line == PAGE_BREAK:
            continue
        bullet = BULLET_RE.match(line)
        numbered = re.match(r"^(?:\d{1,2}\.|[a-z]\.)\s+[A-Z]", line)
        previous = paragraph[-1] if paragraph else ""
        ended = previous.endswith((".", ":", "?", "!", ".”", ".)")) and len(previous) < full_width * 0.85
        if bullet or numbered or ended:
            yield from flush()
        paragraph.append(f"- {line[bullet.end():]}" if bullet else line)
    yield from flush()
    if table:
        yield from TABLE_PARSERS[profile_table](table)


CSF2_ROW_RE = re.compile(r"^((?:GV|ID|PR|DE|RS|RC)(?:\.[A-Z]{2}(?:-\d{2})?)?)(?=\s|$)\s*(.*)$")
CSF2_FUNCTION_RE = re.compile(r"^(?:Govern|Identify|Protect|Detect|Respond|Recover) \((GV|ID|PR|DE|RS|RC)\)\s*(.*)$", re.I)


def parse_csf2_profile(lines):
    """SP 800-61r3 tables: CSF element, description, priority, then R/C/N notes."""
    rows, row = [], None
    for line in lines:
        if line == PAGE_BREAK or line.startswith("CSF Element"):
            continue
        start = CSF2_ROW_RE.match(line) or CSF2_FUNCTION_RE.match(line)
        if start:
            row = {"id": start.group(1), "text": [start.group(2)], "priority": "", "notes": []}
            rows.append(row)
            continue
        if row is None:
            continue
        rest = line
        if not row["priority"]:
            match = re.match(r"^(High|Medium|Low|N/A)\b\s*(.*)$", line)
            if match:
                row["priority"], rest = match.groups()
        for part in re.split(r"(?=(?<![A-Za-z0-9])[RCN]\d{1,2}: )", rest):
            part = part.strip()
            if not part:
                continue
            if re.match(r"^[RCN]\d{1,2}: ", part):
                row["notes"].append(part)
            elif row["notes"]:
                row["notes"][-1] += f" {part}"
            else:
                row["text"].append(part)
    for row in rows:
        priority = f" (priority for incident response: {row['priority']})" if row["priority"] else ""
        yield ("text", f"**{row['id']}**{priority}: {join_hyphens(squash(' '.join(row['text'])))}")
        for note in row["notes"]:
            yield ("text", f"- {join_hyphens(note)}")


CSF1_CATEGORIES = {
    "ID.AM": "Asset Management", "ID.BE": "Business Environment", "ID.GV": "Governance",
    "ID.RA": "Risk Assessment", "ID.RM": "Risk Management Strategy", "ID.SC": "Supply Chain Risk Management",
    "PR.AC": "Identity Management, Authentication and Access Control", "PR.AT": "Awareness and Training",
    "PR.DS": "Data Security", "PR.IP": "Information Protection Processes and Procedures",
    "PR.MA": "Maintenance", "PR.PT": "Protective Technology", "DE.AE": "Anomalies and Events",
    "DE.CM": "Security Continuous Monitoring", "DE.DP": "Detection Processes", "RS.RP": "Response Planning",
    "RS.CO": "Communications", "RS.AN": "Analysis", "RS.MI": "Mitigation", "RS.IM": "Improvements",
    "RC.RP": "Recovery Planning", "RC.IM": "Improvements", "RC.CO": "Communications",
}
CSF1_SUB_RE = re.compile(r"^[A-Z]{2}\.[A-Z]{2}-\d+:")
CSF1_CATEGORY_RE = re.compile(r"^[A-Z][A-Za-z,\- ]+ ?\([A-Z]{2}\.[A-Z]{2}\):?")
CSF1_INLINE_REFERENCE_RE = re.compile(r"\s*\b(?:CIS CSC|COBIT 5|ISA 62443|ISO/IEC 27001|NIST SP 800-53)\b.*$")
CSF1_REFERENCE_TAIL_RE = re.compile(r"^(?:[A-Z]{1,3}[.\d-]|SR |\d|Clause|-1 controls|security control|families|Controls)")


def parse_csf1_core(lines):
    """CSF 1.1 Table 2: keeps categories and subcategories, drops the informative references."""
    blocks, category, current = [], None, None
    in_references = after_page_break = False
    # A category name can wrap over several lines or follow other text on the same line.
    text = "\n".join(lines)
    for code, name in CSF1_CATEGORIES.items():
        pattern = r"\s+".join(map(re.escape, name.split())) + rf"\s*\({re.escape(code)}\):?\s*"
        text = re.sub(pattern, f"\n{name} ({code}): ", text)
    for line in text.split("\n"):
        if line == PAGE_BREAK:
            after_page_break = True
            continue
        if line.startswith(("Function Category Subcategory", "Table 2: ")) or re.match(r"^[A-Z ()]+$", line):
            continue
        line, reference = (CSF1_INLINE_REFERENCE_RE.split(line, maxsplit=1) + [None])[:2]
        if CSF1_CATEGORY_RE.match(line) or CSF1_SUB_RE.match(line):
            current = [line]
            blocks.append(current)
            if CSF1_CATEGORY_RE.match(line):
                category = current
            in_references = after_page_break = False
        elif not line:
            pass
        elif current is None or (in_references and CSF1_REFERENCE_TAIL_RE.match(line)):
            continue
        elif after_page_break and current is not category and not category[-1].endswith("."):
            category.append(line)  # a category cell that continues on the next page
        elif not in_references or after_page_break:
            current.append(line)
        in_references = in_references or reference is not None
    for block in blocks:
        text = squash(" ".join(block))
        yield ("text", text if CSF1_CATEGORY_RE.match(text) else f"- {text}")


TABLE_STARTS = {
    "csf2_profile": re.compile(r"^CSF Element"),
    "csf1_core": re.compile(r"^Table 2: Framework Core"),
}
TABLE_PARSERS = {"csf2_profile": parse_csf2_profile, "csf1_core": parse_csf1_core}


# --- HTML ----------------------------------------------------------------------------


def html_blocks(path: Path):
    from lxml import html

    root = html.parse(str(path), html.HTMLParser(encoding="utf-8")).getroot()
    for junk in root.xpath(
        "//script|//style|//nav|//header|//footer|//*[contains(@class,'header-link')]"
        "|//*[contains(@class,'footnote-reference')]|//img|//figure"
    ):
        junk.drop_tree()
    for br in root.iter("br"):
        br.tail = " " + (br.tail or "")

    def text_of(node) -> str:
        return squash(node.text_content())

    def list_items(node, depth=0):
        letters = "abcdefghijklmnopqrstuvwxyz"
        for number, item in enumerate(node.findall("li")):
            nested = item.xpath("./ul|./ol")
            for sub in nested:
                item.remove(sub)
            marker = "-"
            if node.tag == "ol":
                marker = f"{letters[number % 26]}." if node.get("type") == "a" else f"{number + 1}."
            text = text_of(item)
            if text:
                yield f"{'  ' * depth}{marker} {text}"
            for sub in nested:
                yield from list_items(sub, depth + 1)

    def table_rows(node):
        rows = [[text_of(cell).replace("|", "/") for cell in tr.xpath("./td|./th")] for tr in node.iter("tr")]
        rows = [row for row in rows if any(row)]
        if not rows:
            return
        width = max(map(len, rows))
        for number, row in enumerate(rows):
            yield "| " + " | ".join(row + [""] * (width - len(row))) + " |"
            if number == 0:
                yield "| " + " | ".join(["---"] * width) + " |"

    def walk(node):
        for child in node:
            if not isinstance(child.tag, str):
                continue
            if re.match(r"^h[1-6]$", child.tag):
                title = re.sub(r"^(Appendix [A-Z])\s*:?\s*(?=[A-Z])", r"\1. ", text_of(child))
                title = re.sub(r"^(\d[\d.]*)(?=[A-Z])", r"\1 ", title)
                if title:
                    yield ("heading", int(child.tag[1]), title)
            elif child.tag in ("ul", "ol"):
                items = "\n".join(list_items(child))
                if items:
                    yield ("text", items)
            elif child.tag == "table":
                rows = "\n".join(table_rows(child))
                if rows:
                    yield ("text", rows)
            elif child.tag == "dl":
                for entry in child:
                    text = text_of(entry)
                    if text:
                        yield ("text", f"**{text}**" if entry.tag == "dt" else text)
            elif child.tag in ("p", "pre"):
                if text_of(child):
                    yield ("text", text_of(child))
            else:
                yield from walk(child)

    yield from walk(root.find("body"))


# --- Assembly ------------------------------------------------------------------------


def select_sections(blocks, start: str, drop: list[str], end: str = ""):
    """Skips everything before the first real section, the listed sections and the back page."""
    started, dropping_level = False, None
    for block in blocks:
        if started and end and block[-1].startswith(end):
            return
        if block[0] == "heading":
            _, level, title = block
            if not started and heading_key(title) == heading_key(start):
                started = True
            if dropping_level is not None and level <= dropping_level:
                dropping_level = None
            if dropping_level is None and any(heading_key(title).startswith(heading_key(d)) for d in drop):
                dropping_level = level
        if started and dropping_level is None:
            yield block


def to_markdown(title: str, blocks, html_source: bool, top_level: int) -> str:
    parts = [f"# {title}"]
    for block in blocks:
        if block[0] == "heading":
            level = min(4, block[1] - top_level + 2) if html_source else block[1]
            parts.append(f"{'#' * max(2, level)} {block[2]}")
        else:
            is_item = re.match(r"^\s*(?:-|\d+\.|[a-z]\.)\s", block[1])
            if is_item and re.match(r"^\s*(?:-|\d+\.|[a-z]\.)\s", parts[-1].splitlines()[-1]):
                parts[-1] += f"\n{block[1]}"
            else:
                parts.append(block[1])
    return "\n\n".join(parts) + "\n"


def fetch(source: dict, source_dir: Path) -> Path:
    path = source_dir / source["file"]
    if not path.exists():
        print(f"downloading {source['url']}")
        with urllib.request.urlopen(source["url"], timeout=120) as response:
            path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != source["source_sha256"]:
        sys.exit(f"{path.name}: SHA-256 is {digest}, expected {source['source_sha256']}")
    return path


def convert(source: dict, path: Path) -> str:
    if source["format"] == "html":
        blocks = list(select_sections(html_blocks(path), source["start"], source["drop"], source.get("end", "")))
        top_level = min(b[1] for b in blocks if b[0] == "heading")
        return to_markdown(source["title"], blocks, True, top_level)
    pages, titles = read_pdf(path)
    blocks = pdf_blocks(pages, titles, source.get("table", ""))
    text = to_markdown(source["title"], select_sections(blocks, source["start"], source["drop"], source.get("end", "")), False, 2)
    return repair_split_words(text) if source.get("split_words") else text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", type=Path, required=True, help="folder with the original files")
    parser.add_argument("--check", action="store_true", help="only compare with the committed text")
    args = parser.parse_args()

    args.source_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
    documents = manifest["documents"]
    paths = [fetch(source, args.source_dir) for source in documents]
    with ProcessPoolExecutor(max_workers=4) as pool:
        texts = list(pool.map(convert, documents, paths))
    different = []
    for source, text in zip(documents, texts):
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        target = CORPUS_DIR / "nist" / f"{source['id']}.md"
        print(f"{source['id']:<18}{len(text):>9} characters  {text.count(chr(10) + '#'):>4} headings  {digest[:12]}")
        if digest != source.get("text_sha256"):
            different.append(source["id"])
        if not args.check:
            target.write_text(text, encoding="utf-8", newline="\n")
            source["text_sha256"] = digest
    if args.check:
        sys.exit(f"different from the committed text: {different}" if different else 0)
    SOURCES_FILE.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
