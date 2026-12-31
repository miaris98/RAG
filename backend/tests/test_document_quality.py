"""N50: documents are checked before they enter. The texts here are invented; the corpus is measured in the report."""

import io
import json

import pytest
from api_client import signed_client
from test_phase1_experiment import clean_pipeline  # noqa: F401

import main
from app.agent import operations
from app.agent.operations import Caller
from app.config import RAGSettings, settings
from app.guardrails.audit import audit_logger
from app.ingestion import entry_check
from app.ingestion.pdf_parser import extract_structured_markdown_from_pdf
from app.ingestion.quality import Finding, check_pages, check_text, similarity, sketch
from app.retrieval.hybrid import retrieval_engine
from app.worker.consumer import JOBS

CLEAN = """# Working from home

Staff may work from home for up to three days in a week. The manager of the team decides which days are possible, and
the decision is written down in the calendar of the team. A person who works from home must be reachable by phone from
nine to twelve, and has to use the laptop of the company. Private computers are not allowed, because nobody can check
if they are up to date.

Papers with names of customers must not leave the office. If a laptop is lost or stolen, it has to be reported to the
help desk within one hour. The help desk then locks the account and deletes the data on the device from a distance.
"""
GERMAN = """Wer von zu Hause arbeitet, muss von neun bis zwölf Uhr per Telefon erreichbar sein und den Laptop der Firma
benutzen. Private Rechner sind nicht erlaubt, weil niemand prüfen kann, ob sie auf dem neuesten Stand sind. Wenn ein
Gerät verloren geht oder gestohlen wird, ist das innerhalb einer Stunde bei der Hotline zu melden."""
POLISH = """Osoba pracująca zdalnie musi być dostępna pod telefonem od dziewiątej do dwunastej i używać laptopa firmowego.
Prywatne komputery są zabronione, ponieważ nikt nie może sprawdzić, czy są aktualne. Zgubiony lub skradziony sprzęt
należy zgłosić w ciągu godziny. Dział pomocy blokuje wtedy konto i usuwa dane z urządzenia. Dokumenty z nazwiskami
klientów nie mogą opuszczać biura, chyba że kierownik wyrazi pisemną zgodę na ich wyniesienie poza budynek firmy,
a pracownik potwierdzi odbiór."""
RUSSIAN = "Сотрудник, который работает из дома, должен быть доступен по телефону с девяти до двенадцати часов. " * 3


def kinds(findings):
    return {finding.kind: finding for finding in findings}


# --- clean texts raise no alarm ---


@pytest.mark.parametrize("text", [
    CLEAN,
    "Soup is served at noon.",
    "The coffee machine is cleaned every Friday.",
    "```python\nfor i in range(10):\n    print(i ** 2, ~i, i ^ 3, {i: [i]})\n```\n" * 8,
    "| a | b | c |\n| --- | --- | --- |\n" + "| X | X | X |\n| ja | und | nicht |\n" * 40,
    "Table of contents\n" + "\n".join(f"{n}. Chapter {n} {'.' * 60} {n * 7}" for n in range(1, 40)),
    CLEAN + "\nThe café in Zürich is run by José Núñez. “Très bien”, he said – and left. Price: 5 €.\n",
    CLEAN + "\nC O N F I D E N T I A L\n",
])  # fmt: skip
def test_a_clean_text_has_no_findings(text):
    assert check_text(text) == []


# --- each kind of fault ---


def garbled(text):
    return text.encode("utf-8").decode("latin-1")


@pytest.mark.parametrize("kind, text", [
    ("empty_document", ""),
    ("empty_document", " \n -- 12 -- \n"),
    ("empty_document", "To do"),
    ("broken_encoding", garbled(CLEAN.replace("'", "’") + "\nMüller, Jäger und Köhler: “très bien” – 5 €")),
    ("broken_encoding", CLEAN.replace("w", "\ufffd")),
    ("broken_encoding", "Das Büro in Köln schließt früh.".encode().decode("cp1252")),
    ("broken_encoding", CLEAN.replace(" the ", " t\x00h\x02e ")),
    ("spaced_letters", " ".join(CLEAN.replace(" ", " "))),
    ("glued_words", CLEAN.replace(" ", "")),
    ("strange_signs", "".join(f"{letter}~" if n % 3 == 0 else letter for n, letter in enumerate(CLEAN))),
    ("split_words", "\n".join(CLEAN.replace("\n", " ")[n:n + 60] + "-" for n in range(1, 700, 60))),
    ("wrong_language", GERMAN),
    ("wrong_language", POLISH),
    ("wrong_language", RUSSIAN),
])  # fmt: skip
def test_each_fault_is_found_and_explained_without_quoting_the_text(kind, text):
    finding = kinds(check_text(text))[kind]
    assert finding.severity in ("warn", "refuse") and finding.place and len(finding.reason.split()) > 4
    quoted = [word for word in ("laptop", "Laptop", "calendar", "Büro") if word in finding.reason]
    assert not quoted, "the reason is kept in logs and jobs, where nobody would erase a quote"


def test_signs_that_look_like_a_table_do_not_hide_the_garbage():
    """Found with the planted faults: every line with two bars was left out as a table."""
    garbage = "\n".join("|".join(line[n:n + 4] for n in range(0, len(line), 4)) for line in CLEAN.splitlines())
    assert "strange_signs" in kinds(check_text(garbage))


def test_half_a_page_in_another_language_is_found():
    assert "wrong_language" in kinds(check_pages([CLEAN * 3 + GERMAN * 6, CLEAN]))


def test_the_language_is_named():
    assert "German" in kinds(check_text(GERMAN))["wrong_language"].reason


def test_a_broken_text_is_not_called_a_foreign_language_too():
    assert set(kinds(check_text(CLEAN.replace(" ", "")))) == {"glued_words"}


def test_one_bad_section_in_a_long_document_is_found_with_its_place():
    long = CLEAN * 12
    finding = kinds(check_text(long + GERMAN * 5 + "\n" + long))["wrong_language"]
    assert finding.severity == "warn"
    line = int(finding.place.removeprefix("line "))
    assert abs(line - long.count("\n")) < 25


def test_only_what_makes_a_text_useless_would_be_refused():
    assert kinds(check_text(""))["empty_document"].severity == "refuse"
    assert kinds(check_text("To do"))["empty_document"].severity == "warn"
    assert kinds(check_text(CLEAN.replace(" ", "")))["glued_words"].severity == "refuse"
    assert kinds(check_text(CLEAN * 9 + CLEAN.replace(" ", "")))["glued_words"].severity == "warn"
    assert kinds(check_text(GERMAN))["wrong_language"].severity == "warn"


# --- pages ---


def test_an_empty_page_and_a_repeated_header_are_found():
    pages = [f"Acme Group - internal - page {n}\n{CLEAN[n * 40:]}\nAll rights reserved" for n in range(1, 6)]
    assert "empty_page" not in kinds(check_pages(pages))
    repeated = kinds(check_pages(pages))["repeated_lines"]
    assert "5 of 5" in repeated.reason
    found = kinds(check_pages([*pages[:2], " 3 ", *pages[2:], ""]))["empty_page"]
    assert found.place == "page 3" and "2 of 7" in found.reason and found.severity == "warn"


def test_pages_without_a_header_and_two_equal_pages_are_no_fault():
    assert check_pages([CLEAN, CLEAN]) == []
    lines = [f"The {word} is stored on the {place} shelf of the pantry, and not in the cellar of the house."
             for word in ("tea", "milk", "salt", "rice") for place in ("upper", "lower", "left", "right")]
    assert check_pages(["\n".join(lines[at:at + 4]) for at in range(0, 16, 4)]) == []


def test_a_fault_on_a_page_names_the_page():
    assert kinds(check_pages([CLEAN, CLEAN, GERMAN]))["wrong_language"].place == "page 3"


def test_a_document_with_only_empty_pages_is_empty():
    assert kinds(check_pages(["", " 2 "]))["empty_document"].severity == "refuse"


# --- near duplicates ---


def test_the_similarity_is_close_to_the_exact_share_of_word_groups():
    words = [f"word{n}" for n in range(4000)]
    whole, half = sketch([" ".join(words)]), sketch([" ".join(words[:2000])])
    assert similarity(whole, whole) == 1.0
    assert similarity(whole, half) == pytest.approx(0.5, abs=0.1)
    assert similarity(whole, sketch([" ".join(reversed(words))])) == 0.0
    assert similarity(whole, sketch([""])) == 0.0


def test_the_fast_way_never_hides_a_copy():
    words = [f"word{n}" for n in range(600)]
    texts = [" ".join(words[start:start + length]) for start in range(0, 400, 50) for length in (8, 40, 150, 300)]
    sketches = [sketch([text]) for text in texts]
    for a in sketches:
        for b in sketches:
            exact, fast = similarity(a, b), similarity(a, b, 0.5)
            assert fast == exact if exact >= 0.5 else fast in (0.0, exact)


# --- the ways in ---


@pytest.fixture
def api(clean_pipeline):  # noqa: F811
    retrieval_engine.clear()
    yield signed_client(main.app)
    retrieval_engine.clear()


def add(client, content=CLEAN, title="Home office", **more):
    return client.post("/ingest", json={"title": title, "content": content, **more})


def last_event(kind):
    return next(e for e in audit_logger.get_logs(limit=20)["events"] if e["event_type"] == kind)


def test_the_answer_only_gets_one_new_field_and_the_audit_log_holds_kinds_and_numbers(api):
    clean = add(api).json()
    assert clean["document_check"] == {"mode": "warn", "findings": []}
    broken = add(api, GERMAN, "Heimarbeit").json()
    assert broken["status"] == "success" and broken["chunks_indexed_new"] > 0, "by default nothing is refused"
    assert [f["kind"] for f in broken["document_check"]["findings"]] == ["wrong_language"]
    assert set(broken) == set(clean)
    assert last_event("document_ingested")["metadata"]["document_check"] == {"wrong_language": 1}


def test_a_near_duplicate_is_named_by_its_id_and_a_repeated_upload_is_not_one(api):
    first = add(api).json()
    assert add(api).json()["document_check"]["findings"] == [], "the same document again is handled by its hash"
    changed = add(api, CLEAN.replace("three days", "four days"), "Home office, new").json()
    [finding] = changed["document_check"]["findings"]
    assert finding["kind"] == "near_duplicate" and finding["place"] == first["doc_id"]
    assert "Home office" not in json.dumps(finding), "a job would keep the title after an erasure"
    renamed = add(api, CLEAN, "Another title").json()["document_check"]["findings"]
    assert {f["place"] for f in renamed} == {first["doc_id"], changed["doc_id"]}


def test_a_near_duplicate_never_tells_that_an_unreadable_document_exists(api):
    """The writer may see the titles of the tenant in a list, but this would tell what a text says."""
    writer = signed_client(main.app, "compliance", "engineering")
    settings_of = {"access_roles": ["admin"]}
    add(api, title="Secret", **settings_of)
    other_tenant = signed_client(main.app, tenant="acme")
    for client in (writer, other_tenant):
        result = add(client, CLEAN + "One more line.", "Mine").json()
        assert result["document_check"]["findings"] == []
        assert last_event("document_ingested")["metadata"]["document_check"] == {}
    seen = add(api, CLEAN + "One more line.", "Admin copy").json()["document_check"]["findings"]
    assert len(seen) == 2, "the admin may read the secret one and the copy of the writer"


def test_every_way_in_reports_the_findings(api):
    """The document that is there needs a role, so a way in that forgets the check or the caller's roles finds nothing."""
    original = add(api, access_roles=["compliance"]).json()["doc_id"]
    copy = CLEAN + "One more line."
    event = {"external_id": "p1", "title": "By CDC", "content": copy}
    answers = {
        "cdc": api.post("/ingest/cdc", json=event).json(),
        "pdf": api.post("/ingest/pdf", files={"file": ("a.pdf", pdf_of(copy))}).json(),
        "saga": api.post("/saga/ingest", json={"title": "By saga", "content": copy}).json(),
    }
    job_id = api.post("/ingest-async", json={"title": "By job", "content": copy}).json()["job_id"]
    for _ in range(200):
        if (job := api.get(f"/get-job/{job_id}").json())["status"] in ("completed", "failed"):
            break
    answers["job"] = job["result"]
    who = Caller("wim", "default", ("public", "compliance"))
    approved = operations.describe_addition("By agent", copy, who)
    answers["agent and MCP"] = operations.add_document("By agent", copy, who, approved)
    for way, answer in answers.items():
        findings = answer["document_check"]["findings"]
        assert {f["kind"] for f in findings} == {"near_duplicate"}, way
        assert original in {f["place"] for f in findings}, way
    assert last_event("saga_document_ingested")["metadata"]["document_check"] == {"near_duplicate": 3}
    JOBS.delete([job_id])


def test_a_new_version_is_not_a_duplicate_of_the_old_one(api):
    event = {"external_id": "p1", "title": "Rules", "content": CLEAN}
    api.post("/ingest/cdc", json=event)
    again = api.post("/ingest/cdc", json={**event, "content": CLEAN + "One more line.", "version": 2}).json()
    assert again["document_check"]["findings"] == []


def test_an_erased_document_leaves_no_sketch(api):
    doc_id = add(api).json()["doc_id"]
    add(api, CLEAN + "One more line.", "Copy")
    assert doc_id in entry_check.known
    api.delete(f"/documents/{doc_id}")
    assert doc_id not in entry_check.known
    retrieval_engine.clear()
    assert add(api).json()["document_check"]["findings"] == []


def pdf_of(*texts):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    font = DictionaryObject({NameObject(f"/{key}"): NameObject(f"/{value}") for key, value in
                             {"Type": "Font", "Subtype": "Type1", "BaseFont": "Helvetica"}.items()})  # fmt: skip
    for text in texts:
        page = writer.add_blank_page(600, 800)
        if text:
            lines = "".join(f"({line}) Tj 0 -14 Td " for line in text.splitlines() if line)
            content = DecodedStreamObject()
            content.set_data(f"BT /F1 10 Tf 30 700 Td {lines} ET".encode())
            page[NameObject("/Contents")] = writer._add_object(content)
            fonts = DictionaryObject({NameObject("/F1"): writer._add_object(font)})
            page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
    raw = io.BytesIO()
    writer.write(raw)
    return raw.getvalue()


def test_a_pdf_reports_its_empty_pages(api):
    scan = api.post("/ingest/pdf", files={"file": ("scan.pdf", pdf_of("", "", ""))})
    assert scan.status_code == 400

    result = api.post("/ingest/pdf", files={"file": ("a.pdf", pdf_of(CLEAN, "", CLEAN.upper()))}).json()
    assert result["pdf_parser_backend"] == "pypdf"
    [finding] = result["document_check"]["findings"]
    assert (finding["kind"], finding["place"]) == ("empty_page", "page 2")


def test_the_pages_after_an_empty_one_keep_their_numbers():
    """A source names the page, so a reader would look at the wrong one."""
    parsed = extract_structured_markdown_from_pdf(pdf_of(CLEAN, "", CLEAN.upper()))
    assert parsed["page_count"] == 3
    assert [line for line in parsed["markdown"].splitlines() if line.startswith("## ")] == ["## Page 1", "## Page 3"]


# --- the setting ---


def test_refusing_keeps_a_broken_text_out_of_every_store_and_the_old_version_in(api, monkeypatch):
    event = {"external_id": "p1", "title": "Rules", "content": CLEAN}
    kept = api.post("/ingest/cdc", json=event).json()["doc_id"]
    monkeypatch.setattr(settings, "document_check", "refuse")
    broken = CLEAN.replace(" ", "")
    before = retrieval_engine.stats()
    for path, more in (("/ingest", {}), ("/ingest/cdc", {"external_id": "p1"})):
        answer = api.post(path, json={"title": "Rules", "content": broken, **more})
        assert answer.status_code == 400 and "too long" in answer.json()["detail"], path
        assert last_event("document_refused")["metadata"]["document_check"] == {"glued_words": 1}
    saga = api.post("/saga/ingest", json={"title": "Rules", "content": broken}).json()
    assert saga["saga_status"] == "compensated" and "too long" in saga["error"]
    assert retrieval_engine.stats() == before
    assert [d["doc_id"] for d in retrieval_engine.list_documents()] == [kept]
    assert add(api, GERMAN, "Heimarbeit").status_code == 200, "a warning is no reason to refuse"


def test_off_checks_nothing(api, monkeypatch):
    monkeypatch.setattr(settings, "document_check", "off")
    assert add(api, GERMAN).json()["document_check"] == {"mode": "off", "findings": []}


def test_an_unknown_setting_is_an_error_and_an_empty_one_the_default(monkeypatch):
    monkeypatch.setenv("DOCUMENT_CHECK", "")
    assert RAGSettings().document_check == "warn"
    monkeypatch.setenv("DOCUMENT_CHECK", "reject")
    with pytest.raises(ValueError, match="DOCUMENT_CHECK"):
        RAGSettings()


def test_a_finding_is_plain_data():
    [finding] = check_text(GERMAN)
    assert isinstance(finding, Finding) and json.dumps(finding.as_dict())
