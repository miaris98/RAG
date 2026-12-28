"""N50: the study that plants faults into clean pages. A study that plants nothing would report a perfect result."""

import random

import pytest

from app.evaluation import document_faults as study
from app.evaluation.dataset import CorpusDocument, load_corpus
from app.ingestion.quality import check_pages

PAGE = "\n".join(f"The team of building {n} writes a report for the manager, and it is stored in the archive." for n in range(30))
PAGES = [PAGE.replace("report", word) for word in ("report", "letter", "list", "plan", "note", "memo")]


def sentences(seed, count):
    rng = random.Random(seed)
    things, places = ("report", "letter", "badge", "laptop", "contract", "plan"), ("archive", "office", "cellar", "safe")
    return [
        f"The {rng.choice(things)} number {rng.randrange(900)} is “kept” in the {rng.choice(places)} and it must not leave "
        f"the {rng.choice(places)} for more than {rng.choice(('two', 'three', 'four', 'nine'))} days."
        for _ in range(count)
    ]


def test_every_kind_of_finding_has_a_planted_fault():
    kinds = {rule.kind for rule in (*study.quality.RULES, study.quality.ENCODING, study.quality.SPLIT)}
    kinds |= {"empty_page", "repeated_lines", "wrong_language"}
    assert {fault.kind for fault in study.FAULTS} == kinds


@pytest.mark.parametrize("fault", study.FAULTS, ids=lambda fault: f"{fault.kind}: {fault.strength}")
def test_a_planted_fault_changes_the_pages_and_is_the_same_for_the_same_seed(fault):
    planted = fault.plant(list(PAGES), 2, random.Random(1))
    assert planted is None or planted[0] != PAGES
    assert planted == fault.plant(list(PAGES), 2, random.Random(1))
    if planted and fault.kind != "repeated_lines":
        assert [n for n, (a, b) in enumerate(zip(PAGES, planted[0])) if a != b] == [2], "only the chosen page"


def test_the_strongest_fault_of_each_kind_is_found():
    strongest = {fault.kind: fault for fault in study.FAULTS}
    for kind, fault in strongest.items():
        planted = fault.plant(list(PAGES), 2, random.Random(1))
        assert kind in {finding.kind for finding in check_pages(planted[0])}, kind


def test_no_family_of_documents_is_in_both_halves():
    """An old and a new version of one standard share text, so they must not be on different sides."""
    real = {doc.id for doc in load_corpus() if not doc.simulated}
    assert set(study.TUNED_ON) | set(study.MEASURED_ON) == real
    assert not {name.split("r")[0][:9] for name in study.TUNED_ON} & {name.split("r")[0][:9] for name in study.MEASURED_ON}


def test_pages_hold_the_whole_text():
    text = "\n".join(f"line {n} " + "x" * 50 for n in range(500))
    assert "\n".join(study.pages_of(text)) == text
    exact = "\n".join(["x" * 99] * 30) + "\n"
    assert study.pages_of(exact) == [exact], "an empty rest is no page"


def test_the_study_counts_missed_faults_and_false_alarms(monkeypatch):
    documents = [
        CorpusDocument(f"d{n}", f"T{n}", "\n".join(sentences(n, 300)), "s", ["public"], 1, 0.0, False)
        for n in range(2)
    ]
    result = study.measure(documents, seeds=(1,))
    assert result["clean"]["documents"] > 0 and result["clean"]["alarms"] == {}
    monkeypatch.setattr(study.quality, "check_pages", lambda pages: [])
    blind = study.measure(documents, seeds=(1,))
    assert all(row["found"] == 0 and row["planted"] > 0 for row in blind["faults"])


def test_the_report_names_misses_and_says_which_half_was_used():
    documents = [
        CorpusDocument(name, name, "\n".join(sentences(n, 300)), "s", ["public"], 1, 0.0, False)
        for n, name in enumerate((study.TUNED_ON[0], study.MEASURED_ON[0]))
    ]
    timing = [{"id": "d0", "letters": 1000, "passages": 3, "check_ms": 1.0, "all_ms": 100.0}]
    text = study.quality_report(documents, timing, {"documents": 1000, "ms": 12.0}, seeds=(1,))
    assert "Not found" in text and study.MEASURED_ON[0] in text and study.TUNED_ON[0] in text
    assert "1.0%" in text, "the share of the check in the time of the ingestion"
    assert "\u2014" not in text
