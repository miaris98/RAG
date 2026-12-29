"""A dead app, a lost Milvus and an erasure that waits must not stay silent. `promtool` checks the rules themselves."""

import re
from pathlib import Path

import pytest
from test_stored_copy import add, milvus, restart  # noqa: F401

from app.data.erasure import erase_document
from app.observability.feedback import FeedbackStore
from app.observability.metrics import metrics_collector
from app.retrieval.hybrid import retrieval_engine

ROOT = Path(__file__).resolve().parents[2]
RUNBOOK = ROOT / "specs/001-staff-rag-platform/operations-runbook.md"
RULES = [path for path in (ROOT / "observability").glob("*.yml") if not path.name.endswith(".test.yml")]
ALERTS = [name for path in RULES for name in re.findall(r"- alert: (\w+)", path.read_text(encoding="utf-8"))]


def shown(name):
    text = metrics_collector.format_prometheus({}, True, {})
    return float(re.search(rf"^{name} (\S+)$", text, re.MULTILINE).group(1))


@pytest.mark.parametrize("alert", ALERTS)
def test_the_runbook_says_what_to_do_for_every_alert(alert):
    assert f"### {alert}" in RUNBOOK.read_text(encoding="utf-8")


def test_every_file_with_rules_is_loaded_and_tested():
    loaded = (ROOT / "observability/prometheus.yml").read_text(encoding="utf-8")
    tested = (ROOT / ".github/workflows/edd.yml").read_text(encoding="utf-8")
    for path in RULES:
        if "- alert:" in path.read_text(encoding="utf-8"):
            assert f"/etc/prometheus/{path.name}" in loaded
            assert f"{path.stem}.test.yml" in tested


def test_the_numbers_show_a_lost_milvus(milvus):  # noqa: F811
    doc = add("Plants need water.")
    assert shown("rag_milvus_connected") == 1 and shown("rag_passages_not_stored") == 0
    milvus.up = False
    add("The office has a red door.", "Office")
    assert shown("rag_milvus_connected") == 0 and shown("rag_passages_not_stored") == 1
    assert shown("rag_oldest_waiting_erasure_seconds") == 0
    erase_document(doc)
    assert shown("rag_oldest_waiting_erasure_seconds") > 0
    milvus.up = True
    retrieval_engine.list_documents()
    assert shown("rag_oldest_waiting_erasure_seconds") == 0 and shown("rag_passages_not_stored") == 0


def test_the_numbers_are_right_if_nobody_uses_the_app(milvus):  # noqa: F811
    """Only a use of the app connects again. Otherwise, the alarm would go on until somebody asks a question."""
    add("Plants need water.")
    milvus.up = False
    assert shown("rag_milvus_connected") == 0, "the last use of the app went well, but Milvus is gone now"
    milvus.up = True
    assert shown("rag_milvus_connected") == 1


def test_an_erased_document_is_not_reported_as_not_stored(milvus):  # noqa: F811
    doc = add("The office has a red door.", "A title that is too long for Milvus. " * 1000)
    assert shown("rag_passages_not_stored") == 1
    erase_document(doc)
    assert shown("rag_passages_not_stored") == 0


def test_the_number_of_ratings_never_falls():
    store = FeedbackStore(max_items=3)
    for rating in ("up", "up", "up", "down", "down"):
        store.record(rating, "A question")
    assert store.summary()["ratings_ever"] == {"up": 3, "down": 2}
    assert store.summary()["total_feedback"] == 3, "the page still shows the newest ones"
