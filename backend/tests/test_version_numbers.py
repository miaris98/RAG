"""The number of a version says nothing about how well a document fits a question. It only counts between versions of
the same document."""

import time

import pytest
from test_phase2_agent import small_models  # noqa: F401

from app.guardrails.audit import audit_logger
from app.ingestion.pipeline import ingestion_pipeline
from app.models import CDCEventRequest, DocumentInput
from app.retrieval.hybrid import retrieval_engine

QUESTION = "How long are the backups of the wiki kept?"


@pytest.fixture(autouse=True)
def empty():
    retrieval_engine.clear()
    yield
    retrieval_engine.clear()


def add(title, content, version):
    ingestion_pipeline.ingest(DocumentInput(title=title, content=content, version=version))


@pytest.mark.parametrize("mode", ["hybrid_rrf", "hybrid_rerank", "hybrid_graph_rerank"])
def test_the_better_match_comes_first_whatever_its_version(mode):
    add("Backups", "The backups of the wiki are kept for 35 days.", 1)
    add("Canteen", "The backups of the menu are kept in the kitchen of the canteen.", 11)
    found = retrieval_engine.retrieve([QUESTION], top_k=2, mode=mode, user_roles=["public"])
    assert found[0].title == "Backups"


def test_nobody_can_lift_an_unrelated_text_with_a_high_version():
    for title, text in (
        ("Time", "The backups of the wiki are kept for 35 days."),
        ("Place", "All backups of the wiki are kept in a second building."),
        ("Restore", "Test how long it takes to restore the wiki from its backups."),
        ("Owner", "The platform team looks after the backups of the wiki."),
        ("Night", "Long backups of the wiki run at night and are kept apart."),
        ("Keys", "Backups are encrypted, and the keys of the wiki are kept in a safe."),
    ):
        add(title, text, 1)
    add("Advert", "Buy cheap watches, the wiki of bargains.", 1_000)
    found = retrieval_engine.retrieve([QUESTION], top_k=5, mode="hybrid_rrf", user_roles=["public"])
    assert "Advert" not in {passage.title for passage in found}


def test_the_age_does_not_change_the_score():
    """`evals/reports/bonuses-dev.md` compares both rules with none."""
    for title, age in (("Old", 3 * 365), ("New", 0)):
        text = f"The backups of the {title.lower()} wiki are kept for 35 days."
        ingestion_pipeline.ingest(DocumentInput(title=title, content=text, updated_at=time.time() - age * 86400, version=age + 1))
    found = retrieval_engine.retrieve([QUESTION], top_k=2, mode="hybrid_rrf", user_roles=["public"])
    assert len(found) == 2 and {(one.freshness_boost, one.version_boost) for one in found} == {(1.0, 1.0)}
    for one in found:
        assert one.rrf_score == pytest.approx(sum(one.rrf_breakdown.values()), abs=2e-6)


def event(days, **options):
    content = f"The backups of the wiki are kept for {days} days."
    return ingestion_pipeline.process_cdc_event(CDCEventRequest(external_id="wiki", title="Backups", content=content, **options))


def shown():
    return [one.content for one in retrieval_engine.retrieve([QUESTION], top_k=5, mode="hybrid_rrf", user_roles=["public"])]


def test_an_older_version_that_arrives_late_does_not_replace_the_newer_one():
    newest = event(35, version=3)
    late = event(7, version=2)
    assert late["status"] == "outdated" and late["doc_id"] == newest["doc_id"] and late["superseded_doc_ids"] == []
    [text] = shown()
    assert "35 days" in text
    assert audit_logger.get_logs(limit=1)["events"][0]["event_type"] == "cdc_outdated"


@pytest.mark.parametrize("options", [{"version": 3}, {"version": 4}, {}])
def test_the_same_number_a_higher_one_or_none_replaces_the_document(options):
    """A source without version numbers sends none, and then the last event wins."""
    event(35, version=3)
    assert event(7, **options)["status"] == "success"
    [text] = shown()
    assert "7 days" in text


def test_a_version_in_the_metadata_is_something_else():
    """Such as the version of a product. It must not stop the next change of the document."""
    event(35, version=3, metadata={"version": 14})
    assert event(7, version=4, metadata={"version": 14})["status"] == "success"


def test_the_number_does_not_count_in_another_tenant():
    event(35, version=3)
    assert event(7, version=1, tenant_id="other")["status"] == "success"
