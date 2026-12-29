"""A new document can make a saved answer wrong, also if that answer never used the document."""

import numpy as np
import pytest

from app.agent.graph import execute_rag_pipeline
from app.data import execute_ingestion_saga
from app.ingestion.pipeline import ingestion_pipeline
from app.models import DocumentInput, QueryInput
from app.retrieval import semantic_cache as cache_module
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.semantic_cache import SemanticQueryCache, semantic_cache

PARKING, LUNCH = "Where may visitors park their car?", "When does the canteen serve lunch?"
VECTORS = {PARKING: [1.0, 0.0, 0.0], LUNCH: [0.0, 1.0, 0.0]}
SCOPE = {"tenant_id": "default", "user_roles": ["public"], "retrieval_mode": "hybrid", "enable_web_search": False}


class SmallModel:
    def embed_query(self, text):
        return VECTORS[text]


@pytest.fixture
def cache(monkeypatch):
    model = SmallModel()
    monkeypatch.setattr(cache_module.ModelRegistry, "get_embeddings", lambda: model)
    cache = SemanticQueryCache()
    for question in VECTORS:
        cache.store(question, response_payload={"answer": "As far as we know."}, doc_ids={"old"}, **SCOPE)
    cache.model = model
    return cache


def arrives(cache, text="Behind the building.", vector=(1.0, 0.0, 0.0), tenant="default", roles=("public",)):
    return cache.document_arrived(tenant, roles, [text], np.array([vector]), cache.model)


def saved(cache):
    return {question for question in VECTORS if cache.lookup(question, **SCOPE)}


def test_a_related_document_clears_the_answer_and_leaves_the_others(cache):
    assert arrives(cache) == 1
    assert saved(cache) == {LUNCH}


def test_shared_words_are_enough_because_the_search_uses_them_too(cache):
    assert arrives(cache, "Visitors park their car in row C.", vector=(0.0, 0.0, 1.0)) == 1
    assert saved(cache) == {LUNCH}


def test_a_document_that_this_reader_may_not_see_changes_nothing(cache):
    assert arrives(cache, tenant="other") == arrives(cache, roles=("finance",)) == 0
    assert arrives(cache, roles=("finance", " Public ")) == 1


def test_an_answer_without_any_document_is_always_cleared(cache):
    """It says that nothing was found. That is the first thing a new document can change."""
    cache.clear()
    cache.store(PARKING, response_payload={"answer": "I do not know."}, doc_ids=set(), **SCOPE)
    assert arrives(cache, "Nothing in common.", vector=(0.0, 0.0, 1.0)) == 1


def test_an_answer_of_another_embedding_model_cannot_be_compared_so_it_goes(cache):
    assert cache.document_arrived("default", ["public"], ["Nothing."], np.array([[0.0, 0.0, 1.0]]), SmallModel()) == 2


def test_an_answer_that_was_begun_before_the_document_came_is_not_saved(cache):
    """The search has already run without the document, and the cache was cleared before this answer was there."""
    begun = cache.arrivals
    arrives(cache)
    cache.store(PARKING, response_payload={"answer": "Nobody knows."}, doc_ids={"old"}, arrivals=begun, **SCOPE)
    assert PARKING not in saved(cache)
    cache.store(PARKING, response_payload={"answer": "Behind it."}, doc_ids={"new"}, arrivals=cache.arrivals, **SCOPE)
    assert PARKING in saved(cache)


# --- in the app ---


def document(title, content):
    return DocumentInput(title=title, content=content, source=f"internal://{title}", access_roles=["public"])


def ask(text):
    return execute_rag_pipeline(QueryInput(text=text, user_roles=["public"], enable_web_search=False, enable_semantic_cache=True))


@pytest.mark.parametrize("add", [ingestion_pipeline.ingest, execute_ingestion_saga])
def test_the_next_answer_uses_the_new_document(add, working_model):
    retrieval_engine.clear()
    semantic_cache.clear()
    ingestion_pipeline.ingest(document("Canteen", "The canteen serves lunch from 11:30 to 14:00 on every working day."))
    ingestion_pipeline.ingest(document("Badges", "A lost badge must be reported to the front desk within one hour."))
    jordan, lunch = "Describe Jordan Smith to me", "When does the canteen serve lunch?"
    for question in (jordan, lunch):
        ask(question)
        assert ask(question)["trace"]["cache_hit"]
    add(document("People", "Jordan Smith leads the platform team and is responsible for the backups."))
    answer = ask(jordan)
    assert not answer["trace"]["cache_hit"] and "platform team" in answer["answer"]
    assert ask(lunch)["trace"]["cache_hit"], "it has nothing to do with the new document"
