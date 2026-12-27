"""Typos are corrected with the words of the documents. A correction must never tell what a forbidden one says."""

import json
import random

import pytest
from api_client import signed_client
from fastapi.testclient import TestClient

import main
from app.config import settings
from app.evaluation.experiment import use_ci_substitutes
from app.models import ChunkRecord, QueryInput
from app.observability.tracing import trace_collector
from app.retrieval import spelling
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.explain import SearchWatch, explain_search
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.reranker import STOPWORDS, tokenize_content_words
from app.retrieval.spelling import Vocabulary, distance

PASSAGES = {
    "a": "The organization stores every password and each credential of the incident response team.",
    "b": "An incident is handled with a password reset. The phishing-resistant login of AegisPay is required for access.",
    "c": "The authentication service writes ERR_LEDGER_9042 for SP 800-171 and the gateway policy.",
}


def vocabulary(passages=None):
    passages = PASSAGES if passages is None else passages
    return Vocabulary(list(passages), [tokenize_content_words(text) for text in passages.values()])


def corrected(text, passages=None, may_read=None):
    words = vocabulary(passages)
    return spelling.apply(text, words.corrections([text], set(PASSAGES) if may_read is None else may_read))


@pytest.mark.parametrize(
    ("typed", "right"),
    [
        ("incidnet", "incident"),  # swapped
        ("pasword", "password"),  # dropped
        ("credenntial", "credential"),  # doubled
        ("gatewau", "gateway"),  # the key next to it
        ("authetnicaton", "authentication"),  # two mistakes in a long word
        ("Incidnet", "Incident"),
        ("INCIDNET", "INCIDENT"),
        ("phihsing-resistant", "phishing-resistant"),
        ("incidnet's", "incident's"),
        ("acces", "access"),
    ],
)
def test_a_typo_becomes_the_word_of_the_documents(typed, right):
    assert corrected(f"What is the {typed}, please?") == f"What is the {right}, please?"


@pytest.mark.parametrize(
    "word",
    [
        "incident", "PASSWORD", "phishing-resistant",  # known
        "ERR_LEDGER_9043", "ERR_LEDGRE", "ERR-LEDGRE", "800-172", "passw0rd", "incidnet2",  # ids and digits
        "AegisPya", "webAuthn",  # inner capitals
        "TEHM", "GATEW",  # short words in capitals
        "polcy"[:4], "logn",  # short
        "between", "during", "thruogh", "bewteen",  # function words, also with a typo
        "passwords", "handles", "stored",  # another ending is no typo
        "incidnet.example.com", "https://incidnet/x", "me@incidnet",  # addresses
        "incidnét", "größe",  # other alphabets
        "wouldn't", "zebra", "pswrd",
        "pasowrdd",  # two mistakes in a word that is too short for that
    ],
)
def test_what_is_never_changed(word):
    text = f"Is {word} right?"
    assert corrected(text) == text


def test_the_word_of_most_passages_wins_and_a_draw_changes_nothing():
    passages = {"a": "table", "b": "table", "c": "cable"}
    assert corrected("the xable", passages) == "the table"
    assert corrected("the xable", passages, {"a", "c"}) == "the xable"  # one passage each
    assert corrected("the xable", passages, {"c"}) == "the cable"


def test_one_mistake_is_more_likely_than_two():
    passages = {"a": "statements", "b": "statements", "c": "statements", "d": "settlement"}
    assert corrected("setlement", {**passages, "e": "statement"}, set("abcde")) == "settlement"


@pytest.mark.parametrize(
    ("a", "b", "steps"),
    [("abc", "abc", 0), ("abc", "acb", 1), ("abc", "ab", 1), ("abc", "abcd", 1), ("abc", "xbc", 1), ("abcd", "badc", 2),
     ("ca", "abc", 3), ("", "ab", 2)],
)
def test_the_distance_counts_a_swap_as_one_step(a, b, steps):
    assert distance(a, b) == distance(b, a) == steps


def test_the_fast_filter_loses_no_word():
    """It compares only the letters. Every word that is close enough must pass it."""
    rng = random.Random(0)
    words = sorted({"".join(rng.choices("abcde", k=rng.randint(4, 11))) for _ in range(500)})
    known = vocabulary({str(n): word for n, word in enumerate(words)})
    for _ in range(100):
        typed = "".join(rng.choices("abcde", k=rng.randint(5, 11)))
        for limit in (1, 2):
            near = {word for word in words if distance(typed, word) <= limit}
            assert near == {word for word, steps in known.near(typed, limit)} - STOPWORDS


def test_the_number_of_checked_words_is_limited(monkeypatch):
    known, checked = vocabulary(), []
    monkeypatch.setattr(known, "near", lambda word, limit: checked.append(word) or [])
    letters = "abcdefghij"
    text = " ".join(f"zz{a}{b}{c}zz" for a in letters for b in letters for c in letters)
    assert known.corrections([text + " " + "z" * 100_000], set(PASSAGES)) == {}
    assert len(checked) == spelling.MAX_WORDS and max(map(len, checked)) <= spelling.LONGEST


# --- rights ---


def test_a_word_that_only_a_forbidden_passage_holds_is_not_used():
    assert corrected("the credenital", may_read={"a"}) == "the credential"
    assert corrected("the credenital", may_read={"b", "c"}) == "the credenital"
    assert corrected("the credenital", may_read=set()) == "the credenital"


def random_library(rng):
    words = [" ".join(rng.choices("abc", k=rng.randint(5, 9))).replace(" ", "") for _ in range(40)]
    return {str(number): " ".join(rng.sample(words, 6)) for number in range(12)}


def leaks():
    """Questions whose correction changes when the forbidden passages are taken out of the index."""
    rng, found = random.Random(1), 0
    for _ in range(60):
        library = random_library(rng)
        allowed = set(rng.sample(sorted(library), 5))
        small = {name: text for name, text in library.items() if name in allowed}
        question = " ".join("".join(rng.choices("abc", k=rng.randint(5, 10))) for _ in range(12))
        with_them = vocabulary(library).corrections([question], allowed)
        found += with_them != vocabulary(small).corrections([question], allowed)
    return found


def test_forbidden_passages_never_change_a_correction():
    """Not by a word that they alone hold, not by how often they use a word, and not by making a typo a known word."""
    assert leaks() == 0


@pytest.mark.parametrize("planted", ["knows", "_count"])
def test_a_planted_leak_is_found(monkeypatch, planted):
    wrong = {"knows": lambda self, word, _: word in self._passages, "_count": lambda self, word, _: len(
        self._passages.get(word, ()))}
    monkeypatch.setattr(Vocabulary, planted, wrong[planted])
    assert leaks() > 0


# --- in the search ---


@pytest.fixture
def engine(monkeypatch):
    for name in ("_embeddings", "_embeddings_backend", "_reranker", "_reranker_backend"):
        monkeypatch.setattr(ModelRegistry, name, getattr(ModelRegistry, name))
    use_ci_substitutes()
    monkeypatch.setattr(settings, "correct_typos", True)
    retrieval_engine.clear()
    for name, text in PASSAGES.items():
        add(name, text)
    add("secret", "The quokka project buys the company Zephyrine.", ["compliance"])
    add("foreign", "The wallaby project.", tenant="other")
    yield retrieval_engine
    retrieval_engine.clear()


def add(name, text, roles=("public",), tenant="default"):
    retrieval_engine.add_chunks([
        ChunkRecord(
            chunk_id=name, doc_id=f"doc-{name}", parent_id=f"parent-{name}", title=name, source="test", content=text,
            parent_content=text, access_roles=list(roles), tenant_id=tenant,
        )
    ])


def search(question, roles=("public",), **options):
    found = retrieval_engine.retrieve([question], user_roles=list(roles), **options)
    return found, retrieval_engine.get_last_funnel()["spelling_corrections"]


def test_the_search_finds_the_passage_in_spite_of_the_typo(engine, monkeypatch):
    found, corrections = search("credenital", mode="sparse")
    assert [chunk.chunk_id for chunk in found] == ["a"] and corrections == {"credenital": "credential"}
    monkeypatch.setattr(settings, "correct_typos", False)
    found, corrections = search("credenital", mode="sparse")
    assert corrections == {} and not any(chunk.sparse_rank for chunk in found)


def test_without_a_typo_the_setting_changes_nothing(engine, monkeypatch):
    for question in ("Which credential does the incident team store?", "ERR_LEDGER_9042", "quokka?", "???"):
        on, corrections = search(question)
        assert corrections == {}
        monkeypatch.setattr(settings, "correct_typos", False)
        off, _ = search(question)
        monkeypatch.setattr(settings, "correct_typos", True)
        assert [chunk.model_dump() for chunk in on] == [chunk.model_dump() for chunk in off]


def test_the_original_question_stays_the_first_one(engine):
    queries, _ = spelling.with_corrections(["the incidnet", "incidnet"], {"incidnet": "incident"})
    assert queries[0] == "the incidnet" and "the incident" in queries


def test_the_search_shows_no_word_of_a_forbidden_passage(engine):
    for typed in ("quokak", "zephyrnie", "walalby"):
        _, corrections = search(typed)
        assert corrections == {}
    _, corrections = search("quokak", ["compliance"])
    assert corrections == {"quokak": "quokka"}


def test_an_erased_word_is_forgotten(engine):
    engine.erase_document("doc-a")
    assert search("credenital")[1] == {}


def test_a_document_erased_during_the_search_gives_no_correction(engine, monkeypatch):
    rerank = type(engine._reranker).rerank

    def erases(self, *args, **options):
        engine.erase_document("doc-a")
        return rerank(self, *args, **options)

    monkeypatch.setattr(type(engine._reranker), "rerank", erases)
    watch = SearchWatch()
    engine.retrieve(["credenital"], user_roles=["public"], watch=watch)
    assert watch.corrections == {} and engine.get_last_funnel()["spelling_corrections"] == {}


def test_a_trace_only_names_words_of_passages_that_it_lists(engine):
    """A trace is kept, and an erasure finds it by the documents that it lists."""
    for number in range(8):
        add(f"gate{number}", f"The gateway policy number {number} about lamp {number * 7}.")
    question = "gateway policy about lamp number and credenital"
    found, corrections = search(question, mode="sparse", top_k=1)
    assert found[0].chunk_id != "a" and corrections == {"credenital": None}
    watch = SearchWatch()
    engine.retrieve([question], mode="sparse", top_k=1, user_roles=["public"], watch=watch)
    assert watch.corrections == {"credenital": "credential"}  # the explanation is not kept


def test_the_explanation_and_the_api_show_the_correction(engine):
    answer = explain_search(engine, "the credenital", "default", ["public"], passage_id="a")
    assert answer["spelling_corrections"] == {"credenital": "credential"}
    api = TestClient(main.app)
    shown = api.post("/retrieve/explain", json={"query": "credenital quokak", "passage_id": "a"})
    assert shown.json()["spelling_corrections"] == {"credenital": "credential"} and "quokka" not in shown.text
    with signed_client(main.app, "public", "compliance") as compliance:
        shown = compliance.post("/retrieve", json={"query": "quokak", "user_roles": ["public", "compliance"]})
    assert shown.json()["retrieval_funnel"]["spelling_corrections"] == {"quokak": "quokka"}


def test_the_trace_shows_the_correction(engine):
    from app.agent.graph import _build_initial_state
    from app.agent.nodes import analyze_and_expand_query, retrieve_and_rerank

    asked = QueryInput(text="Where is the credenital?", user_roles=["public"])
    state = _build_initial_state(asked)
    state.update(analyze_and_expand_query(state))
    state.update(retrieve_and_rerank(state))
    trace_id = trace_collector.record_trace(asked, {"answer": "", "trace": state})
    trace = trace_collector.get_trace(trace_id)
    assert trace["retrieval_funnel"]["spelling_corrections"] == {"credenital": "credential"}
    trace_collector.forget_document("doc-a")
    assert "credential" not in json.dumps(trace_collector.get_trace(trace_id))
