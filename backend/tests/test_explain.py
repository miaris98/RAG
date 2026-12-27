"""POST /retrieve/explain names the stage at which each passage dropped out, and shows nothing that is not allowed."""

import math

import pytest
from api_client import signed_client
from fastapi.testclient import TestClient

import main
from app.config import settings
from app.evaluation.experiment import use_ci_substitutes
from app.ingestion.pipeline import ingestion_pipeline
from app.models import ChunkRecord, DocumentInput
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.explain import STAGES, SearchWatch, Stages, explain_search
from app.retrieval.hybrid import retrieval_engine

KEY = "Where is the spare key?"
MODES = ("dense", "sparse", "hybrid_rrf", "hybrid_rerank", "hybrid_graph_rerank")
COLOURS = ("red", "blue", "green", "white", "black", "yellow", "purple", "orange", "brown", "grey", "pink", "golden")


@pytest.fixture(autouse=True)
def clean_pipeline(monkeypatch):
    for name in ("_embeddings", "_embeddings_backend", "_reranker", "_reranker_backend"):
        monkeypatch.setattr(ModelRegistry, name, getattr(ModelRegistry, name))
    use_ci_substitutes()
    retrieval_engine.clear()
    yield
    retrieval_engine.clear()


def add(content, title="Memo", **options):
    return ingestion_pipeline.ingest(DocumentInput(content=content, title=title, **options))["doc_id"]


def add_passage(name, content, parent=None, roles=("public",), tenant="default"):
    """One passage without the ingestion, so that a test knows its id."""
    chunk = ChunkRecord(
        chunk_id=name, doc_id=f"doc-{name}", parent_id=parent or f"parent-{name}", title=name, source="test",
        content=content, parent_content=content, access_roles=list(roles), tenant_id=tenant,
    )
    retrieval_engine.add_chunks([chunk])


def explain(query=KEY, passage=None, document=None, mode="hybrid_graph_rerank", top_k=5, roles=("public",)):
    return explain_search(
        retrieval_engine, query, "default", list(roles),
        passage_id=passage, document_id=document, mode=mode, top_k=top_k,
    )


def the_passage(name, **options):
    [passage] = explain(passage=name, **options)["passages"]
    return passage


def many_keys():
    """More passages about keys than any search keeps, and each one different enough to be no copy."""
    for number in range(40):
        colour, other = COLOURS[number % 12], COLOURS[(number * 5 + number // 12 + 1) % 12]
        add_passage(
            f"k{number:02}",
            f"Room {number} spare key {'key ' * (number % 5)}{colour} drawer {number * 7} near {other} "
            f"lamp number {number * 13}.",
        )


# --- the stages ---


def test_a_found_passage_shows_every_step():
    add_passage("key", "The spare key is under the blue flower pot.")
    add_passage("tax", "Taxes are due in April.")
    passage = the_passage("key")
    assert (passage["stage"], passage["in_result"], passage["relevant"]) == ("in_the_result", True, True)
    assert passage["dense"]["rank"] == passage["bm25"]["rank"] == 1 and passage["bm25"]["score"] > 0
    assert passage["graph"] is None  # it was searched, but the question names nothing that the graph knows
    assert passage["fused_rank"] == passage["reranker_rank"] == passage["result_rank"] == 1
    assert passage["reranker_score"] >= explain(passage="key")["threshold"] == settings.relevance_threshold


def test_a_passage_below_the_threshold_is_returned_but_not_used():
    add_passage("tax", "Taxes are due in April.")
    passage = the_passage("tax")
    assert (passage["stage"], passage["in_result"], passage["relevant"]) == ("below_the_threshold", True, False)
    assert passage["relevance"] < settings.relevance_threshold


def test_a_passage_that_no_search_puts_among_its_best():
    many_keys()
    add_passage("tax", "Taxes are due in April.")
    passage = the_passage("tax", mode="sparse")
    assert (passage["stage"], passage["bm25"], passage["dense"]) == ("not_among_the_best", None, None)
    assert passage["fused_rank"] is None and not passage["in_result"]
    found = [the_passage(f"k{number:02}", mode="sparse") for number in range(40)]
    lost = [p for p in found if p["stage"] == "not_among_the_best"]
    assert lost and all(p["bm25"]["rank"] is None and p["bm25"]["place"] > 10 for p in lost)


def test_a_near_copy_is_named_as_such():
    text = "The spare key is under the blue flower pot next to the old garden door of the house"
    for number in range(4):
        add_passage(f"copy{number}", f"{text}. Note {number}.")
    stages = [the_passage(f"copy{number}")["stage"] for number in range(4)]
    assert sorted(stages) == ["in_the_result"] * 2 + ["near_copy"] * 2


def test_a_near_copy_that_only_the_last_check_drops():
    """Each search keeps two copies, but not the same two. Before the reranker the third one goes."""
    many_keys()
    watch = SearchWatch()
    retrieval_engine.retrieve([KEY], user_roles=["public"], watch=watch)
    victim = watch.merged[-1].chunk_id
    watch.pool = [chunk for chunk in watch.merged if chunk.chunk_id != victim]
    watch.reranked = [(chunk.chunk_id, 0.5) for chunk in watch.pool]
    watch.pool_limit = len(watch.pool) + 1  # there was room for it
    assert Stages(watch, returned=[]).of(victim) == "near_copy"
    watch.pool_limit = len(watch.pool)
    assert Stages(watch, returned=[]).of(victim) == "cut_before_the_reranker"


def test_a_passage_whose_section_is_already_there():
    """Passages of one section bring the same text to the model, so only the best one goes on."""
    add_passage("a", "The spare key is under the blue flower pot.", parent="section")
    add_passage("b", "Ask Maria if the key is not there.", parent="section")
    by_stage = {the_passage(name)["stage"]: the_passage(name) for name in ("a", "b")}
    assert set(by_stage) == {"in_the_result", "same_section"}
    assert by_stage["same_section"]["represented_by"] == by_stage["in_the_result"]["passage_id"]


def test_passages_that_are_cut_before_and_after_the_reranker():
    many_keys()
    found = [the_passage(f"k{number:02}", top_k=1) for number in range(40)]
    cut = [p for p in found if p["stage"] == "cut_before_the_reranker"]
    not_chosen = [p for p in found if p["stage"] == "not_chosen_after_reranking"]
    assert cut and all(p["fused_rank"] > 12 and p["reranker_rank"] is None for p in cut)
    assert len(not_chosen) == 11 and sorted(p["reranker_rank"] for p in not_chosen) == list(range(2, 13))
    assert sum(p["in_result"] for p in found) == 1


def test_without_a_reranker_the_first_ones_are_taken():
    many_keys()
    found = [the_passage(f"k{number:02}", mode="hybrid_rrf", top_k=2) for number in range(40)]
    cut = [p for p in found if p["stage"] == "not_among_the_first"]
    assert cut and all(p["fused_rank"] > 2 and p["reranker_score"] is None for p in cut)


def test_a_search_that_failed_is_not_blamed_on_the_passage(monkeypatch):
    add_passage("key", "The spare key is under the blue flower pot.")

    def broken(*_, **__):
        raise ConnectionError("no vectors today")

    monkeypatch.setattr(type(retrieval_engine), "_dense_rankings", broken)
    answer = explain(passage="key", mode="dense")
    assert answer["passages"][0]["stage"] == "not_searched"
    assert answer["searches"] == {"dense": False, "bm25": False, "graph": False}
    assert explain(passage="key")["passages"][0]["stage"] == "in_the_result"  # BM25 found it


def test_a_document_erased_during_the_search_does_not_exist(monkeypatch):
    add_passage("key", "The spare key is under the blue flower pot.")
    original = type(retrieval_engine._reranker).rerank

    def erases(self, *args, **options):
        retrieval_engine.erase_document("doc-key")
        return original(self, *args, **options)

    monkeypatch.setattr(type(retrieval_engine._reranker), "rerank", erases)
    assert explain(passage="key") is None


# --- it reports what the search did ---


def library():
    many_keys()
    text = "The spare key is under the blue flower pot next to the old garden door of the house"
    for number in range(5):
        add_passage(f"copy{number}", f"{text}. Note {number}.")
    for number in range(6):
        text = f"Part {number}: the key of safe {number * 3} is with person {number}."
        add_passage(f"part{number}", text, parent="one")
    add_passage("graph", "ERR_KEY_9042 means that AegisPay lost the spare key.")
    add_passage("secret", "The spare key of the vault is with KIWI.", roles=("compliance",))
    add_passage("foreign", "The spare key of the other company.", tenant="other")


QUESTIONS = (
    KEY, "Which spare key is not in the blue drawer?", "What does ERR_KEY_9042 of AegisPay mean?", "zebra", "???",
)


@pytest.mark.parametrize("mode", MODES)
def test_the_search_returns_the_same_with_and_without_a_watch(mode):
    library()
    for question in QUESTIONS:
        for top_k in (1, 5):
            options = {"mode": mode, "top_k": top_k, "user_roles": ["public"]}
            plain = retrieval_engine.retrieve([question, "spare key"], **options)
            watched = retrieval_engine.retrieve([question, "spare key"], watch=SearchWatch(), **options)
            assert [c.model_dump() for c in plain] == [c.model_dump() for c in watched]


@pytest.mark.parametrize("mode", MODES)
def test_every_allowed_passage_has_one_stage_and_the_returned_ones_are_in_the_result(mode):
    library()
    names = list(retrieval_engine._chunks_by_id)
    for question in QUESTIONS:
        for top_k in (1, 5):
            returned = retrieval_engine.retrieve([question], mode=mode, top_k=top_k, user_roles=["public"])
            shown = {name: explain(question, passage=name, mode=mode, top_k=top_k) for name in names}
            assert {name for name, answer in shown.items() if answer is None} == {"secret", "foreign"}
            passages = {name: answer["passages"][0] for name, answer in shown.items() if answer}
            assert all(passage["stage"] in STAGES for passage in passages.values())
            in_result = sorted((p for p in passages.values() if p["in_result"]), key=lambda p: p["result_rank"])
            assert [p["passage_id"] for p in in_result] == [chunk.chunk_id for chunk in returned]
            for passage, chunk in zip(in_result, returned):
                assert passage["stage"] == ("in_the_result" if chunk.is_relevant else "below_the_threshold")
                assert passage["relevance"] == chunk.calibrated_prob
                ranks = {"dense": chunk.dense_rank, "bm25": chunk.sparse_rank, "graph": chunk.graph_rank}
                for search, rank in ranks.items():
                    assert (passage[search] or {}).get("rank") == rank
            others = {p["stage"] for p in passages.values() if not p["in_result"]}
            assert not others & {"in_the_result", "below_the_threshold"}


# --- the API and the rights ---


def ask(api, **fields):
    return api.post("/retrieve/explain", json={"query": KEY, **fields})


def test_the_endpoint_explains_all_passages_of_a_document():
    text = "\n\n".join(f"## Part {n}\n\nThe key of room {n} is in the {COLOURS[n]} drawer." for n in range(8))
    document = add(text, "Keys")
    with signed_client(main.app, "public") as api:
        answer = ask(api, document_id=document, top_k=2)
    assert answer.status_code == 200
    body = answer.json()
    own = [cid for cid, chunk in retrieval_engine._chunks_by_id.items() if chunk.doc_id == document]
    assert sorted(p["passage_id"] for p in body["passages"]) == sorted(own)
    assert sum(body["stages"].values()) == len(own)
    assert body["passages"][0]["result_rank"] == 1  # the ones that came furthest are first
    assert all(math.isfinite(p["relevance"]) for p in body["passages"] if p["relevance"] is not None)


def test_a_forbidden_passage_looks_like_one_that_does_not_exist():
    open_document = add("The spare key is under the blue flower pot.", "Key")
    secret = add("The spare key of the vault is with KIWI.", "Vault", access_roles=["compliance"])
    foreign = add("The spare key of the other company is in the safe.", "Theirs", tenant_id="other")
    ids = {c.doc_id: c.chunk_id for c in retrieval_engine._chunks_by_id.values()}
    api = TestClient(main.app)  # no token: an anonymous reader
    unknown = ask(api, document_id="doc_unknown")
    assert unknown.status_code == 404
    for document in (secret, foreign):
        for hidden in (ask(api, document_id=document), ask(api, passage_id=ids[document])):
            assert (hidden.status_code, hidden.content) == (404, unknown.content)
    assert ask(api, passage_id="chk_unknown").content == unknown.content

    allowed = ask(api, document_id=open_document)
    assert allowed.status_code == 200 and "KIWI" not in allowed.text and "Vault" not in allowed.text
    with signed_client(main.app, "public", "compliance") as compliance:
        assert ask(compliance, document_id=secret).json()["passages"][0]["in_result"]
        assert ask(compliance, document_id=secret, user_roles=["public"]).content == unknown.content
        assert ask(compliance, document_id=foreign).content == unknown.content


def test_nobody_can_ask_with_more_rights_than_the_token_holds():
    document = add("The spare key of the vault is with KIWI.", "Vault", access_roles=["compliance"])
    api = TestClient(main.app)
    assert ask(api, document_id=document, user_roles=["compliance"]).status_code == 403
    assert ask(api, document_id=document, tenant_id="other").status_code == 403


def test_the_endpoint_wants_a_question_and_exactly_one_id():
    api = TestClient(main.app)
    assert ask(api).status_code == ask(api, document_id="d", passage_id="p").status_code == 422
    assert api.post("/retrieve/explain", json={"query": "  ", "document_id": "d"}).status_code == 400
