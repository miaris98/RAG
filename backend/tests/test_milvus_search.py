"""The dense search runs in Milvus, with the access rights in the query. The memory helps out if Milvus cannot.

It uses the stand-in from test_stored_copy.py. docs/BASELINE.md describes the check with a real Milvus.
"""

import pytest
from pymilvus import DataType
from test_stored_copy import FakeMilvus, add, milvus, restart, titles  # noqa: F401
from test_web_ui_experiments import ui  # noqa: F401

from app.data.erasure import erase_document
from app.retrieval import hybrid, milvus_copy
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.hybrid import retrieval_engine

KEY = "Where is the spare key?"


def search(question=KEY, roles=("public",), tenant="default", **options):
    options = {"mode": "dense", "top_k": 3, "user_roles": list(roles), "tenant_id": tenant, **options}
    found = retrieval_engine.retrieve([question], **options)
    return [chunk.title for chunk in found], retrieval_engine.get_last_funnel().get("dense_search_in")


@pytest.fixture
def library(milvus):  # noqa: F811
    add("The spare key is under the blue flower pot.", "Key")
    add("Plants need water twice a week.", "Plants")
    return milvus


def test_milvus_does_the_search(library, monkeypatch):
    def forbidden(*vectors):
        raise AssertionError("the vectors in memory were compared")

    monkeypatch.setattr(retrieval_engine, "_similar_in_memory", forbidden)
    found, where = search()
    assert found[0] == "Key" and where == "milvus" and len(library.searches) == 1


def test_the_web_ui_shows_where_the_dense_search_ran(library, ui):  # noqa: F811
    for library.up, where in ((True, "milvus"), (False, "memory")):
        search()
        shown = ui.format_pipeline_trace_markdown({"retrieval_funnel": retrieval_engine.get_last_funnel()}, [])
        assert f"Dense ({where})/BM25/Graph: 2/" in shown
    assert "Dense/BM25/Graph: 0/" in ui.format_pipeline_trace_markdown({"retrieval_funnel": {"top": 1}}, [])


def test_all_versions_of_a_question_go_in_one_request(library):
    retrieval_engine.retrieve([KEY, "spare key place", "flower pot"], mode="dense", user_roles=["public"])
    assert [len(found) for found in library.searches] == [3]


def test_milvus_and_the_memory_find_the_same(library):
    for number in range(20):
        add(f"Fact number {number} is about topic {number * 7}.", f"Fact {number}")
    for question in (KEY, "What is fact number 7?", "How often do plants need water?"):
        in_milvus = search(question)
        library.up = False
        assert search(question) == (in_milvus[0], "memory") and in_milvus[1] == "milvus"
        library.up = True


def test_forbidden_passages_cannot_crowd_out_the_allowed_one(library, monkeypatch):
    """The 10 best passages are all secret. If the rights were checked after the search, nothing would be left."""
    for number in range(15):
        add(f"Where is the spare key? Copy {number}.", f"Secret {number}", access_roles=["admin"])
        add(f"Where is the spare key? Copy {number} of the other company.", f"Foreign {number}", tenant_id="other")
    found, where = search()
    assert found[0] == "Key" and where == "milvus"
    allowed = {row["id"] for row in library.rows.values() if row["title"] in ("Key", "Plants")}
    assert {hit["id"] for hits in library.searches[-1] for hit in hits} == allowed, "Milvus itself left the others out"


def test_a_passage_with_several_roles_is_found_by_each_of_them(library):
    add("The spare key of the lab is in the drawer.", "Lab", access_roles=["Engineering", "compliance"])
    assert "Lab" in search(roles=["engineering"])[0]
    assert "Lab" in search(roles=["Compliance", "public"])[0]
    assert "Lab" not in search(roles=["public"])[0]
    assert search(roles=["nobody"])[0] == []


def test_a_tenant_name_cannot_change_the_filter(library):
    add("The spare key of the others is in the safe.", "Foreign", tenant_id='x" or tenant_id != "')
    assert "Foreign" not in search()[0]
    assert search(tenant='x" or tenant_id != "') == (["Foreign"], "milvus")


def test_what_milvus_should_not_return_is_dropped(library, monkeypatch):
    """A second check, in case the filter or the copy is wrong. Then the memory answers."""
    secret = add("The spare key of the boss is in the car.", "Secret", access_roles=["admin"])
    row = next(row for row in library.rows.values() if row["doc_id"] == secret)
    answer = [[{"id": row["id"], "distance": 0.99}, {"id": "chk_unknown", "distance": 0.98}]]
    monkeypatch.setattr(FakeMilvus, "search", lambda self, *args, **options: answer)
    found, where = search()
    assert sorted(found) == ["Key", "Plants"] and where == "memory"


def test_if_the_index_misses_passages_milvus_looks_at_all_of_them(library):
    """Seen in the real Milvus 2.3: with its usual index and few allowed passages, it often returned none at all."""
    library.lost = 2
    found, where = search()
    assert found[0] == "Key" and where == "milvus"
    assert [len(hits) for [hits] in library.searches] == [0, 2]


@pytest.mark.parametrize("index", ["AUTOINDEX", "IVF_FLAT"])
def test_an_older_collection_gets_the_better_index_and_keeps_its_passages(library, monkeypatch, index):
    library.index, library.metric = index, "COSINE"
    before = dict(library.rows)
    restart(monkeypatch, library)
    assert search()[1] == "milvus"
    assert (library.index, library.metric, library.loaded, library.rows) == ("IVF_FLAT", "IP", True, before)


def test_a_collection_that_could_never_hold_our_passages_is_replaced(library, monkeypatch):
    """The first version of the app made it with numbers as ids, so Milvus refused every passage."""
    library.rows, library.id_type = {}, DataType.INT64
    restart(monkeypatch, library)
    add("The spare key is under the blue flower pot.", "Key")
    assert search() == (["Key"], "milvus")


def test_a_collection_of_somebody_else_is_left_alone(library, monkeypatch, capsys):
    library.id_type = DataType.INT64
    before = dict(library.rows)
    restart(monkeypatch, library)
    add("The spare key is under the blue flower pot.", "Key")
    assert search() == (["Key"], "memory") and library.rows == before
    assert "MILVUS_COLLECTION" in capsys.readouterr().err


def test_a_model_with_long_vectors_finds_the_same(library, monkeypatch):
    """Milvus multiplies the vectors. Without the same length for all, the longest would win."""
    model = type(ModelRegistry.get_embeddings())
    original = model.embed_documents

    def longer(self, texts):
        factors = [100 if "living room" in text else 1 for text in texts]
        return [[factor * value for value in vector] for factor, vector in zip(factors, original(self, texts))]

    monkeypatch.setattr(model, "embed_documents", longer)
    add("Plants in the living room need a lot of water, light, air and love in every week of the year.", "Room")
    in_milvus, where = search()
    assert in_milvus[0] == "Key" and "Room" in in_milvus and where == "milvus"
    library.up = False
    assert search() == (in_milvus, "memory")


def test_a_change_of_the_index_that_stopped_half_way_is_finished(library, monkeypatch):
    library.index, library.loaded = None, False
    restart(monkeypatch, library)
    assert search()[1] == "milvus" and library.loaded


# --- the memory helps out ---


def test_if_the_search_in_milvus_fails_the_memory_answers(library, monkeypatch, capsys):
    monkeypatch.setattr(milvus_copy, "RETRY_S", 60.0)
    asked = []
    monkeypatch.setattr(FakeMilvus, "search", lambda self, *args, **options: asked.append(1) or 1 / 0)
    for _ in range(3):
        found, where = search()
        assert found[0] == "Key" and where == "memory"
    assert len(asked) == 1, "a sick Milvus must not slow down every question"
    assert "division by zero" in capsys.readouterr().err


def test_a_hanging_milvus_is_left_alone_for_a_while(library, monkeypatch):
    """Otherwise each new document and each erasure would wait for it again, and the whole API with them."""
    calls = []
    monkeypatch.setattr(FakeMilvus, "has_collection", lambda self, name, timeout: calls.append(timeout) or 1 / 0)
    monkeypatch.setattr(milvus_copy, "RETRY_S", 60.0)
    erased = add("The third spare key is in the car.", "Car")
    assert search()[1] == "memory"
    assert erase_document(erased)["stored_copy"] == "waiting for Milvus"
    add("The fourth spare key is in the garage.", "Garage")
    assert len(calls) == 1 and calls[0] <= 2


def test_the_search_returns_to_milvus(library):
    library.up = False
    assert search()[1] == "memory"
    library.up = True
    assert search()[1] == "milvus"


def test_a_document_that_milvus_missed_is_stored_later(library, monkeypatch):
    library.up = False
    add("The second spare key is with the neighbour.", "Neighbour")
    assert "Neighbour" in search()[0]
    assert len(library.rows) == 2
    library.up = True
    found, where = search()
    assert "Neighbour" in found and where == "milvus" and len(library.rows) == 3
    restart(monkeypatch, library)
    assert "Neighbour" in titles()


def test_a_missed_document_that_was_erased_is_not_stored_later(library):
    library.up = False
    erase_document(add("The second spare key is with the neighbour.", "Neighbour"))
    library.up = True
    assert "Neighbour" not in search()[0] and len(library.rows) == 2


def test_an_erased_document_is_never_found_while_milvus_still_has_it(library):
    erased = next(doc["doc_id"] for doc in retrieval_engine.list_documents() if doc["title"] == "Key")
    library.up = False
    erase_document(erased)
    library.up = True
    library_delete, FakeMilvus.delete = FakeMilvus.delete, lambda *args, **options: 1 / 0
    try:
        assert search() == (["Plants"], "milvus")
    finally:
        FakeMilvus.delete = library_delete
    assert search() == (["Plants"], "milvus")


def test_a_search_in_one_group_of_similar_passages_uses_the_memory(library):
    """Milvus does not know the semantic id."""
    chunk = next(iter(retrieval_engine._chunks_by_id.values()))
    assert search(semantic_id_prefix=chunk.semantic_id)[1] == "memory"


# --- after a restart ---


def count_embedded(monkeypatch):
    model, texts = type(ModelRegistry.get_embeddings()), []
    original = model.embed_documents
    monkeypatch.setattr(model, "embed_documents", lambda self, batch: texts.extend(batch) or original(self, batch))
    return texts


def test_a_restart_uses_the_stored_vectors(library, monkeypatch):
    """They were calculated again for every passage, which takes long and lost the late chunking."""
    for number in range(20):
        add(f"Fact number {number} is about topic {number * 7}.", f"Fact {number}")
    before = {key: vector.tolist() for key, vector in retrieval_engine._dense_vectors.items()}
    restart(monkeypatch, library)
    texts = count_embedded(monkeypatch)
    assert len(titles()) == 22 and len(texts) <= milvus_copy.SAMPLE
    assert {key: vector.tolist() for key, vector in retrieval_engine._dense_vectors.items()} == before


def test_vectors_of_another_model_are_replaced(library, monkeypatch):
    """The same numbers mean something else to another model, so the search would find nonsense."""
    right = {key: row["vector"] for key, row in library.rows.items()}
    for row in library.rows.values():
        row["vector"] = row["vector"][::-1]
    restart(monkeypatch, library)
    found, where = search()
    assert found[0] == "Key" and where == "milvus"
    assert {key: row["vector"] for key, row in library.rows.items()} == right


def test_a_model_with_another_vector_length_searches_in_memory(library, monkeypatch, capsys):
    for row in library.rows.values():
        row["vector"] = row["vector"][:100]
    restart(monkeypatch, library)
    assert search()[0][0] == "Key" and search()[1] == "memory"
    assert "another embedding model" in capsys.readouterr().err
    assert all(len(row["vector"]) == 100 for row in library.rows.values()), "nothing is deleted without a question"


# --- passages that Milvus cannot hold ---


@pytest.mark.parametrize("odd", [{"title": "Key " * 400}, {"access_roles": ["public", "staff,admin"]}])
def test_one_odd_document_is_searched_in_memory_and_the_others_in_milvus(library, monkeypatch, capsys, odd):
    """A title may be too long for Milvus. And a role with a comma would come back as two roles after a restart."""
    where_is = "Where is the third key? The third key is in the garage."
    add(where_is, **{"title": "Third", **odd})
    assert len(library.rows) == 2 and "Milvus cannot hold" in capsys.readouterr().err
    found, where = search("Where is the third key?")
    assert odd.get("title", "Third") in found and where == "milvus"
    assert len(library.searches[-1][0]) == 2, "the others were still searched in Milvus"
    restart(monkeypatch, library)
    assert titles() == ["Key", "Plants"]
