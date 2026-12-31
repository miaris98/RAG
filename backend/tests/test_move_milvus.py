"""Milvus 3 cannot open the files of 2.3, so a script copies the passages with their vectors from one server to the other."""

import sys
from pathlib import Path

import pytest
from test_stored_copy import FakeMilvus

from app.retrieval.milvus_copy import FIELDS, FOR_SEARCHES, READERS, SHORT

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from move_milvus import Server, move  # noqa: E402


OLD_FIELDS = [name for name in FIELDS if name not in (*FOR_SEARCHES, READERS)]  # Milvus 2.3 has no keyword search


def passage(number, **changes):
    row = {name: f"{name} {number}" for name in OLD_FIELDS}
    return {**row, "id": f"chk_{number}", "vector": [0.6, 0.8], "metadata": '{"version": 2}', "access_roles": "law,staff", **changes}


@pytest.fixture
def servers(monkeypatch):
    fakes = {"old": FakeMilvus(OLD_FIELDS), "new": FakeMilvus()}
    monkeypatch.setattr(Server, "_reachable", lambda self: fakes[self.address].up)
    monkeypatch.setattr(Server, "_client", lambda self: fakes[self.address])
    monkeypatch.setattr(Server, "_create", lambda self, client, dimension: client.create())
    fakes["old"].create()
    for number in range(1200):
        fakes["old"].rows[f"chk_{number}"] = passage(number)
    return fakes


def test_every_passage_arrives_with_its_vector_and_its_rights(servers):
    before = {key: dict(row) for key, row in servers["old"].rows.items()}
    assert move("old", "new") == 1200
    assert before == servers["old"].rows, "the old server keeps everything"
    assert {key: {name: row[name] for name in OLD_FIELDS} for key, row in servers["new"].rows.items()} == before
    assert servers["new"].rows["chk_7"]["access_roles"] == "law,staff" and "title" in SHORT


def test_the_move_adds_what_the_search_without_a_memory_needs(servers):
    row = servers["old"].rows["chk_7"]
    row.update(content="See ERR_LEDGER_9042 in the manual.", access_roles=" Law,staff", metadata='{"external_id": "page-7"}')
    move("old", "new")
    moved = servers["new"].rows["chk_7"]
    assert moved["words"] == "see err_ledger_9042 manual" and moved["readers"] == ["law", "staff"]
    assert moved["external_id"] == "page-7" and moved["shard_id"].startswith("shard_") and moved["semantic_id"].startswith("sem.")


def test_a_server_that_holds_documents_already_is_left_alone(servers):
    """The app was started first. Its open erasures are crossed out by then, so erased documents could come back."""
    servers["new"].create()
    servers["new"].rows["chk_x"] = passage("x")
    with pytest.raises(SystemExit, match="already holds"):
        move("old", "new")
    assert list(servers["new"].rows) == ["chk_x"]


@pytest.mark.parametrize("down", ["old", "new"])
def test_a_server_that_does_not_answer_ends_the_move(servers, down):
    servers[down].up = False
    with pytest.raises(SystemExit, match="does not answer"):
        move("old", "new")


def test_a_move_that_lost_something_says_so(servers, monkeypatch):
    keep = servers["new"].upsert
    monkeypatch.setattr(servers["new"], "upsert", lambda name, data, timeout: keep(name, data=data[1:], timeout=timeout))
    with pytest.raises(SystemExit, match="1,197 of 1,200"):
        move("old", "new")


def test_an_open_erasure_is_done_after_the_move(servers, monkeypatch, tmp_path):
    """The note about it belongs to the app. The move must neither use it nor cross it out."""
    from app.retrieval.milvus_copy import MilvusCopy

    notes = str(tmp_path / "erasures.sqlite")
    MilvusCopy(notes)._note("doc_id 5")
    move("old", "new")
    app = MilvusCopy(notes)
    monkeypatch.setattr(MilvusCopy, "_reachable", staticmethod(lambda: True))
    monkeypatch.setattr(MilvusCopy, "_client", lambda self: servers["new"])
    assert len(app.catch_up()) == 1199 and "chk_5" not in servers["new"].rows
