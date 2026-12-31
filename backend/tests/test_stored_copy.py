"""Milvus holds a copy of the index. An erased document must disappear there too, and must not come back.

The stand-in for Milvus follows the parts of its client that the app uses. docs/BASELINE.md describes the check
with a real Milvus.
"""

import json
import re
from operator import mul

import pytest
from api_client import signed_client
from pymilvus import DataType

import main
from app.config import settings
from app.data.erasure import erase_document
from app.guardrails.audit import audit_logger
from app.ingestion.pipeline import ingestion_pipeline
from app.models import CDCEventRequest, DocumentInput
from app.retrieval import milvus_copy
from app.retrieval.hybrid import PurePythonBM25Okapi, cosine_similarity, retrieval_engine
from app.retrieval.milvus_copy import MilvusCopy


def matches(condition, row):
    """The few forms of conditions that the app uses. Everything else is an error, as in Milvus."""
    result, read = True, json.JSONDecoder().raw_decode
    while condition:
        if call := re.match(r"array_contains_any\((\w+), ", condition):
            values, end = read(condition, call.end())
            assert values and condition[end] == ")" and isinstance(row[call[1]], list)
            result, condition = result and bool(set(values) & set(row[call[1]])), condition[end + 1 :]
        else:
            part = re.match(r"(\w+) (==|in|not in|like) ", condition)
            value, end = read(condition, part.end())
            held, condition = row[part[1]], condition[end:]
            if part[2] == "like":  # a backslash takes the special meaning from the next letter
                pieces = re.findall(r"\\.|.", value, re.DOTALL)
                pattern = "".join({"%": ".*", "_": "."}.get(piece, re.escape(piece[-1])) for piece in pieces)
                result = result and bool(re.fullmatch(pattern, held, re.DOTALL))
            else:
                assert (part[2] == "==") == isinstance(value, str) and isinstance(held, str)
                result = result and {"==": held == value, "in": held in value, "not in": held not in value}[part[2]]
        if condition:
            assert condition.startswith(" and "), condition
            condition = condition[5:]
    return result


class FakeMilvus:
    def __init__(self, fields=milvus_copy.FIELDS):
        self.up, self.fields, self.rows = True, fields, None
        self.searches, self.word_searches, self.lost = [], [], 0
        self.index, self.metric, self.loaded, self.id_type = "IVF_FLAT", "IP", True, DataType.VARCHAR

    def create(self):
        self.rows, self.id_type = {}, DataType.VARCHAR

    def has_collection(self, name, timeout):
        """No call may leave the timeout out: the client then waits for hours if Milvus hangs."""
        return self.rows is not None and not name.endswith(milvus_copy.IN_USE)

    def list_collections(self, timeout):
        return [] if self.rows is None else [settings.milvus_collection]

    def drop_alias(self, alias, timeout):
        pass  # Milvus 2.3 does not complain if there is none

    def describe_collection(self, name, timeout):
        return {"fields": [{"name": field, "type": self.id_type} for field in self.fields]}

    def drop_collection(self, name, timeout):
        self.rows = None

    def upsert(self, collection_name, data, timeout):
        for row in data:
            assert self.id_type == DataType.VARCHAR, "Milvus refuses a text where it expects a number"
            assert set(row) == set(self.fields), "Milvus refuses unknown and missing fields"
            self.rows[row["id"]] = dict(row)

    def query(self, collection_name, filter, output_fields, consistency_level, timeout, limit=None, group_by_fields=None):
        assert consistency_level == "Strong" and self.rows is not None and self.loaded
        found = [row for row in self.rows.values() if matches(filter, row)][:limit]
        if group_by_fields:
            assert output_fields == [*group_by_fields, "count(*)", "min(id)"] and "readers" not in group_by_fields
            groups = {}
            for row in found:
                groups.setdefault(tuple(row[name] for name in group_by_fields), []).append(row["id"])
            return [
                {**dict(zip(group_by_fields, key)), "count(*)": len(ids), "min(id)": min(ids)} for key, ids in groups.items()
            ]
        if output_fields == ["count(*)"]:
            return [{"count(*)": len(found)}]
        assert filter or limit, "Milvus wants a condition or a limit"
        return [{name: row[name] for name in {"id", *output_fields}} for row in found]

    def list_indexes(self, collection_name, timeout):
        return [self.index] if self.index else []

    def describe_index(self, collection_name, index_name, timeout):
        return {"index_type": self.index, "metric_type": self.metric, "field_name": "vector"}

    def drop_index(self, collection_name, index_name, timeout):
        assert not self.loaded, "Milvus refuses this while the collection is in use"
        self.index = None

    def create_index(self, collection_name, index_params, timeout):
        [index] = [index.to_dict() for index in index_params]
        self.index, self.metric = index["index_type"], index["metric_type"]

    def release_collection(self, collection_name, timeout):
        self.loaded = False

    def load_collection(self, collection_name, timeout):
        self.loaded = self.index is not None

    def search(self, collection_name, data, filter, limit, timeout, output_fields=(), anns_field="", **options):
        """Like Milvus it returns nothing that the filter excludes.

        An index looks at a part of the vectors only, so it can miss some (`lost`). With all groups it misses nothing.
        """
        assert options["consistency_level"] == "Strong", "otherwise it may miss what another program has just written"
        assert self.rows is not None and self.loaded
        assert anns_field, "with vectors and words in one collection, Milvus 3 wants to know which of them to search"
        allowed, found = [row for row in self.rows.values() if matches(filter, row)], []
        if anns_field == "word_weights":
            """Every passage counts for how rare a word is, also those that the filter excludes."""
            assert options["search_params"] == {"metric_type": "BM25"} and all(data)
            order = list(self.rows)
            words = PurePythonBM25Okapi([row["words"].split() for row in self.rows.values()])
            for text in data:
                scores = dict(zip(order, words.get_scores(text.split())))
                hits = [(row, scores[row["id"]]) for row in allowed if scores[row["id"]] > 0]
                found.append(sorted(hits, key=lambda hit: -hit[1])[:limit])
        else:
            assert options["search_params"]["metric_type"] == self.metric, "Milvus refuses another metric"
            thorough = options["search_params"]["params"]["nprobe"] == milvus_copy.GROUPS
            for vector in data:
                assert all(len(row["vector"]) == len(vector) for row in allowed), "Milvus refuses another dimension"
                hits = [(row, sum(map(mul, vector, row["vector"]))) for row in allowed]
                found.append(sorted(hits, key=lambda hit: -hit[1])[0 if thorough else self.lost :][:limit])
        found = [
            [{"id": row["id"], "distance": score, "entity": {name: row[name] for name in output_fields}} for row, score in hits]
            for hits in found
        ]
        (self.word_searches if anns_field == "word_weights" else self.searches).append(found)
        return found

    def delete(self, collection_name, ids, timeout):
        """Milvus 2.3 deletes only by primary key, so it takes no filter here."""
        for key in ids:
            del self.rows[key]

    def query_iterator(self, collection_name, batch_size, output_fields, timeout, **options):
        assert options["consistency_level"] == "Strong", "otherwise Milvus may still show what was just erased"
        assert (self.index, self.metric) != ("IVF_FLAT", "COSINE"), "Milvus 2.3 does not return these vectors"
        rows = [{name: row[name] for name in output_fields} for row in self.rows.values()]
        parts = [rows[start : start + batch_size] for start in range(0, len(rows), batch_size)] + [[]]

        class Parts:
            def next(self):
                return parts.pop(0)

            def close(self):
                pass

        return Parts()

    def close(self):
        pass


@pytest.fixture
def milvus(monkeypatch, tmp_path):
    fake = FakeMilvus()
    monkeypatch.setattr(MilvusCopy, "_reachable", staticmethod(lambda: fake.up))
    monkeypatch.setattr(MilvusCopy, "_client", lambda self: fake)
    monkeypatch.setattr(MilvusCopy, "_create", lambda self, client, dimension: fake.create())
    monkeypatch.setattr(milvus_copy, "RETRY_S", 0.0)
    fake.notes = tmp_path / "erasures.sqlite"
    restart(monkeypatch, fake)
    yield fake
    retrieval_engine.clear()


def restart(monkeypatch, fake):
    """The memory is empty. Only Milvus and the notes on the disk are still there."""
    retrieval_engine.clear()
    monkeypatch.setattr(retrieval_engine, "_stored", MilvusCopy(str(fake.notes)))


def add(content, title="Memo", **options):
    return ingestion_pipeline.ingest(DocumentInput(content=content, title=title, **options))["doc_id"]


def titles():
    return sorted(doc["title"] for doc in retrieval_engine.list_documents())


def test_an_erased_document_does_not_come_back_after_a_restart(milvus, monkeypatch):
    kept, erased = add("Plants need water.", "Plants"), add("Anna lives in Lisbon.", "Anna")
    restart(monkeypatch, milvus)
    assert titles() == ["Anna", "Plants"], "the copy must survive a restart, or this test proves nothing"
    assert erase_document(erased)["stored_copy"] == "erased"
    assert {row["doc_id"] for row in milvus.rows.values()} == {kept}
    restart(monkeypatch, milvus)
    assert titles() == ["Plants"]


def test_a_document_is_erased_before_anybody_searched(milvus, monkeypatch):
    """The copy was only loaded by the first search. Until then, a document looked as if it did not exist."""
    erased = add("Anna lives in Lisbon.", "Anna")
    restart(monkeypatch, milvus)
    answer = signed_client(main.app).delete(f"/documents/{erased}")
    assert answer.status_code == 200 and answer.json()["stored_copy"] == "erased"
    assert milvus.rows == {}


def test_a_new_document_does_not_hide_the_stored_ones(milvus, monkeypatch):
    add("Anna lives in Lisbon.", "Anna")
    restart(monkeypatch, milvus)
    add("Plants need water.", "Plants")
    assert titles() == ["Anna", "Plants"]


def test_all_passages_come_back_after_a_restart(milvus, monkeypatch):
    """Only 100 came back, so the others stayed in Milvus where nobody could see or erase them."""
    monkeypatch.setattr(milvus_copy, "BATCH", 10)
    for number in range(25):
        add(f"Fact number {number} is about topic {number * 7}.", f"Fact {number}")
    add("The spare key is under the blue flower pot.", "Key")
    before = retrieval_engine.stats()["total_chunks"]
    restart(monkeypatch, milvus)
    assert len(titles()) == 26 and retrieval_engine.stats()["total_chunks"] == before
    found = retrieval_engine.retrieve(["Where is the spare key?"], top_k=3, user_roles=["public"])
    assert found[0].title == "Key"


def test_an_erasure_while_milvus_is_down_is_done_later(milvus, monkeypatch):
    erased = add("Anna lives in Lisbon.", "Anna")
    milvus.up = False
    assert erase_document(erased)["stored_copy"] == "waiting for Milvus"
    assert milvus.rows, "Milvus still has it"
    restart(monkeypatch, milvus)  # the note must survive this
    milvus.up = True
    assert titles() == [] and milvus.rows == {}
    event = audit_logger.get_logs(limit=1)["events"][0]
    assert event["event_type"] == "gdpr_erasure_finished_in_milvus" and event["doc_ids"] == [erased]


def test_an_error_of_milvus_does_not_lose_the_erasure(milvus, monkeypatch):
    erased = add("Anna lives in Lisbon.", "Anna")
    monkeypatch.setattr(FakeMilvus, "delete", lambda *args, **options: 1 / 0)
    assert erase_document(erased)["stored_copy"] == "waiting for Milvus"
    monkeypatch.undo()
    monkeypatch.setattr(MilvusCopy, "_reachable", staticmethod(lambda: True))
    monkeypatch.setattr(MilvusCopy, "_client", lambda self: milvus)
    monkeypatch.setattr(milvus_copy, "RETRY_S", 0.0)
    restart(monkeypatch, milvus)
    assert titles() == [] and milvus.rows == {}


def test_a_stuck_erasure_hides_only_its_own_document(milvus, monkeypatch):
    add("Plants need water.", "Plants")
    erased = add("Anna lives in Lisbon.", "Anna")
    monkeypatch.setattr(FakeMilvus, "delete", lambda *args, **options: 1 / 0)
    erase_document(erased)
    restart(monkeypatch, milvus)
    assert titles() == ["Plants"]


def test_a_document_may_be_added_again_after_its_erasure(milvus, monkeypatch):
    first = add("Anna lives in Lisbon.", "Anna")
    milvus.up = False
    erase_document(first)
    milvus.up = True
    assert add("Anna lives in Lisbon.", "Anna") == first
    restart(monkeypatch, milvus)
    assert titles() == ["Anna"]


def test_a_document_id_cannot_erase_others(milvus):
    add("Plants need water.", "Plants")
    erase_document('x" or doc_id != "')
    assert len(milvus.rows) == 1


def test_a_change_event_finds_the_old_version_after_a_restart(milvus, monkeypatch):
    page = {"external_id": "page-1", "title": "Page"}
    ingestion_pipeline.process_cdc_event(CDCEventRequest(**page, content="The old price is 10 euros."))
    restart(monkeypatch, milvus)
    ingestion_pipeline.process_cdc_event(CDCEventRequest(**page, content="The new price is 12 euros."))
    stored = json.dumps([row["content"] for row in milvus.rows.values()])
    assert "12 euros" in stored and "10 euros" not in stored


def test_an_older_collection_without_the_new_field_still_works(milvus, monkeypatch):
    milvus.fields = [field for field in milvus_copy.FIELDS if field != "metadata"]
    erased = add("Anna lives in Lisbon.", "Anna")
    restart(monkeypatch, milvus)
    assert titles() == ["Anna"]
    erase_document(erased)
    assert milvus.rows == {}


def test_clearing_the_corpus_also_clears_milvus(milvus, monkeypatch):
    add("Anna lives in Lisbon.", "Anna")
    assert signed_client(main.app).delete("/corpus").json()["stored_copy"] == "erased"
    restart(monkeypatch, milvus)
    assert titles() == []


def test_a_test_or_an_evaluation_never_clears_milvus(milvus):
    """They call clear() for a clean start. It must not touch what somebody stored."""
    add("Anna lives in Lisbon.", "Anna")
    retrieval_engine.clear()
    assert milvus.rows


def test_a_read_only_disk_does_not_stop_the_search(milvus, monkeypatch, tmp_path):
    monkeypatch.setattr(retrieval_engine, "_stored", MilvusCopy(str(tmp_path / "no such folder" / "x.sqlite")))
    assert add("Anna lives in Lisbon.", "Anna") and titles() == ["Anna"]


def test_the_notes_hold_no_texts(milvus):
    erased = add("Anna lives in Lisbon.", "Anna")
    milvus.up = False
    erase_document(erased)
    assert b"Lisbon" not in milvus.notes.read_bytes() and erased.encode() in milvus.notes.read_bytes()


def test_without_milvus_the_app_does_not_ask_for_it_all_the_time(milvus, monkeypatch):
    asked = []
    monkeypatch.setattr(MilvusCopy, "_reachable", staticmethod(lambda: bool(asked.append(1))))
    monkeypatch.setattr(milvus_copy, "RETRY_S", 60.0)
    restart(monkeypatch, milvus)
    for _ in range(5):
        titles()
    assert len(asked) == 1
