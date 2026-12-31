"""Milvus does the dense search, with the access rights in the query, and keeps the passages after a restart.

The memory holds the same passages for the keyword search and the entity graph. It also does the dense search
whenever Milvus cannot: if it is down, or still has to erase everything. With PASSAGES_IN=milvus nothing is in the
memory, and shared.py also uses the fields for the keywords and the readers. They are always stored, so that somebody
can change this setting without adding the documents again.

An erased document must disappear here too, even if Milvus is down at that moment. So every erasure is first noted
in a small local file, and crossed out when Milvus has done it. The notes hold ids and no texts.
"""

from __future__ import annotations

import json
import math
import re
import socket
import sqlite3
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from app.config import settings
from app.models import ChunkRecord
from app.retrieval.entity_graph import extract_entities
from app.retrieval.reranker import tokenize_content_words
from app.retrieval.semantic_ids import compute_semantic_id, compute_shard_id
from app.shared_state import OutOfReach, StateDown

RETRY_S = 15.0  # so long the app does not ask a Milvus that did not answer
# Every call needs one of these. Without it, the client waits for hours if Milvus hangs.
SEARCH_TIMEOUT_S = 2.0
TIMEOUT_S = 10.0
BATCH = 500
# The index sorts the vectors into groups, and a search looks at the nearest ones. The index that Milvus would choose
# by itself (HNSW) misses many passages, or all, if the caller may read only a few. docs/BASELINE.md has the numbers.
INDEX, GROUPS, SEARCHED_GROUPS = "IVF_FLAT", 1024, 256
# The product of two vectors of length 1 is their cosine similarity. With the metric COSINE, Milvus 2.3 does not return
# the stored vectors once the index is ready, so the app would find no documents after a restart.
METRIC = "IP"
SAMPLE = 20  # so many stored vectors are compared with the embedding model after a start
EVERYTHING = "*"
# After a move to another embedding model, this second name shows which collection is in use. See model_move.py
IN_USE = "__in_use"
SHORT, LONG = ("title", "source", "section", "access_roles"), ("content", "parent_content", "metadata")
FOR_SEARCHES = ("semantic_id", "shard_id", "external_id", "words")  # made from the others, and never read back
LENGTHS = {
    **dict.fromkeys(("doc_id", "parent_id", "tenant_id"), 256),
    **dict.fromkeys(SHORT, 1024),
    **dict.fromkeys(LONG, 65535),
    **dict(zip(FOR_SEARCHES, (256, 512, 65535, 65535))),
}
READERS, WORDS = "readers", "word_weights"  # the roles as a list, and what Milvus makes from `words`
FIELDS = ("id", "vector", *LENGTHS, READERS)
BM25 = {"bm25_k1": 1.5, "bm25_b": 0.75}  # as in hybrid.py

Stored = Tuple[ChunkRecord, List[float]]


def stored_roles(chunk: ChunkRecord) -> str:
    return ",".join(chunk.access_roles)


def clean_roles(roles: Iterable[str]) -> Set[str]:
    return {role.strip().lower() for role in roles if role and role.strip()}


def chunk_of(row: Dict[str, Any], number: int = 0) -> ChunkRecord:
    return ChunkRecord(
        **{name: row[name] for name in ("doc_id", "parent_id", "tenant_id", "title", "source", "section")},
        chunk_id=row["id"],
        access_roles=[role for role in row["access_roles"].split(",") if role],
        content=row["content"],
        parent_content=row["parent_content"],
        chunk_index=number,
        token_estimate=max(1, len(row["content"].split())),
        metadata=json.loads(row.get("metadata") or "{}"),
    )


def of_length_one(vector: List[float]) -> List[float]:
    length = math.sqrt(sum(value * value for value in vector))
    return vector if length == 0 or abs(length - 1) < 1e-6 else [value / length for value in vector]


class StoreDown(OutOfReach):
    """Only with PASSAGES_IN=milvus. Otherwise the memory helps out."""

    def __init__(self) -> None:
        super().__init__("Milvus holds the documents and does not answer. Try again in a moment.")


class MilvusCopy:
    def __init__(self, notes_path: Optional[str] = None, model: str = ""):
        self.model = model  # empty: the one of the settings
        self.collection = self._name_for(model)
        self._moved = False
        self.connected = False
        self._notes_path = notes_path or settings.erasures_db
        self._notes: Optional[sqlite3.Connection] = None
        self._notes_lock = threading.Lock()  # one connection for all threads, so only one may use it at a time
        self._lock = threading.RLock()
        self._connection: Any = None
        self._loaded = False
        self._holds_documents: Optional[bool] = None  # as noted on the disk. None: not read yet
        self._usable = True  # False if the stored vectors come from a model with another vector length
        self._waiting: Dict[str, Stored] = {}  # added while Milvus was down
        self._too_odd: Dict[str, str] = {}  # passages that Milvus cannot hold, and their documents
        self._next_try = 0.0

    # --- the connection ---

    @staticmethod
    def _reachable() -> bool:
        try:
            with socket.create_connection((settings.milvus_host, int(settings.milvus_port)), timeout=0.25):
                return True
        except OSError:
            return False

    def _client(self) -> Any:
        from pymilvus import MilvusClient

        return MilvusClient(uri=f"http://{settings.milvus_host}:{settings.milvus_port}", timeout=TIMEOUT_S)

    def _create(self, client: Any, dimension: int) -> None:
        """Our chunk ids are texts, so the schema must say so. The short form of create_collection expects numbers."""
        from pymilvus import DataType, Function, FunctionType

        schema = client.create_schema(auto_id=False, enable_dynamic_field=False, description=self.model)
        schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=256)
        schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=dimension)
        for name, length in LENGTHS.items():
            # Our own code cuts the text into words, and Milvus only splits at the spaces. So ERR_LEDGER_9042 stays whole
            split = {"enable_analyzer": True, "analyzer_params": {"tokenizer": "whitespace"}} if name == "words" else {}
            schema.add_field(field_name=name, datatype=DataType.VARCHAR, max_length=length, **split)
        # `access_roles` holds at most 1024 letters, so there cannot be more or longer ones
        texts = {"element_type": DataType.VARCHAR, "max_length": 1024, "max_capacity": 512}
        schema.add_field(field_name=READERS, datatype=DataType.ARRAY, **texts)
        schema.add_field(field_name=WORDS, datatype=DataType.SPARSE_FLOAT_VECTOR)
        count = {"function_type": FunctionType.BM25, "input_field_names": ["words"], "output_field_names": [WORDS]}
        schema.add_function(Function(name="bm25", **count))
        client.create_collection(
            collection_name=self.collection,
            schema=schema,
            index_params=self._index_params(words=True),
            timeout=3 * TIMEOUT_S,
        )
        if self._moved:  # somebody has erased everything, and the second name with it
            self._point_here(client)

    # --- a move to another embedding model ---

    @staticmethod
    def _name_for(model: str) -> str:
        base = settings.milvus_collection
        return f"{base}__{re.sub(r'[^A-Za-z0-9]+', '_', model)}" if model else base

    def for_model(self, model: str) -> "MilvusCopy":
        """A place for the vectors of another model. It is empty, or a move that a restart ended has left some there."""
        other = MilvusCopy(self._notes_path, model)
        other._loaded = self._loaded  # False without Milvus. Then a move only happens in the memory
        return other

    def model_in_use(self) -> str:
        """The model of the last move. Empty if there was none, or if Milvus does not answer."""

        def look(client: Any) -> str:
            name = settings.milvus_collection + IN_USE
            self.collection, self.model = settings.milvus_collection, ""  # a move without Milvus does not count here
            if client.has_collection(name, timeout=TIMEOUT_S):
                facts = client.describe_collection(name, timeout=TIMEOUT_S)  # Milvus 2.3 has no describe_alias
                self.collection, self.model, self._moved = facts["collection_name"], facts["description"], True
            return self.model

        return self._use(look) or ""

    def use_this(self) -> bool:
        """After a restart, the app takes this collection. False if Milvus lacks a passage or does not answer."""
        with self._lock:
            return self._settled and self._use(lambda client: self._point_here(client) or True) is True

    def _point_here(self, client: Any) -> None:
        name = settings.milvus_collection + IN_USE
        change = client.alter_alias if client.has_collection(name, timeout=TIMEOUT_S) else client.create_alias
        change(self.collection, name, timeout=TIMEOUT_S)
        self._moved = True

    def drop(self) -> bool:
        """Deletes the vectors of a model that nobody uses any more. False if Milvus does not answer."""

        def delete(client: Any) -> bool:
            if client.has_collection(self.collection, timeout=TIMEOUT_S):
                client.drop_collection(self.collection, timeout=TIMEOUT_S)
            return True

        with self._lock:
            gone = not self._loaded or self._use(delete) is True
            if gone:
                self._waiting.clear()
            return gone

    def _collections(self, client: Any) -> List[str]:
        """An erasure must reach the vectors of every model, also those that an ended move has left. A collection of
        another program can have a similar name, but its description does not lead to that name."""

        def is_ours(name: str) -> bool:
            if not name.startswith(settings.milvus_collection + "__"):
                return name == settings.milvus_collection
            return name == self._name_for(client.describe_collection(name, timeout=TIMEOUT_S)["description"])

        return [name for name in client.list_collections(timeout=TIMEOUT_S) if is_ours(name)]

    @staticmethod
    def _index_params(words: bool = False) -> Any:
        from pymilvus import MilvusClient

        params = MilvusClient.prepare_index_params()
        params.add_index(field_name="vector", index_type=INDEX, metric_type=METRIC, params={"nlist": GROUPS})
        if words:
            params.add_index(field_name=WORDS, index_type="SPARSE_INVERTED_INDEX", metric_type="BM25", params=BM25)
        return params

    def _prepare(self, client: Any) -> bool:
        """Makes a collection of an older version fit. False means that there is nothing to load."""
        from pymilvus import DataType

        name = self.collection
        if not client.has_collection(name, timeout=TIMEOUT_S):
            return False
        fields = client.describe_collection(name, timeout=TIMEOUT_S)["fields"]
        if any(field["name"] == "id" and field["type"] != DataType.VARCHAR for field in fields):
            # The first version made it with numbers as ids. Milvus refused every passage, so it must be empty
            count = {"filter": "", "output_fields": ["count(*)"], "consistency_level": "Strong"}
            if client.query(name, timeout=TIMEOUT_S, **count)[0]["count(*)"]:
                raise ValueError(f"{name} holds data of another program. Set MILVUS_COLLECTION to another name.")
            client.drop_collection(name, timeout=TIMEOUT_S)
            return False
        every = client.list_indexes(name, timeout=TIMEOUT_S)
        found = {index: client.describe_index(name, index, timeout=TIMEOUT_S) for index in every}
        indexes = {index: kind for index, kind in found.items() if kind["field_name"] != WORDS}
        if [(kind["index_type"], kind["metric_type"]) for kind in indexes.values()] != [(INDEX, METRIC)]:  # the passages stay
            client.release_collection(name, timeout=TIMEOUT_S)
            for index in indexes:
                client.drop_index(name, index, timeout=TIMEOUT_S)
            client.create_index(name, self._index_params(), timeout=3 * TIMEOUT_S)
        client.load_collection(name, timeout=3 * TIMEOUT_S)
        return True

    def _fields(self, client: Any) -> List[str]:
        """A collection from before December 2026 has no field for the metadata, and an older one none for the words."""
        collection = client.describe_collection(self.collection, timeout=TIMEOUT_S)
        found = {field["name"] for field in collection["fields"]}
        return [name for name in FIELDS if name in found]

    def _use(self, action: Any) -> Any:
        """Runs action(client). None means that Milvus did not answer or refused. Then it is left alone for a while."""
        if time.monotonic() < self._next_try:
            return None
        if self._reachable():
            try:
                self._connection = self._connection or self._client()
                self._connection.has_collection(self.collection, timeout=SEARCH_TIMEOUT_S)  # it may hang
                self.connected = True
                return action(self._connection)
            except Exception as error:
                self._connection = None
                print(f"[MilvusCopy] Milvus did not work, the memory helps out: {error}", file=sys.stderr)
        self.connected, self._next_try = False, time.monotonic() + RETRY_S
        return None

    # --- erasing ---

    def _db(self) -> sqlite3.Connection:
        tables = (
            "CREATE TABLE IF NOT EXISTS erasures (doc_id TEXT PRIMARY KEY, since REAL);"
            "CREATE TABLE IF NOT EXISTS holds_documents (since REAL)"
        )
        if self._notes is None:
            try:
                self._notes = sqlite3.connect(self._notes_path, check_same_thread=False)
                self._notes.executescript(tables)
            except sqlite3.Error as error:  # such as a read-only disk, which must not stop the search
                print(f"[MilvusCopy] open erasures are lost at the next restart: {error}", file=sys.stderr)
                self._notes = sqlite3.connect(":memory:", check_same_thread=False)
                self._notes.executescript(tables)
        return self._notes

    def _note_documents(self, some: bool) -> None:
        """Without this note, nobody could tell after a restart if a missing Milvus holds documents or was never used."""
        if some != self._holds_documents:
            with self._notes_lock, self._db() as db:
                db.execute("DELETE FROM holds_documents")
                if some:
                    db.execute("INSERT INTO holds_documents VALUES (?)", (time.time(),))
            self._holds_documents = some

    @property
    def missing(self) -> bool:
        """True if Milvus holds documents that were not loaded since the start, because it was down."""
        if self._loaded:
            return False
        if self._holds_documents is None:
            with self._notes_lock:
                self._holds_documents = bool(self._db().execute("SELECT 1 FROM holds_documents").fetchone())
        return self._holds_documents

    def _note(self, doc_id: str) -> None:
        with self._notes_lock, self._db() as db:
            db.execute("INSERT OR REPLACE INTO erasures VALUES (?, ?)", (doc_id, time.time()))

    def _cross_out(self, doc_id: str) -> None:
        with self._notes_lock, self._db() as db:
            db.execute("DELETE FROM erasures WHERE doc_id = ?", (doc_id,))

    def _open_erasures(self) -> List[str]:
        with self._notes_lock:
            return [row[0] for row in self._db().execute("SELECT doc_id FROM erasures ORDER BY since")]

    def _finish_erasures(self, client: Any) -> List[str]:
        done = []
        for doc_id in self._open_erasures():
            if doc_id == EVERYTHING:
                client.drop_alias(settings.milvus_collection + IN_USE, timeout=TIMEOUT_S)  # no error if there is none
            for collection in self._collections(client):
                if doc_id == EVERYTHING:
                    client.drop_collection(collection, timeout=TIMEOUT_S)
                    self._usable = True
                else:  # json.dumps, so that no id can add its own conditions to the filter
                    rows = {"filter": f"doc_id == {json.dumps(doc_id)}", "output_fields": ["id"], "limit": BATCH}
                    while found := client.query(collection, consistency_level="Strong", timeout=TIMEOUT_S, **rows):
                        # Milvus 2.3 deletes only by id
                        client.delete(collection, ids=[row["id"] for row in found], timeout=TIMEOUT_S)
            self._cross_out(doc_id)
            done.append(doc_id)
        return done

    def _finish_late_erasures(self, client: Any) -> None:
        if done := self._finish_erasures(client):
            from app.guardrails.audit import audit_logger

            try:
                audit_logger.log_event(
                    event_type="gdpr_erasure_finished_in_milvus",
                    doc_ids=done,
                    summary=f"Milvus was down when {len(done)} erasures were requested. They are done now.",
                )
            except StateDown:  # the requests are in the audit log already, and this must not look as if Milvus was down
                print(f"[MilvusCopy] {len(done)} erasures are finished, but that is not in the audit log", file=sys.stderr)

    def erase(self, doc_id: str) -> str:
        with self._lock:
            self._note(doc_id)
            self.forget_waiting(doc_id)
            self._use(self._finish_erasures)
            return "waiting for Milvus" if doc_id in self._open_erasures() else "erased"

    def forget_waiting(self, doc_id: str) -> None:
        with self._lock:
            for key, (chunk, _) in list(self._waiting.items()):
                if doc_id in (chunk.doc_id, EVERYTHING):
                    del self._waiting[key]
            for key, document in list(self._too_odd.items()):
                if doc_id in (document, EVERYTHING):
                    del self._too_odd[key]

    # --- searching ---

    def search(
        self, vectors: List[List[float]], tenant_id: str, roles: Iterable[str], allowed: Set[str], limit: int
    ) -> Optional[List[Dict[str, float]]]:
        """For each vector the best passages with their similarity. None means that the memory has to search.

        `roles` holds the role lists that the caller may read, in the form of stored_roles(). Milvus filters while it
        searches, so passages that the caller may not read cannot take the places of the others. `allowed` holds the
        ids of the passages that remain. It checks the filter, and shows if the index missed something.
        """

        def ask(client: Any) -> Optional[List[Dict[str, float]]]:
            for groups in (SEARCHED_GROUPS, GROUPS):
                answers = client.search(
                    self.collection,
                    data=[of_length_one(vector) for vector in vectors],
                    anns_field="vector",
                    # json.dumps, so that no name can add its own conditions to the filter
                    filter=f"tenant_id == {json.dumps(tenant_id)} and access_roles in {json.dumps(sorted(roles))}",
                    limit=limit,
                    search_params={"metric_type": METRIC, "params": {"nprobe": groups}},
                    # It also sees what other programs have just written. "Session" sees only what this one wrote, and in
                    # Milvus 3 it takes 0.2 s while somebody stores documents. In 2.3 it was the other way round
                    consistency_level="Strong",
                    timeout=SEARCH_TIMEOUT_S,
                )
                found = [{hit["id"]: hit["distance"] for hit in hits if hit["id"] in allowed} for hits in answers]
                if all(len(hits) >= min(limit, len(allowed)) for hits in found):
                    return found
            return None

        # Without the lock: a search must not wait while a long document is stored. A document that is being erased is
        # not in `allowed` any more, but the erasure of everything also removes the collection.
        if not (self.connected and self._loaded and self._usable) or EVERYTHING in self._open_erasures():
            return None
        return self._use(ask)

    @property
    def not_stored(self) -> Set[str]:
        """These passages are only in the memory, so a search in Milvus misses them."""
        return set(self._too_odd) | set(self._waiting)

    def state(self) -> Dict[str, float]:
        """For the monitoring. It asks Milvus itself, or the numbers would be old while nobody uses the app."""
        self._use(lambda client: True)
        with self._notes_lock:
            since = self._db().execute("SELECT MIN(since) FROM erasures").fetchone()[0]
        return {
            "connected": int(self.connected),
            "not_stored": len(self.not_stored),
            # never 0 for a waiting one: the clock of Windows moves in steps of 16 ms
            "oldest_erasure_s": max(time.time() - since, 0.001) if since else 0,
        }

    # --- storing and loading ---

    def save(self, stored: Iterable[Stored]) -> None:
        with self._lock:
            for chunk, vector in stored:
                if self._fits(chunk):
                    self._waiting[chunk.chunk_id] = (chunk, vector)
                else:
                    self._too_odd[chunk.chunk_id] = chunk.doc_id
                    message = f"[MilvusCopy] Milvus cannot hold {chunk.chunk_id}. It is gone after a restart."
                    print(message, file=sys.stderr)
            if self._usable:
                self._use(self._store_waiting)

    @staticmethod
    def _texts(chunk: ChunkRecord) -> Dict[str, str]:
        return {
            **chunk.model_dump(include={"doc_id", "parent_id", "tenant_id", "title", "source", "section", "content", "parent_content"}),
            "access_roles": stored_roles(chunk),
            "metadata": json.dumps(chunk.metadata, default=str),
        }

    def _fits(self, chunk: ChunkRecord) -> bool:
        texts = self._texts(chunk).items()
        return all(len(str(text).encode("utf-8")) <= LENGTHS[name] for name, text in texts) and not any(
            "," in role for role in chunk.access_roles
        )

    def _row(self, chunk: ChunkRecord, vector: List[float]) -> Dict[str, Any]:
        entities = chunk.entities or extract_entities(chunk.parent_content)
        return {
            "id": chunk.chunk_id,
            "vector": of_length_one(vector),
            **self._texts(chunk),
            "semantic_id": compute_semantic_id(f"{chunk.title} {chunk.content}", vector, entities),
            "shard_id": compute_shard_id(chunk.tenant_id, chunk.doc_id),
            "external_id": str(chunk.metadata.get("external_id") or ""),
            "words": " ".join(tokenize_content_words(chunk.content)),
            READERS: sorted(clean_roles(chunk.access_roles)),
        }

    def _store_waiting(self, client: Any) -> None:
        self._finish_late_erasures(client)  # first, or it would erase a document that was added again
        waiting = list(self._waiting.items())
        if waiting and not client.has_collection(self.collection, timeout=TIMEOUT_S):
            self._create(client, len(waiting[0][1][1]))
        fields = self._fields(client) if waiting else []
        for start in range(0, len(waiting), BATCH):
            part = waiting[start : start + BATCH]
            rows = [self._row(chunk, vector) for _, (chunk, vector) in part]
            rows = [{name: row[name] for name in fields} for row in rows]
            client.upsert(self.collection, data=rows, timeout=TIMEOUT_S)
            self._note_documents(True)
            for key, _ in part:
                del self._waiting[key]

    def forget(self) -> None:
        """The memory was cleared, so nothing is waiting any more. What Milvus holds stays."""
        with self._lock:
            self._waiting.clear()
            self._too_odd.clear()

    def refuse_vectors(self) -> None:
        self._usable = False
        print(
            "[MilvusCopy] The vectors in Milvus come from another embedding model, so the memory does the search and "
            "new documents are not stored. Clear the corpus and add the documents again to change that.",
            file=sys.stderr,
        )

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def _settled(self) -> bool:
        return self._loaded and self.connected and not self._waiting and not self._open_erasures()

    @property
    def behind(self) -> bool:
        """True if catch_up() may have something to do now."""
        return not self._settled and time.monotonic() >= self._next_try

    def catch_up(self) -> List[Stored]:
        """After a start, everything that Milvus holds. Later nothing, but it repeats what Milvus missed."""
        with self._lock:
            return [] if self._settled else self._use(self._catch_up) or []

    def _catch_up(self, client: Any) -> List[Stored]:
        try:
            self._finish_late_erasures(client)
        except Exception as error:  # it stays noted. The other documents must not wait for it
            print(f"[MilvusCopy] an erasure did not work yet: {error}", file=sys.stderr)
            self._next_try = time.monotonic() + RETRY_S
        erased = set(self._open_erasures())
        rows: List[Dict[str, Any]] = []
        if not self._loaded and EVERYTHING not in erased and self._prepare(client):
            parts = client.query_iterator(
                self.collection,
                batch_size=BATCH,
                output_fields=[name for name in self._fields(client) if name not in (*FOR_SEARCHES, READERS)],
                consistency_level="Strong",
                timeout=TIMEOUT_S,
            )
            while part := parts.next():
                rows.extend(part)
            parts.close()
        self._loaded = True
        self._note_documents(bool(rows))
        if self._usable and not erased:
            self._store_waiting(client)
        return [
            (chunk_of(row, number), [float(value) for value in row["vector"]])
            for number, row in enumerate(rows)
            if row["doc_id"] not in erased
        ]
