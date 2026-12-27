"""The copy of the index in Milvus. The search uses the index in memory; the copy only survives a restart.

An erased document must disappear here too, even if Milvus is down at that moment. So every erasure is first noted
in a small local file, and crossed out when Milvus has done it. The notes hold ids and no texts.
"""

from __future__ import annotations

import json
import socket
import sqlite3
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from app.config import settings
from app.models import ChunkRecord

RETRY_S = 60.0  # how often the app looks for a Milvus that did not answer
BATCH = 500
EVERYTHING = "*"
SHORT, LONG = ("title", "source", "section", "access_roles"), ("content", "parent_content", "metadata")
FIELDS = ("id", "vector", "doc_id", "parent_id", "tenant_id", *SHORT, *LONG)


class MilvusCopy:
    def __init__(self, notes_path: Optional[str] = None):
        self.connected = False
        self._notes_path = notes_path or settings.erasures_db
        self._notes: Optional[sqlite3.Connection] = None
        self._lock = threading.RLock()
        self._loaded = False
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

        return MilvusClient(uri=f"http://{settings.milvus_host}:{settings.milvus_port}", timeout=10)

    def _create(self, client: Any, dimension: int) -> None:
        """Our chunk ids are texts, so the schema must say so. The short form of create_collection expects numbers."""
        from pymilvus import DataType

        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=256)
        schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=dimension)
        for names, length in ((("doc_id", "parent_id", "tenant_id"), 256), (SHORT, 1024), (LONG, 65535)):
            for name in names:
                schema.add_field(field_name=name, datatype=DataType.VARCHAR, max_length=length)
        index = client.prepare_index_params()
        index.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
        client.create_collection(collection_name=settings.milvus_collection, schema=schema, index_params=index)

    @staticmethod
    def _fields(client: Any) -> List[str]:
        """A collection from before December 2026 has no field for the metadata."""
        found = {field["name"] for field in client.describe_collection(settings.milvus_collection)["fields"]}
        return [name for name in FIELDS if name in found]

    def _use(self, action: Any) -> Any:
        """Runs action(client). None means that Milvus did not answer or refused."""
        self.connected = self._reachable()
        if not self.connected:
            return None
        try:
            client = self._client()
            try:
                return action(client)
            finally:
                client.close()
        except Exception as error:
            self.connected = False
            print(f"[MilvusCopy] Milvus did not work, the index in memory goes on: {error}", file=sys.stderr)
            return None

    # --- erasing ---

    def _db(self) -> sqlite3.Connection:
        table = "CREATE TABLE IF NOT EXISTS erasures (doc_id TEXT PRIMARY KEY, since REAL)"
        if self._notes is None:
            try:
                self._notes = sqlite3.connect(self._notes_path, check_same_thread=False)
                self._notes.execute(table)
            except sqlite3.Error as error:  # such as a read-only disk, which must not stop the search
                print(f"[MilvusCopy] open erasures are only remembered until the next restart: {error}", file=sys.stderr)
                self._notes = sqlite3.connect(":memory:", check_same_thread=False)
                self._notes.execute(table)
        return self._notes

    def _open_erasures(self) -> List[str]:
        return [row[0] for row in self._db().execute("SELECT doc_id FROM erasures ORDER BY since")]

    def _finish_erasures(self, client: Any) -> List[str]:
        done, collection = [], settings.milvus_collection
        for doc_id in self._open_erasures():
            if client.has_collection(collection):
                if doc_id == EVERYTHING:
                    client.drop_collection(collection)
                else:  # json.dumps, so that no id can add its own conditions to the filter
                    rows = {"filter": f"doc_id == {json.dumps(doc_id)}", "output_fields": ["id"], "limit": BATCH}
                    while found := client.query(collection, consistency_level="Strong", **rows):
                        client.delete(collection, ids=[row["id"] for row in found])  # Milvus 2.3 knows no other way
            with self._db() as db:
                db.execute("DELETE FROM erasures WHERE doc_id = ?", (doc_id,))
            done.append(doc_id)
        return done

    def _finish_late_erasures(self, client: Any) -> None:
        if done := self._finish_erasures(client):
            from app.guardrails.audit import audit_logger

            audit_logger.log_event(
                event_type="gdpr_erasure_finished_in_milvus",
                doc_ids=done,
                summary=f"Milvus was down when {len(done)} erasures were requested. They are done now.",
            )

    def erase(self, doc_id: str) -> str:
        with self._lock:
            with self._db() as db:
                db.execute("INSERT OR REPLACE INTO erasures VALUES (?, ?)", (doc_id, time.time()))
            self._use(self._finish_erasures)
            return "waiting for Milvus" if doc_id in self._open_erasures() else "erased"

    # --- storing and loading ---

    def save(self, chunks: List[ChunkRecord], vectors: Dict[str, List[float]]) -> None:
        def store(client: Any) -> None:
            self._finish_late_erasures(client)  # first, or it would erase a document that was added again
            if not client.has_collection(settings.milvus_collection):
                self._create(client, len(vectors[chunks[0].chunk_id]))
            fields = self._fields(client)
            rows = [
                {
                    **chunk.model_dump(include={"doc_id", "parent_id", "tenant_id", *SHORT, "content", "parent_content"}),
                    "id": chunk.chunk_id,
                    "vector": vectors[chunk.chunk_id],
                    "access_roles": ",".join(chunk.access_roles),
                    "metadata": json.dumps(chunk.metadata, default=str),
                }
                for chunk in chunks
            ]
            client.upsert(settings.milvus_collection, data=[{name: row[name] for name in fields} for row in rows])

        with self._lock:
            self._use(store)

    def catch_up(self) -> List[ChunkRecord]:
        """After a start, everything that Milvus holds. Later nothing, but it repeats erasures that Milvus missed."""
        with self._lock:
            if (self._loaded and not self._open_erasures()) or time.monotonic() < self._next_try:
                return []
            self._next_try = time.monotonic() + RETRY_S
            return self._use(self._catch_up) or []

    def _catch_up(self, client: Any) -> List[ChunkRecord]:
        try:
            self._finish_late_erasures(client)
        except Exception as error:  # it stays noted. The other documents must not wait for it
            print(f"[MilvusCopy] an erasure did not work yet: {error}", file=sys.stderr)
        erased = set(self._open_erasures())
        rows: List[Dict[str, Any]] = []
        if not self._loaded and EVERYTHING not in erased and client.has_collection(settings.milvus_collection):
            parts = client.query_iterator(
                settings.milvus_collection,
                batch_size=BATCH,
                output_fields=[name for name in self._fields(client) if name != "vector"],
                consistency_level="Strong",
            )
            while part := parts.next():
                rows.extend(part)
            parts.close()
        self._loaded = True
        return [
            ChunkRecord(
                **{name: row[name] for name in ("doc_id", "parent_id", "tenant_id", "title", "source", "section")},
                chunk_id=row["id"],
                access_roles=[role for role in row["access_roles"].split(",") if role],
                content=row["content"],
                parent_content=row["parent_content"],
                chunk_index=number,
                token_estimate=max(1, len(row["content"].split())),
                metadata=json.loads(row.get("metadata") or "{}"),
            )
            for number, row in enumerate(rows)
            if row["doc_id"] not in erased
        ]
