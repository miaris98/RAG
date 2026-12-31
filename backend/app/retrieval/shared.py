"""The search without a memory: only Milvus holds the passages, so any number of API processes finds the same.

It is used with PASSAGES_IN=milvus. The steps of a search stay in hybrid.py. Only the places change where it looks for
passages, and every question to Milvus holds the tenant and the roles of the caller.

What is different from the search in the memory of one process:
- Without Milvus there are no passages. A search then finds nothing and says so, and everything else ends with StoreDown.
- There is no entity graph. Its gain was too small to be sure of, and it reads most of the passages for each question
  (evals/reports/shared-search-dev.md).
- Typo correction, earlier dates and the move to another embedding model need all passages at once, so they are refused.

All reads are "Strong": they see what any process has written before. In Milvus 3 that takes no longer than the other kinds.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Callable, Collection, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from app.config import settings
from app.models import ChunkRecord
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.hybrid import SPARE, HybridRetrievalEngine, Ranking, cosine_similarity
from app.retrieval.milvus_copy import (
    EVERYTHING, GROUPS, METRIC, READERS, SAMPLE, SEARCH_TIMEOUT_S, SEARCHED_GROUPS, TIMEOUT_S, WORDS, MilvusCopy, StoreDown,
    Stored, chunk_of, clean_roles, of_length_one,
)  # fmt: skip
from app.retrieval.model_move import MoveRefused
from app.retrieval.semantic_ids import compute_shard_id

OF_A_PASSAGE = [
    "id", "doc_id", "parent_id", "tenant_id", "title", "source", "section", "access_roles", "content", "parent_content",
    "metadata", "semantic_id",
]  # fmt: skip
AT_ONCE = 200  # so many passages with their texts come in one answer
WITHOUT_ROLES = ("public", "engineering", "compliance")  # as in hybrid.py, for calls inside the app that name no roles


def one_of(field: str, values: Iterable[str]) -> str:
    return f"{field} in {json.dumps(list(values))}"  # json.dumps, so that no name can add its own conditions


def readable_by(tenant_id: str, roles: Collection[str], semantic_id_prefix: str = "") -> str:
    parts = [f"tenant_id == {json.dumps(tenant_id)}", f"array_contains_any({READERS}, {json.dumps(sorted(roles))})"]
    if semantic_id_prefix:
        exact = semantic_id_prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        parts.append(f"semantic_id like {json.dumps(exact + '%')}")
    return " and ".join(parts)


class SharedStore(MilvusCopy):
    """Reads and writes passages in Milvus. Nothing waits in the memory: what does not work now is an error."""

    @property
    def missing(self) -> bool:
        return not (self._loaded and self.connected)

    def _use(self, action: Any) -> Any:
        found = super()._use(action)
        if not self.connected:
            self._loaded = False  # Milvus may have started again, and then it has to load the passages first
        return found

    def _catch_up(self, client: Any) -> List[Stored]:
        """Nothing comes into the memory. It only finishes erasures and opens the collection."""
        try:
            self._finish_late_erasures(client)
        except Exception as error:  # it stays noted, and _ask leaves these documents out
            print(f"[SharedStore] an erasure did not work yet: {error}", file=sys.stderr)
        if not self._loaded and self._prepare(client) and READERS not in self._fields(client):
            raise ValueError(
                f"{self.collection} comes from an older version of this app and has no fields for the keyword search. Start "
                "with PASSAGES_IN=memory, or set MILVUS_COLLECTION to a new name and add the documents again."
            )
        self._loaded = True
        return []

    def _ask(self, question: Callable[[Any, str], Any], condition: str = "") -> Any:
        """Calls question(client, condition). The condition also leaves out what is erased but still in Milvus."""
        erased = self._open_erasures()

        def ask(client: Any) -> Any:
            if EVERYTHING in erased or not client.has_collection(self.collection, timeout=TIMEOUT_S):
                return []
            left_out = f"doc_id not in {json.dumps(erased)}" if erased else ""
            return question(client, " and ".join(part for part in (condition, left_out) if part))

        found = self._use(ask) if self._loaded else None
        if found is None:
            raise StoreDown()
        return found

    def rows(self, condition: str, fields: Sequence[str]) -> List[Dict[str, Any]]:
        """For a small number of rows, such as those of one document."""
        options = {"output_fields": list(fields), "consistency_level": "Strong", "timeout": TIMEOUT_S}
        return self._ask(lambda client, where: list(client.query(self.collection, filter=where, **options)), condition)

    def groups(self, fields: Sequence[str], condition: str = "") -> List[Dict[str, Any]]:
        """One row for each different combination of these fields, with `count(*)` and the first id as `min(id)`."""
        options = {"output_fields": [*fields, "count(*)", "min(id)"], "group_by_fields": list(fields)}
        options |= {"consistency_level": "Strong", "timeout": TIMEOUT_S}
        return self._ask(lambda client, where: list(client.query(self.collection, filter=where, **options)), condition)

    def count(self, condition: str = "") -> int:
        found = self.rows(condition, ["count(*)"])
        return int(found[0]["count(*)"]) if found else 0

    def _search(self, field: str, data: List[Any], condition: str, limit: int, how: Dict[str, Any]) -> List[List[Dict[str, Any]]]:
        """For each question the best passages, with all that a search needs. The order of equal ones is always the same."""
        options = {"anns_field": field, "limit": limit, "search_params": how, "output_fields": OF_A_PASSAGE}
        options |= {"consistency_level": "Strong", "timeout": SEARCH_TIMEOUT_S}
        answers = self._ask(
            lambda client, where: list(client.search(self.collection, data=data, filter=where, **options)), condition
        )
        found = [[{**hit["entity"], "id": hit["id"], "score": float(hit["distance"])} for hit in hits] for hits in answers]
        return [sorted(hits, key=lambda hit: (-hit["score"], hit["id"])) for hits in found] or [[] for _ in data]

    def nearest(self, vectors: List[List[float]], condition: str, limit: int) -> List[List[Dict[str, Any]]]:
        """If too few come back, the caller may read only a few passages, or the index missed some. So it looks at all."""
        data = [of_length_one(vector) for vector in vectors]
        for groups in (SEARCHED_GROUPS, GROUPS):
            found = self._search("vector", data, condition, limit, {"metric_type": METRIC, "params": {"nprobe": groups}})
            if all(len(hits) >= limit for hits in found):
                break
        return found

    def with_words(self, questions: List[List[str]], condition: str, limit: int) -> List[List[Dict[str, Any]]]:
        found: List[List[Dict[str, Any]]] = [[] for _ in questions]
        if asked := [number for number, words in enumerate(questions) if words]:
            texts = [" ".join(questions[number]) for number in asked]
            for number, hits in zip(asked, self._search(WORDS, texts, condition, limit, {"metric_type": "BM25"})):
                found[number] = hits
        return found

    def store(self, stored: List[Stored]) -> None:
        for chunk, _ in stored:
            if not self._fits(chunk):
                raise ValueError("A passage or a name in this document is too long for Milvus, or a role holds a comma.")
        with self._lock:
            self._waiting = {chunk.chunk_id: (chunk, vector) for chunk, vector in stored}
            try:
                done = self._loaded and self._use(lambda client: self._store_waiting(client) or True)
            finally:
                self._waiting = {}
            if not done:  # a part of it may be there, and half a document is worse than none
                self._note(stored[0][0].doc_id)
                raise StoreDown()


class SharedView:
    """What one search may see. It has the same methods as MemoryView, but `records` holds only what was found."""

    def __init__(self, engine: "SharedRetrievalEngine", tenant_id: str, user_roles: Optional[List[str]], prefix: Optional[str]):
        self.embedder, self._store = engine._embedder, engine._stored
        self._tenant_id = tenant_id
        self._roles = clean_roles(WITHOUT_ROLES if user_roles is None else user_roles)
        self._condition = readable_by(tenant_id, self._roles, (prefix or "").strip().lower())
        self.records: Dict[str, ChunkRecord] = {}
        # Counting them would be one more question for each search, only for the monitoring
        self.numbers: Dict[str, Any] = {
            "total_corpus_chunks": "not counted", "rbac_authorized_chunks": "not counted", "routed_shards": [], "pruned_shards_count": 0,
        }  # fmt: skip

    @property
    def empty(self) -> bool:
        return not self._roles

    def corrections(self, queries: List[str]) -> Dict[str, str]:
        return {}  # the settings refuse the typo correction

    corrections_still_right = corrections

    def _may_read(self, chunk: ChunkRecord) -> bool:
        """Milvus has checked this already. It is checked again here, in case the condition is wrong."""
        return chunk.tenant_id == self._tenant_id and bool(clean_roles(chunk.access_roles) & self._roles)

    def _ranking(self, hits: List[Dict[str, Any]]) -> Ranking:
        ranking = []
        for hit in hits:
            chunk = chunk_of(hit)
            if self._may_read(chunk):
                chunk.semantic_id, chunk.shard_id = hit["semantic_id"], compute_shard_id(chunk.tenant_id, chunk.doc_id)
                self.records.setdefault(chunk.chunk_id, chunk)
                ranking.append((chunk.chunk_id, hit["score"]))
        return ranking

    def similar(self, vectors: List[List[float]]) -> Tuple[List[Ranking], str]:
        if not self._store._usable:
            raise RuntimeError("the vectors in Milvus come from another embedding model")
        found = self._store.nearest(vectors, self._condition, SPARE * settings.retrieval_top_k_dense)
        return [self._ranking(hits) for hits in found], "milvus"

    def with_words(self, questions: List[List[str]]) -> List[Ranking]:
        try:
            found = self._store.with_words(questions, self._condition, SPARE * settings.retrieval_top_k_sparse)
        except StoreDown:
            return []
        return [self._ranking(hits) for hits in found]

    def linked(self, queries: List[str]) -> Optional[Ranking]:
        return None

    def gone(self, ids: Iterable[str]) -> Set[str]:
        """Somebody may have erased a document, or changed its rights, while this search was running."""
        asked = set(ids)
        if not asked:
            return set()
        try:
            return asked - {row["id"] for row in self._store.rows(f"{one_of('id', asked)} and {self._condition}", ["id"])}
        except StoreDown:
            return asked  # nobody can tell, so none is shown


class SharedRetrievalEngine(HybridRetrievalEngine):
    """The same search. Everything that the other engine looks up in its memory is a question to Milvus here."""

    _stored: SharedStore

    def __init__(self) -> None:
        super().__init__()
        self._stored = SharedStore()
        self._checked: Optional[SharedStore] = None

    # --- the connection ---

    def _load_stored_copy(self, wait: bool = True) -> None:
        super()._load_stored_copy(wait)
        if self._stored.loaded and self._checked is not self._stored:
            self._check_the_model()

    def _check_the_model(self) -> None:
        """Vectors of two models cannot be compared. After a start, a sample shows if the settings name another one."""
        with self.writing:
            embedder = self._embedder = ModelRegistry.get_embeddings()
            fields = ["content", "vector", "metadata"]
            options = {"output_fields": fields, "limit": SAMPLE, "consistency_level": "Strong", "timeout": TIMEOUT_S}
            store = self._stored
            try:
                sample = store._ask(lambda client, where: list(client.query(store.collection, filter=where, **options)))
            except StoreDown:
                return
            fresh = embedder.embed_documents([row["content"] for row in sample]) if sample else []
            for row, vector in zip(sample, fresh):
                mixed = json.loads(row["metadata"] or "{}").get("late_chunking_applied")
                if cosine_similarity(vector, [float(value) for value in row["vector"]]) <= (0.7 if mixed else 0.99):
                    store._usable = False
                    print(
                        f"[SharedStore] The vectors in {store.collection} do not come from {ModelRegistry.embedding_model()}, so "
                        "only the keyword search works and no document can be added. Set EMBEDDING_MODEL to the model that made "
                        "them, or clear the corpus and add the documents again.",
                        file=sys.stderr,
                    )
                    break
            self._checked = store

    @property
    def documents_missing(self) -> bool:
        return self._stored.missing

    def _view(self, tenant_id: str, user_roles: Optional[List[str]], semantic_id_prefix: Optional[str]) -> SharedView:
        return SharedView(self, tenant_id, user_roles, semantic_id_prefix)

    def _ready(self) -> SharedStore:
        self._load_stored_copy()
        return self._stored

    # --- adding and erasing ---

    def _readers_of(self, chunk_ids: List[str]) -> Dict[str, List[str]]:
        if not self._stored._usable:
            raise RuntimeError("The vectors in Milvus come from another embedding model, so nothing can be added.")
        rows = self._stored.rows(one_of("id", chunk_ids), ["id", "access_roles"])
        return {row["id"]: row["access_roles"].split(",") for row in rows}

    def _keep(self, stored: List[Stored]) -> None:
        self._stored.store(stored)

    def erase_document(self, doc_id: str, keep_until: Optional[float] = None) -> Tuple[int, str]:
        with self.writing:
            store = self._ready()
            try:
                count = store.count(one_of("doc_id", [doc_id]))
            except StoreDown:
                count = 0  # it is noted, and done as soon as Milvus answers
            return count, store.erase(doc_id)

    def clear(self) -> None:
        """Tests and evaluations call it for a clean start. Milvus keeps everything."""
        super().clear()
        self._checked = None

    # --- looking up ---

    def missing(
        self, chunk_ids: Iterable[str], as_of: Optional[str] = None, tenant_id: str = "default", user_roles: Optional[List[str]] = None
    ) -> List[str]:
        """The passages that are no longer there. If Milvus does not answer, nobody can tell, so all of them count.
        `as_of` is always None: the settings refuse the history."""
        asked = list(chunk_ids)
        try:
            there = {row["id"] for row in self._ready().rows(one_of("id", asked), ["id"])} if asked else set()
        except StoreDown:
            there = set()
        return [cid for cid in asked if cid not in there]

    def asked_for(
        self, found: Dict[str, ChunkRecord], tenant_id: str, user_roles: List[str], passage_id: Optional[str], document_id: Optional[str]
    ) -> Dict[str, ChunkRecord]:
        roles = clean_roles(user_roles)
        wanted = one_of("id", [passage_id]) if passage_id else one_of("doc_id", [document_id or ""])
        if not roles:
            return {}
        rows = self._ready().rows(f"{wanted} and {readable_by(tenant_id, roles)}", OF_A_PASSAGE)
        return {row["id"]: chunk_of(row) for row in rows}

    def vectors_of(self, chunk_ids: Iterable[str]) -> Tuple[np.ndarray, Any]:
        asked = list(chunk_ids)
        rows = self._ready().rows(one_of("id", asked), ["id", "vector"]) if asked else []
        vectors = [np.asarray(row["vector"], dtype=np.float32) for row in rows]
        return (np.stack(vectors) if vectors else np.empty((0, 0))), self._embedder

    def updated_at(self, chunk_id: str) -> Optional[float]:
        for row in self._ready().rows(one_of("id", [chunk_id]), ["metadata"]):
            date = json.loads(row["metadata"]).get("updated_at")
            return float(date) if isinstance(date, (int, float)) else None
        return None

    def all_document_ids(self) -> List[str]:
        return sorted(row["doc_id"] for row in self._ready().groups(["doc_id"]))

    def versions_of(self, doc_id: str) -> List[str]:
        return [doc_id]  # the settings refuse the history

    def current_version_of(self, doc_id: str) -> Optional[str]:
        return None

    def find_doc_ids_by_external_id(self, external_id: str, tenant_id: str = "default") -> List[str]:
        condition = f"tenant_id == {json.dumps(tenant_id)} and external_id == {json.dumps(external_id)}"
        return sorted(row["doc_id"] for row in self._ready().groups(["doc_id"], condition))

    def newest_version(self, doc_ids: Collection[str]) -> int:
        rows = self._ready().rows(one_of("doc_id", doc_ids), ["metadata"]) if doc_ids else []
        numbers = [json.loads(row["metadata"]).get("source_version") for row in rows]
        return max((number for number in numbers if isinstance(number, int)), default=0)

    def missing_documents(self, doc_ids: Collection[str]) -> List[str]:
        there = {row["doc_id"] for row in self._ready().groups(["doc_id"], one_of("doc_id", doc_ids))} if doc_ids else set()
        return [doc_id for doc_id in doc_ids if doc_id not in there]

    def texts_of_documents(
        self, tenant_id: str, user_roles: Sequence[str], known: Collection[str] = ()
    ) -> Dict[str, List[str]]:
        roles, store = clean_roles(user_roles), self._ready()
        if not roles:
            return {}
        condition = readable_by(tenant_id, roles)
        sizes = {row["doc_id"]: int(row["count(*)"]) for row in store.groups(["doc_id"], condition)}
        texts: Dict[str, Dict[str, None]] = {doc_id: {} for doc_id in sizes}
        part: List[str] = []
        unknown = [doc_id for doc_id in sizes if doc_id not in set(known)]
        for number, doc_id in enumerate(unknown, start=1):
            part.append(doc_id)
            if number == len(unknown) or sum(sizes[one] for one in part) >= AT_ONCE:
                for row in store.rows(f"{one_of('doc_id', part)} and {condition}", ["doc_id", "parent_content", "content"]):
                    texts[row["doc_id"]][row["parent_content"] or row["content"]] = None
                part = []
        return {doc_id: list(found) for doc_id, found in texts.items()}

    def list_documents(self) -> List[Dict[str, object]]:
        documents: Dict[str, Dict[str, Any]] = {}
        fields = ["doc_id", "parent_id", "title", "source", "tenant_id", "access_roles"]
        for row in sorted(self._ready().groups(fields), key=lambda row: (row["title"], row["doc_id"], row["parent_id"])):
            document = documents.setdefault(
                row["doc_id"],
                {
                    **{name: row[name] for name in ("doc_id", "title", "source", "tenant_id")},
                    "access_roles": [role for role in row["access_roles"].split(",") if role],
                    "chunk_count": 0,
                    "sample_chunk_ids": [],
                    "parent_windows_count": 0,
                },
            )
            document["chunk_count"] += int(row["count(*)"])
            document["parent_windows_count"] += 1
            document["sample_chunk_ids"] = [*document["sample_chunk_ids"], row["min(id)"]][:3]
        return list(documents.values())

    def stats(self) -> dict:
        """Also without Milvus, because the page about the health of the app shows it."""
        try:
            rows = self._ready().groups(["doc_id", "parent_id"])
        except StoreDown:
            rows = []
        return {
            "total_chunks": sum(int(row["count(*)"]) for row in rows),
            "total_parent_windows": len({row["parent_id"] for row in rows}),
            "total_documents": len({row["doc_id"] for row in rows}),
            "milvus_connected": self._stored.connected,
            "bm25_ready": bool(rows),
            "entity_graph": {"total_entities": 0, "total_linked_chunks": 0},
        }

    def get_shards_and_clusters(self) -> Dict[str, Any]:
        def sizes(field: str) -> Dict[str, int]:
            return {row[field]: int(row["count(*)"]) for row in sorted(self._ready().groups([field]), key=lambda row: row[field])}

        shards, clusters = sizes("shard_id"), sizes("semantic_id")
        return {
            "total_shards": len(shards), "shards": shards, "total_semantic_clusters": len(clusters), "semantic_clusters": clusters,
        }  # fmt: skip

    def open_space(self, model: str, embedder: Any) -> None:
        raise MoveRefused(
            "With PASSAGES_IN=milvus, no process may change the model alone. Stop all of them, start one with "
            "PASSAGES_IN=memory, finish the move there, and then change the setting back."
        )
