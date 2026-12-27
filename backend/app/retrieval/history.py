"""Old versions of documents, for questions about an earlier date (`as_of`).

A document that `/ingest/cdc` replaces moves from the index to this list. So a normal question cannot find it, and its
words do not change the weights of a normal search either. A question with `as_of` gets a small index of its own, made
from the passages that were valid at that time (`HybridRetrievalEngine._as_it_was`).

What it does not do:
- The list is only in the memory. Milvus has no field for the time, so old versions are gone after a restart. Then a
  question about their time finds nothing of the document, and not the wrong version. `since` says how far back the
  list is complete.
- `/ingest` does not know that a text is a new version of another one: an equal title is no proof. Both stay current.
- An old version is kept until its document is erased, also if it was replaced because it said something wrong.
"""

from __future__ import annotations

import time
from typing import Iterable, List, NamedTuple, Optional, Set, Tuple

import numpy as np

from app.models import ChunkRecord

Identity = Tuple[str, str]  # tenant and external_id: they stay the same when the text changes


class Passage(NamedTuple):
    record: ChunkRecord
    vector: np.ndarray
    words: List[str]


class OldVersion(NamedTuple):
    identity: Identity
    doc_id: str
    start: float
    until: float  # this moment belongs to the next version
    passages: Tuple[Passage, ...]


def identity_of(record: ChunkRecord) -> Optional[Identity]:
    external_id = record.metadata.get("external_id")
    return (record.tenant_id, str(external_id)) if external_id else None


def valid_from(record: ChunkRecord) -> float:
    """Without a date nobody knows if the passage existed at an earlier time, so it counts as newer than all of them."""
    date = record.metadata.get("updated_at")
    return float(date) if isinstance(date, (int, float)) else float("inf")


class NotInMilvus:
    """Takes the place of the copy in Milvus in an index of the past, so that the memory does the dense search."""

    behind = False
    not_stored: frozenset = frozenset()

    @staticmethod
    def search(*question: object) -> None:
        return None


class DocumentHistory:
    """`versions` is replaced and never changed, so a search can read it without waiting."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.versions: Tuple[OldVersion, ...] = ()
        self.since = time.time()

    def keep(self, passages: List[Passage], until: float) -> None:
        """Closes a version. A late event can name an older date than the last one. Then the time of the versions
        before ends there too, so that only one version is valid at each moment."""
        first = passages[0].record
        identity = identity_of(first)
        if identity is None:
            return
        new = OldVersion(identity, first.doc_id, valid_from(first), until, tuple(passages))
        kept = []
        for old in self.versions:
            if old.identity == identity:
                old = old._replace(until=min(old.until, until))
                if self._goes_on(old, new):  # a source can send the same text again and again
                    new = new._replace(start=old.start)
                    continue
            if old.start < old.until:
                kept.append(old)
        self.versions = (*kept, new) if new.start < new.until else tuple(kept)

    @staticmethod
    def _goes_on(old: OldVersion, new: OldVersion) -> bool:
        readers = [set(version.passages[0].record.access_roles) for version in (old, new)]
        return (old.doc_id, old.until) == (new.doc_id, new.start) and readers[0] == readers[1]

    def related(self, doc_id: str, identities: Iterable[Identity]) -> List[OldVersion]:
        """All old versions of these documents, and of the document that `doc_id` is an old version of."""
        wanted = {*identities, *(old.identity for old in self.versions if old.doc_id == doc_id)}
        return [old for old in self.versions if old.identity in wanted]

    def erase(self, doc_id: str, identities: Iterable[Identity]) -> int:
        """The number of erased passages."""
        gone = self.related(doc_id, identities)
        identities = {old.identity for old in gone}
        self.versions = tuple(old for old in self.versions if old.identity not in identities)
        return sum(len(old.passages) for old in gone)

    def at(self, moment: float, readable: Set[Optional[Identity]]) -> List[Passage]:
        """What was valid then, of the documents whose current version the caller may read."""
        return [
            passage
            for old in self.versions
            if old.identity in readable and old.start <= moment < old.until
            for passage in old.passages
        ]
