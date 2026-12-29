"""Moves to another embedding model while the app answers questions, and back.

Vectors of two models cannot be compared, and nothing would complain: the numbers are just wrong. So each model has its
own vectors in the memory and its own collection in Milvus, and a search takes the model, the vectors and the collection
in one step (`HybridRetrievalEngine.retrieve`).

    begin    a thread makes the vectors of the new model. The questions still use the old one
    switch   possible when no vector is missing. Every question after it uses the new model
    back     the same as `switch`, because the thread now keeps the vectors of the old model up to date
    finish   deletes the vectors of the model that is not in use. Before a switch, this cancels the move

Milvus remembers the collection in use under a second name, an alias. So after a restart the app goes on with that model,
whatever EMBEDDING_MODEL says. A restart ends an open move: nothing is lost, but the other vectors must be made again.

What it does not do:
- It does not say if the new model is better. `scripts/search_study.py` compares models on the test questions.
- It gives every model the plain text. Some models, such as e5, want certain words before a question or a passage.
- It works for one running app. Several processes that share one Milvus would switch at different times.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from app import supply_chain
from app.models import ChunkRecord
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.milvus_copy import MilvusCopy, of_length_one

BATCH = 8  # passages. A question waits at most for so many
PAUSE_S = 0.5  # between two looks for new passages
LATE_WINDOW = 2500  # letters
LATE_ALPHA = 0.25


class MoveRefused(ValueError):
    """The step is not possible now. The message says why, and nothing has changed."""


@dataclass
class Space:
    """One embedding model with everything that only fits to it."""

    model: str
    embedder: Any
    stored: MilvusCopy
    vectors: Dict[str, np.ndarray] = field(default_factory=dict)


def vectors_for(chunks: Sequence[ChunkRecord], beginnings: Dict[str, str], embedder: Any) -> List[np.ndarray]:
    """`beginnings`: the first part of each document with late chunking, which mixes its vector into all passages."""
    names = list(beginnings)
    found = embedder.embed_documents([chunk.content for chunk in chunks] + [beginnings[name] for name in names])
    whole = dict(zip(names, found[len(chunks) :]))
    result = []
    for chunk, vector in zip(chunks, found):
        vector = np.asarray(vector, dtype=np.float32)
        if chunk.metadata.get("late_chunking_applied") and chunk.doc_id in whole:
            alpha = float(chunk.metadata.get("late_chunking_alpha", LATE_ALPHA))
            vector = (1 - alpha) * vector + alpha * np.asarray(whole[chunk.doc_id], dtype=np.float32)
        result.append(np.asarray(of_length_one(vector.tolist()), dtype=np.float32))
    return result


class ModelMove:
    def __init__(self, engine: Any):
        self._engine = engine
        self._lock = threading.Lock()  # one step at a time
        self._stop = threading.Event()
        self._error = ""

    # --- the steps ---

    def begin(self, model: str) -> Dict[str, Any]:
        with self._lock:
            if self._engine.other is not None:
                raise MoveRefused(f"A move is open: {self._engine.other.model} is ready to be used or deleted.")
            listed, in_use = supply_chain.model(model), ModelRegistry.embedding_model()
            if model == in_use or listed is not None and listed == supply_chain.model(in_use):  # a long and a short name
                raise MoveRefused(f"{model} is in use already.")
            if listed is None:
                raise MoveRefused(f"{model} is not in {supply_chain.MODELS.name}, so nobody has checked its version and licence.")
            try:
                embedder = ModelRegistry.load_embeddings(model)
            except Exception as error:
                raise MoveRefused(f"{model} did not load: {error}") from error
            if not self._engine.stats()["total_chunks"]:
                raise MoveRefused("There are no passages to move. Set EMBEDDING_MODEL instead.")
            self._engine.open_space(model, embedder)
            self._error, self._stop = "", threading.Event()
            threading.Thread(target=self._fill, args=(self._stop,), name="model-move", daemon=True).start()
        return self.status()

    def switch(self) -> Dict[str, Any]:
        """Also the way back. The questions do not wait, only somebody who adds or erases a document at this moment."""
        with self._lock, self._engine.writing:
            space = self._open()
            missing = self._engine.missing_in(space)
            if len(missing) > BATCH:
                raise MoveRefused(f"{len(missing)} passages have no vector of {space.model} yet.")
            self._add(space, missing)
            self._engine.change_model()
        return self.status()

    def finish(self) -> Dict[str, Any]:
        with self._lock, self._engine.writing:
            space = self._open()
            if not space.stored.drop():
                raise MoveRefused("Milvus does not answer, so the vectors cannot be deleted there. Try again later.")
            self._engine.other = None
            self._stop.set()
        return self.status()

    def _open(self) -> Space:
        if self._engine.other is None:
            raise MoveRefused("No move is open.")
        return self._engine.other

    def status(self) -> Dict[str, Any]:
        space = self._engine.other
        missing = len(self._engine.missing_in(space)) if space else 0
        return {
            "in_use": ModelRegistry.embedding_model(),
            "other": space.model if space else None,
            "passages": self._engine.stats()["total_chunks"],
            "missing": missing,
            "ready": bool(space) and missing <= BATCH,
            "error": self._error,
        }

    # --- the thread ---

    def _add(self, space: Space, chunks: List[ChunkRecord]) -> None:
        """Takes turns with the reranker, which needs the same processor. Questions go first, see `ModelGate`."""
        for start in range(0, len(chunks), BATCH):
            part = chunks[start : start + BATCH]
            beginnings = self._engine.beginnings(part)
            with ModelRegistry.reranker_gate.use(urgent=False, alone=True):
                vectors = vectors_for(part, beginnings, space.embedder)
            self._engine.keep_in(space, part, vectors)

    def _fill(self, stop: threading.Event) -> None:
        """Also after the switch, for the way back, until somebody calls finish()."""
        while not stop.wait(PAUSE_S):
            space = self._engine.other
            if space is None:
                return  # the corpus was cleared
            try:
                for start in range(0, len(missing := self._engine.missing_in(space)), BATCH):
                    if stop.is_set() or self._engine.other is not space:
                        break
                    self._add(space, missing[start : start + BATCH])
                if space.stored.behind:
                    space.stored.catch_up()  # what Milvus missed while it was down
                self._error = ""
            except Exception as error:
                self._error = f"{type(error).__name__}: {error}"
                print(f"[ModelMove] {self._error}. It tries again.")
                stop.wait(5)
