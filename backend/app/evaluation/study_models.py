"""The real models that `model_choice.py` compares. Only `scripts/search_study.py` loads them, never the app.

Every model is loaded in its listed version, only if the hash of its weights is right, only from safetensors, and
without running code of its owner. All run on the CPU with 32 bits per number.
"""

from __future__ import annotations

import string
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

from app import supply_chain
from app.evaluation.model_choice import LATE_LONGEST, late_passage, late_question

FILES = ["*.safetensors", "*.json", "*.txt"]
OTHER_FORMATS = ["onnx/*", "openvino/*"]
BATCH = 16


def folder(name: str, download: bool = False) -> Path:
    from huggingface_hub import snapshot_download

    facts = supply_chain.models()[name]
    path = Path(
        snapshot_download(
            name, revision=facts["revision"], allow_patterns=FILES, ignore_patterns=OTHER_FORMATS,
            local_files_only=not download, token=False,  # these models are public, so nobody has to know who asks
        )
    )  # fmt: skip
    missing = [file for file in facts["files"] if not (path / file).exists()]
    if wrong := missing + supply_chain.changed_files(path, facts["files"]):
        raise SystemExit(f"{name}: {', '.join(wrong)} is missing or not the listed file.")
    return path


def _options() -> Dict[str, Any]:
    import torch

    return {"use_safetensors": True, "dtype": torch.float32}  # some models would start with 16 bits, which is slow here


def _megabytes(parameters: Any) -> float:
    return sum(one.numel() * one.element_size() for one in parameters) / 1e6


class _Model:
    longest: int
    tokenizer: Any
    megabytes: float  # weights in memory
    on_disk: float

    def _files(self, name: str) -> Path:
        path = folder(name)
        self.on_disk = (path / "model.safetensors").stat().st_size / 1e6
        return path

    def lengths(self, texts: Sequence[str]) -> List[int]:
        return [len(ids) for ids in self.tokenizer(list(texts), verbose=False)["input_ids"]]


class Embedder(_Model):
    """Has the same functions as the embedding model of the app."""

    def __init__(self, candidate: Mapping[str, str]):
        from sentence_transformers import SentenceTransformer

        path = self._files(candidate["model"])
        self._model = SentenceTransformer(str(path), device="cpu", model_kwargs=_options())
        self._question, self._passage = candidate["question"], candidate["passage"]
        self.tokenizer, self.longest = self._model.tokenizer, self._model.max_seq_length
        self.megabytes = _megabytes(self._model.parameters())

    def _encode(self, texts: List[str]) -> List[List[float]]:
        return self._model.encode(texts, batch_size=BATCH, normalize_embeddings=True, show_progress_bar=False).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode([self._passage + text for text in texts])

    def embed_query(self, text: str) -> List[float]:
        return self._encode([self._question + text])[0]

    def lengths(self, texts: Sequence[str]) -> List[int]:
        return super().lengths([self._passage + text for text in texts])


class SparseModel(_Model):
    """Reads passages with a model, but questions only with a table that has one weight for each token."""

    def __init__(self, candidate: Mapping[str, str]):
        from sentence_transformers import SparseEncoder

        path = self._files(candidate["model"])
        self.model = SparseEncoder(str(path), device="cpu", model_kwargs=_options())
        reader = self.model[0].sub_modules["query"][0]
        self.tokenizer, self._table = reader.tokenizer, reader.weight.detach().numpy()
        self.longest = 512
        self.megabytes = self._table.nbytes / 1e6  # the large part is only needed for new passages

    def passages(self, texts: Sequence[str]) -> List[Dict[int, float]]:
        found = self.model.encode_document(list(texts), batch_size=BATCH, show_progress_bar=False, convert_to_tensor=False)
        rows = [vector.coalesce() for vector in found]
        return [dict(zip(row.indices()[0].tolist(), row.values().tolist())) for row in rows]

    def question(self, text: str) -> Dict[int, float]:
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return {token: float(self._table[token]) for token in ids}


class LateModel(_Model):
    """ColBERT: one vector for each token. The installed version of sentence-transformers cannot load this kind yet."""

    longest = LATE_LONGEST

    def __init__(self, candidate: Mapping[str, str]):
        from safetensors import safe_open
        from transformers import AutoTokenizer, BertModel

        path = self._files(candidate["model"])
        self.tokenizer = AutoTokenizer.from_pretrained(str(path))
        self._bert = BertModel.from_pretrained(str(path), add_pooling_layer=False, **_options())  # already in the mode for reading
        with safe_open(str(path / "model.safetensors"), framework="pt") as file:
            self._linear = file.get_tensor("linear.weight").float()
        self.size = self._linear.shape[0]
        self.megabytes = _megabytes([*self._bert.parameters(), self._linear])
        self._skipped = {ids[0] for ids in self._tokens(list(string.punctuation))}

    def _tokens(self, texts: Sequence[str]) -> List[List[int]]:
        return self.tokenizer(list(texts), add_special_tokens=False, verbose=False)["input_ids"]

    def _vectors(self, ids: List[List[int]], read: List[List[int]]) -> np.ndarray:
        import torch

        with torch.inference_mode():
            hidden = self._bert(torch.tensor(ids), attention_mask=torch.tensor(read)).last_hidden_state
            return torch.nn.functional.normalize(hidden @ self._linear.T, dim=-1).numpy()

    def question(self, text: str) -> np.ndarray:
        ids, read = late_question(self._tokens([text])[0])
        return self._vectors([ids], [read])[0]

    def passages(self, texts: Sequence[str]) -> List[np.ndarray]:
        made = [late_passage(tokens, self._skipped) for tokens in self._tokens(texts)]
        order, found = sorted(range(len(made)), key=lambda number: len(made[number][0])), {}
        for start in range(0, len(order), BATCH):
            part = order[start : start + BATCH]
            width = max(len(made[number][0]) for number in part)
            ids = [made[number][0] + [0] * (width - len(made[number][0])) for number in part]
            read = [[1] * len(made[number][0]) + [0] * (width - len(made[number][0])) for number in part]
            for number, vectors in zip(part, self._vectors(ids, read)):
                found[number] = vectors[made[number][1]].astype(np.float16)
        return [found[number] for number in range(len(made))]

    def lengths(self, texts: Sequence[str]) -> List[int]:
        return [len(tokens) + 3 for tokens in self._tokens(texts)]

    def stored_megabytes(self, texts: Sequence[str]) -> float:
        """The exact size of all vectors with 16 bits per number. It needs only the tokens."""
        vectors = sum(len(late_passage(tokens, self._skipped)[1]) for tokens in self._tokens(texts))
        return vectors * self.size * 2 / 1e6


# The example on the model card, with the scores that stand there
CARD_QUESTION = "Which planet is known as the Red Planet?"
CARD_PASSAGES = [
    "Venus is often called Earth's twin because of its similar size and proximity.",
    "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
    "Jupiter, the largest planet in our solar system, has a prominent red spot.",
    "Saturn, famous for its rings, is sometimes mistaken for the Red Planet.",
]
CARD_SCORES = [30.5692, 31.4895, 31.3029, 31.3072]


# --- other ways to run the reranker of the app (reranker_ways.py) ---


class ServiceReranker:
    """Asks Text Embeddings Inference (TEI). Each request holds the passages of one question."""

    def __init__(self, address: str):
        import requests

        self._address, self._requests = address.rstrip("/"), requests
        self.version = requests.get(f"{self._address}/info", timeout=10).json()["version"]

    def predict(self, pairs: Sequence[Any]) -> List[float]:
        scores: Dict[int, float] = {}
        for question in dict.fromkeys(question for question, _ in pairs):
            places = [place for place, (asked, _) in enumerate(pairs) if asked == question]
            for start in range(0, len(places), 32):  # TEI takes 32 texts at once
                part = places[start : start + 32]
                body = {"query": question, "texts": [pairs[place][1] for place in part], "raw_scores": True}
                reply = self._requests.post(f"{self._address}/rerank", json=body, timeout=60)
                reply.raise_for_status()
                scores.update({part[one["index"]]: one["score"] for one in reply.json()})
        return [scores[place] for place in range(len(pairs))]
