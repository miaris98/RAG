"""The reranker in the ONNX format, without PyTorch. Same model and same owner, only another file.

Six ways to run it were compared (evals/reports/reranker-ways.md). This one, with 8 bits per number, was the fastest that
lost no evidence. The scores differ a little from those of PyTorch, so 1 in 5 questions gets another passage among its
five.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

SMALL = "onnx/model_qint8_avx512_vnni.onnx"  # 8 bits per number
EXACT = "onnx/model.onnx"  # 32 bits, exactly the scores of PyTorch
AT_ONCE = 4  # questions. 8 would answer 9 % more of them, but leave less of the processor for the rest of the app


def _abilities() -> Dict[str, bool]:
    try:
        from numpy._core._multiarray_umath import __cpu_features__
    except ImportError:  # not a public part of numpy, so it may go away
        return {}
    return __cpu_features__


def file_for_this_processor() -> str:
    """The small file was made for processors with the VNNI instructions. On others its numbers can overflow."""
    return SMALL if _abilities().get("AVX512VNNI") else EXACT


class OnnxReranker:
    """Several threads may use it at the same time."""

    def __init__(self, name: str, file: Optional[str] = None):
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        from app.supply_chain import pinned_revision

        self.file, revision = file or file_for_this_processor(), pinned_revision(name)
        self._tokenizer = Tokenizer.from_file(hf_hub_download(name, "tokenizer.json", revision=revision))
        self._tokenizer.enable_truncation(512)
        self._tokenizer.no_padding()
        self._model = onnxruntime.InferenceSession(
            hf_hub_download(name, self.file, revision=revision), providers=["CPUExecutionProvider"]
        )

    def predict(self, pairs: Sequence[Any]) -> List[float]:
        """One pair after the other. A batch would fill short texts up to the longest one. That is slower on a processor
        and needs much more memory, and the score of a passage would depend on the others next to it."""
        return [self._score(question, passage) for question, passage in pairs]

    def _score(self, question: str, passage: str) -> float:
        import numpy as np

        read = self._tokenizer.encode(question, passage)
        given = {"input_ids": read.ids, "attention_mask": read.attention_mask, "token_type_ids": read.type_ids}
        [scores] = self._model.run(["logits"], {name: np.array([numbers], dtype=np.int64) for name, numbers in given.items()})
        return float(scores[0][0])
