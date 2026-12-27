"""Smaller vectors for the dense search: fewer bits per number or fewer numbers, and what is still found.

Only the stored vectors get smaller. The question stays exact where the method allows it, because there is only one.
Each small search can hand its best candidates to the exact vectors, which put them in the right order.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from app.evaluation.scoring import bootstrap_difference, bootstrap_mean

TOP = 10
FACTORS = (1, 4, 10, 20)  # how many times more candidates than needed are compared again. 1 changes only their order
LENGTHS = (384, 256, 128, 64)
END_SCORES = ("evidence_recall", "hit", "mrr")


@dataclass(frozen=True)
class SmallVectors:
    codes: np.ndarray  # one row for each passage
    similar: Callable[[np.ndarray, np.ndarray], np.ndarray]  # a question and some rows: about the cosine similarity
    shared: int  # bytes that are needed once, such as the range of each number


def of_length_one(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return (vectors / np.where(lengths == 0, 1, lengths)).astype(np.float32)


def exact(vectors: np.ndarray) -> SmallVectors:
    return SmallVectors(vectors, lambda question, codes: codes @ question, 0)


def eight_bits(vectors: np.ndarray) -> SmallVectors:
    """Cuts the range of each number, from its smallest to its largest stored value, into 255 equal steps."""
    low = vectors.min(axis=0)
    step = (vectors.max(axis=0) - low) / 255
    step[step == 0] = 1
    codes = (np.clip(np.round((vectors - low) / step), 0, 255) - 128).astype(np.int8)
    middle = low + 128 * step

    def similar(question: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return rows @ (question * step) + question @ middle

    return SmallVectors(codes, similar, low.nbytes + step.nbytes)


def one_bit(vectors: np.ndarray) -> SmallVectors:
    """Keeps only the sign of each number and counts the signs that differ (Hamming distance)."""
    numbers = vectors.shape[1]

    def similar(question: np.ndarray, rows: np.ndarray) -> np.ndarray:
        different = np.bitwise_count(rows ^ np.packbits(question > 0)).sum(axis=1, dtype=np.int32)
        return 1 - 2 * different / numbers

    return SmallVectors(np.packbits(vectors > 0, axis=1), similar, 0)


def first_numbers(vectors: np.ndarray, length: int) -> SmallVectors:
    """Cuts the end off and makes the rest length 1 again."""
    return SmallVectors(
        of_length_one(vectors[:, :length]), lambda question, codes: codes @ of_length_one(question[:length]), 0
    )


def best_directions(
    vectors: np.ndarray, length: int, code: Callable[[np.ndarray], SmallVectors] = exact
) -> SmallVectors:
    """Principal component analysis (PCA): turns the vectors so that the first numbers hold as much as possible.

    The mean is not subtracted, because the search compares directions from the origin.
    """
    _, directions = np.linalg.eigh(vectors.T.astype(np.float64) @ vectors)
    turn = directions[:, ::-1][:, :length].astype(np.float32)
    small = code(of_length_one(vectors @ turn))
    return SmallVectors(
        small.codes,
        lambda question, codes: small.similar(of_length_one(question @ turn), codes),
        small.shared + turn.nbytes,
    )


def variants(vectors: np.ndarray, lengths: Sequence[int] = LENGTHS) -> Dict[str, SmallVectors]:
    full, shorter = lengths[0], lengths[1:]
    middle = shorter[len(shorter) // 2]
    return {
        f"{full} numbers, float": exact(vectors),
        f"{full} numbers, 8 bits": eight_bits(vectors),
        f"{full} numbers, 1 bit": one_bit(vectors),
        **{f"first {length} numbers, float": first_numbers(vectors, length) for length in shorter},
        **{f"PCA to {length} numbers, float": best_directions(vectors, length) for length in shorter},
        f"PCA to {middle} numbers, 8 bits": best_directions(vectors, middle, eight_bits),
    }


def search(
    small: SmallVectors, vectors: np.ndarray, question: np.ndarray, rows: np.ndarray, limit: int, factor: int
) -> Tuple[np.ndarray, np.ndarray]:
    """The best allowed rows and their similarity. With a factor above 1, the exact vectors decide at the end."""
    scores = small.similar(question, small.codes[rows])
    best = np.argsort(-scores, kind="stable")[: limit * factor]
    if factor > 1:
        again = vectors[rows[best]] @ question
        order = np.argsort(-again, kind="stable")[:limit]
        return rows[best[order]], again[order]
    return rows[best], scores[best]


def recall(
    small: SmallVectors, vectors: np.ndarray, question: np.ndarray, rows: np.ndarray, limit: int, factor: int
) -> float:
    """The share of the exact best passages that is found. An equally similar passage counts, as for equal texts."""
    limit = min(limit, len(rows))
    worst = np.sort(vectors[rows] @ question)[-limit]
    found, _ = search(small, vectors, question, rows, limit, factor)
    # The last digits of a product depend on how many rows are multiplied at once, so there must be some room
    return float(np.mean(vectors[found] @ question >= worst - 1e-6))


def measure(
    vectors: np.ndarray,
    questions: np.ndarray,
    groups: List[str],
    allowed: Dict[str, np.ndarray],
    lengths: Sequence[int] = LENGTHS,
) -> Dict:
    """Bytes, recall for each set of allowed rows, and milliseconds, for each kind of small vectors."""
    group_of = {str(number): group for number, group in enumerate(groups)}
    everything = next(iter(allowed.values()))
    result = {"passages": len(vectors), "allowed": {name: len(rows) for name, rows in allowed.items()}, "rows": {}}
    result["questions"] = len(questions)
    for name, small in variants(vectors, lengths).items():
        stored = small.codes.nbytes
        row = {"bytes": stored / len(vectors), "total": stored + small.shared, "recall": {}, "ms": {}}
        for who, rows in allowed.items():
            for factor in FACTORS:
                found = {str(i): recall(small, vectors, q, rows, TOP, factor) for i, q in enumerate(questions)}
                row["recall"][who, factor] = bootstrap_mean(found, group_of)
        for factor in (1, 10):
            times = []
            for question in questions:
                begin = time.perf_counter()
                search(small, vectors, question, everything, TOP, factor)
                times.append(time.perf_counter() - begin)
            row["ms"][factor] = 1000 * float(np.median(times))
        result["rows"][name] = row
    return result


# --- report ----------------------------------------------------------------------------------------------------------

def _size(count: float) -> str:
    return f"{count / 1e6:.2f} MB"


def _signed(value: float) -> str:
    return f"{round(value, 3) + 0.0:+.3f}"


def _recall_table(result: Dict, who: str) -> List[str]:
    exact_name, again = next(iter(result["rows"])), " | ".join(f"x{factor} compared again" for factor in FACTORS[1:])
    lines = [
        f"### {who}: {result['allowed'][who]:,} passages",
        "",
        f"| Stored as | Small vectors only | 95 % interval | {again} |",
        "|---|---:|---:|" + "---:|" * len(FACTORS[1:]),
    ]
    for name, row in result["rows"].items():
        alone = row["recall"][who, 1]
        again = " | ".join(f"{row['recall'][who, factor].mean:.3f}" for factor in FACTORS[1:])
        between = "the exact search itself" if name == exact_name else f"{alone.low:.3f} to {alone.high:.3f}"
        lines.append(f"| {name} | {alone.mean:.3f} | {between} | {again} |")
    return [*lines, ""]


def _end_section(end: Dict[str, Dict[str, Dict[str, float]]], groups: Dict[str, str]) -> List[str]:
    names = list(end)
    base = end[names[0]]
    lines = [
        "## The whole search with these vectors",
        "",
        "The real search with BM25, the graph and the reranker, and only the vectors of the dense search replaced. The "
        f"scores count {len(base['hit'])} questions that the documents answer. The first row is the exact search, and "
        "the brackets hold the 95 % interval of the difference to it. These variants were chosen before their scores "
        "were known.",
        "",
        "| Dense search with | Evidence recall | Difference | Hit | MRR | Difference |",
        "|---|---:|---|---:|---:|---|",
    ]
    for name, scores in end.items():
        mean = {key: sum(scores[key].values()) / len(scores[key]) for key in END_SCORES}
        cells = {}
        for key in ("evidence_recall", "mrr"):
            if scores[key] == base[key]:
                cells[key] = "none on any question"
                continue
            d = bootstrap_difference(base[key], scores[key], groups)
            cells[key] = f"{_signed(d.mean)} ({_signed(d.low)} to {_signed(d.high)})"
        if name == names[0]:
            cells = dict.fromkeys(cells, "")
        lines.append(
            f"| {name} | {mean['evidence_recall']:.3f} | {cells['evidence_recall']} | {mean['hit']:.3f} | "
            f"{mean['mrr']:.3f} | {cells['mrr']} |"
        )
    return [*lines, ""]


def _meaning(result: Dict, end: Dict) -> List[str]:
    rows, who = result["rows"], next(iter(result["allowed"]))
    names = list(rows)
    whole, bits8, bits1 = names[:3]
    shorter = [name for name in names if name.startswith("first")]
    turned = [name for name in names if name.startswith("PCA") and name.endswith("float")]

    def found(name: str, factor: int = 1) -> str:
        return f"{rows[name]['recall'][who, factor].mean:.1%}"

    def million(name: str) -> str:
        return f"{rows[name]['bytes'] / 1000:.2f} GB"

    cut, best = (names_[len(names_) // 2] for names_ in (shorter, turned))
    return [
        "## What it means",
        "",
        f"- **8 bits** need {rows[bits8]['bytes'] / rows[whole]['bytes']:.0%} of the memory and find {found(bits8)} of "
        "the exact best passages, without any help from the exact vectors.",
        f"- **1 bit** alone finds {found(bits1)}. With x{FACTORS[-1]} compared again it is "
        f"{found(bits1, FACTORS[-1])}, so this only works with the exact vectors on a disk.",
        f"- **Cutting the end off** does harm with this model: the {cut.split(',')[0]} find {found(cut)}. After a PCA, "
        f"the same number of numbers finds {found(best)}. With x4 compared again it is {found(cut, 4)} and "
        f"{found(best, 4)}.",
        f"- **When it pays off:** here all exact vectors together need {_size(rows[whole]['total'])}, so there is "
        f"nothing to save. For a million passages it would be {million(whole)} as floats, {million(bits8)} with 8 bits "
        f"and {million(bits1)} with 1 bit. This is only the bytes per vector times a million, not a measurement.",
        "",
        "## How far to trust this",
        "",
        "- A dense search in a million passages has more near misses. The share that is found there can be lower.",
        f"- {len(end) - 1} variants were compared with the exact search on {len(next(iter(end.values()))['hit'])} "
        "questions. With so many comparisons, one or two look better or worse by luck. Smaller vectors hold less "
        "information, so do not read a higher score as an improvement.",
        "- BM25, the graph and the reranker repair a part of what the small vectors miss. The last table shows this "
        "whole search and not the vectors alone.",
        "- The ranges and the PCA were learned from the same passages that are searched. New documents of another kind "
        "could need new ones.",
        "- Nothing in the app was changed because of this report.",
        "",
    ]


def vector_size_report(result: Dict, end: Dict[str, Dict[str, Dict[str, float]]], groups: Dict[str, str]) -> str:
    rows = result["rows"]
    whole = next(iter(rows.values()))
    lines = [
        "# Smaller vectors for the dense search",
        "",
        "## What was measured",
        "",
        f"- The {result['passages']:,} real passages and the {result['questions']} `dev` questions, with the embedding "
        "model of the app.",
        f"- **Passages found (recall@{TOP}):** the share of the {TOP} most similar passages of the exact search that "
        "the small vectors also find. It says nothing about the right answer. The last table does.",
        "- **8 bits:** the range of each number is cut into 255 steps. The question stays exact.",
        "- **1 bit:** only the sign of each number stays, and the search counts how many signs differ.",
        "- **First numbers:** the end of each vector is cut off. The model `all-MiniLM-L6-v2` was not trained for "
        "this. Models that were (called Matryoshka) put the most important information first.",
        "- **PCA:** a rotation that is learned from the stored vectors and moves most of the information to the front.",
        "- **x4 compared again:** the small vectors choose 4 times as many passages as needed, and the exact vectors "
        "choose the best of these.",
        "",
        "## Memory and time",
        "",
        "| Stored as | Bytes per vector | All passages | Smaller by | ms per question | ms with x10 compared again |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        lines.append(
            f"| {name} | {row['bytes']:.0f} | {_size(row['total'])} | {whole['bytes'] / row['bytes']:.3g}x | "
            f"{row['ms'][1]:.2f} | {row['ms'][10]:.2f} |"
        )
    lines += [
        "",
        "The sizes include what is stored once, such as the ranges or the rotation. The times are medians with plain "
        "numpy on one laptop, for a reader with all rights. Numpy turns 8-bit numbers into floats before it multiplies "
        "them, so a real vector database is faster there. Do not use these times to compare databases.",
        "",
        "**The memory is only saved if the exact vectors are not in memory.** To compare again, the exact vectors must "
        f"still exist, here {_size(whole['total'])}. If they lie on a disk, only the small ones need memory, and each "
        "question reads a few exact ones from the disk. That reading is not part of the times above, because here "
        "everything was in memory. If both are in memory, the small vectors cost extra memory.",
        "",
        "## Passages found",
        "",
        "The rights are checked first, as in the app, so a reader with few passages searches only among those. The "
        "ranges and the rotation were learned from all passages.",
        "",
    ]
    for who in result["allowed"]:
        lines += _recall_table(result, who)
    lines += [*_end_section(end, groups), *_meaning(result, end)]
    return "\n".join(lines)
