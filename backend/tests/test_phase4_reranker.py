"""Phase 4: LoRA training of the reranker with hard negatives."""

import pytest

from finetuning.reranker import CONFIG, batches, mean_reciprocal_rank, rerank_rows

A = "The five functions are Identify, Protect, Detect, Respond, and Recover."
TWIN = "Identify, Protect, Detect, Respond, and Recover are the five functions of the framework core."


def question(**changes):
    return {
        "id": "q1", "side": "train", "question": "Which functions?", "quotes": {"1": [A]},
        "chunks": ["about tiers", f"so: {A}", "about profiles"], "source_chunks": [f"so: {A}"], **changes,
    }  # fmt: skip


def test_the_piece_with_the_quote_is_positive_and_the_other_found_pieces_are_hard_negatives():
    [row] = rerank_rows([question()], forbidden=[])
    assert row["positives"] == [f"so: {A}"] and row["negatives"] == ["about tiers", "about profiles"]
    assert row["found"] is True


def test_a_piece_that_says_the_same_is_not_a_negative():
    [row] = rerank_rows([question(chunks=[TWIN, "about tiers"])], forbidden=[])
    assert TWIN not in row["negatives"] and TWIN not in row["positives"]


def test_a_missed_piece_is_added_for_training_but_marked():
    [row] = rerank_rows([question(chunks=["about tiers", "about profiles"])], forbidden=[])
    assert row["positives"] == [f"so: {A}"] and row["found"] is False


def test_pieces_of_evaluation_questions_are_left_out():
    rows = rerank_rows([question(chunks=["secret evidence sentence", f"so: {A}", "x"])], forbidden=["secret evidence sentence"])
    assert rows[0]["negatives"] == ["x"]
    assert rerank_rows([question()], forbidden=[A]) == [], "nothing is left to learn from"


def test_every_batch_mixes_positives_and_negatives_and_can_be_repeated():
    rows = [
        {"question": f"q{i}", "positives": [f"p{i}"], "negatives": [f"n{i}-{j}" for j in range(9)], "found": True} for i in range(40)
    ]
    first = list(batches(rows, size=32, negatives=7, seed=1))
    assert first == list(batches(rows, size=32, negatives=7, seed=1)) != list(batches(rows, size=32, negatives=7, seed=2))
    assert sum(len(batch) for batch in first) == 40 * 8
    assert all({label for _, _, label in batch} == {0.0, 1.0} for batch in first)


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank([[(0.9, True), (0.1, False)], [(0.9, False), (0.5, True)]]) == pytest.approx(0.75)


def test_the_model_is_the_one_of_the_pipeline():
    from app.config import settings

    assert CONFIG["model"] == settings.reranker_model and len(CONFIG["revision"]) == 40
