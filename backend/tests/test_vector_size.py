"""Smaller vectors: how many bytes they need, and which passages they still find."""

import numpy as np
import pytest

from app.evaluation import vector_size as vs


@pytest.fixture(scope="module")
def vectors():
    """Made-up vectors in 40 loose clusters. A few directions hold most of the information, as with real ones."""
    rng = np.random.default_rng(0)
    strength = 1 / np.sqrt(np.arange(1, 129))
    centres = rng.normal(size=(40, 128)) * strength
    return vs.of_length_one(np.repeat(centres, 25, axis=0) + 0.6 * rng.normal(size=(1000, 128)) * strength)


@pytest.fixture(scope="module")
def questions(vectors):
    rng = np.random.default_rng(1)
    return vs.of_length_one(vectors[::50] + 0.05 * rng.normal(size=(20, 128)))


ROWS = np.arange(1000)


def recall(small, vectors, questions, factor, rows=ROWS):
    return np.mean([vs.recall(small, vectors, question, rows, 10, factor) for question in questions])


def test_the_sizes_are_real(vectors):
    small_vectors = vs.variants(vectors, lengths=(128, 64, 32))
    sizes = {name: small.codes.nbytes / len(vectors) for name, small in small_vectors.items()}
    assert [sizes[f"128 numbers, {kind}"] for kind in ("float", "8 bits", "1 bit")] == [512, 128, 16]
    assert sizes["first 32 numbers, float"] == sizes["PCA to 32 numbers, float"] == 128


def test_eight_bits_give_nearly_the_same_similarity(vectors, questions):
    small = vs.eight_bits(vectors)
    assert small.codes.dtype == np.int8
    step = (vectors.max(axis=0) - vectors.min(axis=0)) / 255
    for question in questions:
        most = float(np.abs(question) @ step / 2) + 1e-5  # each number is off by at most half a step
        assert np.abs(small.similar(question, small.codes) - vectors @ question).max() <= most


def test_eight_bits_accept_a_number_that_is_always_the_same():
    vectors = np.array([[0.6, 0.8], [0.6, -0.8]], dtype=np.float32)
    small = vs.eight_bits(vectors)
    assert np.allclose(small.similar(vectors[0], small.codes), [1.0, -0.28], atol=1e-2)


def test_one_bit_counts_equal_signs():
    first = [1, 1, 1, 1, -1, -1, -1, -1]
    vectors = np.array([first, [-1, *first[1:]], [-number for number in first]], dtype=np.float32)
    small = vs.one_bit(vectors)
    assert small.codes.shape == (3, 1)
    assert small.similar(vectors[0], small.codes).tolist() == [1.0, 0.75, -1.0]


def test_comparing_again_exactly_never_hurts_and_all_candidates_give_the_exact_result(vectors, questions):
    for small in vs.variants(vectors, lengths=(128, 64, 32)).values():
        found = [recall(small, vectors, questions, factor) for factor in (1, 4, 10, 20, 100)]
        assert found == sorted(found) and found[-1] == 1.0
    bits = vs.one_bit(vectors)
    assert recall(bits, vectors, questions, 1) < recall(bits, vectors, questions, 10)


def test_the_best_directions_keep_more_than_the_first_numbers(vectors, questions):
    rng = np.random.default_rng(2)
    turn = np.linalg.qr(rng.normal(size=(128, 128)))[0].astype(np.float32)  # now no number matters more than another
    turned, asked = vectors @ turn, questions @ turn
    first, best = vs.first_numbers(turned, 32), vs.best_directions(turned, 32)
    assert recall(best, turned, asked, 1) > recall(first, turned, asked, 1) + 0.1


def test_only_allowed_rows_are_searched(vectors, questions):
    allowed = np.array([3, 8, 700, 41])
    for small in vs.variants(vectors, lengths=(128, 64, 32)).values():
        rows, scores = vs.search(small, vectors, questions[0], allowed, 10, 4)
        assert sorted(rows) == [3, 8, 41, 700] and list(scores) == sorted(scores, reverse=True)
        assert vs.recall(small, vectors, questions[0], allowed, 10, 1) == 1.0


def test_the_exact_search_finds_everything_for_every_reader(vectors, questions):
    for size in (11, 100, 333, 1000):
        assert recall(vs.exact(vectors), vectors, questions, 1, np.arange(size)) == 1.0


def test_an_equally_good_passage_counts_as_found():
    """Equal texts have equal vectors. It does not matter which of them is found."""
    vectors = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (5, 1))
    small = vs.SmallVectors(-np.arange(5.0)[:, None], lambda question, codes: -codes[:, 0], 0)  # prefers the last ones
    assert vs.recall(small, vectors, vectors[0], np.arange(5), 2, 1) == 1.0


def test_the_report_says_where_the_exact_vectors_must_be(vectors, questions):
    groups = [f"g{number // 2}" for number in range(20)]
    result = vs.measure(vectors, questions, groups, {"all": ROWS, "few": ROWS[:30]}, lengths=(128, 64, 32))
    end = {
        "exact": {"hit": {"a": 1.0, "b": 0.0}, "evidence_recall": {"a": 1.0, "b": 0.0}, "mrr": {"a": 1.0, "b": 0.0}},
        "small": {"hit": {"a": 1.0, "b": 1.0}, "evidence_recall": {"a": 1.0, "b": 0.5}, "mrr": {"a": 0.5, "b": 0.0}},
    }
    text = vs.vector_size_report(result, end, {"a": "g1", "b": "g2"})
    assert "disk" in text and "not trained" in text
    assert "| 128 numbers, 1 bit | 16 |" in text and "+0.25" in text and "\u2014" not in text
