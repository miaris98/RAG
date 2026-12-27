"""Learning the weights of the three searches, and measuring the gain on questions that were not used for it."""

import random

import numpy as np
import pytest

from app.evaluation import fusion_weights as fw
from app.evaluation.experiment import use_ci_substitutes
from app.models import ChunkRecord
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.explain import SearchWatch
from app.retrieval.hybrid import retrieval_engine


def made_up_cases(seed, count, dense_is_good):
    """SIMULATED: 30 passages, three searches with 10 hits each, and one right passage."""
    rng = random.Random(seed)
    cases = []
    for number in range(count):
        right = rng.randrange(30)
        lists = [rng.sample(range(30), 10) for _ in fw.SEARCHES]
        if dense_is_good:
            lists[0] = [right, *[other for other in lists[0] if other != right]][:10]
        candidates = [
            fw.Candidate(
                id=str(one), parent=str(one), text=f"text {one}", parts=frozenset({1} if one == right else ()),
                ranks=tuple(hits.index(one) + 1 if one in hits else None for hits in lists),
            )
            for one in range(30) if any(one in hits for hits in lists)
        ]
        cases.append(fw.Case(f"q{number}", f"group {number // 2}", 1, candidates, (0.3, 1.0, 1.0)))
    return cases


def gains(cases):
    result = fw.study(cases, repeats=4, ks=(60,))["mrr"]
    now = np.mean(result["app"])
    return np.mean(result["held_out"]) - now, np.mean(result["in_sample"]) - now, result


def test_a_planted_better_weight_is_found():
    held_out, in_sample, result = gains(made_up_cases(0, 40, dense_is_good=True))
    dense, bm25, graph = result["best"].weights
    assert dense > max(bm25, graph)
    assert held_out > 0.2 and in_sample >= held_out


def test_on_noise_the_gain_disappears_on_new_questions():
    both = [gains(made_up_cases(seed, 40, dense_is_good=False))[:2] for seed in range(12)]
    held_out, in_sample = np.mean(both, axis=0)
    assert in_sample > 0.03
    assert abs(held_out) < 0.02 < in_sample - held_out


def test_a_group_is_never_split_between_learning_and_testing():
    groups = ["a", "a", "a", "b", "c", "c", "d", "e", "f"]
    for number in range(5):
        parts = fw.folds(groups, 3, seed=number)
        assert sorted(q for part in parts for q in part) == list(range(9))
        owners = [{groups[q] for q in part} for part in parts]
        assert all(not a & b for i, a in enumerate(owners) for b in owners[i + 1:])
    assert fw.folds(groups, 3, seed=0) != fw.folds(groups, 3, seed=1)


def test_the_weights_are_chosen_without_the_questions_of_the_fold():
    """One question can only be answered with its own setting. Learning from the others can never find that."""
    scores = np.eye(6)  # setting i is right for question i only
    used, _ = fw.cross_validate(scores, [str(i) for i in range(6)], repeats=3, count=6)
    assert (used * scores).max() == 0.0 and np.allclose(used.sum(axis=0), 1)


def test_equal_scores_keep_the_setting_that_is_closest_to_the_app():
    assert fw.grid((60, 10))[0] == fw.Setting(fw.USUAL, 60)
    used, chosen = fw.cross_validate(np.ones((5, 4)), list("abcd"), repeats=2, count=2)
    assert set(chosen) == {0} and used[0].tolist() == [1.0] * 4


@pytest.fixture
def engine(monkeypatch):
    for name in ("_embeddings", "_embeddings_backend", "_reranker", "_reranker_backend"):
        monkeypatch.setattr(ModelRegistry, name, getattr(ModelRegistry, name))
    use_ci_substitutes()
    retrieval_engine.clear()
    rng = random.Random(0)
    words = "spare key drawer garden AegisPay vault lamp door blue Milvus safe room".split()
    texts = [
        " ".join(rng.choices(words, k=9)) if n % 5 else f"The spare key is in the blue drawer of room {n}"
        for n in range(60)
    ]
    retrieval_engine.add_chunks([
        ChunkRecord(
            chunk_id=f"c{n:02}", doc_id=f"d{n // 9}", parent_id=f"p{n // 2 if n < 20 else n}", title="t", source="s",
            content=text, parent_content=text, access_roles=["public"],
            metadata={"version": 1 + n % 3, "updated_at": 1.7e9 + n * 1e6},
        )
        for n, text in enumerate(texts)
    ])
    yield retrieval_engine
    retrieval_engine.clear()


@pytest.mark.parametrize("weights", [(1.0, 1.0, 0.85), (0.8, 1.6, 0.85), (0.0, 1.0, 0.3)])
def test_the_copy_of_the_fusion_gives_what_the_search_gives(engine, weights):
    sizes = []
    for question in ("Where is the spare key?", "AegisPay vault", "blue lamp in the garden room"):
        watch = SearchWatch()
        dense, sparse, graph = weights
        engine.retrieve(
            [question, "spare key"], user_roles=["public"], watch=watch,
            dense_weight=dense, sparse_weight=sparse, graph_weight=graph,
        )
        case = fw.case_from_watch("q", "g", watch, [("spare key",)], weights)
        assert case.parts == 1
        sizes.append((len(watch.fused), len(watch.merged), len(watch.pool)))
        assert [candidate.id for candidate in fw.fuse(case, weights, 60)] == [chunk.chunk_id for chunk in watch.pool]
    assert any(fused > merged > pool == fw.POOL for fused, merged, pool in sizes)  # every step had something to do


def test_a_search_can_be_switched_off():
    [case] = made_up_cases(0, 1, dense_is_good=True)
    alone = fw.fuse(case, (1.0, 0.0, 0.0), 60, switch_off=True)
    assert [candidate.ranks[0] for candidate in alone] == list(range(1, 11))
    assert len(fw.fuse(case, (1.0, 0.0, 0.0), 60)) == 15


def test_the_report_shows_the_gain_that_is_too_good_next_to_the_real_one():
    cases = made_up_cases(0, 20, dense_is_good=True)
    results, app = fw.study(cases, repeats=2, ks=(60,)), np.full((20, 2), 0.5)
    final = {setting: app + 0.25 for result in results.values() for setting in result["used"]}
    text = fw.fusion_report(results, cases, 25, app, final)
    assert text.count("| 0.750 | +0.250") == 4  # two rows and two scores after the reranker
    assert "Learned, on new questions" in text and "Learned, on the same questions" in text
    assert "Only dense" in text and "All equal" in text and "\u2014" not in text
