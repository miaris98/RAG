"""The check of a new Milvus version. The numbers come from a real Milvus, these tests check how they are counted."""

import random

import numpy as np

from app.evaluation.milvus_study import CALLERS, milvus_report, random_rights, readable, share_found


def test_a_passage_with_the_same_similarity_counts_as_found():
    """Two equal passages: Milvus may return either of them."""
    similar = {"a": 0.9, "b": 0.8, "copy of b": 0.8, "c": 0.1}
    assert share_found(["a", "b"], similar, best=2) == share_found(["a", "copy of b"], similar, best=2) == 1.0
    assert share_found(["a", "c"], similar, best=2) == 0.5
    assert share_found([], similar, best=2) == 0.0


def test_missing_passages_count_even_if_the_caller_may_read_only_a_few():
    assert share_found(["a"], {"a": 0.9, "b": 0.2}, best=10) == 0.5
    assert share_found([], {}, best=10) == 1.0, "nothing to find"


def test_one_passage_twice_is_not_two():
    assert share_found(["a", "a"], {"a": 0.9, "b": 0.8}, best=2) == 0.5


def test_the_random_rights_are_the_same_in_every_run_and_leave_some_callers_with_little():
    rights = random_rights(5000, seed=1)
    assert rights == random_rights(5000, seed=1) != random_rights(5000, seed=2)
    dice = random.Random(3)
    counts = [len(readable(rights, *dice.choice(CALLERS))) for _ in range(200)]
    assert min(counts) < 100 and max(counts) > 500
    tenant, roles = CALLERS[0]
    for row in readable(rights, tenant, roles):
        assert rights[row][0] == tenant and set(roles) & set(rights[row][1])


ROW = {
    "passages": 5167, "stored_s": 3.2, "same": 64, "as_good": 65, "questions": 65, "loaded_s": 1.5, "came_back": 5167, "vectors_right": True,
    "new_found": True, "erased_gone": True, "memory_mb": {"new": {"milvus": 900, "etcd": 40, "minio": 80}, "restarted": {"milvus": 700}},
    "looks": {when: {"all": 1.0, "few": 0.998, "worst": 0.9, "forbidden": 0, "ms": 4.2} for when in ("new", "settled", "restarted")},
    "without_our_setting": {"all": 0.8, "few": 0.7, "worst": 0.2, "forbidden": 0, "ms": 4.0},
    "old_faults": {"the usual index": 0.34, "vectors with COSINE": False, "delete by filter": True},
}  # fmt: skip


def test_the_report_shows_every_version_and_every_moment():
    text = milvus_report({"v2.3.0": ROW, "v3.0.8": {**ROW, "same": 63}}, "a laptop")
    for part in ("v2.3.0", "v3.0.8", "65 of 65", "64 of 65", "63 of 65", "0.998", "0.900", "0.800 | 0.700 | 0.200", "900", "right after storing", "after a restart"):
        assert part in text, part


def test_a_forbidden_passage_or_a_lost_one_is_named_in_the_first_lines():
    looks = {**ROW["looks"], "settled": {**ROW["looks"]["settled"], "forbidden": 3}}
    first = milvus_report({"v9": {**ROW, "looks": looks, "came_back": 5000}}, "a laptop").split("## ")[1]
    assert "v9 returned 3 forbidden passages" in first and "v9 lost 167 passages" in first
    worse = milvus_report({"v9": {**ROW, "as_good": 60}}, "a laptop").split("## ")[1]
    assert "v9 found worse passages than the search in memory for 5 questions" in worse
    assert "No version returned a forbidden passage" in milvus_report({"v3.0.8": ROW}, "a laptop")


def test_the_exact_answer_is_calculated_without_milvus():
    from app.evaluation.milvus_study import similarities

    vectors = np.array([[1, 0], [0, 2]], dtype=np.float32)
    assert similarities([3, 0], vectors, ["x", "y"], [0, 1]) == {"x": 1.0, "y": 0.0}
