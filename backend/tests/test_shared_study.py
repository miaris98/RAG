"""The study of the search without a memory. A real Milvus gives the numbers, these tests check how they are judged."""

import copy

from app.evaluation.shared_study import NO_GRAPH, SHARED, TODAY, difference, lists_alike, loses_too_much, shared_report

GROUPS = {f"q{number}": f"g{number}" for number in range(40)}


def scores(found: int) -> list:
    """The first `found` of 40 questions have their evidence."""
    return [[float(number < found)] * 4 for number in range(40)]


def run(today=30, no_graph=30, shared=30, **changes) -> dict:
    one = {"title": "The `dev` questions", "groups": GROUPS, "scores": {TODAY: scores(today), NO_GRAPH: scores(no_graph), SHARED: scores(shared)}}
    part = {"dense": 9.0, "words": 17.0, "graph": 22.0, "rest": 3.0}
    process = {"start": 900.0, "passages": 120.0, "searches": 15.0, "together": 1035.0}
    return {
        "version": "v9", "passages": 5160, "sets": {"dev": one, "latest": {**one, "title": "Others"}},
        "words": {"questions": 111, "limit": 10, "same": 106, "as_good": 111, "largest": 0.000002},
        "rights": {"callers": 300, "forbidden": 0, "share": 1.0, "worst": 0.9},
        "facts": {"forbidden_count": True, "erased_count": True},
        "times": {TODAY: part, NO_GRAPH: {**part, "graph": 0.0}, SHARED: {**part, "graph": 0.0, "words": 8.0}},
        "graph_reads": {"median": 4121, "most": 5145}, "while_writing": {"Session": 200.0, "Strong": 12.0},
        "memory": {"searches": 20, "memory": process, "milvus": {**process, "passages": 2.0, "together": 917.0}}, **changes,
    }  # fmt: skip


def test_passages_with_the_same_score_may_change_places():
    exact = {"a": 9.0, "b": 5.0, "c": 4.9999, "d": 1.0, "e": 4.9}
    assert lists_alike(exact, {"a": 9.0, "c": 5.0}, limit=2), "b and c are the same but for the last digits"
    assert not lists_alike(exact, {"a": 9.0, "e": 4.9}, limit=2)
    assert not lists_alike(exact, {"a": 9.0, "d": 5.0}, limit=2)
    assert not lists_alike(exact, {"a": 9.0}, limit=2), "one is missing"
    assert not lists_alike(exact, {"a": 9.0, "x": 5.0}, limit=2), "a passage without these words"
    assert lists_alike({}, {}, limit=2) and not lists_alike({}, {"x": 1.0}, limit=2)


def test_a_loss_that_the_interval_does_not_exclude_misses_the_goal():
    same = run()["sets"]["dev"]
    assert difference(same["scores"], TODAY, SHARED, 0, GROUPS) is None and not loses_too_much(None)
    worse = run(shared=28)["sets"]["dev"]  # 2 of 40 lost: exactly 0.05 on average, so the interval holds more
    gain = difference(worse["scores"], TODAY, SHARED, 0, GROUPS)
    assert gain.mean < 0 and loses_too_much(gain)
    assert not loses_too_much(difference(run(shared=33)["sets"]["dev"]["scores"], TODAY, SHARED, 0, GROUPS)), "a gain"


def first_lines(**changes) -> str:
    return shared_report(run(**changes), "a laptop").split("## ")[1]


def test_the_first_lines_name_the_two_decisions():
    assert "SC-5 is met" in first_lines() and "SC-5 is missed" in first_lines(shared=20)
    assert "does not move into Milvus" in first_lines() and "does not move" in first_lines(today=31), "one question is not clear"
    assert "graph moves into Milvus" in first_lines(today=39, no_graph=20, shared=39)
    forbidden = first_lines(rights={"callers": 300, "forbidden": 4, "share": 1.0, "worst": 1.0})
    assert "keyword search:** 4" in forbidden


def test_a_loss_is_not_blamed_on_milvus_if_the_graph_is_the_reason():
    text = first_lines(today=31)
    assert "without the graph:** the same for every question" in text and "4,121 or more of the 5,160 passages" in text


def test_the_report_shows_the_numbers():
    text = shared_report(run(), "a laptop")
    for part in ("5,160", "106 of 111", "0.0002%", "200 ms", "12 ms", "120 MB", "2 MB", "Yes, as before", "Yes, until Milvus cleans up", "0.900", "51.0 ms", "20.0 ms"):
        assert part in text, part
    assert "They do not decide anything here" in text and "simulated" in text


def test_the_report_changes_nothing_in_the_saved_numbers():
    saved = run()
    before = copy.deepcopy(saved)
    shared_report(saved, "a laptop")
    assert saved == before
