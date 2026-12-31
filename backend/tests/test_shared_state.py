"""What several API processes know together: in the memory of the one process, or in Redis (specification 003, step 5)."""

import threading

import pytest

from app import shared_state
from app.shared_state import Shelf, StateDown


@pytest.fixture(params=["memory", "redis"])
def place(request):
    """Every rule holds in both places."""
    if request.param == "redis":
        request.getfixturevalue("redis_used")
    return request.param


def at_once(number, work):
    """Runs work(0), work(1), ... in threads and returns what they gave back."""
    found = [None] * number

    def one(place):
        found[place] = work(place)

    threads = [threading.Thread(target=one, args=(place,)) for place in range(number)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return found


def test_a_shelf_keeps_the_newest_ones(place):
    shelf = Shelf("test", most=3)
    for number in range(5):
        shelf.put(f"k{number}", {"number": number})
    assert len(shelf) == 3 and shelf.keys() == ["k2", "k3", "k4"]
    assert [one["number"] for one in shelf.newest(2)] == [4, 3] and len(shelf.newest()) == 3
    assert shelf.get("k0") is None and shelf.get("k4") == {"number": 4}
    shelf.clear()
    assert len(shelf) == 0 and shelf.newest() == [] and shelf.quoting("any") == []


def test_nobody_can_push_out_the_things_of_others(place):
    """The one with the most loses the oldest."""
    shelf = Shelf("test", most=3, fair=True)
    shelf.put("important", {}, person="a")
    for number in range(9):
        shelf.put(f"spam-{number}", {}, person="b")
    assert shelf.keys() == ["important", "spam-7", "spam-8"]


def test_a_shelf_knows_whose_text_it_keeps_and_what_it_quotes(place):
    shelf = Shelf("test")
    shelf.put("one", {"text": "x"}, documents=["d1", "d2"], person="anna")
    shelf.put("two", {"text": "y"}, documents=["d2"], person="ben")
    assert shelf.quoting("d1") == ["one"] and sorted(shelf.quoting("d2")) == ["one", "two"] and shelf.of("ben") == ["two"]
    shelf.change("two", lambda value: value.update(text="z"), documents=["d3"])
    assert shelf.quoting("d3") == ["two"] and "two" in shelf.quoting("d2") and shelf.get("two") == {"text": "z"}
    assert shelf.delete(["two", "not there"]) == 1 and shelf.quoting("d3") == [] and shelf.keys() == ["one"]


def test_a_change_never_brings_back_what_is_gone(place):
    shelf = Shelf("test")
    assert shelf.change("gone", lambda value: value.update(a=1)) is None and shelf.get("gone") is None
    assert shelf.change("new", lambda value: value.update(a=1), start={"b": 2}) == {"a": 1, "b": 2}
    assert shelf.get("new") == {"a": 1, "b": 2}


def test_no_change_is_lost_if_many_come_at_once(place):
    shelf = Shelf("test")
    shelf.put("count", {"n": 0})
    at_once(8, lambda _: [shelf.change("count", lambda value: value.update(n=value["n"] + 1)) for _ in range(5)])
    assert shelf.get("count") == {"n": 40}


def test_what_is_read_is_a_copy(place):
    shelf = Shelf("test")
    shelf.put("one", {"a": 1})
    shelf.get("one")["a"] = shelf.newest()[0]["a"] = 2
    assert shelf.get("one") == {"a": 1}


def test_shelves_do_not_mix(place):
    first, second = Shelf("first"), Shelf("second")
    first.put("k", {"a": 1})
    assert second.get("k") is None and len(second) == 0


def test_only_one_at_a_time(place):
    """Two quick clicks may reach two processes."""
    inside, most = [], []

    def work(_):
        with shared_state.one_at_a_time("approval", 30):
            inside.append(1)
            most.append(len(inside))
            threading.Event().wait(0.02)
            inside.pop()

    at_once(4, work)
    assert most == [1, 1, 1, 1]


def test_two_processes_see_the_same(redis_used, redis_address, monkeypatch):
    shelf = Shelf("test")
    shelf.put("k", {"from": "the first process"}, documents=["d"])
    monkeypatch.setattr(shared_state, "connection", shared_state.Connection(redis_address))
    assert Shelf("test").get("k") == {"from": "the first process"} and Shelf("test").quoting("d") == ["k"]


def test_without_redis_it_says_so_and_does_not_wait_long(monkeypatch, capsys):
    connection = shared_state.Connection("redis://:never-print-this@127.0.0.1:1/0")
    monkeypatch.setattr(shared_state, "connection", connection)
    for work in (lambda: Shelf("test").get("k"), lambda: Shelf("test").put("k", {}), lambda: len(Shelf("test"))):
        with pytest.raises(StateDown):
            work()
    with pytest.raises(StateDown), shared_state.one_at_a_time("approval", 30):
        pass
    said = capsys.readouterr().err
    assert not connection.answers() and said.count("Redis") == 1 and "never-print-this" not in said


def test_after_a_failure_redis_is_left_alone_for_a_moment(redis_used, monkeypatch):
    """Otherwise every request would wait for a Redis that hangs."""
    asked = []

    def fails(client):
        asked.append(1)
        raise shared_state.redis.TimeoutError("no answer")

    for _ in range(3):
        with pytest.raises(StateDown):
            redis_used.ask(fails)
    assert len(asked) == 1
    monkeypatch.setattr(shared_state, "REST_S", 0)
    redis_used._next_try = 0
    assert redis_used.ask(lambda client: client.ping()) and redis_used.answers()
