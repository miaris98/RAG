"""What several API processes have to know together: used tokens, the rate limit, saved answers, the audit log, and the
texts that the app keeps for a while.

Without REDIS_URL, all of it is in the memory of the one process. With it, all of it is in Redis, so a request may reach
any process. If Redis does not answer, StateDown follows, and the API says 503. Nothing silently goes back to the memory:
then a used token would work again, and an erased text could come back.
"""

from __future__ import annotations

import copy
import json
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterable, Iterator, List, NamedTuple, Optional, Set, TypeVar
from weakref import WeakValueDictionary

import anyio.to_thread
from anyio import CapacityLimiter

try:
    import redis
except ImportError:
    redis = None  # type: ignore[assignment]  # only needed with REDIS_URL

from app.config import settings

when_back: List[Callable[[], Any]] = []  # runs in a thread as soon as Redis answers again after a failure
REST_S = 2.0  # after a failure, Redis is left alone for so long, or every request would wait for one that hangs
CONNECT_S, ANSWER_S = 0.5, 2.0
Found = TypeVar("Found")


class OutOfReach(RuntimeError):
    """A store that all API processes need does not answer. The API says 503, and the caller may try again."""


class StateDown(OutOfReach):
    def __init__(self) -> None:
        super().__init__("Redis holds what the processes share and does not answer. Try again in a moment.")


class Connection:
    def __init__(self, address: str) -> None:
        from redis.backoff import NoBackoff
        from redis.retry import Retry

        self._client = redis.Redis.from_url(
            address, decode_responses=True, socket_connect_timeout=CONNECT_S, socket_timeout=ANSWER_S, retry=Retry(NoBackoff(), 1)
        )
        self._next_try = 0.0
        self._was_away = False

    def ask(self, action: Callable[[Any], Found]) -> Found:
        if time.monotonic() < self._next_try:
            raise StateDown()
        try:
            found = action(self._client)
        except redis.RedisError as error:
            # An address can hold a password. The messages of the client only name host and port
            print(f"[shared state] Redis did not work: {error}", file=sys.stderr)
            if isinstance(error, (redis.ConnectionError, redis.TimeoutError)):
                self._next_try, self._was_away = time.monotonic() + REST_S, True
            raise StateDown() from error
        if self._was_away:
            self._was_away = False
            for work in when_back:
                threading.Thread(target=work, daemon=True).start()
        return found

    def answers(self) -> bool:
        """For the monitoring."""
        try:
            return bool(self.ask(lambda client: client.ping()))
        except StateDown:
            return False


connection: Optional[Connection] = Connection(settings.redis_url) if settings.redis_url else None


def forget_old_bytes() -> None:
    """Redis writes every change into a file, and an erased text stays there until Redis writes the file anew. This asks
    for it. It may already be doing so, and the next erasure asks again."""
    if connection is not None:
        try:
            connection.ask(lambda client: client.bgrewriteaof())
        except StateDown:
            pass


def name(*parts: str) -> str:
    return ":".join(("rag", *parts))


_few_threads: Optional[CapacityLimiter] = None


async def off_the_loop(work: Callable[..., Found], *given: Any) -> Found:
    """A question to Redis must not stop all other requests. It has threads of its own, because long searches can take all
    the usual ones. Without Redis the work is only a look into the memory."""
    global _few_threads
    if connection is None:
        return work(*given)
    _few_threads = _few_threads or CapacityLimiter(16)
    return await anyio.to_thread.run_sync(lambda: work(*given), limiter=_few_threads)


# --- texts that are kept for a while ---


class _Kept(NamedTuple):
    value: Dict[str, Any]
    documents: Set[str]
    person: str


Change = Callable[[Dict[str, Any]], Any]


def _too_many(owners: Dict[str, str], excess: int, fair: bool) -> List[str]:
    """`owners` begins with the oldest. If it has to be fair, the one with the most loses the oldest."""
    if not fair:
        return list(owners)[:excess]
    gone: List[str] = []
    for _ in range(excess):
        greedy = Counter(owner for key, owner in owners.items() if key not in gone).most_common(1)[0][0]
        gone.append(next(key for key, owner in owners.items() if owner == greedy and key not in gone))
    return gone


class _InMemory:
    def __init__(self, most: Optional[int], fair: bool) -> None:
        self._most, self._fair = most, fair
        self._lock = threading.RLock()
        self._kept: Dict[str, _Kept] = {}
        self._changes = (0, 0.0)

    def _note_change(self) -> None:
        self._changes = (self._changes[0] + 1, time.time())

    def put(self, key: str, value: Dict[str, Any], documents: Iterable[str], person: str) -> None:
        with self._lock:
            self._kept.pop(key, None)
            self._kept[key] = _Kept(copy.deepcopy(value), set(documents), person)
            self._note_change()
            if self._most and (excess := len(self._kept) - self._most) > 0:
                owners = {one: kept.person for one, kept in self._kept.items()}
                for one in _too_many(owners, excess, self._fair):
                    del self._kept[one]

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._kept[key].value) if key in self._kept else None

    def change(
        self, key: str, change: Change, documents: Iterable[str], start: Optional[Dict[str, Any]], emptied: bool
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            if key not in self._kept:
                if start is None:
                    return None
                self.put(key, start, (), "")
            kept = self._kept[key]
            change(kept.value)
            if emptied:
                kept.documents.clear()
            kept.documents.update(documents)
            self._note_change()
            return copy.deepcopy(kept.value)

    def delete(self, keys: Iterable[str]) -> int:
        with self._lock:
            found = sum(self._kept.pop(key, None) is not None for key in keys)
            if found:
                self._note_change()
            return found

    def newest(self, limit: Optional[int]) -> List[Dict[str, Any]]:
        with self._lock:
            values = [kept.value for kept in reversed(self._kept.values())]
            return copy.deepcopy(values[:limit])

    def keys(self) -> List[str]:
        with self._lock:
            return list(self._kept)

    def quoting(self, doc_id: str) -> List[str]:
        with self._lock:
            return [key for key, kept in self._kept.items() if doc_id in kept.documents]

    def of(self, person: str) -> List[str]:
        with self._lock:
            return [key for key, kept in self._kept.items() if kept.person == person]

    def changes(self) -> Any:
        return self._changes

    def clear(self) -> None:
        with self._lock:
            self._kept.clear()
            self._changes = (0, 0.0)


class _InRedis:
    """Each value has a key of its own. `about` holds for all of them the documents and the person, so an erasure does not
    have to read the texts. `order` holds the time of each."""

    def __init__(self, shelf: str, most: Optional[int], fair: bool) -> None:
        self._most, self._fair = most, fair
        self._item = lambda key: name(shelf, "item", key)
        self._about, self._order, self._changed = (name(shelf, part) for part in ("about", "order", "changed"))

    @staticmethod
    def _ask(action: Callable[[Any], Found]) -> Found:
        if connection is None:
            raise StateDown()
        return connection.ask(action)

    def _note_change(self, pipe: Any) -> None:
        pipe.hincrby(self._changed, "count", 1)
        pipe.hset(self._changed, "at", time.time())

    def put(self, key: str, value: Dict[str, Any], documents: Iterable[str], person: str) -> None:
        text, about = json.dumps(value), json.dumps([sorted(set(documents)), person])

        def write(client: Any) -> None:
            with client.pipeline() as pipe:
                pipe.set(self._item(key), text)
                pipe.hset(self._about, key, about)
                pipe.zadd(self._order, {key: time.time()})
                self._note_change(pipe)
                pipe.zcard(self._order)
                number = pipe.execute()[-1]
            if self._most and (excess := number - self._most) > 0:
                about_all = client.hgetall(self._about) if self._fair else {}
                oldest_first = client.zrange(self._order, 0, -1 if self._fair else excess - 1)
                owners = {one: json.loads(about_all[one])[1] if one in about_all else "" for one in oldest_first}
                self.delete(_too_many(owners, excess, self._fair))

        self._ask(write)

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        text = self._ask(lambda client: client.get(self._item(key)))
        return json.loads(text) if text else None

    def change(
        self, key: str, change: Change, documents: Iterable[str], start: Optional[Dict[str, Any]], emptied: bool
    ) -> Optional[Dict[str, Any]]:
        new = set(documents)

        def step(pipe: Any) -> Optional[Dict[str, Any]]:
            """Redis runs it again if somebody else changed the value in the meantime."""
            text = pipe.get(self._item(key))
            if text is None and start is None:
                return None
            value = json.loads(text) if text else copy.deepcopy(start)
            held, person = json.loads(pipe.hget(self._about, key) or '[[], ""]')
            change(value)
            pipe.multi()
            pipe.set(self._item(key), json.dumps(value))
            pipe.hset(self._about, key, json.dumps([sorted(new if emptied else new | set(held)), person]))
            pipe.zadd(self._order, {key: time.time()}, nx=True)
            self._note_change(pipe)
            return value

        return self._ask(lambda client: client.transaction(step, self._item(key), value_from_callable=True))

    def delete(self, keys: Iterable[str]) -> int:
        gone = list(keys)
        if not gone:
            return 0

        def remove(client: Any) -> int:
            with client.pipeline() as pipe:
                pipe.delete(*map(self._item, gone))
                pipe.hdel(self._about, *gone)
                pipe.zrem(self._order, *gone)
                self._note_change(pipe)
                return pipe.execute()[0]

        return self._ask(remove)

    def newest(self, limit: Optional[int]) -> List[Dict[str, Any]]:
        def read(client: Any) -> List[Optional[str]]:
            keys = client.zrevrange(self._order, 0, -1 if limit is None else max(0, limit - 1)) if limit != 0 else []
            return client.mget(list(map(self._item, keys))) if keys else []

        return [json.loads(text) for text in self._ask(read) if text]

    def keys(self) -> List[str]:
        return self._ask(lambda client: client.zrange(self._order, 0, -1))

    def _with(self, fits: Callable[[List[str], str], bool]) -> List[str]:
        about = self._ask(lambda client: client.hgetall(self._about))
        return [key for key, text in about.items() if fits(*json.loads(text))]

    def quoting(self, doc_id: str) -> List[str]:
        return self._with(lambda documents, person: doc_id in documents)

    def of(self, person: str) -> List[str]:
        return self._with(lambda documents, owner: owner == person)

    def changes(self) -> Any:
        found = self._ask(lambda client: client.hgetall(self._changed))
        return int(found.get("count", 0)), float(found.get("at", 0.0))

    def clear(self) -> None:
        self.delete(self.keys())
        self._ask(lambda client: client.delete(self._about, self._order, self._changed))


class Shelf:
    """Keeps dicts that JSON can hold, the newest `most` of them. It knows for each one the documents that it quotes and
    the person it belongs to, so that an erasure finds it. What somebody reads is a copy."""

    def __init__(self, shelf: str, most: Optional[int] = None, fair: bool = False) -> None:
        self._in_memory, self._in_redis = _InMemory(most, fair), _InRedis(shelf, most, fair)

    @property
    def _place(self) -> Any:
        return self._in_memory if connection is None else self._in_redis

    def put(self, key: str, value: Dict[str, Any], documents: Iterable[str] = (), person: str = "") -> None:
        self._place.put(key, value, documents, person)

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        return self._place.get(key)

    def change(
        self,
        key: str,
        change: Change,
        documents: Iterable[str] = (),
        start: Optional[Dict[str, Any]] = None,
        emptied: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Runs change(value), maybe more than once, and returns the new value. If the key is gone, nothing happens unless
        `start` says how it begins. `emptied`: the text is gone, so it quotes no document any more."""
        return self._place.change(key, change, documents, start, emptied)

    def delete(self, keys: Iterable[str]) -> int:
        return self._place.delete(keys)

    def newest(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        return self._place.newest(limit)

    def keys(self) -> List[str]:
        """The oldest first."""
        return self._place.keys()

    def quoting(self, doc_id: str) -> List[str]:
        return self._place.quoting(doc_id)

    def of(self, person: str) -> List[str]:
        return self._place.of(person)

    def changes(self) -> Any:
        """How often something changed, and when for the last time."""
        return self._place.changes()

    def clear(self) -> None:
        self._place.clear()

    def __len__(self) -> int:
        return len(self.keys())


# --- one at a time ---

_locks: "WeakValueDictionary[str, Any]" = WeakValueDictionary()  # one for each name, as long as somebody uses it
_look_at_locks = threading.Lock()


@contextmanager
def one_at_a_time(what: str, longest_s: float) -> Iterator[None]:
    """Others with the same name wait. In Redis, the lock ends after `longest_s`, in case its process has died."""
    if connection is None:
        with _look_at_locks:
            lock = _locks.setdefault(what, threading.Lock())
        with lock:
            yield
        return
    shared = connection.ask(lambda client: client.lock(name("lock", what), timeout=longest_s, sleep=0.05))
    connection.ask(lambda client: shared.acquire())
    try:
        yield
    finally:
        try:
            shared.release()
        except redis.RedisError as error:  # it is over anyway, and the work inside is done
            print(f"[shared state] a lock ended by itself: {error}", file=sys.stderr)
