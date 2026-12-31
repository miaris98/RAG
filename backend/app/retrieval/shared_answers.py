"""The answer cache in Redis, for semantic_cache.py. What each entry needs for a comparison lies in one place, because
every question reads all of them. The answers have places of their own, because they are large and only one is read."""

from __future__ import annotations

import base64
import json
from typing import Any, Collection, Dict, List, Optional

import numpy as np

from app import shared_state
from app.config import settings
from app.shared_state import name

ENTRIES, ARRIVALS = name("answers"), name("arrivals")


def _ask(action: Any) -> Any:
    if shared_state.connection is None:
        raise shared_state.StateDown()
    return shared_state.connection.ask(action)


def _place(entry_id: str) -> str:
    return name("answers", "item", entry_id)


def held() -> List[Dict[str, Any]]:
    """The oldest first, without the answers."""
    entries = [json.loads(text) for text in _ask(lambda client: client.hvals(ENTRIES))]
    for entry in entries:
        entry["vector"] = np.frombuffer(base64.b64decode(entry["vector"]), dtype=np.float32).tolist()
    return sorted(entries, key=lambda entry: entry["created_at"])


def answer(entry_id: str) -> Optional[Dict[str, Any]]:
    text = _ask(lambda client: client.get(_place(entry_id)))
    return json.loads(text) if text else None


def add(entry: Dict[str, Any], payload: Dict[str, Any], arrivals: Optional[int]) -> bool:
    """Not if a document came since `arrivals` was noted. Redis checks that in the same moment."""
    vector = base64.b64encode(np.asarray(entry["vector"], dtype=np.float32).tobytes()).decode("ascii")
    about, text = json.dumps({**entry, "vector": vector}), json.dumps(payload)
    seconds = int(3600 * settings.cache_max_age_hours) or None

    def step(pipe: Any) -> bool:
        if arrivals is not None and int(pipe.get(ARRIVALS) or 0) != arrivals:
            return False
        pipe.multi()
        pipe.set(_place(entry["entry_id"]), text, ex=seconds)
        pipe.hset(ENTRIES, entry["entry_id"], about)
        return True

    return _ask(lambda client: client.transaction(step, ARRIVALS, value_from_callable=True))


def drop(entry_ids: Collection[str]) -> int:
    if not entry_ids:
        return 0

    def remove(client: Any) -> int:
        with client.pipeline() as pipe:
            pipe.hdel(ENTRIES, *entry_ids)
            pipe.delete(*map(_place, entry_ids))
            return pipe.execute()[0]

    return _ask(remove)


def arrivals() -> int:
    return int(_ask(lambda client: client.get(ARRIVALS)) or 0)


def arrived() -> None:
    _ask(lambda client: client.incr(ARRIVALS))


def number() -> int:
    return _ask(lambda client: client.hlen(ENTRIES))
