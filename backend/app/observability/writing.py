"""Takes the time of a language model: how long until its first word, and how fast it writes after that.

The model sends its words one by one, but the user still gets the whole answer at the end. The app checks sources, links
and hidden marks first, and a word that somebody has read cannot be taken back. So these times say where the waiting
comes from, and how much earlier the first word could be shown at most.
"""

from __future__ import annotations

import time
from typing import Any, Optional, Tuple

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import Runnable


class BrokenOff(Exception):
    """The server stopped the reply in the middle, for example because the model wrote the same word again and again."""


class Writing(BaseCallbackHandler):
    raise_error = True  # otherwise the library would only log the end of the time

    def __init__(self, limit: Optional[float] = None):
        self._limit = limit
        self._asked = time.perf_counter()
        self.first: Optional[float] = None  # when the first word came, on the clock of time.perf_counter()
        self._last = 0.0

    def on_llm_new_token(self, token: Any, **_: Any) -> None:
        now = time.perf_counter()
        if self._limit and now - self._asked > self._limit:
            raise TimeoutError(f"The model was still writing after {self._limit:.1f} s.")
        if token:  # servers begin and end with empty pieces
            self.first = self.first or now
            self._last = now

    @property
    def wait(self) -> Optional[float]:
        """Seconds until the first word. None if the model does not send its words one by one."""
        return self.first - self._asked if self.first else None

    def tokens_per_second(self, tokens: int) -> Optional[float]:
        """After the first one. `tokens` comes from the server, because one piece can hold several."""
        writing = self._last - (self.first or 0.0)
        return (tokens - 1) / writing if self.first and tokens > 1 and writing > 0 else None


def _limit_of(model: Any) -> Optional[float]:
    """`bind(timeout=...)` goes before the limit that the model was made with."""
    bound = (getattr(model, "kwargs", None) or {}).get("timeout")
    limit = bound or getattr(getattr(model, "bound", model), "request_timeout", None)
    return limit if isinstance(limit, (int, float)) else None


def ask(model: Any, prompt: Any, **options: Any) -> Tuple[Any, Writing]:
    """The same reply as from `model.invoke`, and its times.

    A limit of the connection starts again with each word that arrives. Here `timeout` stays the limit for the whole
    reply. Only a model that stops in the middle can take up to twice as long.
    """
    writing = Writing(options.get("timeout") or _limit_of(model))
    if isinstance(model, Runnable):
        options.update(stream=True, stream_usage=True, config={"callbacks": [writing]})
    reply = model.invoke(prompt, **options)
    # With a whole reply, the server would answer with an error. Word by word, it just ends without saying why.
    about = getattr(reply, "response_metadata", None)
    if about and not about.get("finish_reason"):
        raise BrokenOff("The model server stopped the reply before its end.")
    return reply, writing
