"""A time budget for one question. A step that takes too long is given up, so that the answer still comes in time.

Python cannot stop a thread. A step that is given up goes on in the background until it ends by itself, and nobody reads
its result. So a step must not change anything that the answer uses, and the number of such steps has a limit.
"""

from __future__ import annotations

import contextvars
import threading
import time
from concurrent.futures import Future, wait
from typing import Callable, List, Optional, TypeVar

from app.config import settings

T = TypeVar("T")
HALF = 0.5  # an optional step may use half of what is left, so that the steps after it get something too
FINISH_SECONDS = 0.1  # kept free for checking the sources and writing the trace
TOO_SHORT_SECONDS = 0.02
_running = threading.BoundedSemaphore(100)  # a search and its reranker need two, and the server answers 40 at once


class OutOfTime(Exception):
    """The step had to be given up, or did not even begin."""


class TimeBudget:
    """The clock runs from the moment this is made."""

    def __init__(self, milliseconds: int, from_caller: bool = True):
        self.milliseconds, self.from_caller = milliseconds, from_caller
        self.skipped: List[str] = []
        self._end = time.perf_counter() + milliseconds / 1000 - FINISH_SECONDS

    def left(self) -> float:
        """Seconds that a slow step may still use."""
        return self._end - time.perf_counter()

    def run(self, step: str, work: Callable[[], T], share: float = 1.0) -> T:
        """The result of `work`, or OutOfTime if it needs more than its share of the time that is left."""
        allowed = self.left() * share
        if allowed < TOO_SHORT_SECONDS or not _running.acquire(blocking=False):
            self.skip(step)
        result: Future = Future()
        context = contextvars.copy_context()  # the trace and the service goals find their request in it

        def in_background() -> None:
            try:
                result.set_result(context.run(work))
            except BaseException as error:
                result.set_exception(error)
            finally:
                _running.release()

        threading.Thread(target=in_background, name=f"budget-{step}", daemon=True).start()
        if not wait([result], timeout=allowed).done or isinstance(result.exception(), OutOfTime):
            self.skip(step)
        return result.result()

    def skip(self, step: str) -> None:
        self.note(step)
        raise OutOfTime(step)

    def note(self, step: str) -> None:
        if step not in self.skipped:
            self.skipped.append(step)


def budget_for(milliseconds: Optional[int]) -> Optional[TimeBudget]:
    """The budget of the caller, else that of the operator. None: a question may take as long as it needs."""
    if milliseconds:
        return TimeBudget(milliseconds)
    return TimeBudget(settings.time_budget_ms, from_caller=False) if settings.time_budget_ms > 0 else None


def within(budget: Optional[TimeBudget], step: str, work: Callable[[], T], share: float = 1.0) -> T:
    """Without a budget nothing changes: no thread and no limit."""
    return work() if budget is None else budget.run(step, work, share)
