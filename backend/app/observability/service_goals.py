"""The goals of the service, and how many requests missed them.

A goal such as 99 % leaves a budget: 1 % of the requests may fail. The rules in observability/service_goals.yml raise an
alert when this budget is used up too fast, and not at every single mistake.

There are two goals for each kind of request, because "it works" needs a stricter one. With only one goal of 95 %, a
complete outage would raise an alert after 43 minutes. With 99 % it takes about 9.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, NamedTuple, Optional

now = time.perf_counter
_request: ContextVar[Optional[Dict[str, Any]]] = ContextVar("request", default=None)


class Goal(NamedTuple):
    target: float
    text: str


# Two seconds is the limit of the load test (evals/reports/load-test.md). Thirty seconds is what 95 % of the saved
# answers to the dev questions needed on a laptop. With a faster model server, lower it.
LIMITS = {"search": 2.0, "answer": 30.0}
PATHS = {"/retrieve": "search", "/query-stream": "answer", "/agent/query": "answer"}
GOALS = {
    "search_works": Goal(0.99, "searches without a server error"),
    "search_fast": Goal(0.95, f"working searches within {LIMITS['search']:g} seconds"),
    "answer_works": Goal(0.99, "answers without a server error that a language model wrote"),
    "answer_fast": Goal(0.95, f"working answers that are complete within {LIMITS['answer']:g} seconds"),
}


@contextmanager
def watch() -> Iterator[Dict[str, Any]]:
    """Everything inside belongs to one request, also in other threads, because they get a copy of the context."""
    request: Dict[str, Any] = {"fallback": False}
    token = _request.set(request)
    try:
        yield request
    finally:
        _request.reset(token)


def note_fallback() -> None:
    """The language model gave no answer, so the caller gets copied passages with status 200."""
    request = _request.get()
    if request is not None:
        request["fallback"] = True


class GoalCounter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._totals = {goal: [0, 0] for goal in GOALS}  # requests, missed

    def add(self, kind: str, works: bool, seconds: float) -> None:
        with self._lock:
            self._add(f"{kind}_works", works)
            if works:  # a failure must not use up both budgets
                self._add(f"{kind}_fast", seconds <= LIMITS[kind])

    def _add(self, goal: str, good: bool) -> None:
        self._totals[goal][0] += 1
        self._totals[goal][1] += not good

    def totals(self) -> Dict[str, List[int]]:
        with self._lock:
            return {goal: list(numbers) for goal, numbers in self._totals.items()}

    def prometheus_lines(self) -> List[str]:
        totals = self.totals()
        return [
            "# HELP rag_goal_requests_total Requests that count for a goal of the service.",
            "# TYPE rag_goal_requests_total counter",
            *(f'rag_goal_requests_total{{goal="{goal}"}} {requests}' for goal, (requests, _) in totals.items()),
            "# HELP rag_goal_missed_total Requests that missed the goal.",
            "# TYPE rag_goal_missed_total counter",
            *(f'rag_goal_missed_total{{goal="{goal}"}} {missed}' for goal, (_, missed) in totals.items()),
            "# HELP rag_goal_target Share of requests that should meet the goal.",
            "# TYPE rag_goal_target gauge",
            *(f'rag_goal_target{{goal="{name}"}} {goal.target}' for name, goal in GOALS.items()),
        ]


goal_counter = GoalCounter()


class ServiceGoals:
    """Measures a request until the last part of its answer has left, so that a streamed answer counts completely.

    Mistakes of the caller (status 4xx) say nothing about the service. A caller who leaves early is not counted either.
    """

    def __init__(self, app: Any, counter: GoalCounter = goal_counter) -> None:
        self.app, self.counter = app, counter

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        kind = PATHS.get(scope.get("path", "")) if scope["type"] == "http" else None
        if kind is None:
            return await self.app(scope, receive, send)
        started, status, done = now(), 0, False
        with watch() as request:

            async def watched(message: Dict[str, Any]) -> None:
                nonlocal status, done
                if message["type"] == "http.response.start":
                    status = message["status"]
                await send(message)
                if message["type"] == "http.response.body" and not message.get("more_body"):
                    done = True
                    if not 400 <= status < 500:
                        self.counter.add(kind, status < 500 and not request["fallback"], now() - started)

            try:
                await self.app(scope, receive, watched)
            except Exception:
                if not done:
                    self.counter.add(kind, False, now() - started)
                raise
