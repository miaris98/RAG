"""The web search that the fixed pipeline and the agent share."""

from __future__ import annotations

from app.observability.metrics import web_circuit_breaker
from app.resilience import bulkhead_registry, chaos_controller, retry_with_backoff


def search_web(query: str) -> str:
    """Returns result snippets, or a sentence that says why there are none."""
    if not web_circuit_breaker.allow_request():
        return "External web search skipped (Circuit Breaker OPEN)."

    def ask_duckduckgo() -> str:
        from langchain_community.tools import DuckDuckGoSearchRun

        with bulkhead_registry.get("web_search").slot(timeout_sec=0.2):
            chaos_controller.maybe_inject("duckduckgo")
            return str(DuckDuckGoSearchRun().invoke(query)).strip()

    try:
        return retry_with_backoff(
            ask_duckduckgo, max_attempts=2, base_delay_sec=0.01, jitter_ratio=0.1, circuit_breaker=web_circuit_breaker
        )
    except Exception as exc:
        return f"External web search unavailable ({exc})."
