"""What the language model costs per question, by tenant and model.

The price list is model_prices.json, and MODEL_PRICES_FILE adds the owner's own prices. An unknown model or missing
token numbers give an unknown cost (None), never 0: a zero would hide the bill. Only the calls that write the answer
count. The judge, which grades a sample of the answers, does not.
"""

import ipaddress
import json
import math
import threading
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from app.config import settings

BUILT_IN_PRICES = Path(__file__).with_name("model_prices.json")
MAX_TENANTS = 20  # each tenant is a series of its own in Prometheus
OTHER_TENANTS = "(other)"
UNKNOWN: Tuple[Optional[float], str] = (None, "")


@dataclass(frozen=True)
class Price:
    input_per_million: float
    output_per_million: float
    currency: str
    date: str
    source: str
    local_only: bool = False  # free on an own server, but not at a provider of the same model

    def __post_init__(self):
        for amount in (self.input_per_million, self.output_per_million):
            is_number = isinstance(amount, (int, float)) and not isinstance(amount, bool)
            if not is_number or not math.isfinite(amount) or amount < 0:
                raise ValueError(f"a price must be a number from 0, not {amount!r}")
        if not all(isinstance(text, str) and text.strip() for text in (self.currency, self.date, self.source)):
            raise ValueError("a price needs its currency, date and source")


def _read(path: Path) -> Dict[str, Price]:
    models = json.loads(path.read_text(encoding="utf-8"))["models"]
    return {name: Price(**entry) for name, entry in models.items()}


@lru_cache(maxsize=8)
def load_prices(own_file: str) -> Dict[str, Price]:
    """Read once per start. If the owner's file is wrong, no price is known: the built-in ones may be outdated."""
    if not own_file:
        return _read(BUILT_IN_PRICES)
    try:
        return {**_read(BUILT_IN_PRICES), **_read(Path(own_file))}
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        print(f"[cost] MODEL_PRICES_FILE cannot be used, so every cost is unknown: {error}")
        return {}


def _is_own_server(address: str) -> bool:
    host = urlsplit(address).hostname or ""
    try:
        return ipaddress.ip_address(host).is_private  # includes this computer
    except ValueError:
        return host == "host.docker.internal" or (host != "" and "." not in host)  # such as "ollama" in Docker


def cost_of(
    model: str, tokens_in: int, tokens_out: int, prices: Dict[str, Price], server: str
) -> Tuple[Optional[float], str]:
    """The cost and its currency, or (None, "") if the price is unknown."""
    price = prices.get(model) or prices.get(model.removesuffix(":latest"))
    if price is None or (price.local_only and not _is_own_server(server)):
        return UNKNOWN
    amount = (tokens_in * price.input_per_million + tokens_out * price.output_per_million) / 1_000_000
    return round(amount, 10), price.currency


def cost_for_trace(tokens_in: int, tokens_out: int, uncounted_calls: int) -> Dict[str, Any]:
    """The fields of the trace. `uncounted_calls` are calls of the model that reported no token numbers."""
    amount, currency = cost_of(
        settings.llm_model, tokens_in, tokens_out, load_prices(settings.model_prices_file), settings.llm_api_base
    )
    if uncounted_calls:
        amount, currency = UNKNOWN
    elif not tokens_in and not tokens_out:
        amount = 0.0  # the model was not asked
    return {"llm_model": settings.llm_model, "cost": amount, "cost_currency": currency}


def _label(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class CostCounter:
    """Sums since the start of this process, as Prometheus expects from a counter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tenants: set = set()
        self._cost: Counter = Counter()
        self._unknown: Counter = Counter()
        self._tokens: Counter = Counter()

    def record(self, tenant: str, trace: Dict[str, Any]) -> None:
        model = trace.get("llm_model")
        if trace.get("cache_hit") or not model:
            return
        with self._lock:
            if tenant not in self._tenants and len(self._tenants) >= MAX_TENANTS:
                tenant = OTHER_TENANTS
            else:
                self._tenants.add(tenant)
            labels = f'model="{_label(model)}",tenant="{_label(tenant)}"'
            for kind, field in (("input", "tokens_in"), ("output", "tokens_out")):
                self._tokens[f'{labels},kind="{kind}"'] += trace[field]
            if trace["cost"] is None:
                self._unknown[labels] += 1
            elif trace["cost_currency"]:
                self._cost[f'{labels},currency="{_label(trace["cost_currency"])}"'] += trace["cost"]

    def prometheus_lines(self) -> List[str]:
        with self._lock:
            cost, unknown, tokens = dict(self._cost), dict(self._unknown), dict(self._tokens)
        return [
            "# HELP rag_llm_cost_total Money for the answers of the language model. Unknown costs are not in it.",
            "# TYPE rag_llm_cost_total counter",
            *(f"rag_llm_cost_total{{{labels}}} {round(amount, 10)}" for labels, amount in cost.items()),
            "# HELP rag_llm_cost_unknown_total Answers without a known cost: no price, or no token numbers.",
            "# TYPE rag_llm_cost_unknown_total counter",
            *(f"rag_llm_cost_unknown_total{{{labels}}} {count}" for labels, count in unknown.items()),
            "# HELP rag_llm_tokens_by_tenant_total Tokens of the language model by model and tenant.",
            "# TYPE rag_llm_tokens_by_tenant_total counter",
            *(f"rag_llm_tokens_by_tenant_total{{{labels}}} {count}" for labels, count in tokens.items()),
        ]


cost_counter = CostCounter()
