"""An A/B test is written down before it starts. The code refuses an incomplete plan, and a plan that changes later."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.experiments.statistics import users_needed

PLAN_DIR = Path(__file__).parent / "plans"
MAIN_METRICS = ("satisfied", "supported")  # shares between 0 and 1, higher is better
GUARDRAILS = ("refused", "latency_ms", "tokens")  # lower is better
# What a variant may change. Tenant, roles and the protection against injections are not here on purpose.
SETTINGS = {"relevance_threshold": lambda value: isinstance(value, (int, float)) and 0 <= value <= 1}


@dataclass(frozen=True)
class Plan:
    name: str
    hypothesis: str
    treatment: Dict[str, Any]  # the settings of the new variant. Empty for an A/A test
    treatment_percent: int
    main_metric: str
    expected_baseline: float
    smallest_useful_effect: float
    users_per_variant: int
    guardrails: Dict[str, float]  # the largest increase that is still acceptable
    alpha: float = 0.05
    power: float = 0.8
    early_looks: bool = False  # the result may be read at any time. Costs wider intervals, and so more users at most

    @property
    def fingerprint(self) -> str:
        values = asdict(self)
        if not self.early_looks:
            del values["early_looks"]  # so that a test from before this field existed can go on
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode("utf-8")).hexdigest()

    @property
    def needed(self) -> int:
        return users_needed(self.expected_baseline, self.smallest_useful_effect, self.alpha, self.power, self.early_looks)

    @property
    def planned_users(self) -> Optional[int]:
        """Users of both variants together, for intervals that hold at every look. None: only one look, at the end."""
        smaller = min(self.treatment_percent, 100 - self.treatment_percent) / 100
        return round(self.users_per_variant / smaller) if self.early_looks else None


def check(values: Dict[str, Any]) -> Plan:
    unknown = sorted(set(values) - {field.name for field in fields(Plan)})
    if unknown:
        raise ValueError(f"Unknown fields in the plan: {', '.join(unknown)}")
    plan = Plan(**values)
    if not re.fullmatch(r"[a-z0-9-]{3,60}", plan.name):
        raise ValueError("The name may only hold small letters, digits and hyphens.")
    if not plan.hypothesis.strip():
        raise ValueError("Write down the hypothesis before the test starts.")
    if not 1 <= plan.treatment_percent <= 99:
        raise ValueError("treatment_percent must be between 1 and 99.")
    if not isinstance(plan.early_looks, bool):
        raise ValueError("early_looks must be true or false.")
    if plan.main_metric not in MAIN_METRICS:
        raise ValueError(f"'{plan.main_metric}' is no main metric. Choose one of {', '.join(MAIN_METRICS)}.")
    if not plan.guardrails or not set(plan.guardrails) <= set(GUARDRAILS):
        raise ValueError(f"Name at least one guardrail, from {', '.join(GUARDRAILS)}.")
    for name, value in plan.treatment.items():
        if name not in SETTINGS or not SETTINGS[name](value):
            raise ValueError(f"A variant cannot set {name} to {value!r}.")
    if plan.users_per_variant < plan.needed:
        raise ValueError(f"To see this effect, the test needs at least {plan.needed} users for each variant.")
    return plan


def load(name: str) -> Plan:
    if name not in names():
        raise ValueError(f"There is no plan '{name}'. Known plans: {', '.join(names()) or 'none'}.")
    plan = check(json.loads((PLAN_DIR / f"{name}.json").read_text(encoding="utf-8")))
    if plan.name != name:
        raise ValueError(f"The file {name}.json holds a plan with another name.")
    return plan


def names() -> List[str]:
    return sorted(path.stem for path in PLAN_DIR.glob("*.json"))
