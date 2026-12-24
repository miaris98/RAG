"""Puts a user into a variant of the running experiment, and records what they saw."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, Optional

from app.config import settings
from app.experiments import plans
from app.experiments.store import experiment_store
from app.models import QueryInput
from app.resilience.progressive_delivery import feature_flags


@dataclass(frozen=True)
class Visit:
    experiment: str
    user: str  # a hash
    variant: str
    settings: Dict[str, Any]

    @property
    def cache_scope(self) -> str:
        return f"{self.experiment}:{self.variant}"

    @property
    def shown(self) -> Dict[str, str]:
        return {"name": self.experiment, "variant": self.variant}


def enter(query_input: QueryInput) -> Optional[Visit]:
    """None if no experiment runs or the request names no user. A problem here never stops the answer."""
    if not settings.experiment or not query_input.user_key:
        return None
    try:
        plan = plans.load(settings.experiment)
        flag = f"experiment:{plan.name}"
        if not feature_flags.exists(flag):
            feature_flags.set_flag(flag, True, plan.treatment_percent, plan.hypothesis)
        if not feature_flags.is_enabled(flag):
            return None  # somebody stopped the test
        experiment_store.start(plan)
        user = hashlib.sha256(f"{plan.name}\n{query_input.tenant_id}\n{query_input.user_key}".encode("utf-8")).hexdigest()
        variant = "treatment" if feature_flags.evaluate(flag, user) else "control"
        variant = experiment_store.assign(plan.name, user, variant)
        return Visit(plan.name, user, variant, plan.treatment if variant == "treatment" else {})
    except Exception as error:
        print(f"[experiments] this question takes part in no experiment: {error}")
        return None


def record(visit: Optional[Visit], output: Dict[str, Any]) -> None:
    """Call it after the answer, so that only users who really saw a variant count."""
    if visit is None:
        return
    from app.evaluation.scoring import is_refusal

    trace = output["trace"]
    outcomes = {
        "latency_ms": trace["total_latency_ms"],
        "refused": float(is_refusal(output["answer"])),
        "tokens": trace["tokens_in"] + trace["tokens_out"],
    }
    try:
        experiment_store.record_visit(
            visit.experiment, visit.user, visit.variant, trace["trace_id"], trace["cache_hit"], outcomes
        )
    except Exception as error:
        print(f"[experiments] a visit was not stored: {error}")


def record_outcome(trace_id: Optional[str], metric: str, value: float) -> None:
    if settings.experiment and trace_id:
        try:
            experiment_store.record_outcome(trace_id, metric, value)
        except Exception as error:
            print(f"[experiments] an outcome was not stored: {error}")
