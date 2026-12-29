"""Reads an A/B test. It hides the effect until the planned number of users is reached.

A plan with `early_looks` may be read at any time instead. Its intervals are wider, so that looking often finds no more
effects that are not there than looking once.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean
from typing import Any, Dict, List, Optional

from app.experiments.plans import Plan
from app.experiments.statistics import Comparison, compare, sample_ratio_p_value
from app.experiments.store import ExperimentStore

VARIANTS = ("control", "treatment")
SPLIT_ALARM = 0.001  # low on purpose: a wrong alarm would throw a good test away
MIN_USERS = 30  # in each variant. The intervals mean little before that


def _per_user(visits: List[Dict[str, Any]], metric: str) -> Dict[str, List[float]]:
    """One mean for each user, because users were assigned, not questions."""
    values: Dict[tuple, List[float]] = defaultdict(list)
    for visit in visits:
        if metric in visit["outcomes"]:
            values[visit["variant"], visit["user"]].append(visit["outcomes"][metric])
    result: Dict[str, List[float]] = {variant: [] for variant in VARIANTS}
    for (variant, _), items in values.items():
        result[variant].append(fmean(items))
    return result


def _guardrail(difference: Optional[Comparison], limit: float) -> str:
    if difference is None or min(difference.n_control, difference.n_treatment) < MIN_USERS:
        return "too few users"
    if difference.high <= limit:
        return "ok"
    return "broken" if difference.low > limit else "unclear"


def analyse(plan: Plan, store: ExperimentStore) -> Dict[str, Any]:
    visits = store.visits(plan.name)
    users = {variant: len({v["user"] for v in visits if v["variant"] == variant}) for variant in VARIANTS}
    main = _per_user(visits, plan.main_metric)
    measured = {variant: len(main[variant]) for variant in VARIANTS}
    split = sample_ratio_p_value(users["control"], users["treatment"], plan.treatment_percent / 100)
    effect = compare(main["control"], main["treatment"], plan.alpha, plan.planned_users)
    if split < SPLIT_ALARM:
        status, effect = "invalid", None
    elif min(measured.values()) >= plan.users_per_variant:
        status = "finished"
    elif not plan.early_looks or min(measured.values()) < MIN_USERS:
        status, effect = "running", None
    else:
        status = "running" if effect.low <= 0 <= effect.high else "decided"
    guardrails = {}
    for metric, limit in plan.guardrails.items():
        values = _per_user(visits, metric)
        difference = compare(values["control"], values["treatment"], plan.alpha, plan.planned_users)
        guardrails[metric] = {"difference": difference, "limit": limit, "verdict": _guardrail(difference, limit)}
    return {
        "plan": plan,
        "status": status,
        "users": users,
        "measured": measured,
        "split_p_value": split,
        "main": effect,
        "guardrails": guardrails,
    }


def _decision(result: Dict[str, Any]) -> str:
    plan, main, verdicts = result["plan"], result["main"], [g["verdict"] for g in result["guardrails"].values()]
    if result["status"] == "invalid":
        return (
            f"**The result is invalid.** The split should be {100 - plan.treatment_percent}:{plan.treatment_percent}, but "
            f"{result['users']['control']} and {result['users']['treatment']} users came. Such a split is not chance. Find the "
            "reason first, for example a variant that crashes before its visit is stored."
        )
    progress = f"{min(result['measured'].values())} of {plan.users_per_variant} planned users in the smaller variant have a result."
    if result["status"] == "running" and plan.early_looks:
        return f"**Keep the test running.** {progress} Nothing is clear yet. You may look as often as you like."
    if result["status"] == "running":
        return (
            f"**Keep the test running.** {progress} The effect stays hidden until then, because stopping at the first good day "
            "finds effects that are not there."
        )
    if result["status"] == "decided":
        return (
            f"{_verdict(main, verdicts)} You may stop early: {progress} The effect probably looks too large, because the test "
            "stops at a good moment."
        )
    return _verdict(main, verdicts)


def _verdict(main: Comparison, verdicts: List[str]) -> str:
    if main.low <= 0 <= main.high:
        return "**There is no clear difference.** Keep the current version."
    if main.high < 0:
        return "**The treatment is worse.** Keep the current version."
    if all(verdict == "ok" for verdict in verdicts):
        return "**The treatment is better,** and every guardrail is ok."
    return "**The main metric improved, but a guardrail is not ok.** Do not switch before that is solved."


def report(result: Dict[str, Any]) -> str:
    plan: Plan = result["plan"]
    lines = [
        f"# A/B test: {plan.name}",
        "",
        f"**Hypothesis:** {plan.hypothesis}",
        "",
        f"**Plan:** {plan.users_per_variant} users for each variant, to see a change of {plan.main_metric} from "
        f"{plan.expected_baseline:.0%} by {plan.smallest_useful_effect:+.0%} with {plan.power:.0%} power. The treatment is "
        f"`{plan.treatment or 'the same as the control (A/A test)'}` for {plan.treatment_percent} % of the users.",
        "",
        _decision(result),
        "",
        f"**Split:** {result['users']['control']} users in control, {result['users']['treatment']} in treatment "
        f"(p = {result['split_p_value']:.3f}, alarm below {SPLIT_ALARM}).",
        "",
        "| Measure | Control | Treatment | Difference, 95 % interval | Verdict |",
        "|---|---:|---:|---|---|",
    ]

    def row(name: str, found: Optional[Comparison], verdict: str) -> str:
        if found is None:
            return f"| {name} | - | - | - | {verdict} |"
        digits = 3 if abs(found.control) < 10 else 0
        cells = [f"{value:.{digits}f}" for value in (found.control, found.treatment)]
        interval = f"{found.difference:+.{digits}f} ({found.low:+.{digits}f} to {found.high:+.{digits}f})"
        return f"| {name} | {cells[0]} | {cells[1]} | {interval} | {verdict} |"

    lines.append(row(f"{plan.main_metric} (main)", result["main"], "see above" if result["main"] else "hidden"))
    for metric, guardrail in result["guardrails"].items():
        lines.append(row(f"{metric} (at most {guardrail['limit']:+g})", guardrail["difference"], guardrail["verdict"]))
    return "\n".join([*lines, "", "Every value is a mean of one mean per user, because the test assigns users and not questions.", ""])
