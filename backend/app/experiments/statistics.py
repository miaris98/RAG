"""The statistics behind the A/B tests. Only the standard library, so that each formula can be read here."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist, fmean, variance
from typing import Optional, Sequence

NORMAL = NormalDist()


@dataclass(frozen=True)
class Comparison:
    control: float
    treatment: float
    difference: float
    low: float
    high: float
    n_control: int
    n_treatment: int


def users_needed(baseline: float, effect: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users for each variant, to see a change of a share from `baseline` by `effect` with this power."""
    changed = baseline + effect
    if effect == 0 or not (0 < baseline < 1 and 0 < changed < 1):
        raise ValueError("The baseline and the baseline plus the effect must lie between 0 and 1, and the effect cannot be 0.")
    middle = (baseline + changed) / 2
    chance = NORMAL.inv_cdf(1 - alpha / 2) * math.sqrt(2 * middle * (1 - middle))
    miss = NORMAL.inv_cdf(power) * math.sqrt(baseline * (1 - baseline) + changed * (1 - changed))
    return math.ceil(((chance + miss) / effect) ** 2)


def compare(control: Sequence[float], treatment: Sequence[float], alpha: float = 0.05) -> Optional[Comparison]:
    """Difference of two means with an interval (Welch). Give one value for each user, not for each question.

    The buckets assign users. Several questions of one user are not independent, so counting them one by one
    would make the interval too narrow. Uses the normal distribution, which is fine from about 30 users.
    """
    if len(control) < 2 or len(treatment) < 2:
        return None
    a, b = fmean(control), fmean(treatment)
    error = math.sqrt(variance(control) / len(control) + variance(treatment) / len(treatment))
    margin = NORMAL.inv_cdf(1 - alpha / 2) * error
    return Comparison(a, b, b - a, b - a - margin, b - a + margin, len(control), len(treatment))


def sample_ratio_p_value(control: int, treatment: int, treatment_share: float) -> float:
    """How likely such an uneven split is by chance (chi-square, one degree of freedom)."""
    total = control + treatment
    if total == 0:
        return 1.0
    expected = total * treatment_share
    square = (treatment - expected) ** 2 / expected + (total - treatment - (total - expected)) ** 2 / (total - expected)
    return math.erfc(math.sqrt(square / 2))


def mcnemar_p_value(only_first: int, only_second: int) -> float:
    """Exact paired test for two versions that answered the same questions.

    `only_first` counts the questions that only the first version got right. Questions where both are right or
    both are wrong say nothing about the difference.
    """
    total = only_first + only_second
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(only_first, only_second) + 1)) / 2**total
    return min(1.0, 2 * tail)
