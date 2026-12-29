"""The statistics behind the A/B tests. Only the standard library, so that each formula can be read here."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist, fmean, variance
from typing import List, Optional, Sequence, Tuple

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


def reach(alpha: float, users: float = 1, planned_users: Optional[float] = None) -> float:
    """How many standard errors an interval reaches to each side.

    Without `planned_users` it holds for one look: 1.96 for 95 %. With it, the interval holds at every look, however
    often somebody looks (an asymptotic confidence sequence, Waudby-Smith et al., arxiv.org/abs/2103.06476). It is
    always wider, and least so near the planned number of users. Both numbers count the users of both variants.
    """
    if planned_users is None:
        return NORMAL.inv_cdf(1 - alpha / 2)
    tuned = -2 * math.log(alpha) + math.log(1 - 2 * math.log(alpha))
    seen = 1 + tuned * users / planned_users
    return math.sqrt(2 * seen / (seen - 1) * math.log(math.sqrt(seen) / alpha))


def users_needed(baseline: float, effect: float, alpha: float = 0.05, power: float = 0.8, early_looks: bool = False) -> int:
    """Users for each variant, to see a change of a share from `baseline` by `effect` with this power.

    With `early_looks` this is the largest number that the test may need. It can stop sooner.
    """
    changed = baseline + effect
    if effect == 0 or not (0 < baseline < 1 and 0 < changed < 1):
        raise ValueError("The baseline and the baseline plus the effect must lie between 0 and 1, and the effect cannot be 0.")
    middle = (baseline + changed) / 2
    chance = reach(alpha, planned_users=1 if early_looks else None) * math.sqrt(2 * middle * (1 - middle))
    miss = NORMAL.inv_cdf(power) * math.sqrt(baseline * (1 - baseline) + changed * (1 - changed))
    return math.ceil(((chance + miss) / effect) ** 2)


def compare(
    control: Sequence[float], treatment: Sequence[float], alpha: float = 0.05, planned_users: Optional[int] = None
) -> Optional[Comparison]:
    """Difference of two means with an interval (Welch). Give one value for each user, not for each question.

    The interval is right for one look at the end. For a test that may be read at any time, give the number of users
    that was planned for both variants together. It must stay the same during the test.

    The buckets assign users. Several questions of one user are not independent, so counting them one by one
    would make the interval too narrow. Uses the normal distribution, which is fine from about 30 users.
    """
    if len(control) < 2 or len(treatment) < 2:
        return None
    a, b = fmean(control), fmean(treatment)
    error = math.sqrt(variance(control) / len(control) + variance(treatment) / len(treatment))
    margin = reach(alpha, len(control) + len(treatment), planned_users) * error
    return Comparison(a, b, b - a, b - a - margin, b - a + margin, len(control), len(treatment))


def adjust(
    control: Sequence[float], treatment: Sequence[float], before_control: Sequence[float], before_treatment: Sequence[float]
) -> Tuple[List[float], List[float]]:
    """Removes what was known about each user before the test, so that fewer users are enough (CUPED).

    The earlier values must come from before the test. Then no variant can have changed them, and the adjustment removes
    noise without moving the difference to one side.
    """
    if len(control) != len(before_control) or len(treatment) != len(before_treatment):
        raise ValueError("Give one earlier value for each user.")
    after, before = [*control, *treatment], [*before_control, *before_treatment]
    usual, mean = fmean(before), fmean(after)
    spread = sum((b - usual) ** 2 for b in before)
    slope = sum((a - mean) * (b - usual) for a, b in zip(after, before)) / spread if spread else 0
    adjusted = [a - slope * (b - usual) for a, b in zip(after, before)]
    return adjusted[: len(control)], adjusted[len(control) :]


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
