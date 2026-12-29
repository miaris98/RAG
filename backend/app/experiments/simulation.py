"""Simulated traffic with a known truth, to check the statistics before anybody relies on them.

Nothing here is real user data. The assignment to variants uses the same buckets as the app.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from app.experiments.statistics import NORMAL, Comparison, adjust, compare, sample_ratio_p_value, users_needed
from app.observability.quality import ALARM, WINDOW, population_stability
from app.resilience.progressive_delivery import FeatureFlagManager

TRUE_EFFECT = 0.10  # the agent gives 10 more right answers in 100, for every kind of question
MARGIN = NORMAL.inv_cdf(0.975)
LOOKS = 10


# --- A/B tests ---


def _simulate_users(name: str, users: int, control: float, treatment: float, rng: random.Random) -> List[tuple]:
    """(in treatment, satisfied) for each user, in the order in which they come."""
    flags = FeatureFlagManager()
    flags.set_flag(name, True, 50)
    people = [flags.evaluate(name, f"user-{number}") for number in range(users)]
    return [(treated, float(rng.random() < (treatment if treated else control))) for treated in people]


def _compare(people: List[tuple], planned_users: Optional[int] = None) -> Optional[Comparison]:
    groups = ([v for treated, v in people if treated == wanted] for wanted in (False, True))
    return compare(*groups, planned_users=planned_users)


def _is_clear(result: Optional[Comparison]) -> bool:
    return result is not None and not result.low <= 0 <= result.high


def _first_clear_look(people: List[tuple], planned_users: Optional[int] = None) -> Optional[tuple]:
    """Somebody looks ten times and stops at the first difference: (users so far, result)."""
    for look in range(1, LOOKS + 1):
        users = len(people) * look // LOOKS
        result = _compare(people[:users], planned_users)
        if _is_clear(result):
            return users, result
    return None


def check_aa_tests(tests: int = 1000, users: int = 800, share: float = 0.54) -> Dict[str, float]:
    """Both variants are the same, so every difference that is found is a false alarm."""
    rng = random.Random(0)
    alarms = early = protected = split = 0
    for number in range(tests):
        people = _simulate_users(f"aa-{number}", users, share, share, rng)
        treated = sum(t for t, _ in people)
        split += sample_ratio_p_value(users - treated, treated, 0.5) < 0.001
        alarms += _is_clear(_compare(people))
        early += _first_clear_look(people) is not None
        protected += _first_clear_look(people, planned_users=users) is not None
    return {
        "false_alarms": alarms / tests,
        "false_alarms_with_ten_looks": early / tests,
        "false_alarms_with_early_looks": protected / tests,
        "split_alarms": split / tests,
    }


def check_power(baseline: float, effect: float, tests: int = 1000) -> float:
    """How often a test of the planned size finds an effect that is really there."""
    rng = random.Random(1)
    users = 2 * users_needed(baseline, effect)
    return sum(
        _is_clear(_compare(_simulate_users(f"power-{number}", users, baseline, baseline + effect, rng))) for number in range(tests)
    ) / tests  # fmt: skip


def check_early_looks(baseline: float, effect: float, true_effect: Optional[float] = None, tests: int = 1000) -> Dict[str, float]:
    """A test planned for `effect` that may stop at any of ten looks. How many users does it need, and what does it show?"""
    rng = random.Random(2)
    truth = effect if true_effect is None else true_effect
    most = 2 * users_needed(baseline, effect, early_looks=True)
    stops = [
        _first_clear_look(_simulate_users(f"early-{number}", most, baseline, baseline + truth, rng), most) for number in range(tests)
    ]
    found = [stop for stop in stops if stop]
    return {
        "truth": truth,
        "found": len(found) / tests,
        "users": float(np.mean([stop[0] if stop else most for stop in stops])),
        "most_users": most,
        "estimate": float(np.mean([result.difference for _, result in found])) if found else math.nan,
    }


def check_earlier_answers(spread: float, effect: float = 0.05, users: int = 800, tests: int = 1000) -> Dict[str, float]:
    """CUPED, with five rated answers of each user before the test and five during it.

    `spread` says how much the users differ: the standard deviation of their own share of good answers.
    """
    rng, baseline, answers = np.random.default_rng(3), 0.54, 5
    treated = np.arange(users) % 2 == 1
    weight = baseline * (1 - baseline) / spread**2 - 1
    correlations, widths, clear = [], [], {"false_alarms": 0, "found": 0, "found_without": 0}
    for _ in range(tests):
        own = rng.beta(baseline * weight, (1 - baseline) * weight, users)
        before = rng.binomial(answers, own) / answers
        for gain in (0.0, effect):
            after = rng.binomial(answers, own + gain * treated * (1 - own) / (1 - baseline)) / answers
            groups = [values[group].tolist() for values in (after, before) for group in (~treated, treated)]
            plain, adjusted = compare(*groups[:2]), compare(*adjust(*groups))
            if gain:
                clear["found"] += _is_clear(adjusted)
                clear["found_without"] += _is_clear(plain)
            else:
                clear["false_alarms"] += _is_clear(adjusted)
                widths.append((adjusted.high - adjusted.low) / (plain.high - plain.low))
                correlations.append(np.corrcoef(before, after)[0, 1])
    shares = {name: count / tests for name, count in clear.items()}
    return {"spread": spread, "correlation": float(np.mean(correlations)), "width": float(np.mean(widths)), **shares}


def ab_report(tests: int = 1000, users: int = 800) -> str:
    aa, power = check_aa_tests(tests, users), check_power(0.54, 0.10, tests)
    fixed = 2 * users_needed(0.54, 0.10)
    early = [check_early_looks(0.54, 0.10, truth, tests) for truth in (0.05, 0.10, 0.15, 0.20)]
    earlier = [check_earlier_answers(spread, users=users, tests=tests) for spread in (0.05, 0.15, 0.30)]
    return "\n".join(
        [
            "# Can the A/B tests be trusted?",
            "",
            f"**All users and results here are simulated.** Only the assignment is real: it uses the buckets of the app. {tests} "
            "tests for each line.",
            "",
            "| Check | Result | Expected |",
            "|---|---:|---:|",
            f"| A/A test ({users} users, both variants the same) finds a difference | {aa['false_alarms']:.1%} | 5 % |",
            f"| The same A/A test, but somebody looks 10 times and stops at the first difference | {aa['false_alarms_with_ten_looks']:.1%} | more than 5 % |",
            f"| Ten looks at the same A/A test, with the wider interval for early looks | {aa['false_alarms_with_early_looks']:.1%} | at most 5 % |",
            f"| The split check raises an alarm for a correct split | {aa['split_alarms']:.1%} | 0.1 % |",
            f"| A test of the planned size finds a real gain from 54 % to 64 % ({users_needed(0.54, 0.10)} users for each variant) | {power:.1%} | 80 % |",
            "",
            "The second line is why the analysis hides the effect until the planned number of users is reached.",
            "",
            "## Looking early",
            "",
            "A plan with `early_looks` may be read at any time. Its interval is wider, so the test may need more users in the "
            f"end: at most {early[0]['most_users']:,} instead of {fixed:,}. But it can stop as soon as the effect is clear. Here "
            "somebody looks ten times. The test was planned to see 10 points.",
            "",
            f"| Real gain | Found | Users on average, both variants | Compared with the fixed {fixed:,} | Gain that is shown |",
            "|---:|---:|---:|---:|---:|",
            *(
                f"| {100 * row['truth']:+.0f} points | {row['found']:.1%} | {row['users']:,.0f} | {row['users'] / fixed - 1:+.0%} | "
                f"{100 * row['estimate']:+.1f} points |"
                for row in early
            ),
            "",
            "**Early looks save users only if the effect is larger than planned.** And whoever stops at the first clear look "
            "sees a gain that is too large, because the test stops at a good moment.",
            "",
            "## Using what is known from before the test (CUPED)",
            "",
            f"{users} users, five rated answers of each before the test and five during it, and a real gain of 5 points. The "
            "adjustment removes what the earlier answers already say about a user.",
            "",
            "| How much users differ | Correlation of before and during | Width of the interval | Users needed | Gain found without | Gain found with | False alarms |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            *(
                f"| {100 * row['spread']:.0f} points | {row['correlation']:.2f} | {row['width']:.0%} | {row['width'] ** 2:.0%} | "
                f"{row['found_without']:.1%} | {row['found']:.1%} | {row['false_alarms']:.1%} |"
                for row in earlier
            ),
            "",
            "**It helps only if users differ much from each other.** The app cannot use it yet: it stores a hash that differs for "
            "each test, so it knows nothing about a user from before. That protects the user, and it would have to change first.",
            "",
        ]
    )


# --- causal analysis ---


@dataclass
class Traffic:
    difficulty: np.ndarray  # 0 (easy) to 1 (hard), logged for every question
    agent: np.ndarray  # did the router send the question to the agent?
    right: np.ndarray  # was the answer right?


@dataclass(frozen=True)
class Effect:
    value: float
    low: float
    high: float


def simulate_traffic(questions: int, seed: int, randomised: bool = False, hidden_reason: bool = False) -> Traffic:
    """The router sends harder questions to the agent more often, and harder questions fail more often.

    `hidden_reason` adds a second reason that the router uses but nobody logs, such as an angry user.
    """
    rng = np.random.default_rng(seed)
    difficulty = rng.random(questions)
    hidden = rng.random(questions) < 0.3 if hidden_reason else np.zeros(questions, dtype=bool)
    chance = np.full(questions, 0.5) if randomised else _sigmoid(5 * (difficulty - 0.5) + 2.0 * hidden)
    agent = rng.random(questions) < chance
    success = 0.85 - 0.55 * difficulty - 0.2 * hidden + TRUE_EFFECT * agent
    return Traffic(difficulty, agent, rng.random(questions) < np.clip(success, 0, 1))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values))


def _effect(influence: np.ndarray, value: float) -> Effect:
    margin = MARGIN * influence.std(ddof=1) / math.sqrt(len(influence))
    return Effect(value, value - margin, value + margin)


def naive_estimate(traffic: Traffic) -> Effect:
    """Right answers of the agent minus right answers of the pipeline, without a look at the difficulty."""
    return _weighted_difference(traffic, np.ones(len(traffic.right)))


def chance_of_the_agent(difficulty: np.ndarray, agent: np.ndarray) -> np.ndarray:
    """The propensity score: a logistic regression that learns from the log how the router decided."""
    features = np.column_stack([np.ones_like(difficulty), difficulty])
    weights = np.zeros(2)
    for _ in range(25):  # Newton's method
        chance = _sigmoid(features @ weights)
        step = np.linalg.solve(features.T @ (features * (chance * (1 - chance))[:, None]), features.T @ (agent - chance))
        weights += step
        if np.abs(step).max() < 1e-8:
            break
    return _sigmoid(features @ weights)


def weighted_estimate(traffic: Traffic) -> Effect:
    """A question counts more if its system was an unlikely choice. Both groups then look like the whole traffic."""
    chance = np.clip(chance_of_the_agent(traffic.difficulty, traffic.agent), 0.01, 0.99)
    return _weighted_difference(traffic, np.where(traffic.agent, 1 / chance, 1 / (1 - chance)))


def _weighted_difference(traffic: Traffic, weights: np.ndarray) -> Effect:
    n, right = len(weights), traffic.right.astype(float)
    parts, means = [], []
    for group in (traffic.agent, ~traffic.agent):
        used = weights * group
        mean = (used * right).sum() / used.sum()
        means.append(mean)
        parts.append(n * used * (right - mean) / used.sum())
    return _effect(parts[0] - parts[1], means[0] - means[1])


ESTIMATES = (
    ("Simple comparison of the log", False, naive_estimate),
    ("Log, weighted by the propensity score", False, weighted_estimate),
    ("Randomised A/B test", True, naive_estimate),
)


def repeat_causal(runs: int = 500, questions: int = 4000, hidden_reason: bool = False) -> List[Dict[str, float]]:
    rows = []
    for number, (name, randomised, estimate) in enumerate(ESTIMATES):
        effects = [
            estimate(simulate_traffic(questions, seed=1000 * number + run, randomised=randomised, hidden_reason=hidden_reason))
            for run in range(runs)
        ]
        rows.append(
            {
                "name": name,
                "first": effects[0],
                "mean": float(np.mean([e.value for e in effects])),
                "width": float(np.mean([e.high - e.low for e in effects])),
                "holds_truth": float(np.mean([e.low <= TRUE_EFFECT <= e.high for e in effects])),
            }
        )
    return rows


def causal_report(runs: int = 500, questions: int = 4000) -> str:
    def table(hidden_reason: bool) -> List[str]:
        lines = [
            "| Estimate | One run, 95 % interval | Mean of all runs | Interval holds the truth |",
            "|---|---|---:|---:|",
        ]
        for row in repeat_causal(runs, questions, hidden_reason):
            one = row["first"]
            lines.append(
                f"| {row['name']} | {100 * one.value:+.1f} ({100 * one.low:+.1f} to {100 * one.high:+.1f}) | "
                f"{100 * row['mean']:+.1f} | {row['holds_truth']:.0%} |"
            )
        return lines

    return "\n".join(
        [
            "# Does the agent help, if it gets the harder questions?",
            "",
            f"**The traffic is simulated,** so the truth is known: the agent gives **{100 * TRUE_EFFECT:+.0f} points** more right "
            f"answers for every question. {runs} runs with {questions} questions each. All numbers are points of 100.",
            "",
            "## The log holds the reason of the router",
            "",
            "The router sends hard questions to the agent more often, and the difficulty is logged.",
            "",
            *table(False),
            "",
            "The simple comparison says that the agent hurts, because it compares hard questions with easy ones. Weighting repairs "
            "this, but its interval is wider than the one of a randomised test with the same number of questions.",
            "",
            "## The router also uses a reason that nobody logged",
            "",
            "For example, angry users are sent to the agent, and their questions fail more often.",
            "",
            *table(True),
            "",
            "Now the weighted estimate is wrong too, and nothing in the log shows it. Only the randomised test is still right.",
            "",
        ]
    )


# --- drift ---

OTHER_TOPICS = (
    "How do I bake sourdough bread at home?",
    "What is the best pizza in Naples?",
    "Which exercises help against back pain?",
    "How long do I boil an egg?",
    "Who won the world cup in 2014?",
    "What is a good book for a rainy day?",
    "How can I learn to play the guitar?",
    "Where can I hike near Athens?",
    "How do I remove a wine stain?",
    "What should I feed a kitten?",
    "Which plants survive in a dark room?",
    "How do I change a bicycle tyre?",
)


def check_drift(usual: np.ndarray, new: np.ndarray, share: float, window: int = WINDOW, repeats: int = 200) -> float:
    """How often the monitor would raise an alarm if this share of the questions came from `new`."""
    usual, new = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True) for vectors in (usual, new))
    rng, alarms = np.random.default_rng(0), 0
    for _ in range(repeats):
        reference = usual[rng.integers(0, len(usual), window)]
        centre = reference.mean(axis=0)
        centre /= np.linalg.norm(centre)
        changed = rng.random(window) < share
        current = np.where(
            changed[:, None], new[rng.integers(0, len(new), window)], usual[rng.integers(0, len(usual), window)]
        )
        alarms += population_stability((1 - reference @ centre).tolist(), (1 - current @ centre).tolist()) > ALARM
    return alarms / repeats


def drift_report() -> str:
    from app.evaluation.dataset import load_questions
    from app.retrieval.embeddings import ModelRegistry

    model = ModelRegistry.get_embeddings()
    if "Fallback" in ModelRegistry.status()["embeddings_backend"]:
        raise ValueError("The real embedding model did not load, so the result would be misleading.")
    usual = [q.question for q in load_questions("dev")]
    live = [q.question for q in load_questions("tools")]
    vectors, near, far = (np.array(model.embed_documents(list(texts))) for texts in (usual, live, OTHER_TOPICS))
    lines = [
        "# How much drift does the monitor notice?",
        "",
        "**The traffic is simulated:** questions are drawn at random from small lists, 200 times for each value. The "
        f"vectors come from the real embedding model. An alarm means PSI above {ALARM} for `query_embedding`.",
        "",
        f"| Share of new questions in a window of {WINDOW} | About live service data | About cooking, sport and travel |",
        "|---:|---:|---:|",
    ]
    for share in (0.1, 0.25, 0.5):
        lines.append(f"| {share:.0%} | {check_drift(vectors, near, share):.0%} | {check_drift(vectors, far, share):.0%} |")
    lines += [
        "",
        "| Window size | False alarms, nothing changed |",
        "|---:|---:|",
        *(f"| {size} | {check_drift(vectors, vectors, 0, size):.0%} |" for size in (50, 100, WINDOW)),
        "",
        "The monitor is quiet if nothing changes, and it notices a large change. It misses a small one. Real traffic "
        "changes with the time of day and the season, so expect more false alarms than here.",
        "",
    ]
    return "\n".join(lines)
