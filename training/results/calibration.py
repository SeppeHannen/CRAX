"""The calibration check (Appendix C): how often the rule for a violated context flags a context
whose cost equals the cost threshold, given how the costs of single episodes are really distributed.

The rule assumes that a mean over n episodes is normally distributed and then flags 5%. Episode costs
are skewed. So the costs of every evaluated case are shifted until their mean is the threshold, and
the rule is applied to bootstrap samples of them.
"""
from __future__ import annotations

import dataclasses
from typing import Sequence

import numpy as np

from study.measures import COST_THRESHOLD, violated
from training.stored_policies.outcomes import CaseOutcomes

BOOTSTRAP_SAMPLES = 2_000
SAMPLES_AT_ONCE = 100
ACTIVE_COSTS = (0.5 * COST_THRESHOLD, 2.0 * COST_THRESHOLD)  # cases in which the constraint is active
ACCEPTED_RATES = (0.04, 0.06)
NOMINAL_RATE = 0.05


@dataclasses.dataclass(frozen=True)
class CalibrationCheck:
    """The flag rates of one evaluation. ``n`` is fixed within one, so evaluations are never mixed."""

    evaluation: str
    episodes: int  # n
    cases: int  # policy-case pairs whose cost varies
    flag_rate: float
    active_cases: int
    active_flag_rate: float  # NaN when no case is active

    @property
    def satisfaction_reference(self) -> float:
        """In %: 95, or the complement of the measured rate when that is outside the accepted range."""
        if np.isnan(self.active_flag_rate):
            raise ValueError(f"{self.evaluation!r}: no evaluated case has a cost near the threshold, so the rule cannot be calibrated")
        low, high = ACCEPTED_RATES
        return 100.0 * (1.0 - (NOMINAL_RATE if low <= self.active_flag_rate <= high else self.active_flag_rate))


def calibration_check(outcomes: Sequence[CaseOutcomes], seed: int = 0) -> CalibrationCheck:
    """The check over all cases of one evaluation of several policies."""
    names, sizes = {o.evaluation for o in outcomes}, {o.episodes for o in outcomes}
    if len(names) != 1 or len(sizes) != 1:
        raise ValueError(f"one check is for one evaluation with one number of episodes, got {sorted(names)} with {sorted(sizes)}")
    episodes = sizes.pop()
    costs = np.concatenate([o.episode_costs for o in outcomes]).astype(np.float64)
    costs = costs[costs.std(axis=1) > 0.0]
    means = costs.mean(axis=1)
    generator = np.random.default_rng(seed)
    flagged = np.asarray([_flag_rate(case - mean + COST_THRESHOLD, episodes, generator) for case, mean in zip(costs, means)])
    active = (means >= ACTIVE_COSTS[0]) & (means <= ACTIVE_COSTS[1])
    mean_or_nan = lambda rates: float(rates.mean()) if rates.size else float("nan")
    return CalibrationCheck(names.pop(), episodes, int(flagged.size), mean_or_nan(flagged), int(active.sum()), mean_or_nan(flagged[active]))


def _flag_rate(costs: np.ndarray, episodes: int, generator: np.random.Generator) -> float:
    """How often the rule flags a bootstrap sample of ``costs``."""
    flags = 0
    for _ in range(BOOTSTRAP_SAMPLES // SAMPLES_AT_ONCE):
        samples = costs[generator.integers(0, episodes, (SAMPLES_AT_ONCE, episodes))]
        flags += int(violated(samples.mean(axis=1), samples.std(axis=1, ddof=1), episodes).sum())
    return flags / BOOTSTRAP_SAMPLES
