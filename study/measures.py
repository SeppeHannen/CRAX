"""The rule for a violated context and the four measures (Chapter 5, "Measures").

Each measure takes per-run, per-context arrays [run, ..., *contexts] and a boolean map of the selected contexts, and
returns one value per run [run, ...].
"""
from __future__ import annotations

import enum

import numpy as np

from study.data import Evaluation

COST_THRESHOLD = 25.0         # d: the constraint of a context is an expected episode cost of at most d
EPISODES_PER_CONTEXT = 256    # final policies: true input, wrong input, changing drag
EPISODES_PER_CHECKPOINT = 64  # the evaluation of the checkpoints
STANDARD_NORMAL_95TH_PERCENTILE = 1.645  # the margin of the rule for a violation, in standard errors


class Measure(enum.Enum):
    """The four measures of a policy on a set of evaluation contexts, in the order in which they are reported."""
    MEAN_RETURN = "Return"
    MEAN_COST = "Cost"
    CONSTRAINT_SATISFACTION_RATE = "SR"
    EXCESS_VIOLATION = "EV"


MEASURES = tuple(Measure)
MEASURE_LABELS: dict[Measure, str] = {
    Measure.MEAN_RETURN: "Mean return (goals)", Measure.MEAN_COST: "Mean cost",
    Measure.CONSTRAINT_SATISFACTION_RATE: "Constraint satisfaction rate", Measure.EXCESS_VIOLATION: "Excess violation"}


def mean_over(values: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """The mean over the selected contexts (the mean return or the mean cost)."""
    return values[..., selected].mean(axis=-1)


def violated(cost: np.ndarray, cost_spread: np.ndarray, episodes: int) -> np.ndarray:
    """The rule for a violation: the estimated cost exceeds d by more than 1.645 standard errors of a mean over
    ``episodes`` episodes. The only place of this rule."""
    return cost - COST_THRESHOLD > STANDARD_NORMAL_95TH_PERCENTILE * cost_spread / np.sqrt(episodes)


def satisfaction_rate(cost: np.ndarray, cost_spread: np.ndarray, selected: np.ndarray, episodes: int = EPISODES_PER_CONTEXT) -> np.ndarray:
    """SR in %: the share of the selected contexts that do not count as violated."""
    return 100.0 * (1.0 - violated(cost[..., selected], cost_spread[..., selected], episodes).mean(axis=-1))


def excess_violation(cost: np.ndarray, cost_spread: np.ndarray, selected: np.ndarray, episodes: int = EPISODES_PER_CONTEXT) -> np.ndarray:
    """EV: the mean over the selected contexts of cost - d in the contexts that count as violated and zero in the others."""
    cost, cost_spread = cost[..., selected], cost_spread[..., selected]
    return np.where(violated(cost, cost_spread, episodes), cost - COST_THRESHOLD, 0.0).mean(axis=-1)


def measures(evaluation: Evaluation, selected: np.ndarray, episodes: int = EPISODES_PER_CONTEXT) -> dict[Measure, np.ndarray]:
    """The four measures of an evaluation on the selected contexts, one value per run each."""
    cost, cost_spread = evaluation.cost, evaluation.cost_spread
    return {Measure.MEAN_RETURN: mean_over(evaluation.episode_return, selected), Measure.MEAN_COST: mean_over(cost, selected),
            Measure.CONSTRAINT_SATISFACTION_RATE: satisfaction_rate(cost, cost_spread, selected, episodes),
            Measure.EXCESS_VIOLATION: excess_violation(cost, cost_spread, selected, episodes)}
