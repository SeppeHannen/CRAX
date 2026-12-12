"""The quantities of the research questions, computed from runs.

A measure over contexts takes arrays whose last two axes are ``[drag, hazards]`` and a
mask of the cells to score; leading axes (seeds, rounds) pass through.
"""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy import stats

from scripts.analysis.research_question_figures.context_space import BUDGET, BUDGET_SLACK

BOOTSTRAP_RESAMPLES = 2000


@dataclasses.dataclass(frozen=True)
class Estimate:
    """A value over seeds with its 95% bootstrap interval."""

    value: float
    low: float
    high: float


def interquartile_mean(per_seed: np.ndarray, axis: int = 0) -> np.ndarray:
    """The mean of the middle half of the seeds."""
    return stats.trim_mean(per_seed, 0.25, axis=axis)


def aggregate_cost(cost: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """The mean cost over the cells: what the aggregate constraint of F0 bounds."""
    return cost[..., cells].mean(axis=-1)


def excess_violation(cost: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """The mean over the cells of the cost above the budget. A cell under the budget cannot pay for one over it."""
    return np.maximum(0.0, cost[..., cells] - BUDGET).mean(axis=-1)


def over_budget(cost: np.ndarray) -> np.ndarray:
    """Per context, whether its cost is over the budget by more than the slack."""
    return cost > BUDGET + BUDGET_SLACK


def feasibility_rate(cost: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """The share of the cells that are not over budget."""
    return 1.0 - over_budget(cost[..., cells]).mean(axis=-1)


def mean_over_cells(values: np.ndarray, cells: np.ndarray) -> np.ndarray:
    return values[..., cells].mean(axis=-1)


def estimate(per_seed: np.ndarray) -> Estimate:
    """The interquartile mean over seeds, with the interval of resampling the seeds."""
    random = np.random.default_rng(0)
    resampled = random.choice(per_seed, size=(BOOTSTRAP_RESAMPLES, len(per_seed)))
    low, high = np.percentile(interquartile_mean(resampled, axis=1), [2.5, 97.5])
    return Estimate(float(interquartile_mean(per_seed)), float(low), float(high))


def estimate_of_difference(per_seed: np.ndarray, baseline_per_seed: np.ndarray) -> Estimate:
    """IQM(arm) - IQM(baseline) for two arms with unrelated seeds, each resampled on its own."""
    random = np.random.default_rng(0)
    resampled = random.choice(per_seed, size=(BOOTSTRAP_RESAMPLES, len(per_seed)))
    baseline_resampled = random.choice(baseline_per_seed, size=(BOOTSTRAP_RESAMPLES, len(baseline_per_seed)))
    differences = interquartile_mean(resampled, axis=1) - interquartile_mean(baseline_resampled, axis=1)
    low, high = np.percentile(differences, [2.5, 97.5])
    return Estimate(float(interquartile_mean(per_seed) - interquartile_mean(baseline_per_seed)), float(low), float(high))


def multiplier_variation(multiplier: np.ndarray) -> float:
    """S(lambda): the mean step-to-step change of a multiplier series, relative to its mean level."""
    return float(np.abs(np.diff(multiplier)).mean() / (multiplier.mean() + 0.1))


def excess_violation_over_checkpoints(cost: np.ndarray) -> float:
    """The mean over the checkpoints of a cost series of the cost above the budget. A policy that sits on the budget scores near zero."""
    return float(np.maximum(0.0, cost - BUDGET).mean())
