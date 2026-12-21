"""Statistics over the runs (Chapter 5, "Measures"): the interquartile mean with a percentile bootstrap interval,
Spearman's rank correlation, and the rule by which a configuration respects the constraints."""
from __future__ import annotations

import dataclasses
import zlib
from typing import Callable

import numpy as np

BOOTSTRAP_RESAMPLES = 10_000


def _generator_for(*groups: np.ndarray) -> np.random.Generator:
    """A bootstrap generator seeded by the values it resamples: the same runs always give the same interval, so a
    figure and a table that show the same quantity agree."""
    return np.random.default_rng(zlib.crc32(b"".join(np.ascontiguousarray(group, dtype=float).tobytes() for group in groups)))


def interquartile_mean(values: np.ndarray, axis: int = -1) -> np.ndarray:
    """The mean of the middle half of ``values`` along ``axis`` (the six middle values of twelve)."""
    ordered = np.sort(values, axis=axis)
    size = ordered.shape[axis]
    cut = size // 4
    return np.take(ordered, np.arange(cut, size - cut), axis=axis).mean(axis=axis)


@dataclasses.dataclass(frozen=True)
class Estimate:
    """A value with its 95% interval."""
    value: float
    low: float
    high: float


def _resampled_runs(generator: np.random.Generator, runs: int) -> np.ndarray:
    """Indices of bootstrap resamples of the runs: [resample, run]."""
    return generator.integers(0, runs, (BOOTSTRAP_RESAMPLES, runs))


def _percentile_interval(value: float, resampled: np.ndarray) -> Estimate:
    """The estimate of ``value`` whose interval runs from the 2.5th to the 97.5th percentile of its resampled values."""
    low, high = np.nanpercentile(resampled, [2.5, 97.5])
    return Estimate(float(value), float(low), float(high))


def estimate_of_combination(combine: Callable[..., np.ndarray], *groups: np.ndarray) -> Estimate:
    """``combine`` of the interquartile means of independent groups of runs; each group is resampled on its own."""
    generator = _generator_for(*groups)
    value = combine(*(interquartile_mean(group) for group in groups))
    return _percentile_interval(value, combine(*(interquartile_mean(group[_resampled_runs(generator, group.size)]) for group in groups)))


def estimate(per_run: np.ndarray) -> Estimate:
    """Interquartile mean over runs with a 95% percentile bootstrap interval (also for a change within each run)."""
    return estimate_of_combination(lambda values: values, per_run)


def estimate_of_difference(first: np.ndarray, second: np.ndarray) -> Estimate:
    """Difference of the interquartile means of two configurations."""
    return estimate_of_combination(np.subtract, first, second)


def estimate_of_ratio(first: np.ndarray, second: np.ndarray) -> Estimate:
    """Ratio of the interquartile means of two configurations."""
    return estimate_of_combination(np.divide, first, second)


def ranks(values: np.ndarray) -> np.ndarray:
    """Ranks from 1, with tied values given the mean of their ranks."""
    order = np.argsort(values, kind="stable")
    position = np.empty(values.size)
    position[order] = np.arange(1, values.size + 1)
    _, tie_group = np.unique(values, return_inverse=True)
    return (np.bincount(tie_group, weights=position) / np.bincount(tie_group))[tie_group]


def spearman_correlation(first: np.ndarray, second: np.ndarray) -> float:
    """Spearman rank correlation: the Pearson correlation of the ranks (NaN if one variable is constant)."""
    first_ranks, second_ranks = ranks(first) - (first.size + 1) / 2.0, ranks(second) - (second.size + 1) / 2.0
    scale = np.sqrt((first_ranks ** 2).sum() * (second_ranks ** 2).sum())
    return float((first_ranks * second_ranks).sum() / scale) if scale > 0.0 else float("nan")


def estimate_of_spearman_correlation(first: np.ndarray, second: np.ndarray) -> Estimate:
    """Spearman correlation of paired values per run, with a bootstrap interval that resamples the runs."""
    resampled = np.array([spearman_correlation(first[indices], second[indices]) for indices in _resampled_runs(_generator_for(first, second), first.size)])
    return _percentile_interval(spearman_correlation(first, second), resampled)


SATISFACTION_REFERENCE = 95.0  # %: the reference value of the constraint satisfaction rate


def respects_constraints(satisfaction: np.ndarray) -> bool:
    """True unless the 95% interval of the constraint satisfaction rate [run] lies entirely below 95%."""
    return estimate(satisfaction).high >= SATISFACTION_REFERENCE
