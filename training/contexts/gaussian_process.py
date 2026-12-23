"""Gaussian-process regression of an episode quantity over a finite set of cells.

The estimator SCG reads the return and the cost of a cell from. It is the model of the authors' public
code (``docs/scg_choices.md``): mean zero, a squared-exponential kernel with one length scale, and
Gaussian noise, whose three hyperparameters move a few steps of gradient ascent on the marginal
likelihood at every update and are carried over to the next.

All episodes of a cell sit at its middle, so the likelihood of the episodes depends on them only
through each cell's number of episodes, mean, and squared deviations from it. The matrices are
therefore as large as the number of cells, however many episodes there are.
"""
from __future__ import annotations

import dataclasses
from typing import Tuple

import numpy as np

HYPERPARAMETERS = 3  # length scale, signal variance, noise variance; before the softplus that makes them positive
FIT_STEPS = 5  # of Adam, per update
FIT_LEARNING_RATE = 0.1
ADAM_FIRST_DECAY, ADAM_SECOND_DECAY, ADAM_EPSILON = 0.9, 0.999, 1e-8
SMALLEST_NOISE_VARIANCE = 1e-4


@dataclasses.dataclass(frozen=True)
class CellObservations:
    """The episodes of every cell, summarised. ``K`` cells."""

    counts: np.ndarray  # [K]
    means: np.ndarray  # [K] 0 where a cell has no episode
    squared_deviations: float  # of every episode from the mean of its cell, summed

    @classmethod
    def of(cls, cells: np.ndarray, values: np.ndarray, number_of_cells: int) -> "CellObservations":
        """``values`` ``[N]`` of the episodes in ``cells`` ``[N]``."""
        counts = np.bincount(cells, minlength=number_of_cells)
        means = np.bincount(cells, weights=values, minlength=number_of_cells) / np.maximum(counts, 1)
        return cls(counts, means, float(((values - means[cells]) ** 2).sum()))


def fitted(raw_hyperparameters: np.ndarray, observations: CellObservations, squared_distances: np.ndarray) -> np.ndarray:
    """``[3]``: the hyperparameters after ``FIT_STEPS`` steps towards a higher marginal likelihood."""
    raw = np.asarray(raw_hyperparameters, dtype=np.float64)
    first, second = np.zeros(HYPERPARAMETERS), np.zeros(HYPERPARAMETERS)
    for step in range(1, FIT_STEPS + 1):
        _, gradient = mean_log_likelihood(raw, observations, squared_distances)
        first = ADAM_FIRST_DECAY * first + (1 - ADAM_FIRST_DECAY) * gradient
        second = ADAM_SECOND_DECAY * second + (1 - ADAM_SECOND_DECAY) * gradient**2
        unbiased_first, unbiased_second = first / (1 - ADAM_FIRST_DECAY**step), second / (1 - ADAM_SECOND_DECAY**step)
        raw = raw + FIT_LEARNING_RATE * unbiased_first / (np.sqrt(unbiased_second) + ADAM_EPSILON)
    return raw


def predicted_means(raw_hyperparameters: np.ndarray, observations: CellObservations, squared_distances: np.ndarray) -> np.ndarray:
    """``[K]``: the posterior mean of the quantity in every cell, also in those without episodes."""
    length_scale, signal, noise = _positive(raw_hyperparameters)
    seen = observations.counts > 0
    kernel = signal * np.exp(-squared_distances[:, seen] / (2.0 * length_scale**2))
    covariance = kernel[seen] + np.diag(noise / observations.counts[seen])
    return kernel @ np.linalg.solve(covariance, observations.means[seen])


def mean_log_likelihood(raw_hyperparameters: np.ndarray, observations: CellObservations, squared_distances: np.ndarray) -> Tuple[float, np.ndarray]:
    """The log marginal likelihood of the episodes, per episode, and its gradient ``[3]`` with respect
    to the raw hyperparameters."""
    length_scale, signal, noise = _positive(raw_hyperparameters)
    seen = observations.counts > 0
    counts, means = observations.counts[seen], observations.means[seen]
    distances = squared_distances[np.ix_(seen, seen)]
    correlation = np.exp(-distances / (2.0 * length_scale**2))
    covariance = signal * correlation + np.diag(noise / counts)
    inverse = np.linalg.inv(covariance)
    weights = inverse @ means
    repeats = (counts - 1).sum()  # episodes beyond the first of their cell: they inform the noise alone
    likelihood = (
        -0.5 * (means @ weights + np.linalg.slogdet(covariance)[1] + counts.size * np.log(2 * np.pi))
        - 0.5 * (repeats * np.log(2 * np.pi * noise) + np.log(counts).sum() + observations.squared_deviations / noise)
    )
    sensitivity = 0.5 * (np.outer(weights, weights) - inverse)
    gradient = np.asarray([
        (sensitivity * signal * correlation * distances).sum() / length_scale**3,
        (sensitivity * correlation).sum(),
        (np.diag(sensitivity) / counts).sum() - 0.5 * repeats / noise + 0.5 * observations.squared_deviations / noise**2,
    ])
    softplus_slope = 1.0 / (1.0 + np.exp(-np.asarray(raw_hyperparameters, dtype=np.float64)))
    episodes = counts.sum()
    return float(likelihood / episodes), gradient * softplus_slope / episodes


def _positive(raw_hyperparameters: np.ndarray) -> Tuple[float, float, float]:
    length_scale, signal, noise = np.logaddexp(0.0, np.asarray(raw_hyperparameters, dtype=np.float64))
    return length_scale, signal, noise + SMALLEST_NOISE_VARIANCE
