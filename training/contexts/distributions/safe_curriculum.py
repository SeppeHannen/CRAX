"""SCG, Safe Curriculum Generation (Koprulu, Simão, Jansen, Topcu, ICLR 2025), over the cells of the
training contexts, as Section "Safe Curriculum Generation" and Appendix B of the thesis define it.

After every round the next training distribution is the one nearest to the target μ (every cell
alike) among those

* with mass only on cells whose estimated return is at least ζ and estimated cost at most d̃, and
* within ε of the *source distribution* q⁺, the contexts of successful episodes,

both distances W₂ over contexts scaled to [0, 1] in each coordinate. An untrained policy succeeds
nowhere, so SCG gets there in three phases, told apart by which episodes the success buffer keeps:

1. **safety**: the cheapest episodes, until their median cost is at most d̃;
2. **performance**: the episodes with the highest return, until their median return is at least ζ;
3. **target**: episodes that meet both thresholds, those nearest to μ when there are too many.

In phases 1 and 2, q⁺ explores around the kept episodes with Gaussian noise that shrinks as they
near the threshold; in phase 3 it is the kept episodes.

The paper is for a continuous context space and episodes that end within one iteration. What is
different here, and what the paper leaves open, is listed in ``docs/scg_choices.md``.

``sample`` runs inside the compiled training step and needs only the probabilities of the cells;
``update`` is NumPy and SciPy on the host, once per round.
"""
from __future__ import annotations

import dataclasses
import enum
import functools
import zlib
from typing import Dict, FrozenSet, Optional, Protocol, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from training.contexts.cells import CellSet
from training.contexts.rollout import CompletedEpisodes, RoundRollout
from training.contexts.space import Contexts, ContextSpace
from training.contexts.statistics import EpisodeStatistic
from training.contexts.transport import nearest_distribution, nearest_selection, wasserstein_distance

EMPTY = -1  # the cell of an unused row of the success buffer


class Phase(enum.IntEnum):
    SAFETY = 1
    PERFORMANCE = 2
    TARGET = 3


class Step(enum.IntEnum):
    """How the distribution now in force was chosen."""

    KEPT = 0  # unchanged: nothing to go by yet
    PROGRAM = 1  # the nearest distribution to μ that meets both conditions
    PROJECTED = 2  # no distribution meets both: the source distribution moved to the nearest feasible cells
    SOURCE = 3  # no cell is feasible: the source distribution itself


class SafeCurriculumFlags(Protocol):
    """The CLI flags of SCG's settings, as parsed arguments."""

    scg_distance_bound: Optional[float]
    scg_return_threshold: Optional[float]
    scg_cost_threshold: float
    episode_length: Optional[int]


@dataclasses.dataclass(frozen=True)
class SafeCurriculumSettings:
    """SCG's hyperparameters. The first three are the thesis's; the others are settings the paper
    does not report or that this setting needs (``docs/scg_choices.md``)."""

    distance_bound: float  # ε (tuned)
    return_threshold: float  # ζ, in goals per episode (calibrated on the first tuning stage)
    episode_length: int  # only episodes this long count: the first one of every environment is cut short
    cost_threshold: float = 30.0  # d̃
    successes_per_cell: int = 12  # the size of the success buffer, per cell
    estimate_rounds: int = 13  # return and cost of a cell are estimated from the episodes of this many last rounds
    estimate_bandwidth: float = 0.025  # the width of the kernel of those estimates, in scaled distance
    secondary_weight: float = 0.25  # the weight the other quantity has in phases 1 and 2 (the paper's 1 − α)
    annealing_rounds: int = 10  # the rounds over which it gets that weight in phase 1 and loses it in phase 2

    def __post_init__(self) -> None:
        for name in ("distance_bound", "estimate_bandwidth", "episode_length", "successes_per_cell", "estimate_rounds", "annealing_rounds"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        if not 0.0 <= self.secondary_weight <= 1.0:
            raise ValueError(f"secondary_weight must be in [0, 1], got {self.secondary_weight}")

    @classmethod
    def from_flags(cls, flags: SafeCurriculumFlags) -> "SafeCurriculumSettings":
        if flags.scg_distance_bound is None or flags.scg_return_threshold is None or flags.episode_length is None:
            raise ValueError("training under SCG needs --scg_distance_bound, --scg_return_threshold and --episode_length")
        return cls(flags.scg_distance_bound, flags.scg_return_threshold, flags.episode_length, flags.scg_cost_threshold)


@struct.dataclass
class SafeCurriculumParameters:
    """The training distribution, and what the next update reads. ``B`` rows in the success
    buffer, ``W`` rounds in the window of the estimates, ``K`` cells."""

    probabilities: jax.Array  # [K] float32: the training distribution over the cells
    phase: jax.Array  # scalar int32: a Phase
    rounds_in_phase: jax.Array  # scalar int32: updates made in this phase
    success_cells: jax.Array  # [B] int32: the cell of each kept episode; EMPTY where unused
    success_returns: jax.Array  # [B] float32
    success_costs: jax.Array  # [B] float32
    window_episodes: jax.Array  # [W, K] int32: episodes that ended in each cell in each of the last rounds
    window_returns: jax.Array  # [W, K] float32: the sum of their returns
    window_costs: jax.Array  # [W, K] float32: the sum of their costs
    lowest_return: jax.Array  # scalar float32: of any episode so far
    highest_cost: jax.Array  # scalar float32: of any episode so far
    feasible: jax.Array  # [K] bool: the cells estimated to meet both thresholds
    step: jax.Array  # scalar int32: a Step


@dataclasses.dataclass(frozen=True)
class _SuccessBuffer:
    """The kept episodes: a row each."""

    cells: np.ndarray
    returns: np.ndarray
    costs: np.ndarray

    @property
    def size(self) -> int:
        return int(self.cells.size)

    def rows(self, rows: np.ndarray) -> "_SuccessBuffer":
        return _SuccessBuffer(self.cells[rows], self.returns[rows], self.costs[rows])

    def joined(self, other: "_SuccessBuffer") -> "_SuccessBuffer":
        return _SuccessBuffer(*(np.concatenate([getattr(self, f.name), getattr(other, f.name)]) for f in dataclasses.fields(self)))


@dataclasses.dataclass(frozen=True)
class SafeCurriculum:
    """SCG over ``cells``. ``context_space`` is the whole context space, whose range scales each
    coordinate to [0, 1]; ``initial_cells`` (``[K]`` of bool) are the cells training starts on, alike."""

    cells: CellSet
    context_space: ContextSpace
    initial_cells: np.ndarray
    settings: SafeCurriculumSettings

    def __post_init__(self) -> None:
        if self.initial_cells.shape != (self.cells.size,) or not self.initial_cells.any():
            raise ValueError(f"initial_cells must select at least one of the {self.cells.size} cells")

    @property
    def space(self) -> ContextSpace:
        return self.cells.region

    @property
    def required_statistics(self) -> FrozenSet[EpisodeStatistic]:
        return frozenset()  # an episode's context, return and cost are all SCG reads

    @property
    def buffer_size(self) -> int:
        return self.settings.successes_per_cell * self.cells.size

    @functools.cached_property
    def _positions(self) -> np.ndarray:
        """``[K, D]``: the middle of every cell, scaled to [0, 1]."""
        low, high = (np.asarray(end, dtype=np.float64) for end in (self.context_space.bounds.low, self.context_space.bounds.high))
        return (self.cells.evaluation_contexts.astype(np.float64) - low) / (high - low)

    @functools.cached_property
    def _squared_distances(self) -> np.ndarray:
        return ((self._positions[:, None] - self._positions[None]) ** 2).sum(axis=-1)

    @functools.cached_property
    def _target(self) -> np.ndarray:
        return np.full(self.cells.size, 1.0 / self.cells.size)

    # ---- the interface of a ContextDistribution ------------------------------ #

    def initialise(self) -> SafeCurriculumParameters:
        window = (self.settings.estimate_rounds, self.cells.size)
        return SafeCurriculumParameters(
            probabilities=jnp.asarray(self.initial_cells / self.initial_cells.sum(), jnp.float32),
            phase=jnp.asarray(Phase.SAFETY, jnp.int32),
            rounds_in_phase=jnp.asarray(0, jnp.int32),
            success_cells=jnp.full((self.buffer_size,), EMPTY, jnp.int32),
            success_returns=jnp.zeros((self.buffer_size,), jnp.float32),
            success_costs=jnp.zeros((self.buffer_size,), jnp.float32),
            window_episodes=jnp.zeros(window, jnp.int32),
            window_returns=jnp.zeros(window, jnp.float32),
            window_costs=jnp.zeros(window, jnp.float32),
            lowest_return=jnp.asarray(jnp.inf, jnp.float32),
            highest_cost=jnp.asarray(-jnp.inf, jnp.float32),
            feasible=jnp.zeros((self.cells.size,), bool),
            step=jnp.asarray(Step.KEPT, jnp.int32),
        )

    def sample(self, parameters: SafeCurriculumParameters, key: jax.Array, n: int) -> Contexts:
        return self.cells.sample(parameters.probabilities, key, n)

    def update(self, parameters: SafeCurriculumParameters, rollout: RoundRollout) -> SafeCurriculumParameters:
        ended = self._whole_episodes(rollout.completed_episodes)
        window_episodes, window_returns, window_costs = self._window_with(parameters, ended)
        if ended.size == 0:
            return parameters.replace(
                window_episodes=jnp.asarray(window_episodes, jnp.int32), window_returns=jnp.asarray(window_returns, jnp.float32),
                window_costs=jnp.asarray(window_costs, jnp.float32), step=jnp.asarray(Step.KEPT, jnp.int32),
            )
        lowest_return = min(float(parameters.lowest_return), float(ended.returns.min()))
        highest_cost = max(float(parameters.highest_cost), float(ended.costs.max()))
        phase, rounds_in_phase = Phase(int(parameters.phase)), int(parameters.rounds_in_phase)

        buffer = self._kept(phase, self._buffer_of(parameters), ended)
        # The noise of phases 1 and 2 is seeded by the round's episodes: they differ between runs with different seeds.
        generator = np.random.default_rng([rollout.round_index, zlib.crc32(rollout.completed_episodes.contexts.tobytes())])
        source = self._source(phase, buffer, rounds_in_phase, lowest_return, highest_cost, generator)
        feasible = self._feasible(window_episodes, window_returns, window_costs)
        probabilities, step = self._next_distribution(source, feasible, np.asarray(parameters.probabilities, dtype=np.float64))
        following = self._phase_after(phase, buffer)

        def padded(values: np.ndarray, fill: float, dtype: jnp.dtype) -> jax.Array:
            row = np.full(self.buffer_size, fill)
            row[: buffer.size] = values
            return jnp.asarray(row, dtype)

        return SafeCurriculumParameters(
            probabilities=jnp.asarray(probabilities, jnp.float32),
            phase=jnp.asarray(following, jnp.int32),
            rounds_in_phase=jnp.asarray(rounds_in_phase + 1 if following == phase else 0, jnp.int32),
            success_cells=padded(buffer.cells, EMPTY, jnp.int32),
            success_returns=padded(buffer.returns, 0.0, jnp.float32),
            success_costs=padded(buffer.costs, 0.0, jnp.float32),
            window_episodes=jnp.asarray(window_episodes, jnp.int32),
            window_returns=jnp.asarray(window_returns, jnp.float32),
            window_costs=jnp.asarray(window_costs, jnp.float32),
            lowest_return=jnp.asarray(lowest_return, jnp.float32),
            highest_cost=jnp.asarray(highest_cost, jnp.float32),
            feasible=jnp.asarray(feasible),
            step=jnp.asarray(step, jnp.int32),
        )

    def summary(self, parameters: SafeCurriculumParameters) -> Dict[str, float]:
        probabilities = np.asarray(parameters.probabilities, dtype=np.float64)
        return {
            "phase": float(parameters.phase),
            "step": float(parameters.step),
            "feasible_cells": float(np.asarray(parameters.feasible).mean()),
            "sampled_cells": float((probabilities > 0.0).mean()),
            "distance_to_target": wasserstein_distance(probabilities, self._target, self._squared_distances),
            "success_buffer": float((np.asarray(parameters.success_cells) != EMPTY).mean()),
        }

    # ---- the parts of an update ----------------------------------------------- #

    def _whole_episodes(self, episodes: CompletedEpisodes) -> _SuccessBuffer:
        """The round's episodes that ran their full length. A partial one has too low a cost and
        would count as safe."""
        whole = episodes.lengths == self.settings.episode_length
        return _SuccessBuffer(self.cells.cell_of(episodes.contexts[whole]), episodes.returns[whole].astype(np.float64), episodes.costs[whole].astype(np.float64))

    def _buffer_of(self, parameters: SafeCurriculumParameters) -> _SuccessBuffer:
        cells = np.asarray(parameters.success_cells)
        used = cells != EMPTY
        return _SuccessBuffer(cells[used], np.asarray(parameters.success_returns, np.float64)[used], np.asarray(parameters.success_costs, np.float64)[used])

    def _window_with(self, parameters: SafeCurriculumParameters, ended: _SuccessBuffer) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The per-cell counts and sums with this round's row added and the oldest dropped."""
        rows = (
            np.bincount(ended.cells, minlength=self.cells.size),
            np.bincount(ended.cells, weights=ended.returns, minlength=self.cells.size),
            np.bincount(ended.cells, weights=ended.costs, minlength=self.cells.size),
        )
        windows = (parameters.window_episodes, parameters.window_returns, parameters.window_costs)
        episodes, returns, costs = (np.concatenate([np.asarray(window)[1:], row[None]]) for window, row in zip(windows, rows))
        return episodes, returns, costs

    def _is_success(self, buffer: _SuccessBuffer) -> np.ndarray:
        return (buffer.returns >= self.settings.return_threshold) & (buffer.costs <= self.settings.cost_threshold)

    def _kept(self, phase: Phase, buffer: _SuccessBuffer, ended: _SuccessBuffer) -> _SuccessBuffer:
        """The success buffer after the round (module docstring)."""
        if phase == Phase.TARGET:
            successes = buffer.rows(self._is_success(buffer)).joined(ended.rows(self._is_success(ended)))
            if successes.size <= self.buffer_size:
                return successes
            keep = nearest_selection(np.bincount(successes.cells, minlength=self.cells.size), self.settings.successes_per_cell, self._squared_distances)
            newest_first = np.arange(successes.size)[::-1]
            order = newest_first[np.argsort(successes.cells[newest_first], kind="stable")]
            place_in_cell = np.arange(order.size) - np.searchsorted(successes.cells[order], successes.cells[order])
            return successes.rows(np.sort(order[place_in_cell < keep[successes.cells[order]]]))
        # phases 1 and 2: an episode enters when it is at least as good as the median, and the best ones stay
        badness = (lambda some: some.costs) if phase == Phase.SAFETY else (lambda some: -some.returns)
        if buffer.size:
            ended = ended.rows(badness(ended) <= np.median(badness(buffer)))
        candidates = buffer.joined(ended)
        return candidates.rows(np.argsort(badness(candidates), kind="stable")[: self.buffer_size])

    def _phase_after(self, phase: Phase, buffer: _SuccessBuffer) -> Phase:
        if phase == Phase.SAFETY and np.median(buffer.costs) <= self.settings.cost_threshold:
            return Phase.PERFORMANCE
        if phase == Phase.PERFORMANCE and np.median(buffer.returns) >= self.settings.return_threshold:
            return Phase.TARGET
        return phase

    def _source(
        self, phase: Phase, buffer: _SuccessBuffer, rounds_in_phase: int, lowest_return: float, highest_cost: float, generator: np.random.Generator
    ) -> Optional[np.ndarray]:
        """``[K]``: q⁺, or ``None`` while phase 3 has no success to build it from."""
        if phase == Phase.TARGET:
            counts = np.bincount(buffer.cells, minlength=self.cells.size)
            return counts / counts.sum() if buffer.size else None
        annealed = self.settings.secondary_weight * min(1.0, rounds_in_phase / self.settings.annealing_rounds)
        by_cost = _shares(np.median(buffer.costs) - buffer.costs)
        by_return = _shares(buffer.returns - np.median(buffer.returns))
        if phase == Phase.SAFETY:
            weights = (1.0 - annealed) * by_cost + annealed * by_return
            shortfall, largest = buffer.costs - self.settings.cost_threshold, highest_cost - self.settings.cost_threshold
        else:
            weight_of_cost = self.settings.secondary_weight - annealed
            weights = weight_of_cost * by_cost + (1.0 - weight_of_cost) * by_return
            shortfall, largest = self.settings.return_threshold - buffer.returns, self.settings.return_threshold - lowest_return
        # an episode that misses the threshold by the most so far is explored around with a quarter of the range
        noise = 0.25 * np.clip(shortfall, 0.0, None) / largest if largest > 0.0 else np.zeros(buffer.size)
        drawn = generator.choice(buffer.size, size=self.buffer_size, p=weights / weights.sum())
        proposals = self._positions[buffer.cells[drawn]] + noise[drawn, None] * generator.standard_normal((self.buffer_size, self._positions.shape[1]))
        nearest_cell = ((proposals[:, None] - self._positions[None]) ** 2).sum(axis=-1).argmin(axis=1)
        return np.bincount(nearest_cell, minlength=self.cells.size) / self.buffer_size

    def _feasible(self, episodes: np.ndarray, returns: np.ndarray, costs: np.ndarray) -> np.ndarray:
        """``[K]`` of bool: the cells whose estimated return and cost meet the thresholds. The
        estimates are kernel means over the episodes of the window. An episode in a neighbouring cell
        weighs 0.14 of one in the cell itself, so a cell with few episodes is judged largely by its
        neighbours, and one without any by the nearest cells that have some."""
        exponents = -self._squared_distances / (2.0 * self.settings.estimate_bandwidth**2)
        seen = episodes.sum(axis=0) > 0
        exponents = exponents[:, seen]
        kernel = np.exp(exponents - exponents.max(axis=1, keepdims=True))  # relative to the nearest: far from all data every weight is 0 otherwise
        total = kernel @ episodes.sum(axis=0)[seen]
        estimated_return = kernel @ returns.sum(axis=0)[seen] / total
        estimated_cost = kernel @ costs.sum(axis=0)[seen] / total
        return (estimated_return >= self.settings.return_threshold) & (estimated_cost <= self.settings.cost_threshold)

    def _next_distribution(self, source: Optional[np.ndarray], feasible: np.ndarray, current: np.ndarray) -> Tuple[np.ndarray, Step]:
        if source is None:
            return current, Step.KEPT
        if not feasible.any():
            return source, Step.SOURCE
        nearest = nearest_distribution(self._target, feasible, source, self.settings.distance_bound, self._squared_distances)
        if nearest is not None:
            return nearest, Step.PROGRAM
        # The thresholds matter more than the size of the step: go to the feasible cells, but no further than needed.
        cells = np.flatnonzero(feasible)
        nearest_feasible = cells[self._squared_distances[:, cells].argmin(axis=1)]
        return np.bincount(nearest_feasible, weights=source, minlength=self.cells.size), Step.PROJECTED


def _shares(advantages: np.ndarray) -> np.ndarray:
    """The positive parts of ``advantages`` as shares of their sum; equal shares when none is positive."""
    positive = np.clip(advantages, 0.0, None)
    total = positive.sum()
    return positive / total if total > 0.0 else np.full(advantages.size, 1.0 / advantages.size)
