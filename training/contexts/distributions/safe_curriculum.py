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

The return and cost of a cell are estimated from the success buffer and the failure buffer together,
which holds the most recent episodes that were no success. Both must cover the same period in every
cell: the success buffer keeps a limited number of episodes per cell, so beside failures from long ago a
cell that has become safe would still look unsafe. So when a success is discarded, the failures of
its cell from before the oldest success that is left there are discarded too.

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

from training.contexts import gaussian_process
from training.contexts.cells import CellSet
from training.contexts.rollout import RoundRollout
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

    KEPT = 0  # unchanged: no whole episode has ended in the round
    PROGRAM = 1  # the nearest distribution to μ that meets both conditions
    SOURCE = 2  # no distribution meets both conditions: the source distribution itself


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
    successes_per_cell: int = 12  # the size of the success buffer, per cell; the failure buffer is as large
    secondary_weight: float = 0.25  # the weight the other quantity has in phases 1 and 2 (the paper's 1 − α)
    annealing_rounds: int = 10  # the rounds over which it gets that weight in phase 1 and loses it in phase 2

    def __post_init__(self) -> None:
        for name in ("distance_bound", "episode_length", "successes_per_cell", "annealing_rounds"):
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
class StoredEpisodes:
    """A buffer of ``B`` rows, an episode each; the used rows come first."""

    cells: jax.Array  # [B] int32: the cell of the episode's context; EMPTY where unused
    returns: jax.Array  # [B] float32
    costs: jax.Array  # [B] float32
    rounds: jax.Array  # [B] int32: the round the episode ended in


@struct.dataclass
class SafeCurriculumParameters:
    """The training distribution, and what the next update reads. ``K`` cells."""

    probabilities: jax.Array  # [K] float32: the training distribution over the cells
    phase: jax.Array  # scalar int32: a Phase
    rounds_in_phase: jax.Array  # scalar int32: updates made in this phase
    successes: StoredEpisodes  # the success buffer
    failures: StoredEpisodes  # the failure buffer
    return_model: jax.Array  # [3] float32: the raw hyperparameters of the regression of the return
    cost_model: jax.Array  # [3] float32: those of the regression of the cost
    lowest_return: jax.Array  # scalar float32: of any episode so far
    highest_cost: jax.Array  # scalar float32: of any episode so far
    feasible: jax.Array  # [K] bool: the cells estimated to meet both thresholds
    step: jax.Array  # scalar int32: a Step


@dataclasses.dataclass(frozen=True)
class _Episodes:
    """Whole episodes on the host: a row each."""

    cells: np.ndarray
    returns: np.ndarray
    costs: np.ndarray
    rounds: np.ndarray

    @classmethod
    def from_buffer(cls, buffer: StoredEpisodes) -> "_Episodes":
        used = np.asarray(buffer.cells) != EMPTY
        return cls(
            np.asarray(buffer.cells)[used], np.asarray(buffer.returns, np.float64)[used],
            np.asarray(buffer.costs, np.float64)[used], np.asarray(buffer.rounds)[used],
        )

    def to_buffer(self, size: int) -> StoredEpisodes:
        def padded(values: np.ndarray, fill: float, dtype: jnp.dtype) -> jax.Array:
            row = np.full(size, fill)
            row[: self.size] = values
            return jnp.asarray(row, dtype)

        return StoredEpisodes(
            padded(self.cells, EMPTY, jnp.int32), padded(self.returns, 0.0, jnp.float32), padded(self.costs, 0.0, jnp.float32), padded(self.rounds, 0, jnp.int32)
        )

    @property
    def size(self) -> int:
        return int(self.cells.size)

    def rows(self, rows: np.ndarray) -> "_Episodes":
        return _Episodes(self.cells[rows], self.returns[rows], self.costs[rows], self.rounds[rows])

    def joined(self, other: "_Episodes") -> "_Episodes":
        return _Episodes(*(np.concatenate([getattr(self, f.name), getattr(other, f.name)]) for f in dataclasses.fields(self)))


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
        empty = _Episodes(*(np.zeros(0) for _ in dataclasses.fields(_Episodes))).to_buffer(self.buffer_size)
        untrained_model = jnp.zeros(gaussian_process.HYPERPARAMETERS, jnp.float32)
        return SafeCurriculumParameters(
            probabilities=jnp.asarray(self.initial_cells / self.initial_cells.sum(), jnp.float32),
            phase=jnp.asarray(Phase.SAFETY, jnp.int32),
            rounds_in_phase=jnp.asarray(0, jnp.int32),
            successes=empty,
            failures=empty,
            return_model=untrained_model,
            cost_model=untrained_model,
            lowest_return=jnp.asarray(jnp.inf, jnp.float32),
            highest_cost=jnp.asarray(-jnp.inf, jnp.float32),
            feasible=jnp.zeros((self.cells.size,), bool),
            step=jnp.asarray(Step.KEPT, jnp.int32),
        )

    def sample(self, parameters: SafeCurriculumParameters, key: jax.Array, n: int) -> Contexts:
        return self.cells.sample(parameters.probabilities, key, n)

    def update(self, parameters: SafeCurriculumParameters, rollout: RoundRollout) -> SafeCurriculumParameters:
        ended = self._whole_episodes(rollout)
        if ended.size == 0:
            return parameters.replace(step=jnp.asarray(Step.KEPT, jnp.int32))
        lowest_return = min(float(parameters.lowest_return), float(ended.returns.min()))
        highest_cost = max(float(parameters.highest_cost), float(ended.costs.max()))
        phase, rounds_in_phase = Phase(int(parameters.phase)), int(parameters.rounds_in_phase)

        successes, failures = self._buffers_with(phase, _Episodes.from_buffer(parameters.successes), _Episodes.from_buffer(parameters.failures), ended)
        # The noise of phases 1 and 2 is seeded by the round's episodes: they differ between runs with different seeds.
        generator = np.random.default_rng([rollout.round_index, zlib.crc32(rollout.completed_episodes.contexts.tobytes())])
        source = self._source(phase, successes, rounds_in_phase, lowest_return, highest_cost, generator)
        feasible, return_model, cost_model = self._feasible(successes.joined(failures), parameters.return_model, parameters.cost_model)
        probabilities, step = self._next_distribution(source, feasible)
        following = self._phase_after(phase, successes)
        return SafeCurriculumParameters(
            probabilities=jnp.asarray(probabilities, jnp.float32),
            phase=jnp.asarray(following, jnp.int32),
            rounds_in_phase=jnp.asarray(rounds_in_phase + 1 if following == phase else 0, jnp.int32),
            successes=successes.to_buffer(self.buffer_size),
            failures=failures.to_buffer(self.buffer_size),
            return_model=jnp.asarray(return_model, jnp.float32),
            cost_model=jnp.asarray(cost_model, jnp.float32),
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
            "success_buffer": float((np.asarray(parameters.successes.cells) != EMPTY).mean()),
            "failure_buffer": float((np.asarray(parameters.failures.cells) != EMPTY).mean()),
        }

    # ---- the parts of an update ----------------------------------------------- #

    def _whole_episodes(self, rollout: RoundRollout) -> _Episodes:
        """The round's episodes that ran their full length. A partial one has too low a cost and
        would count as safe."""
        episodes = rollout.completed_episodes
        whole = episodes.lengths == self.settings.episode_length
        return _Episodes(
            self.cells.cell_of(episodes.contexts[whole]), episodes.returns[whole].astype(np.float64), episodes.costs[whole].astype(np.float64),
            np.full(int(whole.sum()), rollout.round_index),
        )

    def _is_success(self, episodes: _Episodes) -> np.ndarray:
        return (episodes.returns >= self.settings.return_threshold) & (episodes.costs <= self.settings.cost_threshold)

    def _buffers_with(self, phase: Phase, successes: _Episodes, failures: _Episodes, ended: _Episodes) -> Tuple[_Episodes, _Episodes]:
        """The success and the failure buffer after the round (module docstring)."""
        if phase == Phase.TARGET:
            succeeded = self._is_success(ended)
            failures = failures.joined(ended.rows(~succeeded))
            successes, thinned_cells = self._with_new_successes(successes, ended.rows(succeeded))
            failures = failures.rows(~self._outdated(failures, successes, thinned_cells))
        else:
            # an episode enters when it is at least as good as the median, and the best ones stay
            badness = (lambda some: some.costs) if phase == Phase.SAFETY else (lambda some: -some.returns)
            enters = badness(ended) <= np.median(badness(successes)) if successes.size else np.ones(ended.size, dtype=bool)
            failures = failures.joined(ended.rows(~enters))
            candidates = successes.joined(ended.rows(enters))
            successes = candidates.rows(np.argsort(badness(candidates), kind="stable")[: self.buffer_size])
        return successes, failures.rows(np.arange(failures.size)[-self.buffer_size :])

    def _with_new_successes(self, stored: _Episodes, new: _Episodes) -> Tuple[_Episodes, np.ndarray]:
        """The success buffer of phase 3 with the ``new`` successes, and the cells ``[K]`` of bool in
        which a success had to go for lack of room. Episodes left from phase 2 that are no success
        are replaced first, the lowest returns before the others. Among the successes, those
        nearest to μ stay, and of a cell the newest."""
        unsuccessful = np.flatnonzero(~self._is_success(stored))
        replaced = unsuccessful[np.argsort(stored.returns[unsuccessful], kind="stable")[: new.size]]
        episodes = stored.rows(np.setdiff1d(np.arange(stored.size), replaced)).joined(new)
        if episodes.size <= self.buffer_size:
            return episodes, np.zeros(self.cells.size, dtype=bool)
        available = np.bincount(episodes.cells, minlength=self.cells.size)
        keep = nearest_selection(available, self.settings.successes_per_cell, self._squared_distances)
        order = np.lexsort((-episodes.rounds, episodes.cells))  # by cell, the newest first
        place_in_cell = np.arange(order.size) - np.searchsorted(episodes.cells[order], episodes.cells[order])
        return episodes.rows(np.sort(order[place_in_cell < keep[episodes.cells[order]]])), keep < available

    def _outdated(self, failures: _Episodes, successes: _Episodes, thinned_cells: np.ndarray) -> np.ndarray:
        """``[N]`` of bool: the failures in ``thinned_cells`` that ended before the oldest success left in their cell."""
        oldest_success = np.full(self.cells.size, np.iinfo(np.int64).max)
        np.minimum.at(oldest_success, successes.cells, successes.rounds)
        return thinned_cells[failures.cells] & (failures.rounds < oldest_success[failures.cells])

    def _phase_after(self, phase: Phase, buffer: _Episodes) -> Phase:
        if phase == Phase.SAFETY and np.median(buffer.costs) <= self.settings.cost_threshold:
            return Phase.PERFORMANCE
        if phase == Phase.PERFORMANCE and np.median(buffer.returns) >= self.settings.return_threshold:
            return Phase.TARGET
        return phase

    def _source(
        self, phase: Phase, buffer: _Episodes, rounds_in_phase: int, lowest_return: float, highest_cost: float, generator: np.random.Generator
    ) -> np.ndarray:
        """``[K]``: q⁺."""
        if phase == Phase.TARGET:
            counts = np.bincount(buffer.cells, minlength=self.cells.size)
            return counts / counts.sum()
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

    def _feasible(self, known: _Episodes, return_model: jax.Array, cost_model: jax.Array) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The cells ``[K]`` of bool that are estimated from the ``known`` episodes to meet both
        thresholds, and the two regressions refitted to those episodes."""
        refitted_return_model, estimated_return = self._estimated(return_model, known.cells, known.returns)
        refitted_cost_model, estimated_cost = self._estimated(cost_model, known.cells, known.costs)
        feasible = (estimated_return >= self.settings.return_threshold) & (estimated_cost <= self.settings.cost_threshold)
        return feasible, refitted_return_model, refitted_cost_model

    def _estimated(self, model: jax.Array, cells: np.ndarray, values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The regression ``model`` refitted to the episodes' ``values``, and its estimate ``[K]`` in every cell."""
        observations = gaussian_process.CellObservations.of(cells, values, self.cells.size)
        refitted = gaussian_process.fitted(np.asarray(model), observations, self._squared_distances)
        return refitted, gaussian_process.predicted_means(refitted, observations, self._squared_distances)

    def _next_distribution(self, source: np.ndarray, feasible: np.ndarray) -> Tuple[np.ndarray, Step]:
        nearest = nearest_distribution(self._target, feasible, source, self.settings.distance_bound, self._squared_distances)
        return (source, Step.SOURCE) if nearest is None else (nearest, Step.PROGRAM)


def _shares(advantages: np.ndarray) -> np.ndarray:
    """The positive parts of ``advantages`` as shares of their sum; equal shares when none is positive."""
    positive = np.clip(advantages, 0.0, None)
    total = positive.sum()
    return positive / total if total > 0.0 else np.full(advantages.size, 1.0 / advantages.size)
