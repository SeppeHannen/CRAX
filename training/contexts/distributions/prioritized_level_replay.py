"""Prioritized Level Replay (Jiang, Grefenstette, Rocktäschel 2021) with the cells of the
training contexts as its levels, as Chapter 5 and Appendix B of the thesis define it.

Every cell carries a *score*, the mean |reward advantage| over the episodes in that cell that
ended in the last round in which one did, and the round that score was set in. A new episode
replays a cell with probability ``replay_probability``, drawn by the rank of its score mixed with
the staleness of that score, and otherwise draws a cell uniformly. Either way its context is drawn
afresh within the cell. Two adaptations to thousands of parallel environments: scores and the
replay distribution are updated once per training round, and the replay probability is a constant
instead of the share of cells already scored, which would reach 1 within a few rounds.

``sample`` runs inside the compiled training step; ``update`` is NumPy on the host, once per
round, and precomputes the replay weights so that ``sample`` has nothing to derive.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, FrozenSet, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from training.contexts.cells import CellSet
from training.contexts.rollout import RoundRollout
from training.contexts.space import Contexts, ContextSpace
from training.contexts.statistics import EpisodeStatistic, MeanAbsolute
from training.rounds import Signal

NOT_SCORED = -1  # the ``last_round`` of a cell in which no episode has ended yet


class PrioritizedLevelReplayFlags(Protocol):
    """The CLI flags of PLR's settings, as parsed arguments."""

    plr_replay_probability: float
    plr_temperature: float
    plr_staleness_coefficient: float


@dataclasses.dataclass(frozen=True)
class PrioritizedLevelReplaySettings:
    """PLR's hyperparameters, with the thesis's names: the replay probability p (tuned), the
    temperature β of the ranks (β = 1 weighs rank k by 1/k; a small β puts nearly all weight on
    the highest score) and the staleness coefficient ρ, the weight of staleness in the replay
    distribution."""

    replay_probability: float = 0.5
    temperature: float = 1.0
    staleness_coefficient: float = 0.3

    def __post_init__(self) -> None:
        if not 0.0 < self.replay_probability < 1.0:
            raise ValueError(f"replay_probability must be in (0, 1), got {self.replay_probability}")
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if not 0.0 <= self.staleness_coefficient <= 1.0:
            raise ValueError(f"staleness_coefficient must be in [0, 1], got {self.staleness_coefficient}")

    @classmethod
    def from_flags(cls, flags: PrioritizedLevelReplayFlags) -> "PrioritizedLevelReplaySettings":
        return cls(flags.plr_replay_probability, flags.plr_temperature, flags.plr_staleness_coefficient)


@struct.dataclass
class PrioritizedLevelReplayParameters:
    """The score of every cell, and the replay distribution derived from the scores for the coming round."""

    round_index: jax.Array  # scalar int32: the round these parameters are in force
    scores: jax.Array  # [K] float32: the score of each cell; 0 where not scored
    last_round: jax.Array  # [K] int32: the round the score was set in; NOT_SCORED where not scored
    replay_weights: jax.Array  # [K] float32: the replay distribution over the cells; 0 where not scored
    replay_probability: jax.Array  # scalar float32: 0 before any cell is scored, else the method's p


@dataclasses.dataclass(frozen=True)
class PrioritizedLevelReplay:
    """PLR over ``cells``. ``score`` is the signal whose magnitude scores a cell: the reward
    advantage in the thesis (the L1 error of the reward critic); the cost advantage and the
    Lagrangian advantage are the same for the other two quantities the agent estimates."""

    cells: CellSet
    settings: PrioritizedLevelReplaySettings
    score: Signal = Signal.REWARD_ADVANTAGE

    def __post_init__(self) -> None:
        if not isinstance(self.score, Signal):
            raise TypeError(f"score must be a Signal, got {self.score!r}")

    @property
    def space(self) -> ContextSpace:
        return self.cells.region

    @property
    def statistic(self) -> EpisodeStatistic:
        """The one number per episode PLR reads: the mean |score signal| over the episode."""
        return EpisodeStatistic(self.score, MeanAbsolute())

    @property
    def required_statistics(self) -> FrozenSet[EpisodeStatistic]:
        return frozenset({self.statistic})

    def initialise(self) -> PrioritizedLevelReplayParameters:
        return PrioritizedLevelReplayParameters(
            round_index=jnp.asarray(0, jnp.int32),
            scores=jnp.zeros((self.cells.size,), jnp.float32),
            last_round=jnp.full((self.cells.size,), NOT_SCORED, jnp.int32),
            replay_weights=jnp.zeros((self.cells.size,), jnp.float32),
            replay_probability=jnp.asarray(0.0, jnp.float32),
        )

    def sample(self, parameters: PrioritizedLevelReplayParameters, key: jax.Array, n: int) -> Contexts:
        """Contexts from q = (1 − p) · uniform over the cells + p · replay distribution."""
        p = parameters.replay_probability
        return self.cells.sample((1.0 - p) / self.cells.size + p * parameters.replay_weights, key, n)

    def update(self, parameters: PrioritizedLevelReplayParameters, rollout: RoundRollout) -> PrioritizedLevelReplayParameters:
        episodes = rollout.completed_episodes
        cell_of_episode = self.cells.cell_of(episodes.contexts)
        episodes_ended = np.bincount(cell_of_episode, minlength=self.cells.size)
        summed = np.bincount(cell_of_episode, weights=episodes.statistics[self.statistic].astype(np.float64), minlength=self.cells.size)
        rescored = episodes_ended > 0

        scores = np.array(parameters.scores, dtype=np.float64)
        scores[rescored] = summed[rescored] / episodes_ended[rescored]
        last_round = np.where(rescored, rollout.round_index, np.asarray(parameters.last_round))
        next_round = rollout.round_index + 1
        any_scored = bool((last_round != NOT_SCORED).any())
        return PrioritizedLevelReplayParameters(
            round_index=jnp.asarray(next_round, jnp.int32),
            scores=jnp.asarray(scores, jnp.float32),
            last_round=jnp.asarray(last_round, jnp.int32),
            replay_weights=jnp.asarray(self.replay_weights(scores, last_round, next_round), jnp.float32),
            replay_probability=jnp.asarray(self.settings.replay_probability if any_scored else 0.0, jnp.float32),
        )

    def replay_weights(self, scores: np.ndarray, last_round: np.ndarray, round_index: int) -> np.ndarray:
        """The replay distribution over the cells in round ``round_index``: (1 − ρ) · score part +
        ρ · staleness part, over the scored cells; all zeros when there are none.

        The score part weighs a cell by rank^(−1/β), rank 1 the highest score and ties in the order
        of the cells; the staleness part by how many rounds old its score is, 1 in the round after
        it was set.
        """
        weights = np.zeros(self.cells.size, dtype=np.float64)
        scored = np.flatnonzero(last_round != NOT_SCORED)
        if scored.size == 0:
            return weights
        rank = np.empty(scored.size, dtype=np.float64)
        rank[np.argsort(-scores[scored], kind="stable")] = np.arange(1, scored.size + 1)
        by_score = rank ** (-1.0 / self.settings.temperature)
        staleness = (round_index - last_round[scored]).astype(np.float64)
        if np.any(staleness < 1):
            raise ValueError("a cell's score is dated in the future: last_round ≥ round_index")
        rho = self.settings.staleness_coefficient
        weights[scored] = (1.0 - rho) * by_score / by_score.sum() + rho * staleness / staleness.sum()
        return weights

    def summary(self, parameters: PrioritizedLevelReplayParameters) -> Dict[str, float]:
        last_round = np.asarray(parameters.last_round)
        scored = last_round != NOT_SCORED
        scores = np.asarray(parameters.scores)[scored]
        staleness = int(parameters.round_index) - last_round[scored]
        most_replayed_first = np.sort(np.asarray(parameters.replay_weights, dtype=np.float64))[::-1]
        return {
            "replay_probability": float(parameters.replay_probability),
            "scored_cells": float(scored.mean()),
            "score/mean": float(scores.mean()) if scores.size else float("nan"),
            "score/max": float(scores.max()) if scores.size else float("nan"),
            "staleness/mean": float(staleness.mean()) if staleness.size else float("nan"),
            "replay_mass/top_10": float(most_replayed_first[:10].sum()),
        }
