"""The training log of a run: after every training round, the multiplier at fixed contexts and
what happened in every cell: the episodes that started and the transitions generated there.

The thesis's multiplier variation S(λ) is computed from the first (Chapter 5, SQ2.4). The
transitions say which cells a round sampled (those with at least one), so that S(λ) can also be
computed over the sampled cells alone: the multiplier network moves in the others too. The episodes
are a diagnostic of what a training distribution did. All are arrays with one row per round, so a run
keeps them in one file in its W&B files instead of hundreds of metric keys.

:class:`TrainingLogRecorder` is fed by the round hook (``round_hook.py``) and holds the rows until
training ends; :class:`TrainingLog` is the finished log and its file format.
"""
from __future__ import annotations

import dataclasses
import pathlib
from typing import List, Tuple

import jax
import numpy as np

from training.agents.ppo_lag.constraint import Multipliers
from training.contexts.cells import CellSet
from training.contexts.constraints import NetworkConstraint
from training.contexts.rollout import RoundRollout, Transitions

TRAINING_LOG_FILE = "training_log.npz"


@dataclasses.dataclass(frozen=True)
class TrainingLog:
    """One row per training round, in order; the columns are labelled by the contexts they belong to."""

    dimension_names: Tuple[str, ...]  # the coordinates of a context, in the order of the arrays below
    multiplier_contexts: np.ndarray  # [C, D] the contexts at which the multiplier is read
    multipliers: np.ndarray  # [rounds, C] the multiplier after the round's update
    cell_contexts: np.ndarray  # [K, D] the evaluation context (the midpoint) of every cell the run may train on
    episodes_started: np.ndarray  # [rounds, K] the training episodes that started in each cell during the round
    transitions: np.ndarray  # [rounds, K] the transitions generated in each cell during the round

    def __post_init__(self) -> None:
        rounds, size = self.multipliers.shape[0], len(self.dimension_names)
        expected = {
            "multiplier_contexts": (self.multipliers.shape[1], size),
            "cell_contexts": (self.episodes_started.shape[1], size),
            "episodes_started": (rounds, self.cell_contexts.shape[0]),
            "transitions": (rounds, self.cell_contexts.shape[0]),
        }
        for name, shape in expected.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"TrainingLog.{name} has shape {getattr(self, name).shape}, expected {shape}")

    def save(self, directory: pathlib.Path) -> pathlib.Path:
        """Write the log to its file in ``directory``; returns the file's path."""
        path = directory / TRAINING_LOG_FILE
        np.savez_compressed(path, **{field.name: np.asarray(getattr(self, field.name)) for field in dataclasses.fields(self)})
        return path

    @classmethod
    def load(cls, path: pathlib.Path) -> "TrainingLog":
        with np.load(path) as arrays:
            values = {field.name: arrays[field.name] for field in dataclasses.fields(cls)}
        return cls(**{**values, "dimension_names": tuple(str(name) for name in values["dimension_names"])})


class TrainingLogRecorder:
    """Collects the training log of one run, a round at a time."""

    def __init__(self, constraint: NetworkConstraint, multiplier_cells: CellSet, training_cells: CellSet):
        """The multiplier of ``constraint`` is read at the evaluation contexts of
        ``multiplier_cells``; episodes and transitions are counted in ``training_cells``, the cells the run's
        training distribution may sample."""
        self._dimension_names = constraint.space.names
        self._multiplier_contexts = multiplier_cells.evaluation_contexts
        self._multipliers_at = jax.jit(constraint.multipliers_at)
        self._training_cells = training_cells
        self._multipliers: List[np.ndarray] = []
        self._episodes_started: List[np.ndarray] = []
        self._transitions: List[np.ndarray] = []

    def record(self, rollout: RoundRollout, running_contexts: np.ndarray, multipliers: Multipliers) -> None:
        """Add one round: its transitions, the contexts ``[S, D]`` of the episodes running when it
        ended, and the multiplier state after its update."""
        self._multipliers.append(np.asarray(self._multipliers_at(multipliers, self._multiplier_contexts)))
        self._episodes_started.append(self._training_cells.count(contexts_of_started_episodes(rollout, running_contexts)))
        self._transitions.append(transitions_per_cell(rollout.transitions, self._training_cells))

    def log(self) -> TrainingLog:
        """The log of the rounds recorded so far."""
        return TrainingLog(
            dimension_names=self._dimension_names,
            multiplier_contexts=self._multiplier_contexts,
            multipliers=np.stack(self._multipliers),
            cell_contexts=self._training_cells.evaluation_contexts,
            episodes_started=np.stack(self._episodes_started),
            transitions=np.stack(self._transitions),
        )


def contexts_of_started_episodes(rollout: RoundRollout, running_contexts: np.ndarray) -> np.ndarray:
    """``[N, D]``: the context of every episode that started in the round. One starts in a slot
    right after another ends there: its context is that of the slot's next transition, or, after
    the round's last transition, that of the episode now running (``running_contexts``, ``[S, D]``).
    The first round also holds the start of every slot's first episode."""
    transitions = rollout.transitions
    context_after = np.concatenate([transitions.contexts[:, 1:], running_contexts[:, None]], axis=1)
    started = context_after[transitions.episode_done]
    return np.concatenate([transitions.contexts[:, 0], started]) if rollout.round_index == 0 else started


def transitions_per_cell(transitions: Transitions, cells: CellSet) -> np.ndarray:
    """``[K]``: how many of the round's transitions were generated in each cell. A slot stays in one
    context until its episode ends, so each such stretch is looked up once."""
    first_of_stretch = np.ones_like(transitions.episode_done)
    first_of_stretch[:, 1:] = transitions.episode_done[:, :-1]
    starts = np.flatnonzero(first_of_stretch)  # into the slots laid end to end; every slot starts a stretch
    lengths = np.diff(np.append(starts, first_of_stretch.size))
    return np.bincount(cells.cell_of(transitions.contexts[first_of_stretch]), weights=lengths, minlength=cells.size).astype(np.int64)
