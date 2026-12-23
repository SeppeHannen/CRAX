"""The host-side half of context-distribution training.

Inside the compiled training step the wrapper samples contexts from frozen
parameters φ_k, which travel in the environment state. Between calls,
:class:`ContextRoundHook` closes the loop: it takes the round's transitions (the
recorded state fields and the learner's signals on them), reads φ_k out of the
environment state, asks the distribution for φ_{k+1}, and writes φ_{k+1} back
into the state that the next call will run with. It returns the round's
``training_curriculum/*`` metrics (:mod:`training.contexts.training_curriculum`)
for the trainer to log, and adds the round to the run's training log
(:mod:`training.contexts.training_log`) when the run keeps one.

φ lives in the environment state only; the hook keeps no copy. What it keeps on
the host from one round to the next is the :class:`EpisodeTracker`, the per-slot
sums of episodes that have not ended yet, and the rows of the training log.
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

import numpy as np
from crax.envs.base import State

from training.agents.ppo_lag.constraint import Multipliers
from training.rounds import RoundHook, Signal
from training.contexts.distribution import ContextDistribution
from training.contexts.episodes import EpisodeTracker
from training.contexts.rollout import ROLLOUT_FIELDS, RoundRollout, Transitions
from training.contexts.training_curriculum import training_curriculum_metrics
from training.contexts.training_log import TrainingLogRecorder
from training.contexts.wrapper import attach_parameters, current_parameters, running_contexts_by_slot


class ContextRoundHook(RoundHook):
    """The round hook for a :class:`ContextDistribution`.

    ``num_slots`` is the trainer's ``num_envs``: the number of parallel
    environments whose partial episodes the tracker carries across rounds.
    ``training_log`` is ``None`` for a run that keeps no training log.
    """

    def __init__(self, distribution: ContextDistribution, num_slots: int, training_log: Optional[TrainingLogRecorder]):
        self.distribution = distribution
        self.training_log = training_log
        self.episodes = EpisodeTracker(num_slots, distribution.required_statistics)
        self._transitions: Optional[Transitions] = None  # this round's, between observe and on_round_end

    @property
    def extra_fields(self) -> Tuple[str, ...]:
        return ROLLOUT_FIELDS

    @property
    def required_signals(self) -> FrozenSet[Signal]:
        return frozenset(statistic.signal for statistic in self.distribution.required_statistics)

    def observe(self, rollout: Mapping[str, np.ndarray], learning_signals: Mapping[Signal, np.ndarray]) -> None:
        """The trainer's recorded fields become typed, per-slot :class:`Transitions` here,
        at the boundary; nothing downstream sees the recorded layout."""
        self._transitions = Transitions.from_recorded_fields(rollout, learning_signals, self.episodes.num_slots)

    def on_round_end(self, round_index: int, aux_state: Multipliers, env_state: State) -> Tuple[State, Dict[str, Any]]:
        if self._transitions is None:
            raise RuntimeError("on_round_end called before observe: is the hook's extra_fields recorded?")
        transitions, self._transitions = self._transitions, None
        rollout = RoundRollout(round_index, transitions, self.episodes.complete(transitions))
        if self.training_log is not None:
            self.training_log.record(rollout, running_contexts_by_slot(env_state), aux_state)

        parameters = current_parameters(env_state)  # φ_k: the distribution this round was sampled from
        env_state = attach_parameters(env_state, self.distribution.update(parameters, rollout))
        return env_state, training_curriculum_metrics(self.distribution, parameters, rollout)
