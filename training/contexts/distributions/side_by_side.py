"""Several distributions side by side: the contexts of one evaluation rollout.

The slots are divided into equal blocks, one per distribution in the given order, and every slot
of block ``i`` draws its contexts from ``distributions[i]``. The trainer tests a policy on the
training contexts and on every kind of held-out contexts in one rollout this way
(``training/evaluation/populations.py``).
"""
from __future__ import annotations

import dataclasses
from typing import Dict, FrozenSet, Tuple

import jax
import jax.numpy as jnp

from training.contexts.distribution import ContextDistribution, DistributionParameters
from training.contexts.rollout import RoundRollout
from training.contexts.space import Contexts, ContextSpace
from training.contexts.statistics import EpisodeStatistic

SideBySideParameters = Tuple[DistributionParameters, ...]
"""The parameters of every distribution, in order."""


@dataclasses.dataclass(frozen=True)
class SideBySideDistributions:
    space: ContextSpace  # holds the contexts of every distribution
    distributions: Tuple[ContextDistribution, ...]

    @property
    def required_statistics(self) -> FrozenSet[EpisodeStatistic]:
        return frozenset()

    def initialise(self) -> SideBySideParameters:
        return tuple(distribution.initialise() for distribution in self.distributions)

    def sample(self, parameters: SideBySideParameters, key: jax.Array, n: int) -> Contexts:
        slots_per_distribution, left_over = divmod(n, len(self.distributions))
        if left_over:
            raise ValueError(f"{n} slots cannot be divided equally over {len(self.distributions)} distributions")
        keys = jax.random.split(key, len(self.distributions))
        return jnp.concatenate([
            distribution.sample(own_parameters, own_key, slots_per_distribution)
            for distribution, own_parameters, own_key in zip(self.distributions, parameters, keys)
        ])

    def update(self, parameters: SideBySideParameters, rollout: RoundRollout) -> SideBySideParameters:
        return parameters

    def summary(self, parameters: SideBySideParameters) -> Dict[str, float]:
        return {}
