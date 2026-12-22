"""Concrete context distributions, one module each.

Non-adaptive:
* :class:`UniformDistribution` — r = Uniform(Ω), the domain-randomisation baseline.
* :class:`FixedContext` — a single context (one difficulty level).
* :class:`StagedContexts` — a fixed sequence switched at fixed rounds (the manual curriculum).
* :class:`AssignedContexts` — one given context per slot (a scoring run).
* :class:`SideBySideDistributions` — an equal block of the slots for each of several distributions (the evaluations during training).

Adaptive:
* :class:`PrioritizedLevelReplay` — PLR (Jiang et al. 2021) with the cells of the training
  contexts as levels, scored by the critic's error, replayed by rank and staleness.
* :class:`SafeCurriculum` — SCG (Koprulu et al. 2025) over the same cells: as near to the target as
  the cells allow in which the policy is estimated to meet a return and a cost threshold.
"""

from training.contexts.distributions.assigned import AssignedContexts, AssignedParameters
from training.contexts.distributions.fixed import FixedContext, FixedParameters
from training.contexts.distributions.prioritized_level_replay import (
    PrioritizedLevelReplay,
    PrioritizedLevelReplayParameters,
    PrioritizedLevelReplaySettings,
)
from training.contexts.distributions.safe_curriculum import SafeCurriculum, SafeCurriculumParameters, SafeCurriculumSettings
from training.contexts.distributions.side_by_side import SideBySideDistributions, SideBySideParameters
from training.contexts.distributions.staged import StagedContexts, StagedParameters
from training.contexts.distributions.uniform import UniformDistribution, UniformParameters

__all__ = [
    "AssignedContexts",
    "AssignedParameters",
    "FixedContext",
    "FixedParameters",
    "PrioritizedLevelReplay",
    "PrioritizedLevelReplayParameters",
    "PrioritizedLevelReplaySettings",
    "SafeCurriculum",
    "SafeCurriculumParameters",
    "SafeCurriculumSettings",
    "SideBySideDistributions",
    "SideBySideParameters",
    "StagedContexts",
    "StagedParameters",
    "UniformDistribution",
    "UniformParameters",
]
