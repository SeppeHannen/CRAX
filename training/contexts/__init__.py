"""Context spaces, context distributions, and per-episode context sampling.

Vocabulary (matches the thesis):

* **context** ω — a vector of floats identifying one task of a suite.
* **context space** Ω — the box of contexts a suite can instantiate
  (:class:`ContextSpace`); per-suite definitions live in :mod:`registry`.
* **context distribution** — an object that decides which contexts the student
  trains on (:class:`ContextDistribution`). Its parameters φ_k are a pytree that
  is frozen for one training round and updated on the host between rounds.
  ``UniformDistribution`` is the reference r; ``FixedContext`` and
  ``StagedContexts`` reproduce single-level training and CRAX's manual
  curriculum without recompiling.
* **realised curriculum** q̂ — the transition-weighted empirical distribution of
  contexts the student actually trained on. Every transition carries its context
  (``state.info["context"]``), so q̂ is a histogram over the rollout data.

The :class:`ContextualAutoResetWrapper` gives every parallel slot its own
context and a *fresh* episode (new context, new layout) whenever it terminates.

See ``docs/archive/design/`` for the constraints this design follows.
"""

from training.contexts.cells import CellSet
from training.contexts.distribution import ContextDistribution, DistributionParameters
from training.contexts.distributions import (
    AssignedContexts,
    FixedContext,
    PrioritizedLevelReplay,
    PrioritizedLevelReplaySettings,
    SafeCurriculum,
    SafeCurriculumSettings,
    SideBySideDistributions,
    StagedContexts,
    UniformDistribution,
)
from training.contexts.training_curriculum import training_curriculum_metrics
from training.contexts.protocol import NO_PROTOCOL, TRAINING_REGION, Cell, EvaluationProtocol, HeldOutRegion
from training.contexts.registry import (
    HELD_OUT_KINDS_PROTOCOL,
    SuiteContexts,
    registered_environments,
    suite_contexts,
)
from training.contexts.episodes import EpisodeTracker
from training.contexts.rollout import SLOT_INDEX_KEY, TRANSITION_CONTEXT_KEY, CompletedEpisodes, RoundRollout, Transitions
from training.contexts.statistics import EpisodeStatistic, Fold, MeanAbsolute
from training.contexts.round_hook import ContextRoundHook
from training.contexts.constraints import NetworkConstraint
from training.contexts.learner import CONSTRAINTS, POLICY_CONTEXTS, Learner
from training.contexts.networks import make_contextual_ppo_networks
from training.contexts.observation import CONTEXT_OBSERVATION_KEY, SENSORS_KEY, ContextObservationWrapper
from training.contexts.setup import (
    DEFAULT_LEARNER,
    NO_DISTRIBUTION,
    TRAINING_EVALUATION,
    ContextTrainingSetup,
    CurriculumSettings,
    Evaluation,
    arm_label,
    context_training_setup,
    evaluations_for,
    parse_distribution,
    run_name_fragment,
    spec_label,
    training_distribution,
)
from training.contexts.space import Bounds, Context, Contexts, ContextSpace, ContextUnion, Dimension, box, scale_to_bounds, union
from training.contexts.training_log import TRAINING_LOG_FILE, TrainingLog, TrainingLogRecorder
from training.contexts.wrapper import (
    CONTEXT_KEY,
    ContextualAutoResetWrapper,
    attach_parameters,
    current_contexts,
    current_parameters,
    make_evaluation_wrap_env_fn,
    make_wrap_env_fn,
    wrap_for_context_evaluation,
    wrap_for_context_training,
)

__all__ = [
    "CONSTRAINTS",
    "CONTEXT_KEY",
    "CONTEXT_OBSERVATION_KEY",
    "DEFAULT_LEARNER",
    "Evaluation",
    "Learner",
    "POLICY_CONTEXTS",
    "NetworkConstraint",
    "SENSORS_KEY",
    "ContextObservationWrapper",
    "TRAINING_EVALUATION",
    "HELD_OUT_KINDS_PROTOCOL",
    "NO_PROTOCOL",
    "TRAINING_REGION",
    "AssignedContexts",
    "Cell",
    "CellSet",
    "EvaluationProtocol",
    "HeldOutRegion",
    "ContextUnion",
    "union",
    "NO_DISTRIBUTION",
    "SLOT_INDEX_KEY",
    "TRANSITION_CONTEXT_KEY",
    "Context",
    "ContextDistribution",
    "Bounds",
    "ContextRoundHook",
    "ContextSpace",
    "ContextTrainingSetup",
    "Contexts",
    "ContextualAutoResetWrapper",
    "CompletedEpisodes",
    "CurriculumSettings",
    "Dimension",
    "EpisodeStatistic",
    "EpisodeTracker",
    "FixedContext",
    "Fold",
    "DistributionParameters",
    "MeanAbsolute",
    "PrioritizedLevelReplay",
    "PrioritizedLevelReplaySettings",
    "RoundRollout",
    "SafeCurriculum",
    "SafeCurriculumSettings",
    "SideBySideDistributions",
    "StagedContexts",
    "SuiteContexts",
    "TRAINING_LOG_FILE",
    "TrainingLog",
    "TrainingLogRecorder",
    "Transitions",
    "UniformDistribution",
    "arm_label",
    "attach_parameters",
    "box",
    "context_training_setup",
    "make_contextual_ppo_networks",
    "current_contexts",
    "current_parameters",
    "evaluations_for",
    "make_evaluation_wrap_env_fn",
    "make_wrap_env_fn",
    "parse_distribution",
    "training_curriculum_metrics",
    "training_distribution",
    "registered_environments",
    "run_name_fragment",
    "scale_to_bounds",
    "spec_label",
    "suite_contexts",
    "wrap_for_context_evaluation",
    "wrap_for_context_training",
]
