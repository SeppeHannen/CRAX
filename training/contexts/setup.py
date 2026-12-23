"""From the CLI — training distribution, evaluation protocol, and the two learner switches — to the keyword arguments ``train(...)`` needs.

A distribution is written as a short spec, the same grammar wherever one is named:

    uniform            uniform over the region it is given (the training contexts, or Ω)
    level:3            point mass on the suite's difficulty level 3
    staged:1,2,3       CRAX's manual curriculum: level 1, then 2, then 3, equal split of the rounds
    plr                Prioritized Level Replay over the cells of the protocol's training contexts,
                       scored by the reward critic's error (the thesis's PLR)
    plr:<signal>       the same, scored by that signal's magnitude: reward, cost, or lagrangian
                       (the advantage the policy loss optimises, A_r − λ A_c)

    scg                Safe Curriculum Generation over the same cells, starting on the cells without hazards

``plr`` and ``scg`` are curricula: they adapt to the learner, need a protocol with cells, and have
settings of their own (``--plr_*``, ``--scg_*``; :class:`CurriculumSettings`), so only a training
distribution can be one (:func:`training_distribution`).

The training distribution is what the student learns on. The **evaluation
protocol** (:class:`~training.contexts.protocol.EvaluationProtocol`,
``docs/archive/design/generalization_evaluation.md``) says where it may put mass:
on the protocol's training contexts, never on its held-out regions. A
**reference** run trains on all of the protocol's contexts instead. The policy
is tested while it trains on the training contexts and on the protocol's held-out
regions that say so, uniformly on each (metrics ``evaluation/<name>/...``), all in one
rollout. These tests show whether a run goes well; the thesis's results come from
the stored checkpoints. Every run of a protocol has the same tests, reference or not.
The :class:`~training.contexts.learner.Learner` says how the
constraint is held and what the policy observes; it is built over the
protocol's contexts, so a coordinate the protocol keeps fixed is no input to
the multiplier. Nothing here is suite-specific: levels and protocols are
resolved through the registry.

An **arm** of an experiment is everything that may differ between the runs of
one group: the training distribution, the learner, whether the run is a
reference, any environment overrides the run was given (``--env_kwargs``,
e.g. a variant of the suite's sensors), and the hyperparameters an experiment
compares, which it puts into words with ``--arm_variant``. The label
``"<training spec> <learner> [reference] <key>=<value> ... [<variant>]"`` names it in the
run name and in the W&B config (``arm``), which the dashboard groups lines by.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any, Dict, Mapping, Optional, Protocol, Tuple

import numpy as np

from training.contexts.cells import CellSet
from training.contexts.distribution import ContextDistribution
from training.contexts.distributions import (
    FixedContext,
    PrioritizedLevelReplay,
    PrioritizedLevelReplaySettings,
    SafeCurriculum,
    SafeCurriculumSettings,
    SideBySideDistributions,
    StagedContexts,
    UniformDistribution,
)
from training.contexts.distributions.prioritized_level_replay import PrioritizedLevelReplayFlags
from training.contexts.distributions.safe_curriculum import SafeCurriculumFlags
from training.contexts.learner import Learner
from training.contexts.protocol import NO_PROTOCOL, TRAINING_REGION, EvaluationProtocol
from training.contexts.registry import HAZARD_COUNT_DIMENSION, SuiteContexts, suite_contexts
from training.contexts.space import Context, ContextSpace
from training.contexts.round_hook import ContextRoundHook
from training.contexts.training_log import TrainingLogRecorder
from training.contexts.wrapper import make_evaluation_wrap_env_fn, make_wrap_env_fn
from training.evaluation import EvaluationPopulations
from training.rounds import Signal, rounds_of_run

NO_DISTRIBUTION = "none"
# The published PPO-Lagrange: one λ, a policy that does not see ω. Every other learner needs a context distribution.
DEFAULT_LEARNER = Learner(constraint="scalar", policy_context="blind")
# The test on the training contexts, which every context run has; the others have the name of their held-out region.
TRAINING_EVALUATION = TRAINING_REGION
SIGNAL_NAMES = tuple(signal.value for signal in Signal)
PRIORITIZED_LEVEL_REPLAY, SAFE_CURRICULUM = "plr", "scg"
CURRICULUM_HELP = f"{SAFE_CURRICULUM!r}, {PRIORITIZED_LEVEL_REPLAY!r} or '{PRIORITIZED_LEVEL_REPLAY}:<signal>' with signal in {SIGNAL_NAMES}"
SPEC_HELP = "'uniform', 'level:<n>' or 'staged:<n>,<n>,...'"


class CurriculumFlags(PrioritizedLevelReplayFlags, SafeCurriculumFlags, Protocol):
    """The CLI flags that say which curriculum a run trains under and with what settings, as parsed arguments."""

    context_distribution: str


@dataclasses.dataclass(frozen=True)
class CurriculumSettings:
    """The hyperparameters of the curricula. SCG's have no defaults (they are tuned and
    calibrated), so only a run that trains under SCG has them."""

    prioritized_level_replay: PrioritizedLevelReplaySettings = PrioritizedLevelReplaySettings()
    safe_curriculum: Optional[SafeCurriculumSettings] = None

    @classmethod
    def from_flags(cls, flags: CurriculumFlags) -> "CurriculumSettings":
        trains_under_scg = flags.context_distribution == SAFE_CURRICULUM
        return cls(PrioritizedLevelReplaySettings.from_flags(flags), SafeCurriculumSettings.from_flags(flags) if trains_under_scg else None)


@dataclasses.dataclass(frozen=True)
class Evaluation:
    """One distribution the policy is scored on: its W&B name (``evaluation/<name>/*``),
    the distribution, and the words the dashboard uses for it."""

    name: str
    distribution: ContextDistribution
    label: str


def parse_distribution(spec: str, suite: SuiteContexts, region: ContextSpace, total_rounds: int) -> ContextDistribution:
    """A :class:`ContextDistribution` from its CLI spec (see module docstring) that puts mass
    only on ``region``, a region of the suite's Ω: a run's training contexts, or all of its
    protocol's contexts for a replay. A spec that names a context outside ``region`` (a
    held-out level) is refused."""
    kind, _, argument = spec.partition(":")
    if kind == "uniform" and not argument:
        return UniformDistribution(region)
    if kind == "level" and argument:
        return FixedContext(region, _level_within(suite, int(argument), region))
    if kind == "staged" and argument:
        import jax.numpy as jnp

        stages = jnp.stack([_level_within(suite, int(level), region) for level in argument.split(",")])
        return StagedContexts.equal_split(region, stages, total_rounds)
    raise ValueError(f"cannot parse distribution spec {spec!r}; expected {SPEC_HELP} (a training distribution can also be {CURRICULUM_HELP})")


def training_distribution(
    spec: str, suite: SuiteContexts, protocol: EvaluationProtocol, reference: bool, total_rounds: int, curriculum_settings: CurriculumSettings
) -> ContextDistribution:
    """What a run trains on: the distribution its spec names, on the contexts its protocol lets it
    train on. A curriculum chooses among the protocol's cells of those contexts."""
    kind, separator, argument = spec.partition(":")
    region = protocol.training_contexts(reference)
    if kind not in (PRIORITIZED_LEVEL_REPLAY, SAFE_CURRICULUM):
        return parse_distribution(spec, suite, region, total_rounds)
    if separator and (kind == SAFE_CURRICULUM or argument not in SIGNAL_NAMES):
        raise ValueError(f"cannot parse distribution spec {spec!r}; expected {CURRICULUM_HELP}")
    if protocol.name == NO_PROTOCOL:
        raise ValueError(f"{spec!r} chooses among the cells of an evaluation protocol; give --evaluation_protocol")
    cells = CellSet(region, protocol.cells_within(region))
    if kind == PRIORITIZED_LEVEL_REPLAY:
        score = Signal(argument) if separator else Signal.REWARD_ADVANTAGE
        return PrioritizedLevelReplay(cells, curriculum_settings.prioritized_level_replay, score)
    if curriculum_settings.safe_curriculum is None:
        raise ValueError(f"{spec!r} needs the settings of SCG, which have no defaults")
    return SafeCurriculum(cells, suite.space, _cells_without_hazards(cells), curriculum_settings.safe_curriculum)


def _cells_without_hazards(cells: CellSet) -> np.ndarray:
    """``[K]`` of bool: where SCG starts, the cells in which no cost can occur."""
    return cells.evaluation_contexts[:, cells.region.index(HAZARD_COUNT_DIMENSION)] == 0


def _level_within(suite: SuiteContexts, level: int, region: ContextSpace) -> Context:
    """The suite's difficulty level as a context, refused when ``region`` does not contain it."""
    context = suite.level(level)
    if not bool(region.contains(context[None])[0]):
        raise ValueError(
            f"{suite.env_name}: level {level} ({suite.space.decode(context)}) is not among the contexts this "
            f"distribution may sample under the run's evaluation protocol\n{region.describe()}"
        )
    return context


def spec_label(spec: str) -> str:
    """Run-name fragment: ``staged:1,2,3`` -> ``staged123``."""
    return spec.replace(":", "").replace(",", "")


EnvironmentOverrides = Mapping[str, Any]
"""The environment constructor arguments a run overrides (``--env_kwargs``); ``{}`` for the suite's defaults."""


REFERENCE_WORD = "reference"


def arm_label(training_spec: str, learner: Learner, reference: bool, environment_overrides: EnvironmentOverrides, variant: str = "") -> str:
    """The arm as the dashboard legend shows it: ``"plr network told"``,
    ``"uniform network blind reference drag=1.2"``, ``"uniform network told multiplier_rate=3"``."""
    overrides = "".join(f" {key}={value}" for key, value in sorted(environment_overrides.items()))
    return f"{training_spec} {learner.label}{' ' + REFERENCE_WORD if reference else ''}{overrides}{' ' + variant if variant else ''}"


def run_name_fragment(training_spec: str, learner: Learner, reference: bool, environment_overrides: EnvironmentOverrides, variant: str = "") -> str:
    """The arm in a run name: ``plr_network_told``,
    ``uniform_network_blind_reference_drag_12``."""
    overrides = "".join(f"_{key}_{value}" for key, value in sorted(environment_overrides.items()))
    learner_words = learner.label.replace(" ", "_") + (f"_{REFERENCE_WORD}" if reference else "")
    variant_words = f"_{variant}".replace(" ", "_").replace("=", "_") if variant else ""
    return re.sub(r"[^A-Za-z0-9_]", "", f"{spec_label(training_spec)}_{learner_words}{overrides}{variant_words}")


@dataclasses.dataclass(frozen=True)
class ContextTrainingSetup:
    """Everything an entry point needs to run one arm of an experiment."""

    suite: SuiteContexts
    protocol: EvaluationProtocol
    reference: bool  # trains on all of the protocol's contexts, its held-out regions included
    training_spec: str
    distribution: ContextDistribution
    learner: Learner
    environment_overrides: EnvironmentOverrides
    arm_variant: str
    evaluations: Tuple[Evaluation, ...]
    num_envs: int
    steps_per_round: int
    total_rounds: int

    @property
    def arm(self) -> str:
        return arm_label(self.training_spec, self.learner, self.reference, self.environment_overrides, self.arm_variant)

    @property
    def run_name_fragment(self) -> str:
        return run_name_fragment(self.training_spec, self.learner, self.reference, self.environment_overrides, self.arm_variant)

    def training_log_recorder(self) -> Optional[TrainingLogRecorder]:
        """A recorder for the run's training log: the multiplier at the evaluation contexts of the
        protocol's training contexts (the same for a reference run), and the episodes started in
        every cell the run may train on. ``None`` for a run without a multiplier network or
        without a protocol, which has no cells to log."""
        if not self.learner.holds_constraint_per_context or self.protocol.name == NO_PROTOCOL:
            return None
        cells_of = lambda region: CellSet(region, self.protocol.cells_within(region))
        return TrainingLogRecorder(
            self.learner.per_context_constraint(self.protocol.contexts),
            multiplier_cells=cells_of(self.protocol.training),
            training_cells=cells_of(self.protocol.training_contexts(self.reference)),
        )

    def train_kwargs(self, training_log: Optional[TrainingLogRecorder]) -> Dict[str, Any]:
        """Keyword arguments for ``train(...)`` (any CRAX PPO-family trainer; a per-context
        constraint needs PPO-Lagrange, the only agent that takes a ``constraint``).
        ``training_log`` is the recorder every round is added to
        (:meth:`training_log_recorder`), kept by the caller, who saves the log after training.

        ``training_metrics_steps`` makes the trainer report the training
        episodes' return, cost and length (``episodic/*``) once per round, the
        same cadence as every other training-side metric on the dashboard.
        """
        return {
            "wrap_env_fn": make_wrap_env_fn(self.distribution),
            "round_hook": ContextRoundHook(self.distribution, num_slots=self.num_envs, training_log=training_log),
            "evaluation_populations": EvaluationPopulations(
                names=tuple(evaluation.name for evaluation in self.evaluations),
                wrap_env_fn=make_evaluation_wrap_env_fn(SideBySideDistributions(
                    self.protocol.contexts, tuple(evaluation.distribution for evaluation in self.evaluations)
                )),
            ),
            "training_metrics_steps": self.steps_per_round,
            **self.learner.train_kwargs(self.protocol.contexts),
        }

    def wandb_config(self) -> Dict[str, Any]:
        """What the dashboard's text panels need to describe this run (see training/dashboard)."""
        return {
            "task": dataclasses.asdict(self.suite.task),
            "context_space": {
                dimension.name: {"low": dimension.low, "high": dimension.high, "description": dimension.description}
                for dimension in self.suite.space.dimensions
            },
            "context_space_integer_total_cap": self.suite.space.integer_total_cap,
            "evaluation_protocol": self.protocol.name,
            "reference": self.reference,
            "training_distribution": self.training_spec,
            "constraint": self.learner.constraint,
            "policy_context": self.learner.policy_context,
            "arm": self.arm,
            "evaluations": {evaluation.name: evaluation.label for evaluation in self.evaluations},
            "num_rounds": self.total_rounds,
            "environment_steps_per_round": self.steps_per_round,
        }

    def describe(self) -> str:
        switches = getattr(self.distribution, "switch_rounds", None)
        staged_note = f" (stage switches at rounds {list(switches)})" if switches is not None else ""
        if not self.protocol.held_out:
            held_out = ""
        elif self.reference:
            held_out = f"protocol {self.protocol.name}, reference run: nothing held out of training; "
        else:
            held_out = f"protocol {self.protocol.name}, held out of training: {', '.join(region.name for region in self.protocol.held_out)}; "
        return (
            f"training on {self.training_spec}{staged_note}; {held_out}"
            f"constraint {self.learner.constraint}, policy {self.learner.policy_context}, critics told; "
            f"{self.total_rounds} rounds of {self.steps_per_round:,} env steps; "
            f"tested during training on {[evaluation.name for evaluation in self.evaluations]}\n{self.distribution.space.describe()}"
        )


def evaluations_for(protocol: EvaluationProtocol) -> Tuple[Evaluation, ...]:
    """What every run under ``protocol`` is tested on while it trains: uniform over its training
    contexts, and over each held-out region that is ``tested_during_training``. The same for a
    reference run, so the two are compared evaluation by evaluation. The one place that rule is
    written; ``train_kwargs``, the W&B config and the dashboard all read the result."""
    return (
        Evaluation(TRAINING_EVALUATION, UniformDistribution(protocol.training), "the training contexts"),
        *(
            Evaluation(region.name, UniformDistribution(region.space), region.label)
            for region in protocol.held_out if region.tested_during_training
        ),
    )


def context_training_setup(
    env_name: str,
    training_spec: str,
    learner: Learner,
    *,
    curriculum_settings: CurriculumSettings,
    protocol_name: str,
    reference: bool,
    environment_overrides: EnvironmentOverrides,
    num_timesteps: int,
    num_evals: int,
    num_envs: int,
    batch_size: int,
    unroll_length: int,
    num_minibatches: int,
    action_repeat: int = 1,
    arm_variant: str = "",
) -> Optional[ContextTrainingSetup]:
    """The setup for one run, or ``None`` when ``training_spec`` is ``"none"`` (a stock run,
    which has no context for the learner to be contextual about: refused unless the
    learner is the default, scalar and blind, and no protocol is named).
    ``protocol_name`` and ``reference`` are the run's ``--evaluation_protocol`` and
    ``--reference``: where the training distribution may put mass. ``environment_overrides``
    are the run's ``--env_kwargs`` and ``arm_variant`` its ``--arm_variant``; they name the arm with
    the distribution and the learner."""
    if training_spec == NO_DISTRIBUTION:
        if learner != DEFAULT_LEARNER:
            raise ValueError(
                f"--constraint {learner.constraint} / --policy_context {learner.policy_context} need a context "
                f"distribution; a stock run (--context_distribution none) has no context"
            )
        if protocol_name != NO_PROTOCOL or reference:
            raise ValueError("--evaluation_protocol / --reference need a context distribution; a stock run has no context")
        return None
    suite = suite_contexts(env_name)
    protocol = suite.protocol(protocol_name)
    if reference and not protocol.held_out:
        raise ValueError(f"--reference means training on a protocol's held-out contexts too; protocol {protocol.name!r} holds none out")
    steps_per_round = batch_size * unroll_length * num_minibatches * action_repeat
    total_rounds = rounds_of_run(num_timesteps, num_evals, steps_per_round)  # a staged curriculum splits these equally
    return ContextTrainingSetup(
        suite=suite,
        protocol=protocol,
        reference=reference,
        training_spec=training_spec,
        distribution=training_distribution(training_spec, suite, protocol, reference, total_rounds, curriculum_settings),
        learner=learner,
        environment_overrides=dict(environment_overrides),
        arm_variant=arm_variant,
        evaluations=evaluations_for(protocol),
        num_envs=num_envs,
        steps_per_round=steps_per_round,
        total_rounds=total_rounds,
    )
