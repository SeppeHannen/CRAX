"""The training runs of the thesis (Chapter 5, Table "The training configurations"; Appendix C).

Tuning has three stages, because the settings of one are chosen on the runs of the one before; then
come the runs of T1 to T8. Each function returns one :class:`Experiment`. The definitions under
``scripts/experiments/thesis_*.py`` call them with the settings chosen so far.

``training.results.tuning`` chooses the settings from the evaluated runs.
"""
from __future__ import annotations

import dataclasses
from typing import Mapping, Tuple

from study.configurations import RUNS, TRAINING_CONFIGURATIONS, Formulation, TrainingConfiguration, TrainingDistribution, configuration_of
from training.experiments.definition import Arm, Experiment

TUNING_SEEDS = (0, 1, 2)
# T1 has the seeds 100 to 111, T2 200 to 211, ...: no two runs share a seed, nor one with a tuning run
RESULT_SEEDS_APART = 100

COMMON: Tuple[str, ...] = (
    "--env_name", "safe_goal_point", "--alg", "ppo_lag",
    "--evaluation_protocol", "held_out_kinds", "--constraint", "network", "--initial_lambda_lagr", "0.1", "--safety_bound", "25",
    "--num_envs", "8192", "--num_timesteps", "511_180_800", "--num_evals", "21", "--num_eval_envs", "128", "--episode_length", "1000",
    "--unroll_length", "20", "--batch_size", "1024", "--num_minibatches", "32", "--num_updates_per_batch", "4",
    "--clipping_epsilon", "0.3", "--entropy_cost", "5e-3", "--discounting", "0.99", "--gae_lambda", "0.95", "--reward_scaling", "0.1",
    "--normalize_observations", "false",  # the environment scales its sensors by fixed limits (SafeGoal.sensor_limits)
    "--plr_temperature", "1", "--plr_staleness_coefficient", "0.3", "--scg_cost_threshold", "30",
    "--measure_performance", "--skip_rollout", "--skip_video", "--store_model", "true",
)
POLICY_CONTEXT: Mapping[Formulation, str] = {Formulation.F2: "told", Formulation.F3: "blind"}


@dataclasses.dataclass(frozen=True)
class LearnerSetting:
    """What stage 1 tunes."""

    learning_rate: float
    multiplier_rate: float  # η

    @property
    def flags(self) -> Tuple[str, ...]:
        return ("--learning_rate", str(self.learning_rate), "--lagrangian_coef_rate", str(self.multiplier_rate))


@dataclasses.dataclass(frozen=True)
class CurriculumChoice:
    """What stages 2 and 3 tune for one formulation: PLR's replay probability and SCG's distance bound."""

    replay_probability: float
    distance_bound: float


LEARNER_CANDIDATES: Tuple[LearnerSetting, ...] = tuple(LearnerSetting(rate, multiplier_rate) for rate in (2.5e-4, 5e-4) for multiplier_rate in (1.0, 3.0, 10.0))
REPLAY_PROBABILITY_CANDIDATES = (0.5, 0.9)
DISTANCE_BOUND_CANDIDATES = (0.07, 0.14)


def tuning_of_the_learner() -> Experiment:
    """Stage 1: every learner setting for both formulations under Uniform sampling, 36 runs."""
    return Experiment("tuning_learner", COMMON, tuple(
        _tuning_arm(formulation, TrainingDistribution.UNIFORM, setting, (), f"learning_rate={setting.learning_rate:g} multiplier_rate={setting.multiplier_rate:g}")
        for setting in LEARNER_CANDIDATES for formulation in Formulation
    ), TUNING_SEEDS)


def tuning_of_plr(learner: Mapping[Formulation, LearnerSetting]) -> Experiment:
    """Stage 2: PLR's replay probability, with the learner setting chosen for each formulation, 12 runs."""
    return Experiment("tuning_plr", COMMON, tuple(
        _tuning_arm(formulation, TrainingDistribution.PLR, learner[formulation], _plr_flags(probability), f"replay_probability={probability:g}")
        for probability in REPLAY_PROBABILITY_CANDIDATES for formulation in Formulation
    ), TUNING_SEEDS)


def tuning_of_scg(learner: Mapping[Formulation, LearnerSetting], return_threshold: float) -> Experiment:
    """Stage 3: SCG's distance bound, 12 runs. ``return_threshold`` is ζ, calibrated on stage 1."""
    return Experiment("tuning_scg", COMMON, tuple(
        _tuning_arm(formulation, TrainingDistribution.SCG, learner[formulation], _scg_flags(bound, return_threshold), f"distance_bound={bound:g}")
        for bound in DISTANCE_BOUND_CANDIDATES for formulation in Formulation
    ), TUNING_SEEDS)


def result_runs(learner: Mapping[Formulation, LearnerSetting], curriculum: Mapping[Formulation, CurriculumChoice], return_threshold: float) -> Experiment:
    """T1 to T8 with ``RUNS`` seeds each, 96 runs."""
    curriculum_flags = {
        TrainingDistribution.UNIFORM: lambda choice: (),
        TrainingDistribution.PLR: lambda choice: _plr_flags(choice.replay_probability),
        TrainingDistribution.SCG: lambda choice: _scg_flags(choice.distance_bound, return_threshold),
    }
    return Experiment("results", COMMON, tuple(
        Arm(configuration.code,
            (*_configuration_flags(configuration), *learner[configuration.formulation].flags,
             *curriculum_flags[configuration.training_distribution](curriculum[configuration.formulation])),
            seed_offset=RESULT_SEEDS_APART * (index + 1))
        for index, configuration in enumerate(TRAINING_CONFIGURATIONS)
    ), tuple(range(RUNS)))


def _tuning_arm(formulation: Formulation, distribution: TrainingDistribution, learner: LearnerSetting, flags: Tuple[str, ...], variant: str) -> Arm:
    label = f"{formulation.value}_{variant}".replace(" ", "_").replace("=", "_")
    return Arm(label, (*_configuration_flags(configuration_of(formulation, distribution)), *learner.flags, *flags, "--arm_variant", variant))


def _configuration_flags(configuration: TrainingConfiguration) -> Tuple[str, ...]:
    return (
        "--context_distribution", configuration.training_distribution.name.lower(), "--policy_context", POLICY_CONTEXT[configuration.formulation],
        *(("--reference",) if configuration.trains_on_all_cells else ()),
    )


def _plr_flags(replay_probability: float) -> Tuple[str, ...]:
    return ("--plr_replay_probability", str(replay_probability))


def _scg_flags(distance_bound: float, return_threshold: float) -> Tuple[str, ...]:
    return ("--scg_distance_bound", str(distance_bound), "--scg_return_threshold", str(return_threshold))
