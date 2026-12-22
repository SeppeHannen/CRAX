"""A finished training run as the analysis needs it: which configuration it is, and what was recorded."""
from __future__ import annotations

import dataclasses
import pathlib
from typing import Any, List, Mapping, Sequence, Tuple

import wandb

from study.configurations import Formulation, TrainingConfiguration, TrainingDistribution
from training.contexts.registry import HELD_OUT_KINDS_PROTOCOL
from training.contexts.training_log import TRAINING_LOG_FILE, TrainingLog
from training.stored_policies.evaluations import EVALUATIONS, evaluations_of
from training.stored_policies.group import finished_runs
from training.stored_policies.outcomes import CaseOutcomes

FORMULATION_OF_LEARNER: Mapping[Tuple[str, str], Formulation] = {("network", "told"): Formulation.F2, ("network", "blind"): Formulation.F3}
DISTRIBUTION_OF_SPEC: Mapping[str, TrainingDistribution] = {
    "uniform": TrainingDistribution.UNIFORM, "plr": TrainingDistribution.PLR, "scg": TrainingDistribution.SCG,
}

# The hyperparameters that Appendix C tunes, by the training distribution whose runs read them.
TUNED_FLAGS: Mapping[TrainingDistribution, Tuple[str, ...]] = {
    TrainingDistribution.UNIFORM: ("learning_rate", "lagrangian_coef_rate"),
    TrainingDistribution.PLR: ("learning_rate", "lagrangian_coef_rate", "plr_replay_probability"),
    TrainingDistribution.SCG: ("learning_rate", "lagrangian_coef_rate", "scg_distance_bound"),
}


@dataclasses.dataclass(frozen=True)
class TrainedRun:
    """One run of one training configuration."""

    name: str
    configuration: TrainingConfiguration
    seed: int
    tuned: Mapping[str, float]  # the value of every flag of TUNED_FLAGS that this run reads
    environment_steps_per_round: int
    training_log: TrainingLog
    outcomes: Tuple[CaseOutcomes, ...]  # of every evaluation of every checkpoint

    def of_evaluation(self, name: str) -> List[CaseOutcomes]:
        """The outcomes of one evaluation, a checkpoint each, in the order of training."""
        return sorted((outcomes for outcomes in self.outcomes if outcomes.evaluation == name), key=lambda outcomes: outcomes.environment_steps)


def configuration_of_run(config: Mapping[str, Any]) -> TrainingConfiguration:
    """T1 to T8, from the run's W&B config."""
    learner, spec = (config["constraint"], config["policy_context"]), config["training_distribution"]
    if learner not in FORMULATION_OF_LEARNER or spec not in DISTRIBUTION_OF_SPEC or config["evaluation_protocol"] != HELD_OUT_KINDS_PROTOCOL:
        raise ValueError(f"not a training configuration of the thesis: learner {learner}, training distribution {spec!r}, protocol {config['evaluation_protocol']!r}")
    return TrainingConfiguration(FORMULATION_OF_LEARNER[learner], DISTRIBUTION_OF_SPEC[spec], trains_on_all_cells=config["reference"])


def fetch_trained_runs(entity: str, project: str, group: str, evaluations: Sequence[str], cache: pathlib.Path) -> List[TrainedRun]:
    """Every finished run of a W&B group with its training log and the outcomes of ``evaluations`` (names of
    ``EVALUATIONS``), downloaded once into ``cache``. A file that is missing raises."""
    return [_fetch(run, evaluations, cache / run.id) for run in finished_runs(entity, project, group)]


def _fetch(run: wandb.apis.public.Run, evaluations: Sequence[str], directory: pathlib.Path) -> TrainedRun:
    def fetched(name: str) -> pathlib.Path:
        if not (directory / name).exists():
            run.file(name).download(root=str(directory), exist_ok=True)
        return directory / name

    config = run.config
    configuration = configuration_of_run(config)
    return TrainedRun(
        name=run.name,
        configuration=configuration,
        seed=config["seed"],
        tuned={flag: float(config[flag]) for flag in TUNED_FLAGS[configuration.training_distribution]},
        environment_steps_per_round=config["environment_steps_per_round"],
        training_log=TrainingLog.load(fetched(TRAINING_LOG_FILE)),
        outcomes=tuple(CaseOutcomes.load(fetched(CaseOutcomes.file_name(evaluation.name, steps)))
                       for evaluation, steps in evaluations_of(config, [EVALUATIONS[name] for name in evaluations])),
    )
