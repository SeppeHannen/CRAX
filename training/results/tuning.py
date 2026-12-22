"""Choosing the tuned settings (Appendix C, "Hyperparameter tuning").

    .venv/bin/python -m training.results.tuning --group <wandb_group>

For each formulation and training distribution of the group, every candidate gets the median over its
seeds of the mean return and of the excess violation on the training contexts. Among the candidates
with a median excess violation of at most 0.5 the one with the highest median return is chosen; if
there is none, the one with the lowest median excess violation.
"""
from __future__ import annotations

import argparse
import dataclasses
import pathlib
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from study.configurations import Formulation, TrainingConfiguration, TrainingDistribution, configuration_of
from study.context_space import EVALUATION_HAZARD_COUNT, TRAINING_CONTEXTS
from study.measures import excess_violation
from training.config import WANDB_ENTITY, WANDB_PROJECT
from training.results.collect import only_evaluation, outcomes_on_cells
from training.results.runs import TrainedRun, fetch_trained_runs
from training.stored_policies.evaluations import EVALUATIONS
from training.stored_policies.outcomes import CaseOutcomes

EVALUATION = "tuning"
SEEDS_PER_CANDIDATE = 3
ACCEPTED_EXCESS_VIOLATION = 0.5
CACHE = pathlib.Path("runs/results")


@dataclasses.dataclass(frozen=True)
class Candidate:
    """One setting of the tuned hyperparameters for one configuration, with its runs."""

    configuration: TrainingConfiguration
    tuned: Mapping[str, float]
    runs: Tuple[TrainedRun, ...]

    @property
    def median_return(self) -> float:
        return float(np.median([outcomes_on_cells(_outcomes(run), TRAINING_CONTEXTS).episode_return[TRAINING_CONTEXTS].mean() for run in self.runs]))

    @property
    def median_excess_violation(self) -> float:
        return float(np.median([_excess_violation(_outcomes(run)) for run in self.runs]))


def candidates_of(runs: Sequence[TrainedRun]) -> Dict[TrainingConfiguration, List[Candidate]]:
    """The candidates of every configuration of the group. Each needs ``SEEDS_PER_CANDIDATE`` seeds,
    and the same evaluation seed, so that all are compared on the same layouts."""
    if len({_outcomes(run).seed for run in runs}) != 1:
        raise ValueError("the runs were evaluated with different seeds; candidates are compared on the same layouts")
    grouped: Dict[Tuple[TrainingConfiguration, Tuple[Tuple[str, float], ...]], List[TrainedRun]] = {}
    for run in runs:
        grouped.setdefault((run.configuration, tuple(sorted(run.tuned.items()))), []).append(run)
    result: Dict[TrainingConfiguration, List[Candidate]] = {}
    for (configuration, tuned), own in grouped.items():
        if len({run.seed for run in own}) != SEEDS_PER_CANDIDATE or len(own) != SEEDS_PER_CANDIDATE:
            raise ValueError(f"{configuration.code} with {dict(tuned)} has the seeds {[run.seed for run in own]}, expected {SEEDS_PER_CANDIDATE} different ones")
        result.setdefault(configuration, []).append(Candidate(configuration, dict(tuned), tuple(own)))
    return result


def chosen(candidates: Sequence[Candidate]) -> Candidate:
    """The candidate the rule of Appendix C selects."""
    accepted = [candidate for candidate in candidates if candidate.median_excess_violation <= ACCEPTED_EXCESS_VIOLATION]
    if accepted:
        return max(accepted, key=lambda candidate: candidate.median_return)
    return min(candidates, key=lambda candidate: candidate.median_excess_violation)


def return_threshold(candidate: Candidate) -> float:
    """SCG's ζ: half the median over the seeds of the mean return in the contexts without hazards,
    from the setting chosen for F2 under Uniform sampling."""
    if candidate.configuration != configuration_of(Formulation.F2, TrainingDistribution.UNIFORM):
        raise ValueError(f"the return threshold is calibrated on F2 under Uniform sampling, not on {candidate.configuration.code}")
    without_hazards = TRAINING_CONTEXTS & (EVALUATION_HAZARD_COUNT == 0)
    return 0.5 * float(np.median([
        outcomes_on_cells(_outcomes(run), TRAINING_CONTEXTS).episode_return[without_hazards].mean() for run in candidate.runs
    ]))


def _outcomes(run: TrainedRun) -> CaseOutcomes:
    return only_evaluation(run, EVALUATION)


def _excess_violation(outcomes: CaseOutcomes) -> float:
    evaluation = outcomes_on_cells(outcomes, TRAINING_CONTEXTS)
    return float(excess_violation(evaluation.cost, evaluation.cost_spread, TRAINING_CONTEXTS, EVALUATIONS[EVALUATION].episodes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", required=True, help="W&B group of tuning runs, evaluated with --evaluations tuning")
    parser.add_argument("--entity", default=WANDB_ENTITY)
    parser.add_argument("--project", default=WANDB_PROJECT)
    arguments = parser.parse_args()
    runs = fetch_trained_runs(arguments.entity, arguments.project, arguments.group, (EVALUATION,), CACHE)
    for configuration, candidates in candidates_of(runs).items():
        choice = chosen(candidates)
        print(f"\n{configuration.formulation.value} under {configuration.training_distribution.value} (medians over {SEEDS_PER_CANDIDATE} seeds)")
        for candidate in sorted(candidates, key=lambda some: tuple(some.tuned.values())):
            settings = ", ".join(f"{name} {value:g}" for name, value in candidate.tuned.items())
            print(f"  {settings}: return {candidate.median_return:.2f}, excess violation {candidate.median_excess_violation:.2f}{'   <- chosen' if candidate is choice else ''}")
        if configuration == configuration_of(Formulation.F2, TrainingDistribution.UNIFORM):
            print(f"  SCG's return threshold: {return_threshold(choice):.2f}")


if __name__ == "__main__":
    main()
