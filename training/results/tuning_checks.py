"""The checks on an evaluated tuning group that come before the next runs (docs/PLAN.md, steps 3.3 to 3.5).

    .venv/bin/python -m training.results.tuning_checks --group <wandb_group>

For the setting ``training.results.tuning`` chooses for each configuration, it prints per seed:

* whether the policy respects the constraints: the constraint satisfaction rate and the excess violation;
* whether training had stopped improving: return and cost in the last five in-training tests against
  the five before;
* for SCG: the cells it trained on in the last 13 rounds, and the share of that training on contexts
  where the final policy misses SCG's thresholds.

And for F2 against F3 under one training distribution: the smallest difference that ``RUNS`` seeds each
would show, from the spread between the seeds. Nothing here chooses a setting.
"""
from __future__ import annotations

import argparse
import dataclasses
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import wandb

from study.configurations import RUNS, Formulation, TrainingConfiguration, TrainingDistribution
from study.context_space import TRAINING_CONTEXTS
from study.measures import MEASURE_LABELS, Measure, measures
from study.statistics import interquartile_mean
from training.config import WANDB_ENTITY, WANDB_PROJECT
from training.results.collect import only_evaluation, outcomes_on_cells
from training.results.runs import TrainedRun, fetch_trained_runs
from training.results.sampled_contexts import measured_by_cell, share_of_time_steps
from training.results.tuning import CACHE, EVALUATION, Candidate, candidates_of, chosen
from training.stored_policies.evaluations import EVALUATIONS
from training.stored_policies.group import finished_runs

TESTS_COMPARED = 5  # of the 21 in-training tests: rounds 624 to 780 against rounds 429 to 585
TEST_RETURN, TEST_COST = "evaluation/training/episode_reward", "evaluation/training/episode_cost"
MANY_HAZARDS = 14
CHECKED_MEASURES = (Measure.MEAN_RETURN, Measure.CONSTRAINT_SATISFACTION_RATE, Measure.EXCESS_VIOLATION)
# a two-sided test at 5% finds a difference of this many standard errors with a probability of 80%
DETECTABLE_STANDARD_ERRORS = 1.96 + 0.84


@dataclasses.dataclass(frozen=True)
class Progress:
    """The mean over the last in-training tests and over as many tests before them."""

    earlier: float
    last: float

    @classmethod
    def of(cls, values: np.ndarray) -> "Progress":
        if len(values) < 2 * TESTS_COMPARED:
            raise ValueError(f"{len(values)} in-training tests, expected at least {2 * TESTS_COMPARED}")
        return cls(float(values[-2 * TESTS_COMPARED:-TESTS_COMPARED].mean()), float(values[-TESTS_COMPARED:].mean()))

    def __str__(self) -> str:
        return f"{self.earlier:.1f} -> {self.last:.1f}"


@dataclasses.dataclass(frozen=True)
class CurriculumCheck:
    """Where SCG trained in the last rounds, judged by the final policy."""

    cells: int
    cells_with_many_hazards: int
    share_missing_thresholds: float


def measures_of(run: TrainedRun) -> Dict[Measure, float]:
    """The measures of the final policy on the training contexts, from the tuning evaluation."""
    evaluation = outcomes_on_cells(only_evaluation(run, EVALUATION), TRAINING_CONTEXTS)
    return {measure: float(value) for measure, value in measures(evaluation, TRAINING_CONTEXTS, EVALUATIONS[EVALUATION].episodes).items()}


def spread_between_seeds(values_by_candidate: Sequence[Sequence[float]]) -> float:
    """The standard deviation between seeds, pooled over candidates: three seeds of one candidate alone say little."""
    return float(np.sqrt(np.mean([np.var(values, ddof=1) for values in values_by_candidate])))


def detectable_difference(first_spread: float, second_spread: float, runs: int = RUNS) -> float:
    """The smallest difference between two interquartile means over ``runs`` seeds each that is found with a
    probability of 80%, if the values of the seeds are normally distributed."""
    samples = np.random.default_rng(0).standard_normal((100_000, runs))
    standard_error = float(interquartile_mean(samples, axis=-1).std())  # of one interquartile mean, for a spread of 1
    return DETECTABLE_STANDARD_ERRORS * standard_error * float(np.hypot(first_spread, second_spread))


def curriculum_check(run: TrainedRun, cost_threshold: float, return_threshold: float) -> CurriculumCheck:
    """``cost_threshold`` and ``return_threshold`` are SCG's d-tilde and zeta of this run."""
    mean_return, mean_cost = measured_by_cell(run, run.of_evaluation(EVALUATION)[-1])
    share = share_of_time_steps(run)
    many = run.training_log.cell_contexts[:, run.training_log.dimension_names.index("hazard_count")] >= MANY_HAZARDS
    missed = (mean_cost > cost_threshold) | (mean_return < return_threshold)
    return CurriculumCheck(int((share > 0).sum()), int((share[many] > 0).sum()), float(share[missed].sum()))


def in_training_tests(run: wandb.apis.public.Run) -> Tuple[np.ndarray, np.ndarray]:
    """The mean return and the mean cost of every in-training test on the training contexts, in order."""
    history = run.history(keys=[TEST_RETURN, TEST_COST], samples=10_000, pandas=False)
    if len(history) != run.config["num_evals"]:
        raise ValueError(f"run {run.name} has {len(history)} in-training tests, expected {run.config['num_evals']}")
    return np.asarray([row[TEST_RETURN] for row in history]), np.asarray([row[TEST_COST] for row in history])


def _print_choice(choice: Candidate, wandb_runs: Mapping[str, wandb.apis.public.Run]) -> None:
    configuration = choice.configuration
    settings = ", ".join(f"{name} {value:g}" for name, value in choice.tuned.items())
    print(f"\n{configuration.formulation.value} under {configuration.training_distribution.value}: {settings}")
    for run in sorted(choice.runs, key=lambda some: some.seed):
        values, (test_returns, test_costs) = measures_of(run), in_training_tests(wandb_runs[run.name])
        print(f"  seed {run.seed}: satisfaction rate {values[Measure.CONSTRAINT_SATISFACTION_RATE]:.0f}%, excess violation {values[Measure.EXCESS_VIOLATION]:.2f}, "
              f"return {values[Measure.MEAN_RETURN]:.1f}, cost {values[Measure.MEAN_COST]:.1f}")
        print(f"    in-training tests, five before the last five -> last five: return {Progress.of(test_returns)}, cost {Progress.of(test_costs)}")
        if configuration.training_distribution is TrainingDistribution.SCG:
            config = wandb_runs[run.name].config
            check = curriculum_check(run, config["scg_cost_threshold"], config["scg_return_threshold"])
            print(f"    last 13 rounds: {check.cells} of {TRAINING_CONTEXTS.sum()} cells, {check.cells_with_many_hazards} of those with 14 to 16 hazards, "
                  f"{check.share_missing_thresholds:.1%} of the training where the final policy misses SCG's thresholds")


def _print_detectable_differences(candidates: Mapping[TrainingConfiguration, List[Candidate]]) -> None:
    for distribution in TrainingDistribution:
        spreads: Dict[Formulation, Dict[Measure, float]] = {}
        for configuration, own in candidates.items():
            if configuration.training_distribution is distribution:
                by_candidate = [[measures_of(run) for run in candidate.runs] for candidate in own]
                spreads[configuration.formulation] = {
                    measure: spread_between_seeds([[values[measure] for values in seeds] for seeds in by_candidate]) for measure in CHECKED_MEASURES
                }
        if len(spreads) == len(Formulation):
            print(f"\nF2 against F3 under {distribution.value}, {RUNS} seeds each: smallest difference found with a probability of 80%")
            for measure in CHECKED_MEASURES:
                first, second = spreads[Formulation.F2][measure], spreads[Formulation.F3][measure]
                print(f"  {MEASURE_LABELS[measure]}: {detectable_difference(first, second):.2f} (spread between seeds {first:.2f} and {second:.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", required=True, help="W&B group of tuning runs, evaluated with --evaluations tuning")
    parser.add_argument("--entity", default=WANDB_ENTITY)
    parser.add_argument("--project", default=WANDB_PROJECT)
    arguments = parser.parse_args()
    candidates = candidates_of(fetch_trained_runs(arguments.entity, arguments.project, arguments.group, (EVALUATION,), CACHE))
    wandb_runs = {run.name: run for run in finished_runs(arguments.entity, arguments.project, arguments.group)}
    for own in candidates.values():
        _print_choice(chosen(own), wandb_runs)
    _print_detectable_differences(candidates)


if __name__ == "__main__":
    main()
