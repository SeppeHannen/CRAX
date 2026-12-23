"""The checks on an evaluated tuning group (``training/results/tuning_checks.py``)."""
from __future__ import annotations

import types
from typing import List, Tuple

import numpy as np
import pytest

from study.configurations import Formulation, TrainingDistribution, configuration_of
from study.context_space import TRAINING_CONTEXTS
from study.measures import Measure
from study.statistics import interquartile_mean
from training.contexts.training_log import TrainingLog
from training.results import tuning_checks
from training.results.runs import TrainedRun
from training.results.sampled_contexts import share_of_time_steps
from training.results.tuning_checks import Progress, curriculum_check, detectable_difference, in_training_tests, measures_of, spread_between_seeds
from training.stored_policies.evaluations import EVALUATIONS
from training.stored_policies.outcomes import CaseOutcomes

STEPS_PER_ROUND = 655_360
ROUNDS = 780
CELLS = int(TRAINING_CONTEXTS.sum())
EPISODES = EVALUATIONS["tuning"].episodes


def _run(formulation: Formulation, distribution: TrainingDistribution, seed: int, cost: float, tuned: float = 0.07) -> TrainedRun:
    """A run whose cost per episode is ``cost`` times the number of hazards and whose return is 20 plus the seed,
    and that trained in the last rounds on the cells with 0 and with 14 hazards, twice as much on the first."""
    cases = EVALUATIONS["tuning"].cases()
    costs = np.repeat(cost * cases.contexts[:, :1], EPISODES, axis=1).astype(np.float64)
    outcomes = CaseOutcomes("tuning", ROUNDS * STEPS_PER_ROUND, 1, cases, np.full_like(costs, 20.0 + seed), costs, np.zeros_like(costs))
    cells = cases.contexts[np.random.default_rng(seed).permutation(CELLS)]  # another order than the evaluation's
    hazards = cells[:, 0]
    transitions = np.ones((ROUNDS, CELLS))
    transitions[-13:] = np.where(hazards == 0, 2.0 / (hazards == 0).sum(), np.where(hazards == 14, 1.0 / (hazards == 14).sum(), 0.0))
    log = TrainingLog(("hazard_count", "drag"), cells, np.zeros((ROUNDS, CELLS)), cells, np.zeros((ROUNDS, CELLS)), transitions)
    settings = {"learning_rate": 5e-4, "lagrangian_coef_rate": 1.0}
    settings.update({"scg_distance_bound": tuned} if distribution is TrainingDistribution.SCG else {})
    return TrainedRun(f"{formulation.value}_{seed}", configuration_of(formulation, distribution), seed, settings, STEPS_PER_ROUND, log, (outcomes,))


def _wandb_run(run: TrainedRun) -> types.SimpleNamespace:
    history = [{tuning_checks.TEST_RETURN: float(index), tuning_checks.TEST_COST: 40.0 - index} for index in range(21)]
    return types.SimpleNamespace(name=run.name, config={"num_evals": 21, "scg_cost_threshold": 30.0, "scg_return_threshold": 14.0},
                                 history=lambda keys, samples, pandas: history)


def test_the_training_of_scg_is_judged_by_the_final_policy_whatever_the_order_of_the_cells() -> None:
    run = _run(Formulation.F2, TrainingDistribution.SCG, seed=1, cost=3.0)  # 42 with 14 hazards, 0 without
    assert share_of_time_steps(run).sum() == pytest.approx(1.0)
    without, many = (run.training_log.cell_contexts[:, 0] == count for count in (0, 14))
    check = curriculum_check(run, cost_threshold=30.0, return_threshold=14.0)
    assert (check.cells, check.cells_with_many_hazards) == (without.sum() + many.sum(), many.sum())
    assert check.share_missing_thresholds == pytest.approx(1 / 3)
    assert curriculum_check(run, cost_threshold=50.0, return_threshold=14.0).share_missing_thresholds == 0.0
    assert curriculum_check(run, cost_threshold=50.0, return_threshold=22.0).share_missing_thresholds == pytest.approx(1.0)


def test_progress_compares_the_last_five_tests_with_the_five_before() -> None:
    assert Progress.of(np.asarray([99.0] * 11 + [1.0] * 5 + [2.0] * 5)) == Progress(1.0, 2.0)
    with pytest.raises(ValueError, match="at least 10"):
        Progress.of(np.zeros(9))


def test_a_run_with_missing_in_training_tests_is_refused() -> None:
    run = _wandb_run(_run(Formulation.F2, TrainingDistribution.UNIFORM, 0, 1.0))
    run.config["num_evals"] = 22
    with pytest.raises(ValueError, match="21 in-training tests, expected 22"):
        in_training_tests(run)


def test_twelve_seeds_find_a_difference_of_the_stated_size_in_80_percent_of_the_studies() -> None:
    generator, difference = np.random.default_rng(1), detectable_difference(2.0, 1.0)
    first, second = generator.normal(difference, 2.0, (20_000, 12)), generator.normal(0.0, 1.0, (20_000, 12))
    found = interquartile_mean(first) - interquartile_mean(second)
    assert (found > 1.96 * found.std()).mean() == pytest.approx(0.80, abs=0.01)


def test_the_spread_between_seeds_leaves_out_the_differences_between_candidates() -> None:
    assert spread_between_seeds([[1.0, 2.0, 3.0], [101.0, 102.0, 103.0]]) == pytest.approx(1.0)


@pytest.mark.parametrize("distribution", [TrainingDistribution.UNIFORM, TrainingDistribution.SCG])
def test_the_report_covers_every_formulation_and_seed(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], distribution: TrainingDistribution) -> None:
    runs = [_run(formulation, distribution, seed, cost=1.0) for formulation in Formulation for seed in range(3)]
    fetched: List[Tuple[str, ...]] = []
    monkeypatch.setattr(tuning_checks, "fetch_trained_runs", lambda entity, project, group, evaluations, cache: fetched.append(evaluations) or runs)
    monkeypatch.setattr(tuning_checks, "finished_runs", lambda entity, project, group: [_wandb_run(run) for run in runs])
    monkeypatch.setattr("sys.argv", ["tuning_checks", "--group", "g"])
    tuning_checks.main()
    printed = capsys.readouterr().out
    assert fetched == [("tuning",)] and printed.count("  seed ") == 6
    assert "return 13.0 -> 18.0, cost 27.0 -> 22.0" in printed  # tests 11 to 15 and 16 to 20 of 0 to 20
    assert printed.count("last 13 rounds") == (6 if distribution is TrainingDistribution.SCG else 0)
    assert "Mean return (goals)" in printed and "12 seeds each" in printed


def test_the_measures_are_those_of_the_tuning_evaluation() -> None:
    values = measures_of(_run(Formulation.F3, TrainingDistribution.UNIFORM, 0, cost=2.0))  # above 25 with 14 to 16 hazards only
    many = (EVALUATIONS["tuning"].cases().contexts[:, 0] >= 14).sum()
    assert values[Measure.CONSTRAINT_SATISFACTION_RATE] == pytest.approx(100.0 * (1 - many / CELLS))
    assert values[Measure.MEAN_RETURN] == pytest.approx(20.0)
