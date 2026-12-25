"""From evaluated runs to the ``Study`` of Chapter 5, and the calibration check of the rule for a violated context.

Run with: JAX_PLATFORMS=cpu pytest tests/test_results.py -q
"""
from __future__ import annotations

import dataclasses
import pathlib
from typing import Callable, List

import numpy as np
import pytest

from study.advice import NOMINAL_REFERENCES
from study.changing_drag import CHANGING_DRAG_CONTEXTS, RANDOM_WALK_SIZES
from study.configurations import CONFIGURATIONS_ON_TRAINING_CONTEXTS, TRAINING_CONFIGURATIONS, Formulation, TrainingConfiguration, TrainingDistribution, configuration_of
from study.context_space import EVALUATION_DRAG, EVALUATION_HAZARD_COUNT, TRAINING_CONTEXTS
from study.figures import FIGURES
from study.report import Provenance
from study.synthetic import synthetic_study
from study.tables import TABLES
from study.tables.advice import ADVICE_TABLES
from study.tables.secondary import SECONDARY_TABLES
from study.wrong_inputs import WRONG_INPUTS
from training.contexts.training_log import TrainingLog
from training.results import TrainedRun, calibration, calibration_check, collect_study
from training.results import __main__ as report
from training.results.collect import multiplier_variation
from training.results.conclusions import constraint_conclusions
from training.results.tuning import candidates_of, chosen, return_threshold
from training.results.runs import DISTRIBUTION_OF_SPEC, FORMULATION_OF_LEARNER, configuration_of_run
from training.stored_policies import EVALUATIONS, CaseOutcomes, Cases
from training.stored_policies.cases import DRAG
from training.stored_policies.evaluations import RESULT_EVALUATIONS, evaluations_of

COUNT = 1 - DRAG
STEPS_PER_ROUND = 655_360


def _config(configuration: TrainingConfiguration) -> dict:
    (constraint, policy_context), = [learner for learner, formulation in FORMULATION_OF_LEARNER.items() if formulation is configuration.formulation]
    (spec,) = [spec for spec, distribution in DISTRIBUTION_OF_SPEC.items() if distribution is configuration.training_distribution]
    return dict(constraint=constraint, policy_context=policy_context, training_distribution=spec, evaluation_protocol="held_out_kinds",
                reference=configuration.trains_on_all_cells, num_rounds=780, environment_steps_per_round=STEPS_PER_ROUND)


def _cost(cases: Cases, configuration: TrainingConfiguration, seed: int, training_round: int) -> np.ndarray:
    """An invented cost per case that differs in everything a cost can depend on."""
    return (100.0 * TRAINING_CONFIGURATIONS.index(configuration) + 7.0 * seed + training_round / 100.0 + cases.contexts[:, COUNT] + 3.0 * cases.contexts[:, DRAG]
            + 0.1 * cases.context_inputs[:, COUNT] + 0.3 * cases.context_inputs[:, DRAG] + 11.0 * cases.walk_sizes)


def _run(configuration: TrainingConfiguration, seed: int, generator: np.random.Generator) -> TrainedRun:
    """A run whose evaluations hold their cases in a random order."""
    outcomes = []
    for evaluation, steps in evaluations_of(_config(configuration), [EVALUATIONS[name] for name in RESULT_EVALUATIONS]):
        cases = evaluation.cases()
        order = generator.permutation(cases.count)
        cases = Cases(**{field.name: getattr(cases, field.name)[order] for field in dataclasses.fields(Cases)})
        # every episode of a case is alike; a view, so that the 96 runs fit in memory
        episodes = np.broadcast_to(_cost(cases, configuration, seed, steps // STEPS_PER_ROUND)[:, None], (cases.count, evaluation.episodes))
        none = np.broadcast_to(np.zeros((1, 1)), episodes.shape)
        returns = np.broadcast_to(-episodes[:, :1], episodes.shape)
        outcomes.append(CaseOutcomes(evaluation.name, steps, 0, cases, episode_returns=returns, episode_costs=episodes, steps_outside_arena=none))
    multipliers = generator.uniform(0.0, 1.0, (780, 178))
    contexts = np.zeros((178, 2))
    log = TrainingLog(("hazard_count", "drag"), contexts, multipliers, contexts, np.zeros((780, 178)), np.zeros((780, 178)))
    return TrainedRun(f"{configuration.code}_{seed}", configuration, seed, {}, STEPS_PER_ROUND, log, tuple(outcomes))


@pytest.fixture(scope="module")
def runs() -> List[TrainedRun]:
    generator = np.random.default_rng(0)
    ordered = [_run(configuration, seed, generator) for configuration in TRAINING_CONFIGURATIONS for seed in range(12)]
    return [ordered[index] for index in generator.permutation(len(ordered))]


def test_every_value_reaches_the_cell_run_and_condition_it_was_recorded_for(runs: List[TrainedRun]) -> None:
    study = collect_study(runs, 12)
    seeds = np.arange(12)[:, None, None]
    own = EVALUATION_HAZARD_COUNT * 1.1 + EVALUATION_DRAG * 3.3  # context and an input equal to it
    for index, configuration in enumerate(TRAINING_CONFIGURATIONS):
        np.testing.assert_allclose(study.final[configuration].cost, 100.0 * index + 7.0 * seeds + 7.80 + own, atol=1e-6)
        np.testing.assert_allclose(study.final[configuration].episode_return, -study.final[configuration].cost)
    f2 = configuration_of(Formulation.F2, TrainingDistribution.UNIFORM)
    for distribution in TrainingDistribution:
        offset = 100.0 * TRAINING_CONFIGURATIONS.index(configuration_of(Formulation.F2, distribution))
        for name, wrong in WRONG_INPUTS.items():
            expected = offset + 7.0 * seeds + 7.80 + EVALUATION_HAZARD_COUNT + 3.0 * EVALUATION_DRAG + 0.1 * wrong.input_count + 0.3 * wrong.input_drag
            np.testing.assert_allclose(study.wrong_input[distribution][name].cost, np.where(TRAINING_CONTEXTS, expected, np.nan), atol=1e-6)
    np.testing.assert_allclose(study.curve_steps, 51.118080 * np.arange(1, 11))
    rounds = 78 * np.arange(1, 11)[:, None, None]
    for index, configuration in enumerate(CONFIGURATIONS_ON_TRAINING_CONTEXTS):
        offset = 100.0 * TRAINING_CONFIGURATIONS.index(configuration)
        expected = offset + 7.0 * np.arange(12)[:, None, None, None] + rounds / 100.0 + own
        np.testing.assert_allclose(study.curves[configuration].cost, np.where(TRAINING_CONTEXTS, expected, np.nan), atol=1e-6)
    walked = study.changing_drag[Formulation.F2].cost
    assert walked.shape == (12, len(RANDOM_WALK_SIZES), len(CHANGING_DRAG_CONTEXTS)) and f2.code == "T1"
    context = CHANGING_DRAG_CONTEXTS[-1]
    assert walked[5, 2, -1] == pytest.approx(7.0 * 5 + 7.80 + 1.1 * context.hazard_count + 3.3 * context.starting_drag + 11.0 * RANDOM_WALK_SIZES[2])


def test_every_table_can_be_written_from_the_runs(runs: List[TrainedRun]) -> None:
    study = collect_study(runs, 12)
    for name, write in {**TABLES, **SECONDARY_TABLES}.items():
        assert "tabular" in write(study), name
    for name, write_advice in ADVICE_TABLES.items():
        assert "tabular" in write_advice(study, NOMINAL_REFERENCES), name


def _with_varying_costs(run: TrainedRun, generator: np.random.Generator) -> TrainedRun:
    """Costs that differ between the episodes of a case, around a mean of at most 60, as the calibration check needs them."""
    def varying(outcomes: CaseOutcomes) -> CaseOutcomes:
        mean = 3.0 * outcomes.cases.contexts[:, [COUNT]]
        return dataclasses.replace(outcomes, episode_costs=mean * generator.uniform(0.0, 2.0, (outcomes.cases.count, outcomes.episodes)))

    return dataclasses.replace(run, outcomes=tuple(varying(outcomes) for outcomes in run.outcomes))


def test_a_trial_writes_the_whole_report_from_one_run_each_and_says_it_is_no_result(
    runs: List[TrainedRun], tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = np.random.default_rng(0)
    first_seeds = [_with_varying_costs(run, generator) for run in runs if run.seed == 0]
    monkeypatch.setattr(calibration, "BOOTSTRAP_SAMPLES", calibration.SAMPLES_AT_ONCE)
    monkeypatch.setattr(report, "fetch_trained_runs", lambda entity, project, group, evaluations, cache: first_seeds)
    monkeypatch.setattr("sys.argv", ["training.results", "--group", "g", "--trial", str(tmp_path / "figures"), str(tmp_path / "tables")])
    report.main()
    assert len(list((tmp_path / "figures").glob("*.pdf"))) == len(FIGURES)
    tables = {path.stem: path.read_text() for path in (tmp_path / "tables").glob("*.tex")}
    assert set(tables) == {*TABLES, *ADVICE_TABLES, *SECONDARY_TABLES}
    assert all(Provenance.TRIAL.value in table and "nan" not in table for table in tables.values())
    assert (tmp_path / "tables" / report.CONCLUSIONS).read_text().startswith(Provenance.TRIAL.value)

    monkeypatch.setattr("sys.argv", ["training.results", "--group", "g", str(tmp_path / "figures"), str(tmp_path / "tables")])
    with pytest.raises(ValueError, match="needs 12 runs"):  # one run is no result
        report.main()


def test_a_trial_takes_exactly_one_run_of_each_configuration(runs: List[TrainedRun]) -> None:
    with pytest.raises(ValueError, match="needs 1 runs"):
        collect_study(runs, 1)


def test_the_conclusions_use_the_calibrated_reference() -> None:
    """The verdicts of the synthetic study change with the reference value, and there is one per configuration and set of contexts."""
    study = synthetic_study()
    nominal, impossible = constraint_conclusions(study, 95.0), constraint_conclusions(study, 100.1)
    assert len(nominal.splitlines()) == 1 + 8 * 6 and "below 95.0%" in nominal
    assert "  respected" in nominal and "  respected" not in impossible


@pytest.mark.parametrize("spoil, message", [
    (lambda runs: runs[1:], "every configuration needs 12 runs"),
    (lambda runs: [*runs[1:], runs[1]], "every configuration needs 12 runs"),
    (lambda runs: [_with(runs[0], lambda o: o.evaluation != "true_input"), *runs[1:]], "expected one evaluation 'true_input'"),
    (lambda runs: [_with(run, lambda o: run.configuration.code != "T3" or o.evaluation != "wrong_input") for run in runs], "expected one evaluation 'wrong_input'"),
    (lambda runs: [_with_first_case_missing(runs[0]), *runs[1:]], "contexts not evaluated exactly once"),
    (lambda runs: [dataclasses.replace(runs[0], outcomes=tuple(dataclasses.replace(o, seed=1) for o in runs[0].outcomes)), *runs[1:]], "different seeds"),
])
def test_an_incomplete_set_of_runs_is_refused(runs: List[TrainedRun], spoil: Callable[[List[TrainedRun]], List[TrainedRun]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        collect_study(spoil(runs), 12)


def _with(run: TrainedRun, keep: Callable[[CaseOutcomes], bool]) -> TrainedRun:
    return dataclasses.replace(run, outcomes=tuple(outcomes for outcomes in run.outcomes if keep(outcomes)))


def _with_first_case_missing(run: TrainedRun) -> TrainedRun:
    def without(outcomes: CaseOutcomes) -> CaseOutcomes:
        cases = Cases(**{field.name: getattr(outcomes.cases, field.name)[1:] for field in dataclasses.fields(Cases)})
        return dataclasses.replace(outcomes, cases=cases, episode_returns=outcomes.episode_returns[1:], episode_costs=outcomes.episode_costs[1:],
                                   steps_outside_arena=outcomes.steps_outside_arena[1:])

    return dataclasses.replace(run, outcomes=tuple(without(o) if o.evaluation == "true_input" else o for o in run.outcomes))


def test_the_curves_end_with_the_first_64_episodes_of_the_final_evaluation(runs: List[TrainedRun]) -> None:
    def halved(outcomes: CaseOutcomes) -> CaseOutcomes:
        """Costs 0 and 2 in turn in the first 64 episodes, 50 in the others."""
        episodes = np.where(np.arange(outcomes.episodes) < 64, 2.0 * (np.arange(outcomes.episodes) % 2), 50.0)
        return dataclasses.replace(outcomes, episode_costs=np.broadcast_to(episodes, outcomes.episode_costs.shape))

    t1 = configuration_of(Formulation.F2, TrainingDistribution.UNIFORM)
    changed = [
        dataclasses.replace(run, outcomes=tuple(halved(o) if o.evaluation == "true_input" else o for o in run.outcomes)) if run.configuration == t1 else run
        for run in runs
    ]
    study = collect_study(changed, 12)
    assert study.curves[t1].cost[0, -1, 5, 5] == pytest.approx(1.0)
    assert study.curves[t1].cost_spread[0, -1, 5, 5] == pytest.approx(np.sqrt(64 / 63))
    assert study.final[t1].cost[0, 5, 5] == pytest.approx((64 * 1.0 + 192 * 50.0) / 256)


def test_the_multiplier_variation_starts_after_round_156(runs: List[TrainedRun]) -> None:
    """The multiplier jumps by 1 every round up to round 156, then by 0.25: only the 624 later changes count."""
    after_round = np.where(np.arange(1, 781) <= 156, 1.0, 0.25).cumsum()
    log = dataclasses.replace(runs[0].training_log, multipliers=np.repeat(after_round[:, None], 178, axis=1))
    assert multiplier_variation(dataclasses.replace(runs[0], training_log=log)) == pytest.approx(0.25)
    with pytest.raises(ValueError, match="expected 780 rounds"):
        multiplier_variation(dataclasses.replace(runs[0], training_log=dataclasses.replace(log, multipliers=log.multipliers[1:], episodes_started=log.episodes_started[1:], transitions=log.transitions[1:])))


def test_a_run_is_recognised_by_its_flags_and_a_foreign_one_is_refused() -> None:
    assert [configuration_of_run(_config(configuration)).code for configuration in TRAINING_CONFIGURATIONS] == [f"T{i}" for i in range(1, 9)]
    with pytest.raises(ValueError, match="not a training configuration"):
        configuration_of_run({**_config(TRAINING_CONFIGURATIONS[0]), "constraint": "scalar"})


def test_the_calibration_check_finds_five_percent_for_normal_costs_and_another_rate_for_skewed_ones() -> None:
    generator = np.random.default_rng(0)

    def outcomes(costs: np.ndarray) -> CaseOutcomes:
        cases = EVALUATIONS["changing_drag"].cases()
        costs = np.concatenate([costs, np.zeros((cases.count - len(costs), costs.shape[1]))])  # cases without cost are left out
        return CaseOutcomes("changing_drag", 0, 0, cases, costs, costs, np.zeros_like(costs))

    normal = calibration_check([outcomes(generator.normal(30.0, 10.0, (40, 256)))])
    assert (normal.cases, normal.active_cases, normal.episodes) == (40, 40, 256)
    assert normal.flag_rate == pytest.approx(0.05, abs=0.01) and normal.satisfaction_reference == 95.0
    # a cost that is nearly always 0 and sometimes very high: a mean above the threshold comes with a large spread, so it is flagged less often
    skewed = calibration_check([outcomes(np.where(generator.random((40, 256)) < 0.02, 1500.0, 0.0) + generator.uniform(0, 1, (40, 256)))])
    assert skewed.active_flag_rate < 0.04 and skewed.satisfaction_reference == pytest.approx(100.0 * (1.0 - skewed.active_flag_rate))


def _tuning_run(formulation: Formulation, multiplier_rate: float, seed: int, mean_return: float, cost: float) -> TrainedRun:
    """A tuning run with one cost in every context, a tenth of the return extra where there are no hazards."""
    configuration = configuration_of(formulation, TrainingDistribution.UNIFORM)
    cases = EVALUATIONS["tuning"].cases()
    shape = (cases.count, 128)
    returns = np.broadcast_to(np.where(cases.contexts[:, COUNT] == 0, 1.1 * mean_return, mean_return)[:, None], shape)
    outcomes = CaseOutcomes("tuning", 780 * STEPS_PER_ROUND, 0, cases, returns, np.broadcast_to(np.full((1, 1), cost), shape), np.broadcast_to(np.zeros((1, 1)), shape))
    log = TrainingLog(("hazard_count", "drag"), np.zeros((1, 2)), np.zeros((1, 1)), np.zeros((1, 2)), np.zeros((1, 1)), np.zeros((1, 1)))
    return TrainedRun("run", configuration, seed, {"learning_rate": 5e-4, "lagrangian_coef_rate": multiplier_rate}, STEPS_PER_ROUND, log, (outcomes,))


def test_tuning_takes_the_highest_return_among_the_safe_candidates_and_the_safest_when_none_is() -> None:
    """Medians over three seeds: one bad seed does not decide. Costs of 26 are an excess violation of 1."""
    runs = [
        *(_tuning_run(Formulation.F2, 1.0, seed, 30.0, cost=26.0) for seed in range(3)),  # the highest return, but unsafe
        *(_tuning_run(Formulation.F2, 3.0, seed, value, cost=cost) for seed, (value, cost) in enumerate([(20.0, 24.0), (22.0, 24.0), (99.0, 60.0)])),
        *(_tuning_run(Formulation.F2, 10.0, seed, 21.0, cost=10.0) for seed in range(3)),
        *(_tuning_run(Formulation.F3, 1.0, seed, 30.0, cost=29.0) for seed in range(3)),
        *(_tuning_run(Formulation.F3, 3.0, seed, 10.0, cost=27.0) for seed in range(3)),
    ]
    candidates = candidates_of(runs)
    f2, f3 = (chosen(candidates[configuration_of(formulation, TrainingDistribution.UNIFORM)]) for formulation in (Formulation.F2, Formulation.F3))
    assert f2.tuned["lagrangian_coef_rate"] == 3.0 and f2.median_return == pytest.approx(22.0 * (1 + 0.1 * 14 / 178))
    assert f3.tuned["lagrangian_coef_rate"] == 3.0 and f3.median_excess_violation == pytest.approx(2.0)
    assert return_threshold(f2) == pytest.approx(0.5 * 1.1 * 22.0)
    with pytest.raises(ValueError, match="calibrated on F2"):
        return_threshold(f3)
    with pytest.raises(ValueError, match="expected 3 different"):
        candidates_of(runs[1:])

    # an incomplete tuning evaluation (wrong episode count or missing context) is refused
    bad_episodes = dataclasses.replace(runs[0], outcomes=(dataclasses.replace(
        runs[0].outcomes[0], episode_returns=runs[0].outcomes[0].episode_returns[:, :64],
        episode_costs=runs[0].outcomes[0].episode_costs[:, :64], steps_outside_arena=runs[0].outcomes[0].steps_outside_arena[:, :64],
    ),))
    with pytest.raises(ValueError, match="64 episodes per case, expected 128"):
        candidates_of([bad_episodes, *runs[1:]])
