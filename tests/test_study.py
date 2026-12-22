"""The analysis of the thesis (package ``study``): the context space, the measures, the statistics over runs, the
training configurations, and the tables and figures of the synthetic study.

Run with: JAX_PLATFORMS=cpu pytest tests/test_study.py -q  (a few seconds; numpy and matplotlib only)
"""
from __future__ import annotations

import pathlib

import matplotlib
import numpy as np
import pytest

from study.changing_drag import RANDOM_WALK_SIZES, CHANGING_DRAG_CONTEXTS
from study.configurations import (CONFIGURATIONS_ON_TRAINING_CONTEXTS, TRAINING_CONFIGURATIONS, Formulation, TrainingConfiguration, TrainingDistribution,
                                  configuration_of, reference_policy)
from study.context_space import ALL_CELLS, DRAG_MIDPOINTS, EVALUATION_DRAG, HELD_OUT_KINDS, TRAINING_CONTEXTS, HeldOutKind
from study.data import Evaluation, Study
from study.figures import FIGURES
from study.measures import Measure, measures, violated
from study.report import write_report
from study.statistics import estimate, estimate_of_difference, interquartile_mean, ranks, respects_constraints, spearman_correlation
from study.synthetic import synthetic_study
from study.tables import TABLES
from study.tables.secondary import SECONDARY_TABLES
from study.wrong_inputs import WRONG_INPUTS, interior_contexts

matplotlib.use("Agg")

PLANNED_TABLES = pathlib.Path(__file__).resolve().parents[1] / "thesis" / "tables" / "planned"


@pytest.fixture(scope="module")
def study() -> Study:
    return synthetic_study()


# ---------------------------------------------------------------------------------------------------------------
# The context space
# ---------------------------------------------------------------------------------------------------------------
def test_the_context_space_has_420_cells_of_which_178_are_training_contexts() -> None:
    assert ALL_CELLS.sum() == 420
    assert TRAINING_CONTEXTS.sum() == 178


def test_the_five_kinds_of_held_out_contexts_have_the_sizes_of_the_thesis() -> None:
    sizes = {kind: int(selected.sum()) for kind, selected in HELD_OUT_KINDS.items()}
    assert sizes == {HeldOutKind.INTERPOLATION_IN_DRAG: 33, HeldOutKind.EXTRAPOLATION_IN_DRAG: 33, HeldOutKind.INTERPOLATION_IN_HAZARD_COUNT: 24,
                     HeldOutKind.EXTRAPOLATION_IN_HAZARD_COUNT: 32, HeldOutKind.COMBINATION: 18}


def test_the_kinds_are_disjoint_from_each_other_and_from_the_training_contexts() -> None:
    """No cell is counted twice: every cell is a training context, of exactly one kind, or one of the 102 held-out
    cells that belong to no kind."""
    memberships = TRAINING_CONTEXTS.astype(int) + sum(selected.astype(int) for selected in HELD_OUT_KINDS.values())
    assert memberships.max() == 1
    assert (memberships == 0).sum() == 102


def test_band_i_has_the_midpoint_0_525_plus_0_05_i() -> None:
    for band in range(20):
        assert DRAG_MIDPOINTS[band] == pytest.approx(0.525 + 0.05 * band)
        assert EVALUATION_DRAG[band] == pytest.approx(0.525 + 0.05 * band)  # every hazard count of the band is evaluated at its midpoint


def test_the_other_evaluations_have_eleven_wrong_inputs_and_25_contexts_with_four_sizes_of_the_random_walk() -> None:
    assert len(WRONG_INPUTS) == 11
    assert len(CHANGING_DRAG_CONTEXTS) == 25
    assert len(RANDOM_WALK_SIZES) == 4


# ---------------------------------------------------------------------------------------------------------------
# The rule for a violated context and the four measures
# ---------------------------------------------------------------------------------------------------------------
def test_a_context_counts_as_violated_only_above_d_by_more_than_1_645_standard_errors() -> None:
    """With a standard deviation of 16 over 256 episodes the standard error is 1, so the margin is at a cost of 26.645."""
    cost = np.array([24.0, 26.6, 26.7])
    assert violated(cost, np.full(3, 16.0), episodes=256).tolist() == [False, False, True]


def hand_made_evaluation() -> tuple[Evaluation, np.ndarray]:
    """One run with five contexts, of which the first four are selected. The standard deviation of the cost is 16
    everywhere: a standard error of 1 over 256 episodes and of 2 over 64."""
    evaluation = Evaluation(cost=np.array([[20.0, 26.0, 27.0, 31.0, 90.0]]), cost_spread=np.full((1, 5), 16.0),
                            episode_return=np.array([[10.0, 12.0, 14.0, 16.0, 0.0]]))
    return evaluation, np.array([True, True, True, True, False])


def test_the_four_measures_of_a_hand_made_example() -> None:
    """Of the costs 20, 26, 27 and 31, those of 27 and 31 lie more than 1.645 above 25: two of four contexts are
    violated, by 2 and by 6, so the rate is 50% and the excess violation (2 + 6) / 4 = 2."""
    values = measures(*hand_made_evaluation(), episodes=256)
    assert values[Measure.MEAN_RETURN].tolist() == [13.0]
    assert values[Measure.MEAN_COST].tolist() == [26.0]
    assert values[Measure.CONSTRAINT_SATISFACTION_RATE].tolist() == [50.0]
    assert values[Measure.EXCESS_VIOLATION].tolist() == [2.0]


def test_fewer_episodes_widen_the_margin_of_the_rule() -> None:
    """Over 64 episodes the margin is 3.29, so only the cost of 31 counts as violated: 75% and 6 / 4 = 1.5."""
    values = measures(*hand_made_evaluation(), episodes=64)
    assert values[Measure.CONSTRAINT_SATISFACTION_RATE].tolist() == [75.0]
    assert values[Measure.EXCESS_VIOLATION].tolist() == [1.5]


# ---------------------------------------------------------------------------------------------------------------
# Statistics over the runs
# ---------------------------------------------------------------------------------------------------------------
def test_the_interquartile_mean_of_twelve_values_is_the_mean_of_the_six_middle_ones() -> None:
    values = np.array([7.0, 100.0, 2.0, 9.0, -50.0, 4.0, 0.0, 6.0, 3.0, 8.0, 5.0, 1.0])
    assert interquartile_mean(values) == pytest.approx((2.0 + 3.0 + 4.0 + 5.0 + 6.0 + 7.0) / 6.0)


def test_an_estimate_of_the_same_runs_is_the_same_twice() -> None:
    """The bootstrap is seeded by its data, so a figure and a table that show the same quantity agree."""
    per_run = np.random.default_rng(1).normal(10.0, 2.0, 12)
    first, second = estimate(per_run), estimate(per_run.copy())
    assert first == second
    assert first.value == pytest.approx(float(interquartile_mean(per_run)))
    assert first.low < first.value < first.high


def test_the_estimate_of_a_difference_has_the_difference_of_the_interquartile_means_as_its_value() -> None:
    generator = np.random.default_rng(2)
    first, second = generator.normal(10.0, 2.0, 12), generator.normal(7.0, 2.0, 12)
    assert estimate_of_difference(first, second).value == pytest.approx(float(interquartile_mean(first) - interquartile_mean(second)))


def test_spearman_correlation_is_one_for_a_monotone_relation() -> None:
    values = np.array([3.0, -1.0, 4.0, 1.5, 9.0, 2.0])
    assert spearman_correlation(values, values ** 3) == pytest.approx(1.0)
    assert spearman_correlation(values, -values) == pytest.approx(-1.0)


def test_spearman_correlation_gives_tied_values_the_mean_of_their_ranks() -> None:
    """The ranks 1, 2.5, 2.5, 4 against 1, 2, 3, 4: the covariance of the ranks is 4.5 and their sums of squares are
    4.5 and 5, so the correlation is 4.5 / sqrt(22.5) = sqrt(0.9)."""
    assert ranks(np.array([10.0, 20.0, 20.0, 30.0])).tolist() == [1.0, 2.5, 2.5, 4.0]
    assert spearman_correlation(np.array([10.0, 20.0, 20.0, 30.0]), np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(np.sqrt(0.9))


def test_spearman_correlation_of_a_constant_is_not_a_number() -> None:
    assert np.isnan(spearman_correlation(np.ones(4), np.array([1.0, 2.0, 3.0, 4.0])))


def test_a_configuration_respects_the_constraints_unless_its_interval_lies_below_95_percent() -> None:
    assert respects_constraints(np.full(12, 96.0), 95.0)
    assert not respects_constraints(np.full(12, 90.0), 95.0)
    assert respects_constraints(np.full(12, 90.0), 89.0)  # the calibration check can lower the reference


def test_the_interior_contexts_have_the_sizes_that_appendix_c_states() -> None:
    assert interior_contexts("drag").sum() == 78 and interior_contexts("count").sum() == 98


def test_the_secondary_tables_can_be_written(study: Study) -> None:
    for name, write in SECONDARY_TABLES.items():
        assert "tabular" in write(study), name
    assert "78 contexts" in SECONDARY_TABLES["sq1_2_interior"](study) and "98 contexts" in SECONDARY_TABLES["sq1_3_interior"](study)


# ---------------------------------------------------------------------------------------------------------------
# The training configurations
# ---------------------------------------------------------------------------------------------------------------
def test_the_eight_configurations_have_the_codes_of_the_thesis() -> None:
    f2, f3 = Formulation.F2, Formulation.F3
    uniform, plr, scg = TrainingDistribution.UNIFORM, TrainingDistribution.PLR, TrainingDistribution.SCG
    codes = {"T1": configuration_of(f2, uniform), "T2": configuration_of(f3, uniform), "T3": configuration_of(f2, plr), "T4": configuration_of(f3, plr),
             "T5": configuration_of(f2, scg), "T6": configuration_of(f3, scg), "T7": reference_policy(f2), "T8": reference_policy(f3)}
    assert {configuration.code: configuration for configuration in TRAINING_CONFIGURATIONS} == codes
    assert [configuration.code for configuration in TRAINING_CONFIGURATIONS] == ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]
    assert not codes["T1"].trains_on_all_cells and codes["T7"].trains_on_all_cells


def test_the_six_configurations_on_the_training_contexts_are_ordered_by_formulation() -> None:
    assert [configuration.code for configuration in CONFIGURATIONS_ON_TRAINING_CONTEXTS] == ["T1", "T3", "T5", "T2", "T4", "T6"]


def test_a_reference_policy_under_a_curriculum_is_not_a_configuration() -> None:
    with pytest.raises(ValueError, match="Uniform"):
        TrainingConfiguration(Formulation.F2, TrainingDistribution.PLR, trains_on_all_cells=True)


# ---------------------------------------------------------------------------------------------------------------
# The synthetic study: its tables are the mock-ups of the thesis
# ---------------------------------------------------------------------------------------------------------------
def test_the_synthetic_study_has_the_final_policies_of_all_eight_configurations(study: Study) -> None:
    assert set(study.final) == set(TRAINING_CONFIGURATIONS)
    assert set(study.curves) == set(study.multiplier_variation) == set(CONFIGURATIONS_ON_TRAINING_CONTEXTS)


def test_the_thesis_has_one_planned_table_per_table_of_the_study() -> None:
    assert {path.stem for path in PLANNED_TABLES.glob("*.tex")} == set(TABLES)


@pytest.mark.parametrize("name", list(TABLES))
def test_a_table_of_the_synthetic_study_equals_the_planned_table_of_the_thesis(study: Study, name: str) -> None:
    """This keeps the mock-ups of the thesis reproducible: byte for byte."""
    assert TABLES[name](study).encode() == (PLANNED_TABLES / f"{name}.tex").read_bytes()


def test_the_report_writes_every_figure_and_every_table(study: Study, tmp_path: pathlib.Path) -> None:
    write_report(study, tmp_path / "figures", tmp_path / "tables", mock_up=True)
    assert {path.name for path in (tmp_path / "figures").iterdir()} == {f"{name}.pdf" for name in FIGURES}
    assert {path.name for path in (tmp_path / "tables").iterdir()} == {f"{name}.tex" for name in TABLES}
    assert len(FIGURES) == 15 and len(TABLES) == 14
