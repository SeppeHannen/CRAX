"""The advice of the thesis (``study.advice``): the rule that turns the measures of F2 and F3 into advice, the situations
it is applied to, and the two parts of the advice table.

Run with: JAX_PLATFORMS=cpu pytest tests/test_advice.py -q  (a few seconds; numpy and matplotlib only)
"""
from __future__ import annotations

import pathlib

import numpy as np
import pytest

from study.advice import (NOMINAL_REFERENCES, Advice, Candidate, Case, Preference, SatisfactionReferences, preference_for_the_higher,
                          preference_for_the_lower, situations_in_held_out_contexts, situations_in_training_contexts)
from study.configurations import Formulation, TrainingDistribution, configuration_of
from study.data import Study
from study.measures import Measure
from study.quantities import final_measures
from study.statistics import Estimate, estimate_of_difference
from study.synthetic import synthetic_study
from study.tables.advice import ADVICE_TABLES

PLANNED_TABLES = pathlib.Path(__file__).resolve().parents[1] / "thesis" / "tables" / "planned"


@pytest.fixture(scope="module")
def study() -> Study:
    return synthetic_study()


# ---------------------------------------------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------------------------------------------
def candidate(episode_return: float, satisfaction: float, excess: float) -> Candidate:
    """A formulation whose twelve runs are all alike, so that every interval is a single point."""
    values = {Measure.MEAN_RETURN: episode_return, Measure.MEAN_COST: 20.0, Measure.CONSTRAINT_SATISFACTION_RATE: satisfaction, Measure.EXCESS_VIOLATION: excess}
    return Candidate({measure: np.full(12, value) for measure, value in values.items()}, satisfaction_reference=95.0)


def advice_of(f2: Candidate, f3: Candidate) -> Advice:
    return Case("a case", f2, f3).advice


def test_the_only_formulation_that_respects_the_constraints_is_advised_whatever_its_return() -> None:
    safe, unsafe = candidate(10.0, 99.0, 0.0), candidate(30.0, 50.0, 8.0)
    assert advice_of(safe, unsafe) == Advice(Preference.F2, neither_is_safe=False)
    assert advice_of(unsafe, safe) == Advice(Preference.F3, neither_is_safe=False)


def test_of_two_safe_formulations_the_one_with_the_higher_return_is_advised() -> None:
    higher, lower = candidate(30.0, 99.0, 0.5), candidate(25.0, 99.0, 0.0)
    assert advice_of(higher, lower) == Advice(Preference.F2, neither_is_safe=False)
    assert advice_of(lower, higher) == Advice(Preference.F3, neither_is_safe=False)
    assert advice_of(higher, higher) == Advice(Preference.NO_CLEAR_DIFFERENCE, neither_is_safe=False)


def test_of_two_unsafe_formulations_the_one_with_the_lower_excess_violation_is_named_and_neither_is_called_safe() -> None:
    worse, better = candidate(30.0, 50.0, 8.0), candidate(25.0, 60.0, 3.0)
    assert advice_of(worse, better) == Advice(Preference.F3, neither_is_safe=True)
    assert advice_of(better, worse) == Advice(Preference.F2, neither_is_safe=True)


@pytest.mark.parametrize("difference, expected", [
    (Estimate(3.0, 2.0, 4.0), Preference.F2),
    (Estimate(-3.0, -4.0, -2.0), Preference.F3),
    (Estimate(0.4, 0.1, 0.7), Preference.F2),  # small, but its interval excludes zero
    (Estimate(3.0, -0.5, 6.0), Preference.NO_CLEAR_DIFFERENCE),  # large, but its interval contains zero
])
def test_a_difference_counts_when_its_interval_excludes_zero(difference: Estimate, expected: Preference) -> None:
    assert preference_for_the_higher(difference) is expected


def test_the_lower_value_is_preferred_by_the_same_condition() -> None:
    assert preference_for_the_lower(Estimate(3.0, 2.0, 4.0)) is Preference.F3
    assert preference_for_the_lower(Estimate(-3.0, -4.0, -2.0)) is Preference.F2
    assert preference_for_the_lower(Estimate(-0.8, -1.7, 0.1)) is Preference.NO_CLEAR_DIFFERENCE


# ---------------------------------------------------------------------------------------------------------------
# The situations and the table
# ---------------------------------------------------------------------------------------------------------------
def test_the_situations_cover_every_comparison_of_the_plan(study: Study) -> None:
    """Uniform; the two curricula; the eleven wrong inputs; the constant drag and the three walks. Then the five kinds for each training distribution."""
    in_training = {situation.answered_by: len(situation.cases) for situation in situations_in_training_contexts(study, NOMINAL_REFERENCES)}
    assert in_training == {"SQ1.1": 1, "SQ2.3": 2, "SQ1.3": 11, "RQ4": 4}
    assert [len(situation.cases) for situation in situations_in_held_out_contexts(study, NOMINAL_REFERENCES)] == [5, 5, 5]


def test_a_case_repeats_the_estimate_of_the_table_of_its_subquestion(study: Study) -> None:
    known, curricula, *_ = situations_in_training_contexts(study, NOMINAL_REFERENCES)
    for case, distribution in ((known.cases[0], TrainingDistribution.UNIFORM), (curricula.cases[1], TrainingDistribution.SCG)):
        f2, f3 = (final_measures(study, configuration_of(formulation, distribution))[Measure.MEAN_RETURN] for formulation in (Formulation.F2, Formulation.F3))
        assert case.difference(Measure.MEAN_RETURN) == estimate_of_difference(f2, f3)


def test_each_case_uses_the_reference_value_of_the_evaluation_it_comes_from(study: Study) -> None:
    """A reference above 100% cannot be reached, so exactly the policies of that evaluation stop respecting the constraints."""
    references = SatisfactionReferences(true_input=0.0, wrong_input=100.1, changing_drag=0.0)
    known, curricula, estimated, changing = situations_in_training_contexts(study, references)
    assert all(case.f3.respects_constraints and not case.f2.respects_constraints for case in estimated.cases)
    assert all(case.f2.respects_constraints and case.f3.respects_constraints for situation in (known, curricula, changing) for case in situation.cases)


@pytest.mark.parametrize("name", list(ADVICE_TABLES))
def test_an_advice_table_of_the_synthetic_study_equals_the_planned_table_of_the_thesis(study: Study, name: str) -> None:
    assert ADVICE_TABLES[name](study, NOMINAL_REFERENCES).encode() == (PLANNED_TABLES / f"{name}.tex").read_bytes()
