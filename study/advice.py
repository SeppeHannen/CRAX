"""The advice of the thesis: for each situation of a reader, whether to use F2 or F3.

The rule has the priorities of the tuning rule: first the constraints, then the return.

1. If only one formulation respects the constraints, use that one.
2. If both do, use the one with the higher return.
3. If neither does, neither is safe; name the one with the lower excess violation.

A difference counts when its 95% interval excludes zero (Appendix C). This module is the only place of the rule.
"""
from __future__ import annotations

import dataclasses
import enum

import numpy as np

from study.changing_drag import RANDOM_WALK_SIZES
from study.configurations import CURRICULA, TRAINING_DISTRIBUTIONS, Formulation, TrainingDistribution, configuration_of
from study.context_space import HELD_OUT_KINDS, TRAINING_CONTEXTS
from study.data import Study
from study.measures import Measure, measures
from study.quantities import changing_drag_measures, final_measures, input_evaluation
from study.statistics import Estimate, estimate_of_difference, respects_constraints
from study.wrong_inputs import WRONG_INPUT_GROUPS, WRONG_INPUTS


@dataclasses.dataclass(frozen=True)
class SatisfactionReferences:
    """The reference value of the constraint satisfaction rate, in %, for each evaluation that the advice uses: 95, or
    its replacement from the calibration check, which is made for each evaluation separately (Appendix C)."""
    true_input: float
    wrong_input: float
    changing_drag: float


NOMINAL_REFERENCES = SatisfactionReferences(true_input=95.0, wrong_input=95.0, changing_drag=95.0)


@dataclasses.dataclass(frozen=True)
class Candidate:
    """One of the two formulations in the situation of a reader: its four measures, one value per run each, and the
    reference value of the evaluation that they come from."""
    per_run: dict[Measure, np.ndarray]
    satisfaction_reference: float

    @property
    def respects_constraints(self) -> bool:
        return respects_constraints(self.per_run[Measure.CONSTRAINT_SATISFACTION_RATE], self.satisfaction_reference)


class Preference(enum.Enum):
    """What a difference between F2 and F3 says."""
    F2 = "F2"
    F3 = "F3"
    NO_CLEAR_DIFFERENCE = "no clear difference"  # the interval contains zero


@dataclasses.dataclass(frozen=True)
class Advice:
    """The advice for one case. When neither formulation is safe, the preference only names the smaller violation."""
    preference: Preference
    neither_is_safe: bool


@dataclasses.dataclass(frozen=True)
class Case:
    """One comparison of F2 with F3 that a reader can look up."""
    label: str
    f2: Candidate
    f3: Candidate

    def difference(self, measure: Measure) -> Estimate:
        """F2 minus F3."""
        return estimate_of_difference(self.f2.per_run[measure], self.f3.per_run[measure])

    @property
    def advice(self) -> Advice:
        """The rule at the top of this module."""
        if self.f2.respects_constraints != self.f3.respects_constraints:
            return Advice(Preference.F2 if self.f2.respects_constraints else Preference.F3, neither_is_safe=False)
        if self.f2.respects_constraints:
            return Advice(preference_for_the_higher(self.difference(Measure.MEAN_RETURN)), neither_is_safe=False)
        return Advice(preference_for_the_lower(self.difference(Measure.EXCESS_VIOLATION)), neither_is_safe=True)


def preference_for_the_higher(difference: Estimate) -> Preference:
    """The formulation with the higher value, given F2 minus F3, if the interval of the difference excludes zero."""
    if difference.low > 0.0:
        return Preference.F2
    if difference.high < 0.0:
        return Preference.F3
    return Preference.NO_CLEAR_DIFFERENCE


def preference_for_the_lower(difference: Estimate) -> Preference:
    """The formulation with the lower value, given F2 minus F3, by the same condition."""
    return preference_for_the_higher(Estimate(-difference.value, -difference.high, -difference.low))


@dataclasses.dataclass(frozen=True)
class Situation:
    """What a reader knows about their own problem, and the cases that answer it."""
    description: str
    answered_by: str  # the research question or subquestion that reports the same policies and contexts
    cases: tuple[Case, ...]


def situations_in_training_contexts(study: Study, references: SatisfactionReferences) -> tuple[Situation, ...]:
    """The situations of a reader who stays in the training contexts: the context is known, is only estimated, or
    changes during the episode."""
    return (_known_training_context(study, references), _trained_with_a_curriculum(study, references),
            _estimated_context(study, references), _changing_dynamics(study, references))


def situations_in_held_out_contexts(study: Study, references: SatisfactionReferences) -> tuple[Situation, ...]:
    """The situations of a reader who meets contexts outside the training contexts: one for each training distribution."""
    return tuple(_held_out_contexts(study, references, distribution) for distribution in TRAINING_DISTRIBUTIONS)


def _on_training_contexts(study: Study, references: SatisfactionReferences, distribution: TrainingDistribution, label: str) -> Case:
    """F2 with the true context input against F3 on the training contexts."""
    return Case(label, *(Candidate(final_measures(study, configuration_of(formulation, distribution)), references.true_input)
                         for formulation in (Formulation.F2, Formulation.F3)))


def _known_training_context(study: Study, references: SatisfactionReferences) -> Situation:
    case = _on_training_contexts(study, references, TrainingDistribution.UNIFORM, "Uniform")
    return Situation("Context known, no curriculum", "SQ1.1", (case,))


def _trained_with_a_curriculum(study: Study, references: SatisfactionReferences) -> Situation:
    cases = tuple(_on_training_contexts(study, references, curriculum, curriculum.value) for curriculum in CURRICULA)
    return Situation("Context known, trained with a curriculum", "SQ2.3", cases)


def _held_out_contexts(study: Study, references: SatisfactionReferences, distribution: TrainingDistribution) -> Situation:
    def candidate(formulation: Formulation, contexts: np.ndarray) -> Candidate:
        return Candidate(measures(study.final[configuration_of(formulation, distribution)], contexts), references.true_input)

    cases = tuple(Case(kind.value.capitalize(), candidate(Formulation.F2, contexts), candidate(Formulation.F3, contexts))
                  for kind, contexts in HELD_OUT_KINDS.items())
    return Situation(f"Trained under {distribution.value}", "SQ3.1", cases)


# How a case names a wrong context input of each group; the label of the input follows.
_WRONG_INPUT_PREFIXES: dict[str, str] = {"fixed": "", "drag": "drag error ", "count": "hazard-count error "}


def _estimated_context(study: Study, references: SatisfactionReferences) -> Situation:
    """F3 has no context input, so an error in the estimate changes F2 only."""
    f3 = Candidate(final_measures(study, configuration_of(Formulation.F3, TrainingDistribution.UNIFORM)), references.true_input)
    cases = tuple(Case(f"{_WRONG_INPUT_PREFIXES[group]}{WRONG_INPUTS[name].label}".capitalize(),
                       Candidate(measures(input_evaluation(study, name), TRAINING_CONTEXTS), references.wrong_input), f3)
                  for group, names in WRONG_INPUT_GROUPS.items() for name in names)
    return Situation("Context only estimated: F2 receives a wrong context input", "SQ1.3", cases)


def _changing_dynamics(study: Study, references: SatisfactionReferences) -> Situation:
    """The two formulations at a constant drag and under each size of the random walk, so that a reader who knows how much
    the dynamics change can see where the advice changes. The table of RQ4 gives the change of each formulation."""
    under_walks = {formulation: changing_drag_measures(study, formulation) for formulation in Formulation}

    def candidate(formulation: Formulation, size_index: int) -> Candidate:
        return Candidate({measure: values[:, size_index] for measure, values in under_walks[formulation].items()}, references.changing_drag)

    cases = tuple(Case("Constant drag" if size == 0.0 else rf"Random walk, $\sigma = {size:.2f}$", candidate(Formulation.F2, index), candidate(Formulation.F3, index))
                  for index, size in enumerate(RANDOM_WALK_SIZES))
    return Situation("Drag changes during the episode", "RQ4", cases)
