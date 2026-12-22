"""Quantities derived from a Study that the figures and the tables share."""
from __future__ import annotations

import numpy as np

from study.changing_drag import ALL_CHANGING_DRAG_CONTEXTS
from study.configurations import FORMULATIONS, Formulation, TrainingConfiguration, TrainingDistribution, configuration_of
from study.context_space import HELD_OUT_KINDS, TRAINING_CONTEXTS, HeldOutKind
from study.data import Evaluation, Study
from study.measures import EPISODES_PER_CHECKPOINT, Measure, excess_violation, mean_over, measures
from study.statistics import Estimate, estimate_of_combination, estimate_of_difference
from study.wrong_inputs import TRUE_INPUT

FIRST_CHECKPOINT_AFTER_ROUND_156 = 1  # checkpoint 0 lies before 10^8 time steps


def input_evaluation(study: Study, name: str) -> Evaluation:
    """F2 under Uniform sampling with the context input ``name`` (TRUE_INPUT or a key of WRONG_INPUTS)."""
    uniform = TrainingDistribution.UNIFORM
    return study.final[configuration_of(Formulation.F2, uniform)] if name == TRUE_INPUT else study.wrong_input[uniform][name]


def final_measures(study: Study, configuration: TrainingConfiguration) -> dict[Measure, np.ndarray]:
    """The four measures of the final policy of a configuration on the training contexts, one value per run each."""
    return measures(study.final[configuration], TRAINING_CONTEXTS)


def curve_return(study: Study, configuration: TrainingConfiguration) -> np.ndarray:
    """Return on the training contexts at each checkpoint: [run, checkpoint]."""
    return mean_over(study.curves[configuration].episode_return, TRAINING_CONTEXTS)


def curve_excess(study: Study, configuration: TrainingConfiguration) -> np.ndarray:
    """Excess violation on the training contexts at each checkpoint: [run, checkpoint]."""
    curve = study.curves[configuration]
    return excess_violation(curve.cost, curve.cost_spread, TRAINING_CONTEXTS, EPISODES_PER_CHECKPOINT)


def excess_after_warm_up(study: Study, configuration: TrainingConfiguration) -> np.ndarray:
    """Mean excess violation over the checkpoints from round 156 on: [run]."""
    return curve_excess(study, configuration)[:, FIRST_CHECKPOINT_AFTER_ROUND_156:].mean(axis=1)


def changing_drag_measures(study: Study, formulation: Formulation) -> dict[Measure, np.ndarray]:
    """The four measures under a random walk of the drag over the 25 contexts, for each size of the walk: [run, spread].
    The rule for a violated context is applied to each case (context and standard deviation)."""
    return measures(study.changing_drag[formulation], ALL_CHANGING_DRAG_CONTEXTS)


def held_out_measure(study: Study, configuration: TrainingConfiguration, kind: HeldOutKind, measure: Measure) -> np.ndarray:
    """A measure of the final policy of a configuration on a kind of held-out contexts, one value per run."""
    return measures(study.final[configuration], HELD_OUT_KINDS[kind])[measure]


def curriculum_difference(study: Study, formulation: Formulation, curriculum: TrainingDistribution, kind: HeldOutKind, measure: Measure) -> Estimate:
    """SQ3.2: the curriculum minus Uniform sampling for one formulation on one kind."""
    return estimate_of_difference(held_out_measure(study, configuration_of(formulation, curriculum), kind, measure),
                                  held_out_measure(study, configuration_of(formulation, TrainingDistribution.UNIFORM), kind, measure))


def change_of_formulation_difference(study: Study, curriculum: TrainingDistribution, kind: HeldOutKind, measure: Measure) -> Estimate:
    """SQ3.3: (F2 - F3 under the curriculum) - (F2 - F3 under Uniform sampling) on one kind. The runs of the four
    configurations are resampled independently and the whole contrast is recomputed for each resample."""
    return estimate_of_combination(lambda f2, f3, f2_uniform, f3_uniform: (f2 - f3) - (f2_uniform - f3_uniform),
                                   *(held_out_measure(study, configuration_of(formulation, distribution), kind, measure)
                                     for distribution in (curriculum, TrainingDistribution.UNIFORM) for formulation in FORMULATIONS))
