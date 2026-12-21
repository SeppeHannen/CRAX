"""The tables of RQ1: F2 and F3 in the training contexts (SQ1.1) and F2 with a wrong context input (SQ1.2, SQ1.3)."""
from __future__ import annotations

import numpy as np

from study.configurations import FORMULATIONS, Formulation, TrainingDistribution, configuration_of
from study.context_space import TRAINING_CONTEXTS
from study.data import Study
from study.measures import MEASURE_LABELS, MEASURES, Measure, measures
from study.quantities import final_measures, input_evaluation
from study.statistics import estimate, estimate_of_difference
from study.tables.layout import contexts_label, format_estimate, format_level, group_heading, measure_header, table_row, tabular
from study.wrong_inputs import TRUE_INPUT, WRONG_INPUT_GROUP_TITLES, WRONG_INPUT_GROUPS, WRONG_INPUTS


def table_sq1_1(study: Study) -> str:
    """SQ1.1: F2 and F3 under Uniform sampling on the training contexts, and their difference."""
    values = {formulation: final_measures(study, configuration_of(formulation, TrainingDistribution.UNIFORM)) for formulation in FORMULATIONS}
    body = [table_row(MEASURE_LABELS[measure], *(format_level(values[formulation][measure], measure) for formulation in FORMULATIONS),
                      format_estimate(estimate_of_difference(values[Formulation.F2][measure], values[Formulation.F3][measure]), measure))
            for measure in MEASURES]
    return tabular("@{}lccc@{}", [table_row("Measure", "F2", "F3", "F2 $-$ F3")], body)


def wrong_input_table(study: Study, title: str, other: dict[Measure, np.ndarray], same_run: bool) -> str:
    """The 11 wrong inputs in three groups. Each cell compares F2 with the wrong input with ``other``, the measures of
    another policy on the training contexts: per run if both are the same run, otherwise as a difference of two
    configurations."""
    body = []
    for group, names in WRONG_INPUT_GROUPS.items():
        if body:
            body.append(r"\addlinespace")
        body.append(group_heading(contexts_label(WRONG_INPUT_GROUP_TITLES[group], TRAINING_CONTEXTS), 5))
        for name in names:
            wrong = measures(study.wrong_input[name], TRAINING_CONTEXTS)
            comparisons = [estimate(wrong[measure] - other[measure]) if same_run else estimate_of_difference(wrong[measure], other[measure])
                           for measure in MEASURES]
            body.append(table_row(WRONG_INPUTS[name].label, *(format_estimate(value, measure) for value, measure in zip(comparisons, MEASURES))))
    head = [table_row("", rf"\multicolumn{{4}}{{c}}{{{title}}}"), r"\cmidrule(l){2-5}", table_row("Wrong input", *measure_header())]
    return tabular("@{}lcccc@{}", head, body)


def table_sq1_2(study: Study) -> str:
    """SQ1.2: change of each measure when F2 gets a wrong input instead of the true input (same run)."""
    return wrong_input_table(study, "F2 with the wrong input minus F2", measures(input_evaluation(study, TRUE_INPUT), TRAINING_CONTEXTS), same_run=True)


def table_sq1_3(study: Study) -> str:
    """SQ1.3: F2 with a wrong input minus F3 on the same contexts."""
    return wrong_input_table(study, "F2 with the wrong input minus F3", final_measures(study, configuration_of(Formulation.F3, TrainingDistribution.UNIFORM)),
                             same_run=False)
