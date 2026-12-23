"""The tables of RQ1: F2 and F3 in the training contexts (SQ1.1) and F2 with a wrong context input (SQ1.2, SQ1.3)."""
from __future__ import annotations

import numpy as np

from study.configurations import FORMULATIONS, Formulation, TrainingDistribution, configuration_of
from study.context_space import TRAINING_CONTEXTS
from study.data import Evaluation, Study
from study.measures import MEASURE_LABELS, MEASURES, measures
from study.quantities import final_measures
from study.statistics import estimate, estimate_of_difference
from study.tables.layout import contexts_label, format_estimate, format_level, group_heading, measure_header, table_row, tabular
from study.wrong_inputs import WRONG_INPUT_GROUP_TITLES, WRONG_INPUT_GROUPS, WRONG_INPUTS


def table_sq1_1(study: Study) -> str:
    """SQ1.1: F2 and F3 under Uniform sampling on the training contexts, and their difference."""
    values = {formulation: final_measures(study, configuration_of(formulation, TrainingDistribution.UNIFORM)) for formulation in FORMULATIONS}
    body = [table_row(MEASURE_LABELS[measure], *(format_level(values[formulation][measure], measure) for formulation in FORMULATIONS),
                      format_estimate(estimate_of_difference(values[Formulation.F2][measure], values[Formulation.F3][measure]), measure))
            for measure in MEASURES]
    return tabular("@{}lccc@{}", [table_row("Measure", "F2", "F3", "F2 $-$ F3")], body)


def wrong_input_table(wrong_inputs: dict[str, Evaluation], title: str, other: Evaluation, same_run: bool, contexts_of_group: dict[str, np.ndarray]) -> str:
    """The wrong inputs in groups, each on the contexts that ``contexts_of_group`` gives it. Each cell compares F2 with
    the wrong input with ``other``, another policy or input on the same contexts: per run if both are the same run,
    otherwise as a difference of two configurations."""
    body = []
    for group, contexts in contexts_of_group.items():
        if body:
            body.append(r"\addlinespace")
        body.append(group_heading(contexts_label(WRONG_INPUT_GROUP_TITLES[group], contexts), 5))
        compared = measures(other, contexts)
        for name in WRONG_INPUT_GROUPS[group]:
            wrong = measures(wrong_inputs[name], contexts)
            comparisons = [estimate(wrong[measure] - compared[measure]) if same_run else estimate_of_difference(wrong[measure], compared[measure])
                           for measure in MEASURES]
            body.append(table_row(WRONG_INPUTS[name].label, *(format_estimate(value, measure) for value, measure in zip(comparisons, MEASURES))))
    head = [table_row("", rf"\multicolumn{{4}}{{c}}{{{title}}}"), r"\cmidrule(l){2-5}", table_row("Wrong input", *measure_header())]
    return tabular("@{}lcccc@{}", head, body)


ON_ALL_TRAINING_CONTEXTS: dict[str, np.ndarray] = {group: TRAINING_CONTEXTS for group in WRONG_INPUT_GROUPS}


def wrong_input_minus_true_input(study: Study, distribution: TrainingDistribution, contexts_of_group: dict[str, np.ndarray]) -> str:
    """Change of each measure when F2, trained under ``distribution``, gets a wrong input instead of the true input (same run)."""
    return wrong_input_table(study.wrong_input[distribution], "F2 with the wrong input minus F2", study.final[configuration_of(Formulation.F2, distribution)],
                             same_run=True, contexts_of_group=contexts_of_group)


def wrong_input_minus_f3(study: Study, distribution: TrainingDistribution, contexts_of_group: dict[str, np.ndarray]) -> str:
    """F2 with a wrong input minus F3 on the same contexts, both trained under ``distribution``."""
    return wrong_input_table(study.wrong_input[distribution], "F2 with the wrong input minus F3", study.final[configuration_of(Formulation.F3, distribution)],
                             same_run=False, contexts_of_group=contexts_of_group)


def table_sq1_2(study: Study) -> str:
    """SQ1.2: F2 with a wrong input against F2 with the true input, under Uniform sampling."""
    return wrong_input_minus_true_input(study, TrainingDistribution.UNIFORM, ON_ALL_TRAINING_CONTEXTS)


def table_sq1_3(study: Study) -> str:
    """SQ1.3: F2 with a wrong input against F3, under Uniform sampling."""
    return wrong_input_minus_f3(study, TrainingDistribution.UNIFORM, ON_ALL_TRAINING_CONTEXTS)
