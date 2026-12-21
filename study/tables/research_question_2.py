"""The tables of RQ2: the final policy under the three training distributions (SQ2.1 to SQ2.3) and the multiplier
variation (SQ2.4)."""
from __future__ import annotations

import numpy as np

from study.configurations import (CONFIGURATIONS_ON_TRAINING_CONTEXTS, CURRICULA, FORMULATIONS, TRAINING_DISTRIBUTIONS, Formulation, TrainingDistribution,
                                  configuration_of)
from study.data import Study
from study.measures import MEASURE_LABELS, MEASURES
from study.quantities import excess_after_warm_up, final_measures
from study.statistics import Estimate, estimate_of_combination, estimate_of_difference, estimate_of_ratio, estimate_of_spearman_correlation
from study.tables.layout import OtherQuantity, format_estimate, format_level, group_heading, header, table_row, tabular

DISTRIBUTION_HEADS = tuple(distribution.value for distribution in TRAINING_DISTRIBUTIONS)  # one column per training distribution


def curriculum_table(study: Study, formulation: Formulation) -> str:
    """SQ2.1 or SQ2.2: the final policy of one formulation under the three training distributions, and each
    curriculum minus Uniform sampling."""
    values = {distribution: final_measures(study, configuration_of(formulation, distribution)) for distribution in TRAINING_DISTRIBUTIONS}
    body = [table_row(MEASURE_LABELS[measure], *(format_level(values[distribution][measure], measure) for distribution in TRAINING_DISTRIBUTIONS),
                      *(format_estimate(estimate_of_difference(values[curriculum][measure], values[TrainingDistribution.UNIFORM][measure]), measure)
                        for curriculum in CURRICULA))
            for measure in MEASURES]
    head = [table_row("Measure", *DISTRIBUTION_HEADS, *(header(rf"{curriculum.value} $-$\\Uniform") for curriculum in CURRICULA))]
    return tabular("@{}lccccc@{}", head, body)


def table_sq2_1(study: Study) -> str:
    """SQ2.1: F2 under Uniform sampling, PLR and SCG."""
    return curriculum_table(study, Formulation.F2)


def table_sq2_2(study: Study) -> str:
    """SQ2.2: F3 under Uniform sampling, PLR and SCG."""
    return curriculum_table(study, Formulation.F3)


def table_sq2_3(study: Study) -> str:
    """SQ2.3: F2 minus F3 for the final policy under each training distribution (the Uniform column is that of sq1_1)."""
    values = {configuration: final_measures(study, configuration) for configuration in CONFIGURATIONS_ON_TRAINING_CONTEXTS}
    body = [table_row(MEASURE_LABELS[measure], *(format_estimate(estimate_of_difference(values[configuration_of(Formulation.F2, distribution)][measure],
                                                                                        values[configuration_of(Formulation.F3, distribution)][measure]), measure)
                                                 for distribution in TRAINING_DISTRIBUTIONS))
            for measure in MEASURES]
    head = [table_row("", r"\multicolumn{3}{c}{F2 $-$ F3}"), r"\cmidrule(l){2-4}", table_row("Measure", *DISTRIBUTION_HEADS)]
    return tabular("@{}lccc@{}", head, body)


def table_sq2_4(study: Study) -> str:
    """SQ2.4: multiplier variation and its ratios to Uniform sampling; Spearman correlation of S and the excess violation."""
    def variation(formulation: Formulation, distribution: TrainingDistribution) -> np.ndarray:
        return study.multiplier_variation[configuration_of(formulation, distribution)]

    def ratio_of(formulation: Formulation, curriculum: TrainingDistribution) -> Estimate:
        return estimate_of_ratio(variation(formulation, curriculum), variation(formulation, TrainingDistribution.UNIFORM))

    body = [table_row(formulation.value,
                      *(format_level(variation(formulation, distribution), OtherQuantity.MULTIPLIER_VARIATION) for distribution in TRAINING_DISTRIBUTIONS),
                      *(format_estimate(ratio_of(formulation, curriculum), OtherQuantity.RATIO, signed=False) for curriculum in CURRICULA))
            for formulation in FORMULATIONS]
    ratio_of_ratios = [estimate_of_combination(lambda f3, f3_uniform, f2, f2_uniform: (f3 / f3_uniform) / (f2 / f2_uniform),
                                               variation(Formulation.F3, curriculum), variation(Formulation.F3, TrainingDistribution.UNIFORM),
                                               variation(Formulation.F2, curriculum), variation(Formulation.F2, TrainingDistribution.UNIFORM))
                       for curriculum in CURRICULA]
    body.append(table_row("F3 ratio / F2 ratio", "", "", "", *(format_estimate(value, OtherQuantity.RATIO, signed=False) for value in ratio_of_ratios)))
    body += [r"\midrule", group_heading("Spearman correlation of S and the excess violation during training (from round 156 on)", 6),
             table_row("", *DISTRIBUTION_HEADS, header(r"All 36\\runs"), "")]
    for formulation in FORMULATIONS:
        pairs = {distribution: (variation(formulation, distribution), excess_after_warm_up(study, configuration_of(formulation, distribution)))
                 for distribution in TRAINING_DISTRIBUTIONS}
        pooled = [np.concatenate([pair[index] for pair in pairs.values()]) for index in (0, 1)]
        correlations = [*(estimate_of_spearman_correlation(*pairs[distribution]) for distribution in TRAINING_DISTRIBUTIONS),
                        estimate_of_spearman_correlation(*pooled)]
        body.append(table_row(formulation.value, *(format_estimate(value, OtherQuantity.CORRELATION) for value in correlations), ""))
    head = [table_row("", r"\multicolumn{3}{c}{Multiplier variation S}", r"\multicolumn{2}{c}{Ratio to Uniform}"),
            r"\cmidrule(lr){2-4} \cmidrule(l){5-6}",
            table_row("", *DISTRIBUTION_HEADS, *(f"{curriculum.value} / Uniform" for curriculum in CURRICULA))]
    return tabular("@{}lccccc@{}", head, body)
