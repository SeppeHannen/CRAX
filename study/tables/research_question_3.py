"""The tables of RQ3: the two formulations (SQ3.1), the curricula (SQ3.2) and their interaction (SQ3.3) on each kind of
held-out contexts."""
from __future__ import annotations

from typing import Callable

from study.configurations import CURRICULA, FORMULATIONS, Formulation, TrainingDistribution, configuration_of, reference_policy
from study.context_space import HELD_OUT_KINDS, HeldOutKind
from study.data import Study
from study.measures import MEASURES, measures
from study.quantities import change_of_formulation_difference, curriculum_difference
from study.statistics import estimate_of_difference
from study.tables.layout import contexts_label, format_estimate, format_level, group_heading, measure_header, table_row, tabular


def kind_heading(kind: HeldOutKind, columns: int) -> str:
    """The line that names a kind of held-out contexts and the number of its contexts."""
    return group_heading(contexts_label(kind.value.capitalize(), HELD_OUT_KINDS[kind]), columns)


def kind_groups(rows_of_kind: Callable[[HeldOutKind], list[str]], columns: int) -> list[str]:
    """The body of a table with one group of rows per kind of held-out contexts."""
    body = []
    for kind in HELD_OUT_KINDS:
        if body:
            body.append(r"\addlinespace")
        body += [kind_heading(kind, columns), *rows_of_kind(kind)]
    return body


def formulation_table(study: Study, distribution: TrainingDistribution) -> str:
    """SQ3.1: F2, F3 and their difference on each kind of held-out contexts under one training distribution."""
    def rows(kind: HeldOutKind) -> list[str]:
        values = {formulation: measures(study.final[configuration_of(formulation, distribution)], HELD_OUT_KINDS[kind])
                  for formulation in FORMULATIONS}
        differences = [format_estimate(estimate_of_difference(values[Formulation.F2][measure], values[Formulation.F3][measure]), measure)
                       for measure in MEASURES]
        return [*(table_row(formulation.value, *(format_level(values[formulation][measure], measure) for measure in MEASURES))
                  for formulation in FORMULATIONS),
                table_row("F2 $-$ F3", *differences)]
    return tabular("@{}lcccc@{}", [table_row("Policy", *measure_header())], kind_groups(rows, len(MEASURES) + 1))


def table_sq3_1_uniform(study: Study) -> str:
    """SQ3.1: F2, F3 and their difference on each kind of held-out contexts under Uniform sampling."""
    return formulation_table(study, TrainingDistribution.UNIFORM)


def table_sq3_1_plr(study: Study) -> str:
    """SQ3.1: F2, F3 and their difference on each kind of held-out contexts under PLR."""
    return formulation_table(study, TrainingDistribution.PLR)


def table_sq3_1_scg(study: Study) -> str:
    """SQ3.1: F2, F3 and their difference on each kind of held-out contexts under SCG."""
    return formulation_table(study, TrainingDistribution.SCG)


def table_sq3_1_reference(study: Study) -> str:
    """SQ3.1: on each kind of held-out contexts, the reference policy of each formulation and the formulation under
    Uniform sampling minus its reference policy."""
    def rows(kind: HeldOutKind) -> list[str]:
        lines = []
        for formulation in FORMULATIONS:
            reference = measures(study.final[reference_policy(formulation)], HELD_OUT_KINDS[kind])
            policy = measures(study.final[configuration_of(formulation, TrainingDistribution.UNIFORM)], HELD_OUT_KINDS[kind])
            lines.append(table_row(f"{formulation.value} reference", *(format_level(reference[measure], measure) for measure in MEASURES)))
            lines.append(table_row(f"{formulation.value} $-$ {formulation.value} reference",
                                   *(format_estimate(estimate_of_difference(policy[measure], reference[measure]), measure) for measure in MEASURES)))
        return lines
    return tabular("@{}lcccc@{}", [table_row("Policy", *measure_header())], kind_groups(rows, len(MEASURES) + 1))


def table_sq3_2(study: Study) -> str:
    """SQ3.2: each curriculum minus Uniform sampling on each kind of held-out contexts, for F2 and for F3."""
    def rows(kind: HeldOutKind) -> list[str]:
        return [table_row(f"{formulation.value}: {curriculum.value} $-$ Uniform",
                          *(format_estimate(curriculum_difference(study, formulation, curriculum, kind, measure), measure) for measure in MEASURES))
                for formulation in FORMULATIONS for curriculum in CURRICULA]
    return tabular("@{}lcccc@{}", [table_row("Difference", *measure_header())], kind_groups(rows, len(MEASURES) + 1))


def table_sq3_3(study: Study) -> str:
    """SQ3.3: the change of F2 - F3 when a curriculum replaces Uniform sampling, on each kind of held-out contexts."""
    def rows(kind: HeldOutKind) -> list[str]:
        return [table_row(curriculum.value,
                          *(format_estimate(change_of_formulation_difference(study, curriculum, kind, measure), measure) for measure in MEASURES))
                for curriculum in CURRICULA]
    head = [table_row("", r"\multicolumn{4}{c}{(F2 $-$ F3 under the curriculum) $-$ (F2 $-$ F3 under Uniform)}"), r"\cmidrule(l){2-5}",
            table_row("Curriculum", *measure_header())]
    return tabular("@{}lcccc@{}", head, kind_groups(rows, len(MEASURES) + 1))
