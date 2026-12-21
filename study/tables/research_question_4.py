"""The table of RQ4: F2 and F3 under a drag that performs a random walk within the episode."""
from __future__ import annotations

from study.changing_drag import RANDOM_WALK_SIZES
from study.configurations import FORMULATIONS, Formulation
from study.data import Study
from study.measures import MEASURES
from study.quantities import changing_drag_measures
from study.statistics import estimate, estimate_of_difference
from study.tables.layout import format_estimate, group_heading, measure_header, table_row, tabular


def spread_heading(spread: float, columns: int) -> str:
    """The line that names a size of the random walk of the drag."""
    text = "Constant drag" if spread == 0.0 else rf"Random walk of the drag, $\sigma = {spread:.2f}$"
    return group_heading(text, columns)


def table_rq4(study: Study) -> str:
    """RQ4: the change of each measure against the constant drag (per run), for F2 and F3, and F2 minus F3 of the changes."""
    values = {formulation: changing_drag_measures(study, formulation) for formulation in FORMULATIONS}
    body = []
    for index, spread in enumerate(RANDOM_WALK_SIZES):
        if spread == 0.0:
            continue
        if body:
            body.append(r"\addlinespace")
        body.append(spread_heading(spread, len(MEASURES) + 1))
        change = {formulation: {measure: values[formulation][measure][:, index] - values[formulation][measure][:, 0] for measure in MEASURES}
                  for formulation in FORMULATIONS}
        body += [table_row(formulation.value, *(format_estimate(estimate(change[formulation][measure]), measure) for measure in MEASURES))
                 for formulation in FORMULATIONS]
        body.append(table_row("F2 $-$ F3", *(format_estimate(estimate_of_difference(change[Formulation.F2][measure], change[Formulation.F3][measure]), measure)
                                             for measure in MEASURES)))
    head = [table_row("", r"\multicolumn{4}{c}{Change against the constant drag}"), r"\cmidrule(l){2-5}", table_row("Policy", *measure_header())]
    return tabular("@{}lcccc@{}", head, body)
