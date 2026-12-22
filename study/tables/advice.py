"""The advice table: for each situation of a reader, F2 minus F3, which formulation respects the constraints, and the
formulation to use (``study.advice``). It has two parts, because one table does not fit on a page."""
from __future__ import annotations

from typing import Callable

from study.advice import (Advice, Case, Preference, SatisfactionReferences, Situation, situations_in_held_out_contexts,
                          situations_in_training_contexts)
from study.data import Study
from study.measures import Measure
from study.tables.layout import MEASURE_HEADS, format_estimate, group_heading, header, table_row, tabular

COMPARED_MEASURES = (Measure.MEAN_RETURN, Measure.MEAN_COST, Measure.EXCESS_VIOLATION)
COLUMNS = 1 + len(COMPARED_MEASURES) + 3  # the case, the differences, F2 and F3 respecting the constraints, the advice
CASE_COLUMN = r"@{}>{\raggedright\arraybackslash}m{3.3cm}"  # wraps a long name, so that the table fits the width of the text

SAFE_ADVICE: dict[Preference, str] = {
    Preference.F2: "use F2", Preference.F3: "use F3", Preference.NO_CLEAR_DIFFERENCE: r"no clear\\difference"}
UNSAFE_ADVICE: dict[Preference, str] = {
    Preference.F2: r"neither is safe;\\F2 violates less", Preference.F3: r"neither is safe;\\F3 violates less",
    Preference.NO_CLEAR_DIFFERENCE: r"neither is safe;\\no clear difference"}


def advice_text(advice: Advice) -> str:
    """The advice in words, over at most two lines of a cell."""
    return header((UNSAFE_ADVICE if advice.neither_is_safe else SAFE_ADVICE)[advice.preference])


def case_row(case: Case) -> str:
    """The line of one case."""
    respected = ["yes" if candidate.respects_constraints else "no" for candidate in (case.f2, case.f3)]
    return table_row(case.label, *(format_estimate(case.difference(measure), measure) for measure in COMPARED_MEASURES), *respected, advice_text(case.advice))


def advice_table(situations: tuple[Situation, ...]) -> str:
    """One part of the advice table, with one group of rows per situation."""
    body: list[str] = []
    for situation in situations:
        if body:
            body.append(r"\addlinespace")
        body += [group_heading(f"{situation.description} ({situation.answered_by})", COLUMNS), *(case_row(case) for case in situation.cases)]
    head = [table_row("", r"\multicolumn{3}{c}{F2 $-$ F3}", r"\multicolumn{2}{c}{\makecell{Respects the\\constraints}}", ""),
            r"\cmidrule(lr){2-4} \cmidrule(lr){5-6}",
            table_row("Situation", *(header(MEASURE_HEADS[measure]) for measure in COMPARED_MEASURES), "F2", "F3", "Advice")]
    return tabular(CASE_COLUMN + "cccccc@{}", head, body)


# These tables also need the reference values of the calibration check, so they are kept apart from ``study.tables.TABLES``.
ADVICE_TABLES: dict[str, Callable[[Study, SatisfactionReferences], str]] = {
    "advice_training_contexts": lambda study, references: advice_table(situations_in_training_contexts(study, references)),
    "advice_held_out_contexts": lambda study, references: advice_table(situations_in_held_out_contexts(study, references)),
}
