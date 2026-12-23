"""The number formats of the tables and the lines of a booktabs ``tabular``.

Every table is a single ``tabular`` with booktabs rules; the chapter wraps it in a ``table`` environment.
"""
from __future__ import annotations

import enum

import numpy as np

from study.measures import MEASURES, Measure
from study.statistics import Estimate, estimate


class OtherQuantity(enum.Enum):
    """A quantity that a table shows and that is not one of the four measures."""
    MULTIPLIER_VARIATION = "S"
    RATIO = "ratio"
    COST_SPREAD = "standard deviation of the episode cost"


# The number of decimals and the unit of every quantity that a table shows: (decimals, level unit, difference unit).
NUMBER_FORMAT: dict[Measure | OtherQuantity, tuple[int, str, str]] = {
    Measure.MEAN_RETURN: (2, "", ""), Measure.MEAN_COST: (2, "", ""), Measure.EXCESS_VIOLATION: (2, "", ""),
    Measure.CONSTRAINT_SATISFACTION_RATE: (1, r"\%", r"\,pp"),
    OtherQuantity.MULTIPLIER_VARIATION: (3, "", ""), OtherQuantity.RATIO: (2, "", ""), OtherQuantity.COST_SPREAD: (2, "", "")}
MEASURE_HEADS: dict[Measure, str] = {
    Measure.MEAN_RETURN: r"Mean return\\(goals)", Measure.MEAN_COST: r"Mean\\cost",
    Measure.CONSTRAINT_SATISFACTION_RATE: r"Constraint\\satisfaction rate", Measure.EXCESS_VIOLATION: r"Excess\\violation"}


def format_number(value: float, kind: Measure | OtherQuantity, signed: bool = False, unit: str | None = None) -> str:
    """A number in the format of ``kind``; a negative number gets the minus sign $-$, a signed positive one a plus."""
    decimals, level_unit, difference_unit = NUMBER_FORMAT[kind]
    suffix = (difference_unit if signed else level_unit) if unit is None else unit
    rounded = round(float(value), decimals) + 0.0  # + 0.0 turns -0.0 into 0.0
    text = f"{abs(rounded):.{decimals}f}{suffix}"
    if rounded < 0.0:
        return "$-$" + text
    return "+" + text if signed and rounded > 0.0 else text


def format_estimate(value: Estimate, kind: Measure | OtherQuantity, signed: bool = True) -> str:
    """An estimate with its 95% interval on a second line of the same cell. The only place of this format."""
    _, level_unit, difference_unit = NUMBER_FORMAT[kind]
    if signed and difference_unit:
        bounds = f"[{format_number(value.low, kind, unit='')}, {format_number(value.high, kind, unit='')}]{difference_unit}"
    else:
        bounds = f"[{format_number(value.low, kind, unit=level_unit)}, {format_number(value.high, kind, unit=level_unit)}]"
    return rf"\makecell{{{format_number(value.value, kind, signed)}\\{{}}{bounds}}}"


def format_level(per_run: np.ndarray, kind: Measure | OtherQuantity) -> str:
    """A level: the interquartile mean over runs with its 95% interval, without a sign."""
    return format_estimate(estimate(per_run), kind, signed=False)


def table_row(*entries: str) -> str:
    """One line of a tabular: the entries of its columns."""
    return " & ".join(entries) + r" \\"


def group_heading(text: str, columns: int) -> str:
    """A line in italics over all ``columns`` columns that names the group of rows below it."""
    return rf"\multicolumn{{{columns}}}{{@{{}}l}}{{\textit{{{text}}}}} \\"


def header(text: str) -> str:
    """A column heading; a line break in ``text`` becomes a line break in the cell."""
    return rf"\makecell{{{text}}}" if r"\\" in text else text


def tabular(columns: str, head: list[str], body: list[str]) -> str:
    """A booktabs tabular with the given column specification, heading lines and body lines."""
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *head, r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def contexts_label(text: str, contexts: np.ndarray) -> str:
    """``text`` followed by the number of contexts in the boolean map ``contexts``."""
    return f"{text} ({int(contexts.sum())} contexts)"


def measure_header() -> list[str]:
    """Column headings with the full names of the four measures, broken over two lines."""
    return [header(MEASURE_HEADS[measure]) for measure in MEASURES]
