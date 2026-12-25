"""The report of a study: every figure of Chapter 5 as a PDF and every table as the LaTeX source of a tabular."""
from __future__ import annotations

import enum
import pathlib
from typing import Mapping

import matplotlib.pyplot as plt

from study.advice import SatisfactionReferences
from study.data import Study
from study.figures import FIGURES, FIGURES_OF_THE_DESIGN
from study.figures.style import apply_style, mark_as_no_result
from study.tables import TABLES
from study.tables.advice import ADVICE_TABLES


class Provenance(enum.Enum):
    """What the data of a report are. The value is the note that every figure with data carries, empty for results."""
    RESULTS = ""
    MOCK_UP = "Mock-up from synthetic data. Not a result."
    TRIAL = "Trial with one run per configuration. Not a result."


def write_report(study: Study, references: SatisfactionReferences, figure_folder: pathlib.Path, table_folder: pathlib.Path, provenance: Provenance) -> None:
    """Write every figure of the study to ``figure_folder`` (<name>.pdf) and every table, with the two
    advice tables, to ``table_folder`` (<name>.tex). ``references`` decide which formulation respects the constraints in
    the advice tables. What is no result says so: ``provenance``."""
    apply_style()
    figure_folder.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        figure = draw(study)
        if provenance is not Provenance.RESULTS and name not in FIGURES_OF_THE_DESIGN:
            mark_as_no_result(figure, provenance.value)
        figure.savefig(figure_folder / f"{name}.pdf")
        plt.close(figure)
    write_tables({name: write(study) for name, write in TABLES.items()}, table_folder, provenance)
    write_tables({name: write(study, references) for name, write in ADVICE_TABLES.items()}, table_folder, provenance)
    print(f"figures written to {figure_folder}, tables written to {table_folder}")


def write_tables(tables: Mapping[str, str], folder: pathlib.Path, provenance: Provenance) -> None:
    """Write each table to <name>.tex. A table of a trial has the note above it; the captions of the
    thesis say it for a mock-up."""
    folder.mkdir(parents=True, exist_ok=True)
    note = rf"{{\footnotesize\itshape {provenance.value}\par}}" + "\n" if provenance is Provenance.TRIAL else ""
    for name, table in tables.items():
        (folder / f"{name}.tex").write_text(note + table)
