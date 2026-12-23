"""The report of a study: every figure of Chapter 5 as a PDF and every table as the LaTeX source of a tabular."""
from __future__ import annotations

import pathlib

import matplotlib.pyplot as plt

from study.advice import SatisfactionReferences
from study.data import Study
from study.figures import FIGURES, FIGURES_OF_THE_DESIGN
from study.figures.style import apply_style, mark_as_mock_up
from study.tables import TABLES
from study.tables.advice import ADVICE_TABLES


def write_report(study: Study, references: SatisfactionReferences, figure_folder: pathlib.Path, table_folder: pathlib.Path, mock_up: bool) -> None:
    """Write every figure of the study to ``figure_folder`` (<name>.pdf) and every table, with the two
    advice tables, to ``table_folder`` (<name>.tex). ``references`` decide which formulation respects the constraints in
    the advice tables.
    With ``mock_up``, every figure that shows data of the study carries the note that the data are synthetic."""
    apply_style()
    figure_folder.mkdir(parents=True, exist_ok=True)
    table_folder.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        figure = draw(study)
        if mock_up and name not in FIGURES_OF_THE_DESIGN:
            mark_as_mock_up(figure)
        figure.savefig(figure_folder / f"{name}.pdf")
        plt.close(figure)
    for name, write in TABLES.items():
        (table_folder / f"{name}.tex").write_text(write(study))
    for name, write_advice in ADVICE_TABLES.items():
        (table_folder / f"{name}.tex").write_text(write_advice(study, references))
    print(f"figures written to {figure_folder}, tables written to {table_folder}")
