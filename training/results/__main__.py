"""Write every table and figure of Chapter 5 from the runs of a W&B group.

    .venv/bin/python -m training.results --group <wandb_group> <figure_folder> <table_folder>

The group holds the runs of T1 to T8, evaluated by ``training.stored_policies``. The figures and
tables are those of the mock-ups (``python -m study``), from the same code; the secondary tables of
Appendix C and ``conclusions.txt`` go to the table folder too.
"""
from __future__ import annotations

import argparse
import dataclasses
import pathlib

import matplotlib

from study.advice import SatisfactionReferences
from study.report import write_report
from study.tables.secondary import SECONDARY_TABLES
from training.config import WANDB_ENTITY, WANDB_PROJECT
from training.results.calibration import calibration_check
from training.results.collect import collect_study
from training.results.conclusions import constraint_conclusions
from training.results.runs import fetch_trained_runs
from training.stored_policies.evaluations import RESULT_EVALUATIONS

CACHE = pathlib.Path("runs/results")
CONCLUSIONS = "conclusions.txt"  # whether each configuration respects the constraints, and the calibration check


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", required=True, help="W&B group with the evaluated runs of T1 to T8")
    parser.add_argument("--entity", default=WANDB_ENTITY)
    parser.add_argument("--project", default=WANDB_PROJECT)
    parser.add_argument("figure_folder", type=pathlib.Path, help="the folder that receives one PDF per figure")
    parser.add_argument("table_folder", type=pathlib.Path, help="the folder that receives one .tex file per table")
    arguments = parser.parse_args()
    matplotlib.use("Agg")
    runs = fetch_trained_runs(arguments.entity, arguments.project, arguments.group, RESULT_EVALUATIONS, CACHE)
    study = collect_study(runs)
    checks = {name: calibration_check([outcomes for run in runs for outcomes in run.of_evaluation(name)]) for name in RESULT_EVALUATIONS}
    references = SatisfactionReferences(**{field.name: checks[field.name].satisfaction_reference for field in dataclasses.fields(SatisfactionReferences)})
    write_report(study, references, arguments.figure_folder, arguments.table_folder, mock_up=False)
    for name, write in SECONDARY_TABLES.items():
        (arguments.table_folder / f"{name}.tex").write_text(write(study))
    lines = [constraint_conclusions(study, references.true_input), ""]
    for name, check in checks.items():
        lines.append(f"calibration of {name} (n = {check.episodes}): flags {check.flag_rate:.1%} of {check.cases} cases, "
              f"{check.active_flag_rate:.1%} of the {check.active_cases} with a cost near the threshold; reference {check.satisfaction_reference:.1f}%")
    (arguments.table_folder / CONCLUSIONS).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
