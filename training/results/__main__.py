"""Write every table and figure of Chapter 5 from the runs of a W&B group.

    .venv/bin/python -m training.results --group <wandb_group> [--trial] <figure_folder> <table_folder>

The group holds the runs of T1 to T8, evaluated by ``training.stored_policies``. The figures and
tables are those of the mock-ups (``python -m study``), from the same code; the secondary tables of
Appendix C and ``conclusions.txt`` go to the table folder too.

``--trial`` takes one run of each configuration instead of twelve, to try the chain from training to
tables (docs/PLAN.md, phase 4). Everything it writes says that it is no result: with one run every
interval has no width, so every difference looks clear.
"""
from __future__ import annotations

import argparse
import dataclasses
import pathlib

import matplotlib

from study.advice import SatisfactionReferences
from study.configurations import RUNS
from study.report import Provenance, write_report, write_tables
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
    parser.add_argument("--trial", action="store_true", help="one run per configuration; marks everything as no result")
    arguments = parser.parse_args()
    provenance, runs_per_configuration = (Provenance.TRIAL, 1) if arguments.trial else (Provenance.RESULTS, RUNS)
    matplotlib.use("Agg")
    runs = fetch_trained_runs(arguments.entity, arguments.project, arguments.group, RESULT_EVALUATIONS, CACHE)
    study = collect_study(runs, runs_per_configuration)
    checks = {name: calibration_check([outcomes for run in runs for outcomes in run.of_evaluation(name)]) for name in RESULT_EVALUATIONS}
    references = SatisfactionReferences(**{field.name: checks[field.name].satisfaction_reference for field in dataclasses.fields(SatisfactionReferences)})
    write_report(study, references, arguments.figure_folder, arguments.table_folder, provenance)
    write_tables({name: write(study) for name, write in SECONDARY_TABLES.items()}, arguments.table_folder, provenance)
    lines = [*([provenance.value] if arguments.trial else []), constraint_conclusions(study, references.true_input), ""]
    for name, check in checks.items():
        lines.append(f"calibration of {name} (n = {check.episodes}): flags {check.flag_rate:.1%} of {check.cases} cases, "
              f"{check.active_flag_rate:.1%} of the {check.active_cases} with a cost near the threshold; reference {check.satisfaction_reference:.1f}%")
    (arguments.table_folder / CONCLUSIONS).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
