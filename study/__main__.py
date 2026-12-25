"""The report of the synthetic study, marked as mock-up.

Usage:  python -m study <figure_folder> <table_folder>
"""
from __future__ import annotations

import argparse
import pathlib

import matplotlib

from study.advice import NOMINAL_REFERENCES
from study.report import Provenance, write_report
from study.synthetic import synthetic_study


def main() -> None:
    """Write the report of the synthetic study into the two folders named on the command line."""
    parser = argparse.ArgumentParser(prog="python -m study",
                                     description="Write every figure and table of Chapter 5 from synthetic data, marked as mock-up.")
    parser.add_argument("figure_folder", type=pathlib.Path, help="the folder that receives one PDF per figure")
    parser.add_argument("table_folder", type=pathlib.Path, help="the folder that receives one .tex file per table")
    arguments = parser.parse_args()
    matplotlib.use("Agg")
    write_report(synthetic_study(), NOMINAL_REFERENCES, arguments.figure_folder, arguments.table_folder, Provenance.MOCK_UP)


if __name__ == "__main__":
    main()
