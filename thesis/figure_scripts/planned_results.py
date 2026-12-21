"""Planned figures and tables of the empirical analysis, computed from SYNTHETIC data.

Every figure and every table of Chapter 5 that will show a result is produced here from invented numbers, so that
the presentation of each analysis is fixed before any experiment runs. Nothing this script writes is a result: all
data come from ``study.synthetic.synthetic_study``. Every measure, estimate, figure and table is computed from that
``Study`` by the package ``study`` at the root of the repository; this script runs it.

Usage, from the thesis folder:  python figure_scripts/planned_results.py figures/planned tables/planned
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # the root of the repository, where the package ``study`` lives

from study.__main__ import main  # noqa: E402

if __name__ == "__main__":
    main()
