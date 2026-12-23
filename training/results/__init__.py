"""From the runs in W&B to the results of Chapter 5.

* :mod:`runs` — :class:`TrainedRun`: a finished training run with its evaluations and its training log.
* :mod:`collect` — :func:`collect_study`: the runs of T1 to T8 as one ``study.data.Study``, which
  every table and figure is computed from. A missing evaluation, case or run raises.
* :mod:`calibration` — the check of the rule for a violated context on the stored episode costs.

``python -m training.results --group <wandb_group> <figure_folder> <table_folder>`` writes the report.
"""

from training.results.calibration import CalibrationCheck, calibration_check
from training.results.collect import collect_study
from training.results.runs import TrainedRun, fetch_trained_runs

__all__ = ["CalibrationCheck", "TrainedRun", "calibration_check", "collect_study", "fetch_trained_runs"]
