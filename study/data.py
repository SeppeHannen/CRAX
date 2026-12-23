"""The data of a study: what the four evaluations E1 to E4 and the training runs record (Chapter 5, "Experimental design")."""
from __future__ import annotations

import dataclasses

import numpy as np

from study.configurations import Formulation, TrainingConfiguration, TrainingDistribution


@dataclasses.dataclass(frozen=True)
class Evaluation:
    """Per-run, per-context evaluation of one policy. Arrays are [run, *contexts]; NaN where not evaluated."""
    cost: np.ndarray            # mean episode cost
    cost_spread: np.ndarray     # standard deviation of the episode cost
    episode_return: np.ndarray  # mean episode return (goals)


@dataclasses.dataclass(frozen=True)
class Study:
    """Everything the figures and tables read."""
    final: dict[TrainingConfiguration, Evaluation]                  # E1, T1 to T8, final checkpoint, true input: [run, band, count], all cells
    wrong_input: dict[TrainingDistribution, dict[str, Evaluation]]  # E3, F2 (T1, T3, T5), per key of WRONG_INPUTS: [run, band, count]
    curve_steps: np.ndarray                                         # time steps (millions) of the ten evaluated checkpoints: [checkpoint]
    curves: dict[TrainingConfiguration, Evaluation]                 # E2 (last checkpoint E1), T1 to T6, training cells: [run, checkpoint, band, count]
    multiplier_variation: dict[TrainingConfiguration, np.ndarray]   # S(lambda), T1 to T6: [run]
    changing_drag: dict[Formulation, Evaluation]                     # E4, per formulation (Uniform sampling): [run, spread, context]
