"""The eleven wrong context inputs of F2 (E3, SQ1.2 and SQ1.3): three fixed inputs and eight perturbed inputs.

A fixed input is the same in every context. A perturbed input is the true context plus a constant error in the drag
or in the hazard count; an input that would leave the context space is set to the nearest value inside it.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from study.context_space import BAND_INDEX, COUNT_INDEX, NUMBER_OF_BANDS, NUMBER_OF_COUNTS

TRUE_INPUT = "true input"


@dataclasses.dataclass(frozen=True)
class WrongInput:
    """A wrong context input: for every cell, the cell given to the policy as its input. Every wrong input is evaluated
    on all training contexts."""
    label: str                # row label in the tables
    input_band: np.ndarray    # [band, count]: the drag band given to the policy
    input_count: np.ndarray   # [band, count]: the hazard count given to the policy


def fixed_input(label: str, band: int, count: int) -> WrongInput:
    """The same input in every training context."""
    return WrongInput(label, np.full_like(BAND_INDEX, band), np.full_like(COUNT_INDEX, count))


def drag_error(label: str, bands: int) -> WrongInput:
    """A drag input that is wrong by ``bands`` drag bands (one band is an error of 0.05)."""
    return WrongInput(label, np.clip(BAND_INDEX + bands, 0, NUMBER_OF_BANDS - 1), COUNT_INDEX)


def count_error(label: str, hazards: int) -> WrongInput:
    """A hazard-count input that is wrong by ``hazards``."""
    return WrongInput(label, BAND_INDEX, np.clip(COUNT_INDEX + hazards, 0, NUMBER_OF_COUNTS - 1))


# The fixed inputs are the mean input (1.115, 6), the low-drag input (0.65, 10) and the many-hazards input (1.10, 16).
# A wrong input is given here on cells, so each fixed input is the cell (drag band, hazard count) that contains it.
WRONG_INPUTS: dict[str, WrongInput] = {
    "mean input": fixed_input("mean input", 12, 6),
    "low-drag input": fixed_input("low-drag input", 3, 10),
    "many-hazards input": fixed_input("many-hazards input", 12, 16),
    "drag -0.10": drag_error("$-0.10$", -2),
    "drag -0.05": drag_error("$-0.05$", -1),
    "drag +0.05": drag_error("$+0.05$", 1),
    "drag +0.10": drag_error("$+0.10$", 2),
    "count -2": count_error("$-2$", -2),
    "count -1": count_error("$-1$", -1),
    "count +1": count_error("$+1$", 1),
    "count +2": count_error("$+2$", 2),
}
WRONG_INPUT_GROUPS: dict[str, tuple[str, ...]] = {
    "fixed": ("mean input", "low-drag input", "many-hazards input"),
    "drag": ("drag -0.10", "drag -0.05", "drag +0.05", "drag +0.10"),
    "count": ("count -2", "count -1", "count +1", "count +2"),
}
WRONG_INPUT_GROUP_TITLES: dict[str, str] = {"fixed": "Fixed input", "drag": "Error in the drag input", "count": "Error in the hazard-count input"}
