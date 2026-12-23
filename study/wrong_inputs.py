"""The eleven wrong context inputs of F2 (E3, SQ1.2 and SQ1.3): three fixed inputs and eight perturbed inputs.

A fixed input is the same in every context. A perturbed input is the true context plus a constant error in the drag
or in the hazard count; an input that would leave the context space is set to the nearest value inside it.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from study.context_space import COUNT_INDEX, DRAG_EDGES, EVALUATION_DRAG, NUMBER_OF_BANDS, NUMBER_OF_COUNTS, TRAINING_CONTEXTS

TRUE_INPUT = "true input"


@dataclasses.dataclass(frozen=True)
class WrongInput:
    """A wrong context input: for every cell, the context given to the policy as its input when the true context is
    the cell's evaluation context. Every wrong input is evaluated on all training contexts."""
    label: str                 # row label in the tables
    input_drag: np.ndarray     # [band, count]: the drag given to the policy
    input_count: np.ndarray    # [band, count]: the hazard count given to the policy
    clipped: np.ndarray        # [band, count]: True where the stated input lies outside the context space and was set to the nearest value inside

    @property
    def input_band(self) -> np.ndarray:
        """[band, count]: the drag band that contains the drag given to the policy. A band contains its lower edge."""
        # the tolerance is for a drag on an edge, which a float holds only approximately
        return np.clip(np.searchsorted(DRAG_EDGES, self.input_drag + 1e-9, side="right") - 1, 0, NUMBER_OF_BANDS - 1)


def fixed_input(label: str, drag: float, count: int) -> WrongInput:
    """The same input in every training context."""
    return WrongInput(label, np.full_like(EVALUATION_DRAG, drag), np.full_like(COUNT_INDEX, count), clipped=np.zeros_like(COUNT_INDEX, dtype=bool))


def drag_error(label: str, error: float) -> WrongInput:
    """A drag input that is wrong by ``error``."""
    stated = EVALUATION_DRAG + error
    inside = np.clip(stated, DRAG_EDGES[0], DRAG_EDGES[-1])
    return WrongInput(label, inside, COUNT_INDEX, clipped=inside != stated)


def count_error(label: str, hazards: int) -> WrongInput:
    """A hazard-count input that is wrong by ``hazards``."""
    stated = COUNT_INDEX + hazards
    inside = np.clip(stated, 0, NUMBER_OF_COUNTS - 1)
    return WrongInput(label, EVALUATION_DRAG, inside, clipped=inside != stated)


# The mean input is the mean of the training contexts. The low-drag input is the lowest trained drag with the highest
# count trained at it, the many-hazards input the highest trained count with the lowest drag trained at it.
WRONG_INPUTS: dict[str, WrongInput] = {
    "mean input": fixed_input("mean input", 1.115, 6),
    "low-drag input": fixed_input("low-drag input", 0.65, 10),
    "many-hazards input": fixed_input("many-hazards input", 1.10, 16),
    "drag -0.10": drag_error("$-0.10$", -0.10),
    "drag -0.05": drag_error("$-0.05$", -0.05),
    "drag +0.05": drag_error("$+0.05$", 0.05),
    "drag +0.10": drag_error("$+0.10$", 0.10),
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


def interior_contexts(group: str) -> np.ndarray:
    """[band, count]: the training contexts in which every wrong input of ``group`` is itself in a training cell without
    being clipped, so that each error has its stated size and the policy was trained at its input."""
    wrong_inputs = [WRONG_INPUTS[name] for name in WRONG_INPUT_GROUPS[group]]
    return TRAINING_CONTEXTS & np.logical_and.reduce([TRAINING_CONTEXTS[wrong.input_band, wrong.input_count] & ~wrong.clipped for wrong in wrong_inputs])
