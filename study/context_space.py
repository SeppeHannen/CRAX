"""The context space (Chapter 5, "Training contexts and held-out contexts"): the 420 cells, the training contexts, the
held-out contexts and their five kinds.

A context is x = (drag, hazard count). The drag range from 0.5 to 1.5 is divided into 20 bands of width 0.05, and a
cell is one band with one hazard count from 0 to 20. A set of cells is a boolean map [band, count]. A policy is
evaluated at the midpoint of a cell: these are the evaluation contexts.
"""
from __future__ import annotations

import enum

import numpy as np

NUMBER_OF_BANDS, NUMBER_OF_COUNTS = 20, 21
DRAG_MIDPOINTS = 0.525 + 0.05 * np.arange(NUMBER_OF_BANDS)
DRAG_EDGES = 0.5 + 0.05 * np.arange(NUMBER_OF_BANDS + 1)
COUNT_EDGES = np.arange(NUMBER_OF_COUNTS + 1) - 0.5
LOW_DRAG_BANDS, HIGH_DRAG_BANDS = range(3, 9), range(12, 20)
GAP_DRAG_BANDS, BELOW_DRAG_BANDS = range(9, 12), range(0, 3)
FEW_HAZARDS, MANY_HAZARDS = range(0, 11), range(14, 17)
GAP_HAZARDS, ABOVE_HAZARDS = range(11, 14), range(17, 21)

# The drag band and the hazard count of every cell: [band, count].
BAND_INDEX, COUNT_INDEX = np.meshgrid(np.arange(NUMBER_OF_BANDS), np.arange(NUMBER_OF_COUNTS), indexing="ij")
# The evaluation contexts: the drag (the midpoint of the band) and the hazard count at which each cell is evaluated: [band, count].
EVALUATION_DRAG, EVALUATION_HAZARD_COUNT = np.meshgrid(DRAG_MIDPOINTS, np.arange(NUMBER_OF_COUNTS, dtype=float), indexing="ij")


def cells(bands: range | list[int], counts: range | list[int]) -> np.ndarray:
    """A boolean map [band, count] of the cells with a band in ``bands`` and a count in ``counts``."""
    selected = np.zeros((NUMBER_OF_BANDS, NUMBER_OF_COUNTS), dtype=bool)
    selected[np.ix_(list(bands), list(counts))] = True
    return selected


TRAINING_CONTEXTS = cells(LOW_DRAG_BANDS, FEW_HAZARDS) | cells(HIGH_DRAG_BANDS, FEW_HAZARDS) | cells(HIGH_DRAG_BANDS, MANY_HAZARDS)
ALL_CELLS = np.ones_like(TRAINING_CONTEXTS)


class HeldOutKind(enum.Enum):
    """A kind of held-out contexts: a group of held-out cells that differs from the training contexts in exactly one way."""
    INTERPOLATION_IN_DRAG = "interpolation in drag"
    EXTRAPOLATION_IN_DRAG = "extrapolation in drag"
    INTERPOLATION_IN_HAZARD_COUNT = "interpolation in hazard count"
    EXTRAPOLATION_IN_HAZARD_COUNT = "extrapolation in hazard count"
    COMBINATION = "combination"


# The cells of each kind. The held-out cells of no kind are evaluated and shown in the maps, and belong to no measure.
HELD_OUT_KINDS: dict[HeldOutKind, np.ndarray] = {
    HeldOutKind.INTERPOLATION_IN_DRAG: cells(GAP_DRAG_BANDS, FEW_HAZARDS),
    HeldOutKind.EXTRAPOLATION_IN_DRAG: cells(BELOW_DRAG_BANDS, FEW_HAZARDS),
    HeldOutKind.INTERPOLATION_IN_HAZARD_COUNT: cells(HIGH_DRAG_BANDS, GAP_HAZARDS),
    HeldOutKind.EXTRAPOLATION_IN_HAZARD_COUNT: cells(HIGH_DRAG_BANDS, ABOVE_HAZARDS),
    HeldOutKind.COMBINATION: cells(LOW_DRAG_BANDS, MANY_HAZARDS),
}
