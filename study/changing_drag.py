"""The evaluation with changing drag (E4, RQ4): 25 contexts, each with four sizes of the random walk of the drag."""
from __future__ import annotations

import dataclasses

import numpy as np

from study.context_space import DRAG_EDGES, FEW_HAZARDS, HIGH_DRAG_BANDS, LOW_DRAG_BANDS, MANY_HAZARDS


@dataclasses.dataclass(frozen=True)
class ChangingDragContext:
    """A context of the evaluation with changing drag: the drag at the start of the episode and the hazard count."""
    starting_drag: float
    hazard_count: int

    @property
    def drag_range(self) -> tuple[float, float]:
        """The trained drag range that contains the starting drag. The walk is reflected at its ends."""
        ranges = [(float(DRAG_EDGES[bands.start]), float(DRAG_EDGES[bands.stop])) for bands in (LOW_DRAG_BANDS, HIGH_DRAG_BANDS)]
        (containing,) = [(low, high) for low, high in ranges if low <= self.starting_drag <= high]
        return containing


# The size of the walk: the standard deviation that the drag has at the end of the episode around its starting value,
# before the reflection at the edges of the trained drag range. 0 is a constant drag.
RANDOM_WALK_SIZES = (0.0, 0.05, 0.10, 0.15)
# The centre of each trained drag range with every hazard count trained there.
CHANGING_DRAG_CONTEXTS: tuple[ChangingDragContext, ...] = (
    *(ChangingDragContext(0.80, count) for count in FEW_HAZARDS),
    *(ChangingDragContext(1.30, count) for count in (*FEW_HAZARDS, *MANY_HAZARDS)),
)
ALL_CHANGING_DRAG_CONTEXTS = np.ones(len(CHANGING_DRAG_CONTEXTS), dtype=bool)
