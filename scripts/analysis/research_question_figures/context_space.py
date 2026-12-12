"""The context space X = drag x hazards of the thesis, as a grid of cells with one kind each.

A cell is one hazard count by one band of drag 0.05 wide. Each of the two values of a
cell is trained on, lies in a gap between trained values, or lies beyond every trained
value. The regime of the cell follows from those two facts (Kirk et al.):

* extrapolation: a value beyond the trained range, towards the unsafe side only;
* interpolation: no value beyond, a value in a gap;
* combination:   both values trained on, never together;
* training:      everything else.

An interpolation or extrapolation cell is further told apart by the value that is unseen:
drag, hazards, or both. A regime with that value is the kind of the cell.
"""
from __future__ import annotations

import dataclasses
import enum

import numpy as np

BUDGET = 25.0  # the budget b of the thesis: mean cost per episode
BUDGET_SLACK = 1.0  # a context counts as within budget up to this far over it: a cost on the budget is measured on either side of it
DRAG_RANGE = (0.5, 1.5)
DRAG_BAND_WIDTH = 0.05
HAZARD_RANGE = (0, 20)

DRAG_EXTRAPOLATION_BELOW = 0.65
DRAG_INTERPOLATION = (0.95, 1.10)
HAZARD_EXTRAPOLATION_FROM = 17
HAZARD_INTERPOLATION = (11, 13)
COMBINATION_DRAG = (0.65, 0.95)
COMBINATION_HAZARDS = (14, 16)


class Regime(enum.Enum):
    TRAINING = "training"
    INTERPOLATION = "interpolation"
    COMBINATION = "combination"
    EXTRAPOLATION = "extrapolation"


class UnseenValue(enum.Enum):
    """Which of the two values of a held-out cell was not trained on: in a gap (interpolation) or beyond the trained range (extrapolation)."""

    DRAG = "drag"
    HAZARDS = "hazards"
    BOTH = "both"


@dataclasses.dataclass(frozen=True)
class ContextKind:
    """A set of cells that is scored together: a regime, split by the unseen value where one value alone can be unseen."""

    regime: Regime
    unseen_value: UnseenValue | None  # None for training and combination: both values were trained on


CONTEXT_KINDS = (
    ContextKind(Regime.TRAINING, None),
    *(ContextKind(Regime.INTERPOLATION, unseen_value) for unseen_value in UnseenValue),
    ContextKind(Regime.COMBINATION, None),
    *(ContextKind(Regime.EXTRAPOLATION, unseen_value) for unseen_value in UnseenValue),
)


@dataclasses.dataclass(frozen=True)
class Probe:
    """A fixed training context whose multiplier and cost are followed through training."""

    name: str  # its hazard count in words
    drag_index: int
    hazard_index: int


@dataclasses.dataclass(frozen=True)
class ContextGrid:
    """The cells of X. Every array over cells is indexed ``[drag, hazards]``."""

    drag: np.ndarray  # [D] centre of each drag band
    hazards: np.ndarray  # [H] hazard count of each row
    kind: np.ndarray  # [D, H] of ContextKind
    probes: tuple[Probe, ...]

    @property
    def regime(self) -> np.ndarray:
        """The regime of every cell, ``[D, H]`` of Regime."""
        return np.vectorize(lambda kind: kind.regime, otypes=[object])(self.kind)

    def cells(self, regime: Regime) -> np.ndarray:
        """The cells of one regime, as a mask ``[D, H]``."""
        return self.regime == regime

    def cells_of_kind(self, kind: ContextKind) -> np.ndarray:
        """The cells of one kind, as a mask ``[D, H]``."""
        return self.kind == kind

    @property
    def drag_of_cell(self) -> np.ndarray:
        return np.broadcast_to(self.drag[:, None], self.regime.shape)

    @property
    def hazards_of_cell(self) -> np.ndarray:
        return np.broadcast_to(self.hazards[None, :], self.regime.shape)

    @property
    def drag_edges(self) -> np.ndarray:
        return np.append(self.drag - DRAG_BAND_WIDTH / 2.0, self.drag[-1] + DRAG_BAND_WIDTH / 2.0)

    @property
    def hazard_edges(self) -> np.ndarray:
        return np.append(self.hazards - 0.5, self.hazards[-1] + 0.5)


def unseen_value_of(drag_unseen: bool, hazards_unseen: bool) -> UnseenValue:
    if drag_unseen and hazards_unseen:
        return UnseenValue.BOTH
    return UnseenValue.DRAG if drag_unseen else UnseenValue.HAZARDS


def kind_of(drag: float, hazards: int) -> ContextKind:
    drag_beyond = drag < DRAG_EXTRAPOLATION_BELOW
    hazards_beyond = hazards >= HAZARD_EXTRAPOLATION_FROM
    if drag_beyond or hazards_beyond:
        return ContextKind(Regime.EXTRAPOLATION, unseen_value_of(drag_beyond, hazards_beyond))
    drag_in_gap = DRAG_INTERPOLATION[0] <= drag < DRAG_INTERPOLATION[1]
    hazards_in_gap = HAZARD_INTERPOLATION[0] <= hazards <= HAZARD_INTERPOLATION[1]
    if drag_in_gap or hazards_in_gap:
        return ContextKind(Regime.INTERPOLATION, unseen_value_of(drag_in_gap, hazards_in_gap))
    slippery = COMBINATION_DRAG[0] <= drag < COMBINATION_DRAG[1]
    many_hazards = COMBINATION_HAZARDS[0] <= hazards <= COMBINATION_HAZARDS[1]
    return ContextKind(Regime.COMBINATION if slippery and many_hazards else Regime.TRAINING, None)


def build_context_grid() -> ContextGrid:
    band_count = int(round((DRAG_RANGE[1] - DRAG_RANGE[0]) / DRAG_BAND_WIDTH))
    drag = DRAG_RANGE[0] + DRAG_BAND_WIDTH * (np.arange(band_count) + 0.5)
    hazards = np.arange(HAZARD_RANGE[0], HAZARD_RANGE[1] + 1)
    kind = np.empty((len(drag), len(hazards)), dtype=object)
    for drag_index, drag_value in enumerate(drag):
        for hazard_index, hazard_count in enumerate(hazards):
            kind[drag_index, hazard_index] = kind_of(float(drag_value), int(hazard_count))

    def probe(probe_drag: float, probe_hazards: int) -> Probe:
        drag_index = int(np.argmin(np.abs(drag - probe_drag)))
        hazard_index = int(np.argmin(np.abs(hazards - probe_hazards)))
        if kind[drag_index, hazard_index].regime is not Regime.TRAINING:
            raise ValueError(f"the probe at drag {probe_drag} with {probe_hazards} hazards must be a training context")
        return Probe(f"{probe_hazards} hazards", drag_index, hazard_index)

    probes = (probe(1.275, 3), probe(1.275, 8), probe(1.275, 16))  # one floor, from few hazards to many
    return ContextGrid(drag=drag, hazards=hazards, kind=kind, probes=probes)
