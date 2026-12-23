"""The figure of the context space: the training cells, the five kinds of held-out cells and the other held-out cells."""
from __future__ import annotations

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from study.context_space import COUNT_EDGES, DRAG_EDGES, HELD_OUT_KINDS, NUMBER_OF_BANDS, NUMBER_OF_COUNTS, TRAINING_CONTEXTS
from study.figures.style import INK, MUTED, TEXT_WIDTH, new_figure, outline


def draw_context_space() -> Figure:
    """Figure: the training cells, the five kinds of held-out cells and the other held-out cells."""
    figure = new_figure(3.4, 0.8 * TEXT_WIDTH)
    axis = figure.add_subplot()
    axis.pcolormesh(DRAG_EDGES, COUNT_EDGES, np.zeros((NUMBER_OF_COUNTS, NUMBER_OF_BANDS)), cmap=ListedColormap(["white"]), edgecolors="#d9d9d9", linewidth=0.3)

    def fill(selected: np.ndarray, colour: str, edge: str) -> None:
        axis.pcolormesh(DRAG_EDGES, COUNT_EDGES, np.ma.masked_where(~selected, np.ones(selected.shape)).T, cmap=ListedColormap([colour]), edgecolors=edge, linewidth=0.3)

    fill(TRAINING_CONTEXTS, "#4d4d4d", "#6e6e6e")
    for selected, colour in zip(HELD_OUT_KINDS.values(), ["#c9dcf2", "#f2d3c4", "#d5ead9", "#efe3b6", "#dccfe9"]):
        fill(selected, colour, "#ffffff")
        outline(axis, selected, 0.6)
    outline(axis, TRAINING_CONTEXTS, 1.1)
    labels = (("training", 0.80, 5.0, 0, "white", "#4d4d4d"), ("training", 1.375, 5.5, 0, "white", "#4d4d4d"), ("training", 1.375, 15.0, 0, "white", "#4d4d4d"),
              ("interpolation in drag", 1.025, 5.0, 90, INK, "#c9dcf2"), ("extrapolation in drag", 0.575, 5.0, 90, INK, "#f2d3c4"),
              ("interpolation\nin hazard count", 1.30, 12.0, 0, INK, "#d5ead9"), ("extrapolation\nin hazard count", 1.30, 18.5, 0, INK, "#efe3b6"),
              ("combination", 0.80, 15.0, 0, INK, "#dccfe9"), ("other held-out\ncells", 0.80, 18.5, 0, MUTED, "white"))
    for text, drag, count, rotation, colour, background in labels:  # the background hides the cell borders behind the text
        axis.text(drag, count, text, rotation=rotation, color=colour, ha="center", va="center", linespacing=0.95,
                  bbox=dict(facecolor=background, edgecolor="none", pad=1.2))
    axis.set_xlim(0.5, 1.5)
    axis.set_ylim(-0.5, 20.5)
    axis.set_xticks([0.5, 0.65, 0.95, 1.1, 1.5], ["0.5", "0.65", "0.95", "1.1", "1.5"])
    axis.set_yticks([0, 10, 14, 16, 20])
    axis.set_xlabel("drag")
    axis.set_ylabel("hazard count")
    for spine in axis.spines.values():
        spine.set_visible(True)
    return figure
