"""Setup figure: how the context space is split into the training set and the three kinds of held-out contexts."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Patch

from scripts.analysis.research_question_figures import style
from scripts.analysis.research_question_figures.context_space import ContextGrid, Regime

REGIME_FILL = {Regime.TRAINING: "#ffffff", Regime.INTERPOLATION: "#dfe3e8", Regime.COMBINATION: "#9ba6b5", Regime.EXTRAPOLATION: "#56616f"}
NAME_PLACES = {  # where each regime is named on the map: (drag, hazards)
    Regime.TRAINING: ((0.8, 5.0), (1.3, 5.0), (1.3, 15.0)),
    Regime.INTERPOLATION: ((1.3, 12.0),),
    Regime.COMBINATION: ((0.8, 15.0),),
    Regime.EXTRAPOLATION: ((1.0, 18.6),),
}
REGIME_WORDS = {
    Regime.TRAINING: "sampled in training",
    Regime.INTERPOLATION: "a value between trained values",
    Regime.COMBINATION: "both values trained, never together",
    Regime.EXTRAPOLATION: "a value beyond every trained value",
}


def draw(grid: ContextGrid) -> None:
    figure, axis = plt.subplots(figsize=(style.TEXT_WIDTH * 0.78, 2.5))
    order = list(Regime)
    regime_index = np.vectorize(order.index)(grid.regime)  # [D, H]
    axis.pcolormesh(grid.drag_edges, grid.hazard_edges, regime_index.T, cmap=ListedColormap([REGIME_FILL[regime] for regime in order]),
                    norm=Normalize(0, len(order) - 1), rasterized=True)
    axis.set_xlim(grid.drag_edges[0], grid.drag_edges[-1])
    axis.set_ylim(grid.hazard_edges[0], grid.hazard_edges[-1])
    axis.set_xticks([0.5, 0.75, 1.0, 1.25, 1.5], ["0.5", "0.75", "1", "1.25", "1.5"])
    axis.set_yticks([0, 5, 10, 15, 20])
    axis.set_xlabel(f"{style.DRAG_LABEL}   (← more slippery)")
    axis.set_ylabel("number of hazards $h$")
    for spine in axis.spines.values():
        spine.set_visible(True)
    for regime, places in NAME_PLACES.items():
        for drag, hazards in places:
            axis.text(drag, hazards, regime.value, ha="center", va="center", fontsize=6.5, color="#ffffff" if regime is Regime.EXTRAPOLATION else style.INK)
    handles = [Patch(facecolor=REGIME_FILL[regime], edgecolor=style.AXIS, linewidth=0.6,
                     label=f"{regime.value} ({grid.cells(regime).mean():.0%} of cells)\n{REGIME_WORDS[regime]}") for regime in order]
    figure.legend(handles=handles, loc="outside right center", fontsize=6.5, labelspacing=1.0, handlelength=1.4)
    style.save(figure, "context_space")
