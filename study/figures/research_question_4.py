"""The figure of RQ4: F2 and F3 under a drag that performs a random walk within the episode."""
from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from study.changing_drag import RANDOM_WALK_SIZES
from study.configurations import FORMULATIONS, Formulation, TrainingDistribution
from study.data import Study
from study.figures.style import (DISTRIBUTION_COLOUR, FORMULATION_MARKER, FORMULATION_OFFSET, MEASURE_TITLES, formulation_handles, interval, new_figure,
                                 start_at_zero)
from study.measures import MEASURES, Measure
from study.quantities import changing_drag_measures
from study.statistics import estimate


def draw_rq4_changing_drag(study: Study) -> Figure:
    """Figure (RQ4): the four measures of F2 and F3 against the size of the random walk of the drag."""
    figure = new_figure(3.9)
    axes = figure.subplots(2, 2, sharex=True).ravel()
    grey = DISTRIBUTION_COLOUR[TrainingDistribution.UNIFORM]
    positions = np.arange(len(RANDOM_WALK_SIZES))
    for axis, measure in zip(axes, MEASURES):
        for formulation in FORMULATIONS:
            estimates = [estimate(changing_drag_measures(study, formulation)[measure][:, spread]) for spread in positions]
            shifted = positions + FORMULATION_OFFSET[formulation] / 2.0
            axis.plot(shifted, [value.value for value in estimates], color=grey, linewidth=0.8,
                      linestyle="solid" if formulation is Formulation.F2 else (0, (4, 2)))
            for position, value in zip(shifted, estimates):
                interval(axis, value, position, grey, FORMULATION_MARKER[formulation], filled=formulation is Formulation.F2, size=4.6)
        axis.set_xticks(positions, ["0" if spread == 0.0 else f"{spread:.2f}" for spread in RANDOM_WALK_SIZES])
        axis.set_xlim(-0.5, len(RANDOM_WALK_SIZES) - 0.5)
        axis.set_title(MEASURE_TITLES[measure].replace("\n", " "), fontsize=8)
        axis.grid(axis="y")
        axis.margins(y=0.2)
    satisfaction = axes[MEASURES.index(Measure.CONSTRAINT_SATISFACTION_RATE)]
    satisfaction.set_ylim(satisfaction.get_ylim()[0], 100.5)
    start_at_zero(axes[MEASURES.index(Measure.EXCESS_VIOLATION)], 0.2)
    figure.supxlabel("size σ of the random walk", fontsize=9)
    figure.legend(handles=formulation_handles(), loc="outside upper center", ncols=2, handlelength=1.0, columnspacing=1.6)
    return figure
