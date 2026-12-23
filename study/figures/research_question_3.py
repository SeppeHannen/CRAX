"""The figures of RQ3: the two formulations (SQ3.1), the curricula (SQ3.2) and their interaction (SQ3.3) on each kind
of held-out contexts."""
from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from study.configurations import (CONFIGURATIONS_ON_TRAINING_CONTEXTS, CURRICULA, FORMULATIONS, TRAINING_DISTRIBUTIONS, Formulation, TrainingDistribution,
                                  configuration_of, reference_policy)
from study.context_space import ALL_CELLS, HELD_OUT_KINDS, TRAINING_CONTEXTS, HeldOutKind
from study.data import Study
from study.figures.style import (COST_NORM, COST_SCALE, DISTRIBUTION_COLOUR, FORMULATION_MARKER, INK, colour_bar, context_map, distribution_handles,
                                 formulation_handles, interval, new_figure, outline, start_at_zero)
from study.measures import COST_THRESHOLD, Measure, measures
from study.quantities import change_of_formulation_difference, curriculum_difference
from study.statistics import estimate, interquartile_mean

KIND_TICK_LABELS: dict[HeldOutKind, str] = {
    HeldOutKind.INTERPOLATION_IN_DRAG: "interpolation\nin drag",
    HeldOutKind.EXTRAPOLATION_IN_DRAG: "extrapolation\nin drag",
    HeldOutKind.INTERPOLATION_IN_HAZARD_COUNT: "interpolation\nin hazard count",
    HeldOutKind.EXTRAPOLATION_IN_HAZARD_COUNT: "extrapolation\nin hazard count",
    HeldOutKind.COMBINATION: "combination",
}
KIND_OFFSETS = np.linspace(-0.33, 0.33, 6)  # the six configurations at each kind: F2 on the left, F3 on the right
RQ3_PANELS: tuple[tuple[str, Measure], ...] = (("excess violation", Measure.EXCESS_VIOLATION), ("return (goals)", Measure.MEAN_RETURN))


def kind_axes(figure: Figure, grid: GridSpec, rows: int) -> list[Axes]:
    """One full-width panel per row with the five kinds of held-out contexts across; kind i is at position i."""
    kind_names = [KIND_TICK_LABELS[kind] for kind in HELD_OUT_KINDS]
    axes = []
    for row in range(rows):
        axis = figure.add_subplot(grid[row, :])
        axis.set_xlim(-0.6, len(kind_names) - 0.4)
        axis.set_xticks(range(len(kind_names)), kind_names if row == rows - 1 else [""] * len(kind_names))
        axis.grid(axis="y")
        axes.append(axis)
    return axes


def draw_rq3_generalization(study: Study) -> Figure:
    """Figure (SQ3.1): excess violation and return per kind of held-out contexts for the six configurations, with the
    reference policy of each formulation as a line behind the markers of that formulation; cost maps over all contexts."""
    figure = new_figure(5.6)
    grid = figure.add_gridspec(3, 5, height_ratios=[1.0, 1.0, 1.3], width_ratios=[1.0, 1.0, 1.0, 1.0, 0.07])
    half = {Formulation.F2: (-0.42, 0.0), Formulation.F3: (0.0, 0.42)}
    for axis, (label, measure) in zip(kind_axes(figure, grid, 2), RQ3_PANELS):
        for position, selected in enumerate(HELD_OUT_KINDS.values()):
            for formulation, (left, right) in half.items():
                level = estimate(measures(study.final[reference_policy(formulation)], selected)[measure]).value
                axis.plot([position + left, position + right], [level] * 2, color=INK, linewidth=1.2, zorder=1)
            for offset, configuration in zip(KIND_OFFSETS, CONFIGURATIONS_ON_TRAINING_CONTEXTS):
                interval(axis, estimate(measures(study.final[configuration], selected)[measure]), position + offset,
                         DISTRIBUTION_COLOUR[configuration.training_distribution], FORMULATION_MARKER[configuration.formulation],
                         filled=configuration.formulation is Formulation.F2, size=4.2)
        axis.set_ylabel(label)
        if measure is Measure.EXCESS_VIOLATION:
            start_at_zero(axis)
        else:
            axis.margins(y=0.15)
    maps = [*((formulation.value, study.final[configuration_of(formulation, TrainingDistribution.UNIFORM)].cost) for formulation in FORMULATIONS),
            *((f"{formulation.value} reference", study.final[reference_policy(formulation)].cost) for formulation in FORMULATIONS)]
    for column, (title, cost) in enumerate(maps):
        axis = figure.add_subplot(grid[2, column])
        context_map(axis, interquartile_mean(cost, axis=0), ALL_CELLS, COST_SCALE, COST_NORM)
        outline(axis, TRAINING_CONTEXTS, 0.8)
        axis.set_title(title)
        axis.set_xlabel("drag")
        if column == 0:
            axis.set_ylabel("hazard count")
        else:
            axis.set_yticklabels([])
    colour_bar(figure, figure.add_subplot(grid[2, 4]), COST_SCALE, COST_NORM, "cost per episode", [0.0, COST_THRESHOLD, 2.0 * COST_THRESHOLD], "max")
    handles = formulation_handles() + distribution_handles(TRAINING_DISTRIBUTIONS) + [Line2D([], [], color=INK, linewidth=1.2, label="reference policy")]
    figure.legend(handles=handles, loc="outside upper center", ncols=6, handlelength=2.0, columnspacing=1.4)
    return figure


def draw_rq3_curricula(study: Study) -> Figure:
    """Figure (SQ3.2): each curriculum minus Uniform sampling per kind of held-out contexts, for F2 and for F3
    (the values of table sq3_2 for the excess violation and the mean return)."""
    figure = new_figure(3.3)
    offsets = (-0.27, -0.09, 0.09, 0.27)
    pairs = [(formulation, curriculum) for formulation in FORMULATIONS for curriculum in CURRICULA]
    for axis, (label, measure) in zip(kind_axes(figure, figure.add_gridspec(2, 1), 2), RQ3_PANELS):
        axis.axhline(0.0, color=INK, linewidth=0.6, zorder=1)
        for position, kind in enumerate(HELD_OUT_KINDS):
            for offset, (formulation, curriculum) in zip(offsets, pairs):
                interval(axis, curriculum_difference(study, formulation, curriculum, kind, measure), position + offset, DISTRIBUTION_COLOUR[curriculum],
                         FORMULATION_MARKER[formulation], filled=formulation is Formulation.F2, size=4.2)
        axis.set_ylabel(label)
        axis.margins(y=0.15)
    figure.suptitle("Curriculum minus Uniform sampling", fontsize=8, x=0.01, ha="left")
    handles = formulation_handles() + distribution_handles(CURRICULA)
    figure.legend(handles=handles, loc="outside upper right", ncols=4, handlelength=2.0, columnspacing=1.4)
    return figure


def draw_rq3_interaction(study: Study) -> Figure:
    """Figure (SQ3.3): the change of F2 - F3 when a curriculum replaces Uniform sampling, per kind of held-out
    contexts (the values of table sq3_3 for the excess violation and the mean return)."""
    figure = new_figure(3.3)
    for axis, (label, measure) in zip(kind_axes(figure, figure.add_gridspec(2, 1), 2), RQ3_PANELS):
        axis.axhline(0.0, color=INK, linewidth=0.6, zorder=1)
        for position, kind in enumerate(HELD_OUT_KINDS):
            for offset, curriculum in zip((-0.12, 0.12), CURRICULA):
                interval(axis, change_of_formulation_difference(study, curriculum, kind, measure), position + offset, DISTRIBUTION_COLOUR[curriculum], "D",
                         size=4.2)
        axis.set_ylabel(label)
        axis.margins(y=0.15)
    figure.suptitle("Change of F2 − F3 against Uniform sampling", fontsize=8, x=0.01, ha="left")
    handles = [Line2D([], [], color=DISTRIBUTION_COLOUR[curriculum], marker="D", markersize=4.2, linestyle="none", label=curriculum.value)
               for curriculum in CURRICULA]
    figure.legend(handles=handles, loc="outside upper right", ncols=2, handlelength=1.0, columnspacing=1.4)
    return figure
