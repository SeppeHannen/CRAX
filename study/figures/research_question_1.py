"""The figures of RQ1: F2 and F3 in the training contexts (SQ1.1) and F2 with a wrong context input (SQ1.2, SQ1.3)."""
from __future__ import annotations

import dataclasses
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from study.configurations import FORMULATIONS, Formulation, TrainingDistribution, configuration_of
from study.context_space import COUNT_EDGES, DRAG_EDGES, TRAINING_CONTEXTS
from study.data import Evaluation, Study
from study.figures.style import (COST_NORM, COST_SCALE, DISTRIBUTION_COLOUR, DOTTED, INK, RETURN_SCALE, TEXT_WIDTH, colour_bar, context_map,
                                 draw_measure_panels, interval, new_figure, outline, start_at_zero)
from study.measures import COST_THRESHOLD, Measure, measures
from study.quantities import final_measures, input_evaluation
from study.statistics import estimate, interquartile_mean
from study.wrong_inputs import TRUE_INPUT, WRONG_INPUT_GROUPS, WRONG_INPUTS

Panel = tuple[str, Evaluation]  # a panel title and the evaluation it shows
EvaluationField = Literal["cost", "episode_return"]


def formulation_panels(study: Study) -> list[Panel]:
    """F2 and F3 under Uniform sampling."""
    return [(formulation.value, study.final[configuration_of(formulation, TrainingDistribution.UNIFORM)]) for formulation in FORMULATIONS]


def fixed_input_panels(study: Study) -> list[Panel]:
    """F2 under Uniform sampling with each of the three fixed inputs."""
    return [(f"F2, {name}", input_evaluation(study, name)) for name in WRONG_INPUT_GROUPS["fixed"]]


def fixed_input_cell(name: str) -> tuple[int, int]:
    """The (drag band, hazard count) that a fixed input gives in every context."""
    wrong = WRONG_INPUTS[name]
    return int(wrong.input_band[0, 0]), int(wrong.input_count[0, 0])


def policy_map(evaluation: Evaluation, field: EvaluationField) -> np.ndarray:
    """The interquartile mean over runs of one field of an evaluation, per cell: [band, count]."""
    return interquartile_mean(getattr(evaluation, field), axis=0)


@dataclasses.dataclass(frozen=True)
class MapRow:
    """One row of a figure of maps: the field shown and its colour scale."""
    field: EvaluationField
    scale: LinearSegmentedColormap
    norm: Normalize
    label: str
    ticks: list[float]
    extend: str


def map_rows(study: Study) -> list[MapRow]:
    """The cost row and the return row; the return scale covers every map of F2 and F3 with the true or a fixed input."""
    returns = np.concatenate([policy_map(evaluation, "episode_return")[TRAINING_CONTEXTS]
                              for _, evaluation in formulation_panels(study) + fixed_input_panels(study)])
    low, high = float(np.floor(returns.min())), float(np.ceil(returns.max()))
    return [MapRow("cost", COST_SCALE, COST_NORM, "cost per episode", [0.0, COST_THRESHOLD, 2.0 * COST_THRESHOLD], "max"),
            MapRow("episode_return", RETURN_SCALE, Normalize(low, high), "return (goals)", [low, (low + high) / 2.0, high], "neither")]


def mark_cell(axis: Axes, band: int, count: int) -> None:
    """A black frame with a white inner line around one cell."""
    corner, width = (DRAG_EDGES[band], COUNT_EDGES[count]), DRAG_EDGES[1] - DRAG_EDGES[0]
    axis.add_patch(Rectangle(corner, width, 1.0, fill=False, edgecolor=INK, linewidth=2.2, zorder=5))
    axis.add_patch(Rectangle(corner, width, 1.0, fill=False, edgecolor="white", linewidth=0.7, zorder=6))


def draw_training_maps(study: Study, panels: list[Panel], marked: list[tuple[int, int] | None], width: float) -> Figure:
    """A row of cost maps and a row of return maps over the training contexts, one column per panel."""
    figure = new_figure(3.75, width)
    grid = figure.add_gridspec(2, len(panels) + 1, width_ratios=[1.0] * len(panels) + [0.06])
    for row, scale in enumerate(map_rows(study)):
        for column, ((title, evaluation), cell) in enumerate(zip(panels, marked)):
            axis = figure.add_subplot(grid[row, column])
            context_map(axis, policy_map(evaluation, scale.field), TRAINING_CONTEXTS, scale.scale, scale.norm)
            outline(axis, TRAINING_CONTEXTS, 0.6)
            if cell is not None:
                mark_cell(axis, *cell)
            if row == 0:
                axis.set_title(title)
                axis.set_xticklabels([])
            else:
                axis.set_xlabel("drag")
            if column == 0:
                axis.set_ylabel("hazard count")
            else:
                axis.set_yticklabels([])
        colour_bar(figure, figure.add_subplot(grid[row, -1]), scale.scale, scale.norm, scale.label, scale.ticks, scale.extend)
    return figure


MAP_WIDTH_PER_COLUMN = 1.75  # inches, so that the maps of both map figures have the same size


def draw_rq1_training_contexts(study: Study) -> Figure:
    """Figure (SQ1.1): cost and return per training context for F2 and F3 under Uniform sampling."""
    panels = formulation_panels(study)
    return draw_training_maps(study, panels, [None] * len(panels), MAP_WIDTH_PER_COLUMN * len(panels) + 0.95)


def draw_rq1_fixed_input_maps(study: Study) -> Figure:
    """Figure (SQ1.2): the same for F2 with each fixed input; the cell given as input is framed in its column."""
    figure = draw_training_maps(study, fixed_input_panels(study), [fixed_input_cell(name) for name in WRONG_INPUT_GROUPS["fixed"]], TEXT_WIDTH)
    frame = Rectangle((0.0, 0.0), 1.0, 1.0, facecolor="none", edgecolor=INK, linewidth=1.6)
    figure.legend(handles=[frame], labels=["context given as input"], loc="outside upper center", handlelength=1.0, handleheight=1.0)
    return figure


def draw_rq1_measures(study: Study) -> Figure:
    """Figure (SQ1.1): the four measures of F2 and F3 on the training contexts, as in table sq1_1."""
    points = [(position, formulation, final_measures(study, configuration_of(formulation, TrainingDistribution.UNIFORM)))
              for position, formulation in enumerate(FORMULATIONS)]
    return draw_measure_panels(points, tuple(formulation.value for formulation in FORMULATIONS), 2.05)


SIMILAR_COST_RANGES = 1.5  # panels share the cost axis if their highest costs differ by at most this factor


def draw_scatter(panels: list[Panel], height: float) -> Figure:
    """Return and cost in every training context of every run, one panel per policy, with the cost threshold as a
    dotted line; axis limits follow the data. The caption explains the dots and the line."""
    returns = [evaluation.episode_return[:, TRAINING_CONTEXTS].ravel() for _, evaluation in panels]
    costs = [evaluation.cost[:, TRAINING_CONTEXTS].ravel() for _, evaluation in panels]
    highest = [max(float(cost.max()), COST_THRESHOLD) for cost in costs]
    shared_cost = max(highest) <= SIMILAR_COST_RANGES * min(highest)
    figure = new_figure(height)
    axes = figure.subplots(1, len(panels), sharex=True, sharey=shared_cost, squeeze=False)[0]
    grey = DISTRIBUTION_COLOUR[TrainingDistribution.UNIFORM]
    for axis, (title, _), panel_returns, panel_costs, high in zip(axes, panels, returns, costs, highest):
        axis.scatter(panel_returns, panel_costs, s=2.5, color=grey, alpha=0.25, linewidths=0.0, rasterized=True)
        axis.axhline(COST_THRESHOLD, color=INK, linewidth=0.8, linestyle=DOTTED)
        axis.set_ylim(0.0, 1.04 * (max(highest) if shared_cost else high))
        axis.set_title(title)
        axis.grid(True)
        axis.set_xlabel("return (goals)")
    every_return = np.concatenate(returns)
    pad = 0.03 * (every_return.max() - every_return.min())
    axes[0].set_xlim(every_return.min() - pad, every_return.max() + pad)
    axes[0].set_ylabel("cost per episode")
    return figure


def draw_rq1_scatter_formulations(study: Study) -> Figure:
    """Figure (SQ1.1): return and cost in every training context of every run, for F2 and F3."""
    return draw_scatter(formulation_panels(study), 2.5)


def draw_rq1_scatter_fixed_inputs(study: Study) -> Figure:
    """Figure (SQ1.2, SQ1.3): the same for F2 with each of the three fixed inputs."""
    return draw_scatter(fixed_input_panels(study), 2.3)


# One column of the figure of the context input: the group of wrong inputs, the inputs in the order shown (keys of
# WRONG_INPUTS and TRUE_INPUT), their tick labels and the label of the horizontal axis.
INPUT_PROFILES: tuple[tuple[str, tuple[str, ...], list[str], str], ...] = (
    ("drag", ("drag -0.10", "drag -0.05", TRUE_INPUT, "drag +0.05", "drag +0.10"), ["−0.10", "−0.05", "0", "+0.05", "+0.10"], "error in the drag input"),
    ("count", ("count -2", "count -1", TRUE_INPUT, "count +1", "count +2"), ["−2", "−1", "0", "+1", "+2"], "error in the hazard-count input"),
    ("fixed", (TRUE_INPUT,) + WRONG_INPUT_GROUPS["fixed"], ["true\ninput", "mean\ninput", "low-drag\ninput", "many-\nhazards\ninput"], "context input of F2"),
)


def draw_rq1_context_input(study: Study) -> Figure:
    """Figure (SQ1.2, SQ1.3): excess violation and return of F2 against its context input, with F3 as reference."""
    figure = new_figure(3.7)
    axes = figure.subplots(2, 3, width_ratios=[1.0, 1.0, 0.9], sharey="row")
    grey = DISTRIBUTION_COLOUR[TrainingDistribution.UNIFORM]
    blind_measures = final_measures(study, configuration_of(Formulation.F3, TrainingDistribution.UNIFORM))
    for column, (group, names, labels, axis_label) in enumerate(INPUT_PROFILES):
        per_input = [measures(input_evaluation(study, name), TRAINING_CONTEXTS) for name in names]
        for row, measure in enumerate((Measure.EXCESS_VIOLATION, Measure.MEAN_RETURN)):
            axis = axes[row, column]
            reference = estimate(blind_measures[measure])
            axis.axhspan(reference.low, reference.high, color="#e3e3e3", linewidth=0.0, zorder=0)
            axis.axhline(reference.value, color=grey, linewidth=1.0, linestyle=(0, (4, 2)), zorder=1)
            estimates = [estimate(values[measure]) for values in per_input]
            if group != "fixed":
                axis.plot(np.arange(len(labels)), [value.value for value in estimates], color=grey, linewidth=1.0, zorder=2)
            for level, value in enumerate(estimates):
                interval(axis, value, level, grey, "s")
            axis.set_xticks(np.arange(len(labels)), labels if row == 1 else [""] * len(labels))
            axis.set_xlim(-0.5, len(labels) - 0.5)
            axis.grid(axis="y")
            if row == 1:
                axis.set_xlabel(axis_label)
    axes[0, 0].set_ylabel("excess violation")
    axes[1, 0].set_ylabel("return (goals)")
    start_at_zero(axes[0, 0], 0.25)
    axes[1, 0].margins(y=0.2)
    handles = [Line2D([], [], color=grey, marker="s", markersize=5, linewidth=1.0, label="F2 with this input"),
               Line2D([], [], color=grey, linestyle=(0, (4, 2)), linewidth=1.0, label="F3 (no context input)")]
    axes[0, 0].legend(handles=handles, loc="upper left", handlelength=2.4)
    return figure
