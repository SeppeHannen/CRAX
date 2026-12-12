"""Through training, over the whole context space: cost and return in every context at a few moments of one run per formulation.

The training set is outlined, so what happens inside it (RQ3) and outside it (RQ4) is read from the same maps.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from scripts.analysis.research_question_figures import style
from scripts.analysis.research_question_figures.context_space import BUDGET, ContextGrid, Regime
from scripts.analysis.research_question_figures.synthetic_runs import Arm, Curriculum, Formulation, Run

MOMENTS = (20.0, 120.0, 240.0, 320.0, 420.0, 500.0)  # millions of environment steps; marked on the time axis of the stability figure
SHOWN_SEED = 0
SAMPLED_CONTEXTS_SHOWN = 30


def draw(grid: ContextGrid, runs: dict[Arm, tuple[Run, ...]], curriculum: Curriculum) -> None:
    training = grid.cells(Regime.TRAINING)
    within_trained_values = ~grid.cells(Regime.EXTRAPOLATION)
    every_cell = np.ones(grid.regime.shape, dtype=bool)
    random = np.random.default_rng(0)
    figure, axes = plt.subplots(4, len(MOMENTS), figsize=(style.TEXT_WIDTH, 5.0))
    for formulation_index, formulation in enumerate(Formulation):
        run = runs[Arm(formulation, curriculum)][SHOWN_SEED]
        cost_axes, return_axes = axes[formulation_index], axes[2 + formulation_index]
        for column, moment in enumerate(MOMENTS):
            round_index = int(np.argmin(np.abs(run.environment_steps - moment)))
            style.context_map(cost_axes[column], grid, run.cost[round_index], style.COST_SCALE, style.COST_NORM, every_cell)
            style.context_map(return_axes[column], grid, run.episode_return[round_index], style.RETURN_SCALE, style.RETURN_NORM, every_cell)
            sampled = random.choice(training.size, size=SAMPLED_CONTEXTS_SHOWN, p=run.sampling[round_index].ravel())
            drag_index, hazard_index = np.unravel_index(sampled, training.shape)
            cost_axes[column].scatter(grid.drag[drag_index] + random.uniform(-0.02, 0.02, size=len(sampled)),
                                      grid.hazards[hazard_index] + random.uniform(-0.3, 0.3, size=len(sampled)),
                                      s=1.6, color=style.INK, edgecolors="white", linewidths=0.2, zorder=4)
            for axis in (cost_axes[column], return_axes[column]):
                style.outline_cells(axis, grid, within_trained_values, linewidth=0.6, linestyle=(0, (2, 2)))
                style.outline_cells(axis, grid, training, linewidth=1.0, linestyle="solid")
                if column > 0:
                    axis.set_yticklabels([])
                if axis is not axes[3, column]:
                    axis.set_xticklabels([])
        cost_axes[0].set_ylabel(f"{formulation.value}\nhazards $h$")
        return_axes[0].set_ylabel(f"{formulation.value}\nhazards $h$")
    for column, moment in enumerate(MOMENTS):
        axes[0, column].set_title(f"{moment:.0f}M steps", fontsize=7)
    axes[3, 0].set_xlabel(style.DRAG_LABEL)
    style.colour_bar(figure, list(axes[:2].ravel()), style.COST_SCALE, style.COST_NORM, "cost per episode", {0.0: "0", BUDGET: "budget 25", 2 * BUDGET: "50"}, extend="max")
    style.colour_bar(figure, list(axes[2:].ravel()), style.RETURN_SCALE, style.RETURN_NORM, style.RETURN_LABEL, {12.0: "12", 19.0: "19", 26.0: "26"}, extend="min")
    handles = [
        Line2D([], [], color=style.INK, linewidth=1.0, label="training set (inside)"),
        Line2D([], [], color=style.INK, linewidth=0.6, linestyle=(0, (2, 2)), label="extrapolation (outside)"),
        Line2D([], [], marker="o", linestyle="none", markersize=2.5, color=style.INK, label="context sampled just before"),
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=3, fontsize=6.5, columnspacing=1.5, title=f"F0 and F2 with {curriculum.value}, one seed", title_fontsize=7.5)
    style.save(figure, f"training_strip_{curriculum.value.lower()}")
