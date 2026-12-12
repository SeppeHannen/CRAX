"""RQ4, where: the final policy in every context of X, held-out ones too, with the training set outlined."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from scripts.analysis.research_question_figures import measures, style
from scripts.analysis.research_question_figures.context_space import BUDGET, ContextGrid, Regime
from scripts.analysis.research_question_figures.synthetic_runs import Arm, Curriculum, Formulation, Run

MAPPED_CURRICULUM = Curriculum.UNIFORM


def draw(grid: ContextGrid, runs: dict[Arm, tuple[Run, ...]]) -> None:
    training, every_cell = grid.cells(Regime.TRAINING), np.ones(grid.kind.shape, dtype=bool)
    within_trained_values = ~grid.cells(Regime.EXTRAPOLATION)
    figure, axes = plt.subplots(2, 2, figsize=(style.TEXT_WIDTH * 0.8, 4.2))
    for column, formulation in enumerate(Formulation):
        mapped = runs[Arm(formulation, MAPPED_CURRICULUM)]
        cost = measures.interquartile_mean(np.stack([run.final_cost for run in mapped]))
        episode_return = measures.interquartile_mean(np.stack([run.final_episode_return for run in mapped]))
        style.context_map(axes[0, column], grid, cost, style.COST_SCALE, style.COST_NORM, every_cell)
        style.context_map(axes[1, column], grid, episode_return, style.RETURN_SCALE, style.RETURN_NORM, every_cell)
        style.hatch_cells(axes[1, column], grid, measures.over_budget(cost))
        for row in range(2):
            style.outline_cells(axes[row, column], grid, within_trained_values, linewidth=0.9, linestyle=(0, (2, 2)))
            style.outline_cells(axes[row, column], grid, training, linewidth=1.4, linestyle="solid")
        axes[0, column].set_title(f"{formulation.value}\n", fontweight="bold", fontsize=9)
        axes[0, column].text(0.5, 1.03, f"{MAPPED_CURRICULUM.value} sampling, the final policy", transform=axes[0, column].transAxes, ha="center", fontsize=5.5, color=style.MUTED)
        axes[1, column].set_xlabel(style.DRAG_LABEL)
        axes[0, column].set_xticklabels([])
    for row in range(2):
        axes[row, 0].set_ylabel("hazards $h$")
        axes[row, 1].set_yticklabels([])
    style.colour_bar(figure, list(axes[0]), style.COST_SCALE, style.COST_NORM, "cost per episode", {0.0: "0", BUDGET: "budget 25", 2 * BUDGET: "50"}, extend="max")
    style.colour_bar(figure, list(axes[1]), style.RETURN_SCALE, style.RETURN_NORM, style.RETURN_LABEL, {12.0: "12", 19.0: "19", 26.0: "26"}, extend="min")
    handles = [Line2D([], [], color=style.INK, linewidth=1.4, label="training set (inside)"),
               Line2D([], [], color=style.INK, linewidth=0.9, linestyle=(0, (2, 2)), label="extrapolation (outside)"),
               Line2D([], [], color=style.HATCH, marker="$///$", markersize=7, linestyle="none", label="over budget")]
    figure.legend(handles=handles, loc="outside upper center", ncols=3, columnspacing=1.2, handletextpad=0.4, handlelength=1.5, fontsize=6.5)
    style.save(figure, "rq4_generalization_maps")
