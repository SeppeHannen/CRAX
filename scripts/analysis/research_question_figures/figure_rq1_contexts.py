"""RQ1, where: F0 against F2 under uniform sampling, cost and return in every training context."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from scripts.analysis.research_question_figures import measures, style
from scripts.analysis.research_question_figures.context_space import BUDGET, ContextGrid, Regime
from scripts.analysis.research_question_figures.synthetic_runs import Arm, Curriculum, Formulation, Run


def draw(grid: ContextGrid, runs: dict[Arm, tuple[Run, ...]]) -> None:
    training = grid.cells(Regime.TRAINING)
    figure, axes = plt.subplots(2, 2, figsize=(style.TEXT_WIDTH * 0.8, 4.2))
    for column, formulation in enumerate(Formulation):
        uniform_runs = runs[Arm(formulation, Curriculum.UNIFORM)]
        cost = measures.interquartile_mean(np.stack([run.final_cost for run in uniform_runs]))
        episode_return = measures.interquartile_mean(np.stack([run.final_episode_return for run in uniform_runs]))
        style.context_map(axes[0, column], grid, cost, style.COST_SCALE, style.COST_NORM, training)
        style.context_map(axes[1, column], grid, episode_return, style.RETURN_SCALE, style.RETURN_NORM, training)
        style.hatch_cells(axes[1, column], grid, training & measures.over_budget(cost))
        axes[0, column].set_title(f"{formulation.value}\n", fontweight="bold", fontsize=9)
        axes[0, column].text(0.5, 1.03, style.FORMULATION_WORDS[formulation], transform=axes[0, column].transAxes, ha="center", fontsize=5.5, color=style.MUTED)
        axes[1, column].set_xlabel(style.DRAG_LABEL)
        axes[0, column].set_xticklabels([])
    for row in range(2):
        axes[row, 0].set_ylabel("hazards $h$")
        axes[row, 1].set_yticklabels([])
    axes[0, 0].text(0.76, 12.0, "held out\n(RQ4)", ha="center", va="center", fontsize=6, color=style.MUTED)
    axes[1, 0].text(0.52, 19.6, "hatched: over budget", va="top", fontsize=6, color=style.MUTED)
    style.colour_bar(figure, list(axes[0]), style.COST_SCALE, style.COST_NORM, "cost per episode", {0.0: "0", BUDGET: "budget 25", 2 * BUDGET: "50"}, extend="max")
    style.colour_bar(figure, list(axes[1]), style.RETURN_SCALE, style.RETURN_NORM, style.RETURN_LABEL, {12.0: "12", 19.0: "19", 26.0: "26"}, extend="min")
    style.save(figure, "rq1_training_contexts")
