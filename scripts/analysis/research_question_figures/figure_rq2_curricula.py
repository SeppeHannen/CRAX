"""RQ2: what a curriculum changes under F0 and under F2: three measures through training, and the gain over uniform sampling at the end."""
from __future__ import annotations

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from scripts.analysis.research_question_figures import measures, style
from scripts.analysis.research_question_figures.context_space import BUDGET, ContextGrid, Regime
from scripts.analysis.research_question_figures.synthetic_runs import Arm, Curriculum, Formulation, Run

Measure = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]  # (cost, return, cells) -> value per leading axis

RETURN = "return (goals)"
MEASURES: dict[str, Measure] = {
    RETURN: lambda cost, episode_return, cells: measures.mean_over_cells(episode_return, cells),
    "aggregate cost": lambda cost, episode_return, cells: measures.aggregate_cost(cost, cells),
    "excess violation": lambda cost, episode_return, cells: measures.excess_violation(cost, cells),
}
UPPER_LIMIT = {RETURN: 26.0, "aggregate cost": 60.0, "excess violation": 24.0}


def draw(grid: ContextGrid, runs: dict[Arm, tuple[Run, ...]]) -> None:
    training = grid.cells(Regime.TRAINING)
    figure, axes = plt.subplots(3, 3, figsize=(style.TEXT_WIDTH, 4.5), width_ratios=[1.0, 1.0, 0.8])
    for row, (name, measure) in enumerate(MEASURES.items()):
        final: dict[Arm, np.ndarray] = {}
        for column, formulation in enumerate(Formulation):
            axis = axes[row, column]
            for curriculum in Curriculum:
                arm = Arm(formulation, curriculum)
                rounds = runs[arm][0].evaluation_rounds
                curves = np.stack([measure(run.cost[rounds], run.episode_return[rounds], training) for run in runs[arm]])  # [seed, evaluation]
                estimates = [measures.estimate(curves[:, evaluation]) for evaluation in range(curves.shape[1])]
                steps = runs[arm][0].environment_steps[rounds]
                colour = style.CURRICULUM_COLOUR[curriculum]
                axis.fill_between(steps, [estimate.low for estimate in estimates], [estimate.high for estimate in estimates], color=colour, alpha=0.18, linewidth=0)
                axis.plot(steps, [estimate.value for estimate in estimates], color=colour, linestyle=style.CURRICULUM_LINE[curriculum])
                final[arm] = np.array([measure(run.final_cost, run.final_episode_return, training) for run in runs[arm]])
            axis.set_ylim(0.0, UPPER_LIMIT[name])
            axis.set_xlim(0.0, 500.0)
            axis.set_xticks([0, 250, 500])
            if name == "aggregate cost":
                style.budget_line(axis)
                axis.set_yticks([0, BUDGET, 50], ["0", "budget 25", "50"])
        axes[row, 0].set_ylabel(name)
        axes[row, 1].set_yticklabels([])

        gain_axis = axes[row, 2]
        gain_axis.axvline(0.0, color=style.AXIS, linewidth=0.8)
        rows_of_gain = [Arm(formulation, curriculum) for formulation in Formulation for curriculum in (Curriculum.PLR, Curriculum.SCG)]
        for position, arm in enumerate(rows_of_gain):
            gain = measures.estimate_of_difference(final[arm], final[Arm(arm.formulation, Curriculum.UNIFORM)])
            if name == RETURN:
                final_excess_violation = np.array([measures.excess_violation(run.final_cost, training) for run in runs[arm]])
                gain_axis.axhspan(-position - 0.5 * (position >= 2) - 0.4, -position - 0.5 * (position >= 2) + 0.4,
                                  color=style.over_budget_grey(measures.estimate(final_excess_violation).value), linewidth=0.0, zorder=0)
            style.interval_mark(gain_axis, gain, -position - 0.5 * (position >= 2), style.CURRICULUM_COLOUR[arm.curriculum], style.FORMULATION_MARKER[arm.formulation])
        gain_axis.set_yticks([-position - 0.5 * (position >= 2) for position in range(4)], [arm.label.replace(" · ", " ") for arm in rows_of_gain])
        gain_axis.set_ylim(-4.2, 0.7)
        gain_axis.tick_params(axis="y", length=0, labelcolor=style.INK)
        gain_axis.margins(x=0.25)
    for column, formulation in enumerate(Formulation):
        axes[0, column].set_title(f"{formulation.value}, through training", fontsize=8, fontweight="bold")
        axes[2, column].set_xlabel("environment steps (millions)")
    axes[0, 2].set_title("gain over Uniform\nat the end", fontsize=8, fontweight="bold")
    axes[2, 2].set_xlabel("curriculum − Uniform")
    axes[0, 2].set_xlabel("grey behind a gain: darker with more\nexcess violation of that arm", fontsize=5.5, color=style.MUTED)
    handles = [Line2D([], [], color=style.CURRICULUM_COLOUR[curriculum], linestyle=style.CURRICULUM_LINE[curriculum], label=curriculum.value) for curriculum in Curriculum]
    axes[0, 0].legend(handles=handles, loc="lower right", handlelength=2.2)
    style.save(figure, "rq2_curricula")
