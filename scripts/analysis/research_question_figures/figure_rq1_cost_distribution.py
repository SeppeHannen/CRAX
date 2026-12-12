"""RQ1, how the cost is distributed over the training contexts, F0 next to F2.

The curve is the complementary cumulative distribution of the mean cost of a context: the share of contexts above each
cost. Its height at the budget is the share of contexts over budget, and the red area to the right of the budget is the
excess violation.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from scripts.analysis.research_question_figures import measures, style
from scripts.analysis.research_question_figures.context_space import BUDGET, ContextGrid, Regime
from scripts.analysis.research_question_figures.synthetic_runs import Arm, Curriculum, Formulation, Run

OVER_BUDGET_COLOUR = style.COST_SCALE(1.0)  # the red end of the cost scale
COST_STEP = 0.25  # the spacing of the costs the curve is evaluated at


def share_above(cost: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Per seed and level, the share of the contexts with a cost above the level: ``[seeds, contexts]`` to ``[seeds, levels]``."""
    return (cost[:, None, :] > levels[None, :, None]).mean(axis=-1)


def draw(grid: ContextGrid, runs: dict[Arm, tuple[Run, ...]]) -> None:
    training = grid.cells(Regime.TRAINING)
    cost = {formulation: np.stack([run.final_cost[training] for run in runs[Arm(formulation, Curriculum.UNIFORM)]]) for formulation in Formulation}
    levels = np.arange(0.0, 5.0 * np.ceil(max(values.max() for values in cost.values()) / 5.0) + COST_STEP, COST_STEP)
    beyond_budget = levels >= BUDGET
    figure, axes = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 2.3), sharey=True)
    for axis, formulation in zip(axes, Formulation):
        share = 100.0 * measures.interquartile_mean(share_above(cost[formulation], levels))
        axis.plot(levels, share, color=style.INK, linewidth=1.5)
        axis.fill_between(levels[beyond_budget], share[beyond_budget], color=OVER_BUDGET_COLOUR, alpha=0.3, linewidth=0.0)
        style.budget_line(axis, horizontal=False)
        axis.set_xlim(0.0, levels[-1])
        axis.set_xticks([0, BUDGET, 50], ["0", "budget 25", "50"])
        axis.set_xlabel("mean cost of a context")
        axis.set_title(formulation.value, fontweight="bold", fontsize=9)
    axes[0].set_ylim(0.0, 103.0)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("contexts above this cost (%)")
    style.save(figure, "rq1_cost_over_contexts")
