"""RQ1, what the cost buys: per training context, the extra cost of F0 over F2 against its extra return, averaged over contexts.

Cost and return both change with how hard a context is, so one policy's return against its own cost measures the
difficulty of the contexts. Two policies in the same context share the difficulty; their difference does not.
"""
from __future__ import annotations

import dataclasses

import matplotlib.pyplot as plt
import numpy as np

from scripts.analysis.research_question_figures import measures, style
from scripts.analysis.research_question_figures.context_space import ContextGrid, Regime
from scripts.analysis.research_question_figures.synthetic_runs import Arm, Curriculum, Formulation, Run

EXTRA_COST_BIN_WIDTH = 5.0  # contexts are averaged in ranges of extra cost of this width


@dataclasses.dataclass(frozen=True)
class AverageByExtraCost:
    """The contexts averaged in ranges of extra cost; a range without contexts is left out."""

    extra_cost: np.ndarray  # [ranges] the mean extra cost of the contexts in the range
    extra_return: np.ndarray  # [ranges] their mean extra return
    lower_quartile: np.ndarray  # [ranges] of the extra return
    upper_quartile: np.ndarray  # [ranges]


def average_by_extra_cost(extra_cost: np.ndarray, extra_return: np.ndarray) -> AverageByExtraCost:
    """Average the extra return of the contexts, ``[contexts]``, over ranges of their extra cost."""
    range_of_context = np.floor(extra_cost / EXTRA_COST_BIN_WIDTH).astype(int)
    members = [np.flatnonzero(range_of_context == index) for index in np.unique(range_of_context)]
    quartiles = np.array([np.percentile(extra_return[contexts], [25.0, 75.0]) for contexts in members])
    return AverageByExtraCost(extra_cost=np.array([extra_cost[contexts].mean() for contexts in members]),
                              extra_return=np.array([extra_return[contexts].mean() for contexts in members]),
                              lower_quartile=quartiles[:, 0], upper_quartile=quartiles[:, 1])


def draw(grid: ContextGrid, runs: dict[Arm, tuple[Run, ...]]) -> None:
    training = grid.cells(Regime.TRAINING)
    cost = {formulation: measures.interquartile_mean(np.stack([run.final_cost[training] for run in runs[Arm(formulation, Curriculum.UNIFORM)]])) for formulation in Formulation}
    episode_return = {formulation: measures.interquartile_mean(np.stack([run.final_episode_return[training] for run in runs[Arm(formulation, Curriculum.UNIFORM)]]))
                      for formulation in Formulation}
    extra_cost = cost[Formulation.F0] - cost[Formulation.F2]
    extra_return = episode_return[Formulation.F0] - episode_return[Formulation.F2]
    average = average_by_extra_cost(extra_cost, extra_return)
    goals_per_cost = float((extra_cost * extra_return).sum() / (extra_cost ** 2).sum())  # the slope of the line through the origin, by least squares

    figure, axis = plt.subplots(figsize=(style.TEXT_WIDTH, 2.5))
    axis.axhline(0.0, color=style.AXIS, linewidth=0.6, zorder=1)
    axis.axvline(0.0, color=style.AXIS, linewidth=0.6, zorder=1)
    axis.fill_between(average.extra_cost, average.lower_quartile, average.upper_quartile, color=style.INK, alpha=0.12, linewidth=0.0)
    axis.plot(average.extra_cost, average.extra_return, color=style.INK, linewidth=1.5)
    axis.text(0.98, 0.04, f"{goals_per_cost:.2f} goals per unit of cost", transform=axis.transAxes, ha="right", va="bottom", fontsize=6)
    axis.set_aspect("equal", adjustable="datalim")  # one unit of cost is as long as one goal, so the slope of the line is what it looks like
    axis.set_xlim(5.0 * np.floor(extra_cost.min() / 5.0), 5.0 * np.ceil(extra_cost.max() / 5.0))
    axis.set_yticks([-5, 0, 5])
    axis.text(0.98, 0.96, "F0 spends more", transform=axis.transAxes, ha="right", va="top", fontsize=6, color=style.MUTED)
    axis.text(0.02, 0.96, "F0 spends less", transform=axis.transAxes, ha="left", va="top", fontsize=6, color=style.MUTED)
    axis.set_xlabel("cost of F0 minus cost of F2, same context")
    axis.set_ylabel("return of F0 minus return of F2")
    style.save(figure, "rq1_cost_return_tradeoff")
