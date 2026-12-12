"""RQ1, the check on tuning: every searched setting as a row and every tuning seed as a mark, so the reader sees whether another setting would fix F0."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from scripts.analysis.research_question_figures import measures, style
from scripts.analysis.research_question_figures.context_space import BUDGET, BUDGET_SLACK, ContextGrid, Regime
from scripts.analysis.research_question_figures.synthetic_runs import SETTINGS_OF_THE_BENCHMARK, Formulation, SearchedSetting

FORMULATION_COLOUR = {Formulation.F0: "#8f8f8f", Formulation.F2: style.INK}
HEIGHT_IN_ROW = {Formulation.F0: 0.17, Formulation.F2: -0.17}  # F0 above F2 within the row of a setting


def holds_own_constraint(formulation: Formulation, aggregate_cost: np.ndarray, excess_violation: np.ndarray) -> np.ndarray:
    """Per setting, whether the formulation keeps what it promises: F0 the budget on average over the contexts, F2 the budget in every context."""
    if formulation is Formulation.F0:
        return aggregate_cost.mean(axis=1) <= BUDGET + BUDGET_SLACK
    return excess_violation.mean(axis=1) <= BUDGET_SLACK


def chosen_setting(holds_constraint: np.ndarray, episode_return: np.ndarray) -> int:
    """The rule of the search on ``[setting, seed]`` returns: among the settings that hold their constraint, the highest mean return."""
    if not holds_constraint.any():
        raise ValueError("no searched setting holds its constraint; the ranges of the search have to be widened")
    candidates = np.flatnonzero(holds_constraint)
    return int(candidates[np.argmax(episode_return.mean(axis=1)[candidates])])


def draw_setting(axis: Axes, per_seed: np.ndarray, height: float, formulation: Formulation, chosen: bool) -> None:
    """One formulation under one setting: a tick per tuning seed on the line from the lowest seed to the highest, and their mean."""
    colour = FORMULATION_COLOUR[formulation]
    axis.plot([per_seed.min(), per_seed.max()], [height, height], color=colour, linewidth=0.7)
    axis.plot(per_seed, np.full(len(per_seed), height), marker="|", linestyle="none", color=colour, markersize=7, markeredgewidth=0.9)
    axis.plot(per_seed.mean(), height, marker=style.FORMULATION_MARKER[formulation], linestyle="none", color=colour, markersize=4.5, markeredgecolor="white", markeredgewidth=0.4)
    if chosen:
        axis.plot(per_seed.mean(), height, marker="o", linestyle="none", markersize=10, markerfacecolor="none", markeredgecolor=style.INK, markeredgewidth=0.9)


def name_of(searched: SearchedSetting, number: int) -> str:
    """The row label of a setting. The toy model has no PPO settings to print, so a setting is named by its number in the search."""
    return "the benchmark's\nown setting" if searched.settings == SETTINGS_OF_THE_BENCHMARK else f"setting {number}"


def draw(grid: ContextGrid, search: tuple[SearchedSetting, ...]) -> None:
    training = grid.cells(Regime.TRAINING)
    excess_violation = {formulation: np.array([[measures.excess_violation(run.final_cost, training) for run in searched.runs[formulation]] for searched in search])
                        for formulation in Formulation}  # [setting, seed]
    episode_return = {formulation: np.array([[measures.mean_over_cells(run.final_episode_return, training) for run in searched.runs[formulation]] for searched in search])
                      for formulation in Formulation}
    aggregate_cost = {formulation: np.array([[measures.aggregate_cost(run.final_cost, training) for run in searched.runs[formulation]] for searched in search])
                      for formulation in Formulation}
    from_least_violation = np.argsort(excess_violation[Formulation.F0].mean(axis=1))  # the F0 setting that holds the budget best is the top row
    figure, (violation_axis, return_axis) = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 3.3), sharey=True)
    for formulation in Formulation:
        chosen = chosen_setting(holds_own_constraint(formulation, aggregate_cost[formulation], excess_violation[formulation]), episode_return[formulation])
        for row, setting in enumerate(from_least_violation):
            height = -row + HEIGHT_IN_ROW[formulation]
            draw_setting(violation_axis, excess_violation[formulation][setting], height, formulation, setting == chosen)
            draw_setting(return_axis, episode_return[formulation][setting], height, formulation, setting == chosen)
    for row in range(len(search)):
        if row % 2 == 0:
            for axis in (violation_axis, return_axis):
                axis.axhspan(-row - 0.5, -row + 0.5, color="#f4f4f4", linewidth=0.0, zorder=0)
    violation_axis.set_yticks([-row for row in range(len(search))], [name_of(search[setting], setting + 1) for setting in from_least_violation])
    violation_axis.tick_params(axis="y", length=0, labelcolor=style.INK)
    return_axis.tick_params(axis="y", length=0)
    violation_axis.set_ylim(-len(search) + 0.5, 0.5)
    violation_axis.axvline(0.0, color=style.AXIS, linewidth=0.8)
    violation_axis.set_xlim(left=-0.4)
    violation_axis.set_xlabel("excess violation on the training contexts\n(cost over the budget; 0: every context within budget)")
    return_axis.set_xlabel(style.RETURN_LABEL)
    handles = [Line2D([], [], marker=style.FORMULATION_MARKER[formulation], linestyle="none", color=FORMULATION_COLOUR[formulation], markersize=4.5, label=f"{formulation.value}, mean of 3 tuning seeds")
               for formulation in Formulation]
    handles.append(Line2D([], [], marker="|", linestyle="none", color=style.MUTED, markersize=7, markeredgewidth=0.9, label="one tuning seed"))
    handles.append(Line2D([], [], marker="o", linestyle="none", markersize=9, markerfacecolor="none", markeredgecolor=style.INK, markeredgewidth=0.9, label="the setting the rule picks"))
    figure.legend(handles=handles, loc="outside upper center", ncols=4, columnspacing=1.4, handletextpad=0.3, fontsize=6.5)
    figure.supxlabel("one row per searched setting, the same eight for F0 and F2", x=0.01, ha="left", fontsize=5.5, color=style.MUTED)
    style.save(figure, "rq1_search")
