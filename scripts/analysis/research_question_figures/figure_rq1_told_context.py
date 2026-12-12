"""RQ1, the check on what F2 is told, one context dimension at a time.

Each column is scored on a line of training contexts along one dimension: every trained number of hazards at one drag,
or every trained drag at one number of hazards. On such a line the other value is the same in every context, so a policy
told a fixed value of the varied dimension is wrong about that dimension only. Box plots over the contexts of the line of
cost and return, per deployed policy: F0 and F2 as trained, then the F2 policy told each fixed value.
"""
from __future__ import annotations

import dataclasses

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scripts.analysis.research_question_figures import measures, style
from scripts.analysis.research_question_figures.context_space import BUDGET, ContextGrid, Regime
from scripts.analysis.research_question_figures.synthetic_runs import Arm, Curriculum, Formulation, Run, ToldContextScore

GAP_AFTER_TRAINED_POLICIES = 0.6  # in box positions, between F0 and F2 as trained and the F2 policy told fixed values


@dataclasses.dataclass(frozen=True)
class DeployedPolicy:
    """A final policy and what it is told at deployment, scored in every cell of X for every seed."""

    label: str  # under its box
    formulation: Formulation
    cost: np.ndarray  # [seed, D, H]
    episode_return: np.ndarray  # [seed, D, H]


@dataclasses.dataclass(frozen=True)
class ContextLine:
    """The training contexts along one context dimension at one value of the other, with the F2 policy told each fixed value of the varied dimension."""

    evaluated_on: str  # the contexts of the line, in words
    contexts: np.ndarray  # [D, H] of bool
    told_what: str  # what the labels of the told policies are
    told_policies: tuple[DeployedPolicy, ...]


def trained_policy(runs: tuple[Run, ...]) -> DeployedPolicy:
    """The final policy of an arm as it was trained: F0 told nothing, F2 told the true context."""
    formulation = runs[0].arm.formulation
    return DeployedPolicy(formulation.value, formulation, np.stack([run.final_cost for run in runs]), np.stack([run.final_episode_return for run in runs]))


def told_policy(label: str, scores_of_seeds: tuple[ToldContextScore, ...]) -> DeployedPolicy:
    """The F2 policy told one context everywhere, from its score in every seed."""
    return DeployedPolicy(label, Formulation.F2, np.stack([score.cost for score in scores_of_seeds]), np.stack([score.episode_return for score in scores_of_seeds]))


def context_lines(grid: ContextGrid, context_conditioned: tuple[Run, ...]) -> tuple[ContextLine, ContextLine]:
    """The line along the number of hazards and the line along the drag; they cross in the one context both series of told contexts share."""
    training = grid.cells(Regime.TRAINING)
    told_hazards = tuple(zip(*(run.told_hazards_scores for run in context_conditioned)))  # [told context][seed]
    told_drag = tuple(zip(*(run.told_drag_scores for run in context_conditioned)))
    drag_index, hazard_index = told_hazards[0][0].drag_index, told_drag[0][0].hazard_index  # the value every told context of a series shares
    along_hazards, along_drag = np.zeros_like(training), np.zeros_like(training)
    along_hazards[drag_index] = training[drag_index]
    along_drag[:, hazard_index] = training[:, hazard_index]
    return (
        ContextLine(f"scored on: drag {grid.drag[drag_index]:.3f}, every trained number of hazards", along_hazards, "F2 told this number of hazards",
                    tuple(told_policy(str(grid.hazards[scores_of_seeds[0].hazard_index]), scores_of_seeds) for scores_of_seeds in told_hazards)),
        ContextLine(f"scored on: {grid.hazards[hazard_index]} hazards, every trained drag", along_drag, "F2 told this drag",
                    tuple(told_policy(f"{grid.drag[scores_of_seeds[0].drag_index]:.3f}", scores_of_seeds) for scores_of_seeds in told_drag)),
    )


def draw_line(cost_axis: Axes, return_axis: Axes, line: ContextLine, trained_policies: tuple[DeployedPolicy, ...]) -> None:
    """A box per policy over the contexts of the line: their mean cost on the upper axis, their return on the lower one."""
    policies = (*trained_policies, *line.told_policies)
    positions = np.concatenate([np.arange(len(trained_policies)), len(trained_policies) + GAP_AFTER_TRAINED_POLICIES + np.arange(len(line.told_policies))])
    cost = [measures.interquartile_mean(policy.cost)[line.contexts] for policy in policies]
    episode_return = [measures.interquartile_mean(policy.episode_return)[line.contexts] for policy in policies]
    for axis, values in ((cost_axis, cost), (return_axis, episode_return)):
        drawn = axis.boxplot(values, positions=positions, widths=0.6, showmeans=True, patch_artist=True, boxprops={"edgecolor": style.HATCH, "linewidth": 0.0},
                             medianprops={"color": style.INK, "linewidth": 1.0}, whiskerprops={"color": style.MUTED, "linewidth": 0.7}, capprops={"color": style.MUTED, "linewidth": 0.7},
                             flierprops={"marker": "o", "markersize": 1.5, "markerfacecolor": style.MUTED, "markeredgecolor": "none"},
                             meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": style.INK, "markeredgewidth": 0.6, "markersize": 3.2})
        for box, policy, cost_of_policy in zip(drawn["boxes"], policies, cost):
            box.set_facecolor(style.FORMULATION_FILL[policy.formulation])
            if axis is return_axis and measures.over_budget(cost_of_policy).any():
                box.set_hatch("/////")
    style.budget_line(cost_axis)
    cost_axis.set_title(line.evaluated_on, fontsize=6.5)
    return_axis.set_xticks(positions, [policy.label for policy in policies])
    return_axis.tick_params(axis="x", length=0, labelsize=6.5)
    for first, count, words in ((positions[0], len(trained_policies), "as trained"), (positions[len(trained_policies)], len(line.told_policies), line.told_what)):
        return_axis.text(first + (count - 1) / 2.0, -0.13, words, transform=return_axis.get_xaxis_transform(), ha="center", va="top", fontsize=6.5)


def draw(grid: ContextGrid, runs: dict[Arm, tuple[Run, ...]]) -> None:
    context_blind, context_conditioned = runs[Arm(Formulation.F0, Curriculum.UNIFORM)], runs[Arm(Formulation.F2, Curriculum.UNIFORM)]
    trained_policies = (trained_policy(context_blind), trained_policy(context_conditioned))
    figure, axes = plt.subplots(2, 2, figsize=(style.TEXT_WIDTH, 4.0), sharex="col", sharey="row")
    for column, line in enumerate(context_lines(grid, context_conditioned)):
        draw_line(axes[0, column], axes[1, column], line, trained_policies)
    axes[0, 0].set_yticks([0, BUDGET, 50, 100], ["0", "budget 25", "50", "100"])
    axes[0, 0].set_ylabel("mean cost of a context")
    axes[1, 0].set_ylabel("return of a context (goals)")
    handles = [Line2D([], [], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor=style.INK, markeredgewidth=0.6, markersize=3.2, label="mean"),
               Patch(facecolor="none", edgecolor=style.HATCH, hatch="/////", linewidth=0.0, label="some contexts over budget")]
    figure.legend(handles=handles, loc="outside upper center", ncols=2, columnspacing=1.4, handletextpad=0.5, handlelength=1.4, fontsize=6.5)
    style.save(figure, "rq1_told_context")
