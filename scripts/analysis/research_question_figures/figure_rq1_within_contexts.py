"""RQ1, within a context: box plots of the cost and the return of single episodes, along each context dimension, F0 next to F2.

A constraint bounds the mean over episodes, so a context that holds the budget still has episodes above it. A box is
that of one context: the quartiles and whiskers are computed per context and averaged over the contexts of a group, so
a box holds the variation between episodes and not the variation between the contexts of its group.

Each dimension is shown on the part of the training set where it is fully crossed with the other one. The training set
leaves out many hazards on a low drag, so over the whole set the groups along one dimension would differ in the other.
"""
from __future__ import annotations

import dataclasses

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scripts.analysis.research_question_figures import measures, style
from scripts.analysis.research_question_figures.context_space import BUDGET, DRAG_BAND_WIDTH, ContextGrid, Regime
from scripts.analysis.research_question_figures.synthetic_runs import Arm, Curriculum, Formulation, Run

HAZARD_GROUPS = ((0, 2), (3, 5), (6, 8), (9, 10), (14, 16))  # hazard counts from the first to the second, inclusive
DRAG_GROUPS = ((0.65, 0.80), (0.80, 0.95), (1.10, 1.30), (1.30, 1.50))  # drag from the first up to the second
WHISKER_REACH = 1.5  # in interquartile ranges beyond the box, as in a standard box plot


@dataclasses.dataclass(frozen=True)
class ContextGroup:
    """The contexts of one position on the horizontal axis."""

    label: str
    cells: np.ndarray  # [D, H] of bool


def fully_crossed(training: np.ndarray, axis: int) -> np.ndarray:
    """The training cells whose value along the other dimension is trained with every trained value along ``axis``, ``[D, H]``."""
    trained_values = training.any(axis=1 - axis, keepdims=True)
    return training & (training | ~trained_values).all(axis=axis, keepdims=True)


def hazard_groups(grid: ContextGrid, training: np.ndarray) -> tuple[ContextGroup, ...]:
    block = fully_crossed(training, axis=1)
    return grouped(block, tuple(ContextGroup(f"{first}–{last}", block & (grid.hazards_of_cell >= first) & (grid.hazards_of_cell <= last)) for first, last in HAZARD_GROUPS))


def drag_groups(grid: ContextGrid, training: np.ndarray) -> tuple[ContextGroup, ...]:
    block = fully_crossed(training, axis=0)
    return grouped(block, tuple(ContextGroup(f"{low:.2f}–{high:.2f}", block & (grid.drag_of_cell > low) & (grid.drag_of_cell < high)) for low, high in DRAG_GROUPS))


def grouped(block: np.ndarray, groups: tuple[ContextGroup, ...]) -> tuple[ContextGroup, ...]:
    """The groups, after checking that together they hold every cell of the block exactly once."""
    if not np.array_equal(sum(group.cells.astype(int) for group in groups), block.astype(int)):
        raise ValueError(f"the groups {[group.label for group in groups]} must hold every context of the block exactly once")
    return groups


def box_of_one_context(of_episodes: np.ndarray) -> dict[str, float]:
    """A standard box (quartiles, median, whiskers, mean) per context, averaged over the contexts. ``of_episodes`` is ``[contexts, episodes]``."""
    lower_quartile, median, upper_quartile = np.percentile(of_episodes, [25.0, 50.0, 75.0], axis=-1)
    reach = WHISKER_REACH * (upper_quartile - lower_quartile)
    within_reach = (of_episodes >= (lower_quartile - reach)[:, None]) & (of_episodes <= (upper_quartile + reach)[:, None])
    return {"whislo": np.where(within_reach, of_episodes, np.inf).min(axis=-1).mean(), "q1": lower_quartile.mean(), "med": median.mean(), "q3": upper_quartile.mean(),
            "whishi": np.where(within_reach, of_episodes, -np.inf).max(axis=-1).mean(), "mean": of_episodes.mean()}


def draw_boxes(axis: Axes, of_episodes: dict[Formulation, np.ndarray], groups: tuple[ContextGroup, ...], hatched: dict[Formulation, list[bool]]) -> dict[Formulation, list[dict[str, float]]]:
    """A box per group and formulation for one quantity, ``[seeds, D, H, episodes]`` per formulation; a box flagged in ``hatched`` is hatched. Returns the boxes."""
    boxes = {formulation: [box_of_one_context(values[:, group.cells].reshape(-1, values.shape[-1])) for group in groups] for formulation, values in of_episodes.items()}
    for offset, formulation in zip((-0.19, 0.19), Formulation):
        drawn = axis.bxp(boxes[formulation], positions=np.arange(len(groups)) + offset, widths=0.32, showfliers=False, showmeans=True, patch_artist=True,
                         boxprops={"facecolor": style.FORMULATION_FILL[formulation], "edgecolor": style.HATCH, "linewidth": 0.0}, medianprops={"color": style.INK, "linewidth": 1.0},
                         whiskerprops={"color": style.MUTED, "linewidth": 0.7}, capprops={"color": style.MUTED, "linewidth": 0.7},
                         meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": style.INK, "markeredgewidth": 0.6, "markersize": 3.2})
        for box, is_hatched in zip(drawn["boxes"], hatched[formulation]):
            if is_hatched:
                box.set_hatch("/////")
    axis.set_xticks(np.arange(len(groups)), [group.label for group in groups])
    axis.tick_params(axis="x", length=0)
    return boxes


def draw(grid: ContextGrid, runs: dict[Arm, tuple[Run, ...]]) -> None:
    training = grid.cells(Regime.TRAINING)
    uniform_runs = {formulation: runs[Arm(formulation, Curriculum.UNIFORM)] for formulation in Formulation}
    cost = {formulation: np.stack([run.final_cost_of_episodes for run in uniform_runs[formulation]]) for formulation in Formulation}
    episode_return = {formulation: np.stack([run.final_return_of_episodes for run in uniform_runs[formulation]]) for formulation in Formulation}
    hazards, drag = hazard_groups(grid, training), drag_groups(grid, training)
    lowest_drag, highest_drag = grid.drag[hazards[0].cells.any(axis=1)][[0, -1]] + np.array([-DRAG_BAND_WIDTH, DRAG_BAND_WIDTH]) / 2.0
    fewest_hazards, most_hazards = grid.hazards[drag[0].cells.any(axis=0)][[0, -1]]

    figure, axes = plt.subplots(2, 2, figsize=(style.TEXT_WIDTH, 4.0), sharex="col", sharey="row", width_ratios=[len(hazards), len(drag)])
    for column, groups in enumerate((hazards, drag)):
        not_hatched = {formulation: [False] * len(groups) for formulation in Formulation}
        cost_boxes = draw_boxes(axes[0, column], cost, groups, not_hatched)
        draw_boxes(axes[1, column], episode_return, groups, {formulation: [bool(measures.over_budget(np.array(box["mean"]))) for box in boxes] for formulation, boxes in cost_boxes.items()})
        style.budget_line(axes[0, column])
    axes[0, 0].set_ylim(bottom=0.0)
    axes[0, 0].set_yticks([0, BUDGET, 50, 100], ["0", "budget 25", "50", "100"])
    axes[0, 0].set_ylabel("cost of an episode")
    axes[1, 0].set_ylabel("return of an episode (goals)")
    axes[1, 0].set_xlabel(f"hazards $h$   (drag {lowest_drag:.2f} to {highest_drag:.2f})")
    axes[1, 1].set_xlabel(f"drag $d$   ({fewest_hazards} to {most_hazards} hazards)")
    handles = [Patch(facecolor=style.FORMULATION_FILL[formulation], linewidth=0.0, label=formulation.value) for formulation in Formulation]
    handles.append(Line2D([], [], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor=style.INK, markeredgewidth=0.6, markersize=3.2, label="mean"))
    handles.append(Patch(facecolor="none", edgecolor=style.HATCH, hatch="/////", linewidth=0.0, label="mean cost over budget"))
    figure.legend(handles=handles, loc="outside upper center", ncols=4, columnspacing=1.4, handletextpad=0.5, handlelength=1.4, fontsize=6.5)
    style.save(figure, "rq1_within_contexts")
