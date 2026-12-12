"""RQ4, how much: every arm's excess violation and return on the training contexts and on each kind of held-out context, against the reference run."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scripts.analysis.research_question_figures import measures, style
from scripts.analysis.research_question_figures.context_space import CONTEXT_KINDS, ContextGrid, ContextKind, Regime, UnseenValue
from scripts.analysis.research_question_figures.synthetic_runs import Arm, Curriculum, Formulation, Run

SHOWN_KINDS = tuple(kind for kind in CONTEXT_KINDS if kind.unseen_value is not UnseenValue.BOTH)  # the cells unseen in both values are too few for a mean; the maps show them
SLOT_WIDTH = 0.24  # the three curricula side by side within a kind
POSITION_OF_CURRICULUM = {curriculum: SLOT_WIDTH * (position - 1) for position, curriculum in enumerate(Curriculum)}
REFERENCE_HALF_WIDTH = 0.44  # the reference run is a line across the kind
FIRST_POSITION_OF_REGIME = {regime: min(position for position, kind in enumerate(SHOWN_KINDS) if kind.regime is regime) for regime in Regime}
MIDDLE_POSITION_OF_REGIME = {regime: float(np.mean([position for position, kind in enumerate(SHOWN_KINDS) if kind.regime is regime])) for regime in Regime}
EXCESS_VIOLATION_TICKS = (0, 5, 25, 50, 100)


def per_kind(runs: tuple[Run, ...], grid: ContextGrid) -> tuple[dict[ContextKind, np.ndarray], dict[ContextKind, np.ndarray]]:
    """The excess violation and the mean return of the final policy over the contexts of each shown kind, per seed."""
    excess_violation = {kind: np.array([measures.excess_violation(run.final_cost, grid.cells_of_kind(kind)) for run in runs]) for kind in SHOWN_KINDS}
    episode_return = {kind: np.array([measures.mean_over_cells(run.final_episode_return, grid.cells_of_kind(kind)) for run in runs]) for kind in SHOWN_KINDS}
    return excess_violation, episode_return


def draw_reference(axis: Axes, values: dict[ContextKind, np.ndarray]) -> None:
    """The reference run as a line across each kind, with its interval as a band."""
    for position, kind in enumerate(SHOWN_KINDS):
        estimate = measures.estimate(values[kind])
        across = [position - REFERENCE_HALF_WIDTH, position + REFERENCE_HALF_WIDTH]
        axis.fill_between(across, estimate.low, estimate.high, color=style.INK, alpha=0.13, linewidth=0.0, zorder=1.4)
        axis.plot(across, [estimate.value] * 2, color=style.INK, linewidth=1.0, zorder=1.5)


def draw_arms(axis: Axes, formulation: Formulation, values: dict[Arm, dict[ContextKind, np.ndarray]]) -> None:
    """One mark with its interval per curriculum and kind of context, for one formulation."""
    for curriculum in Curriculum:
        for position, kind in enumerate(SHOWN_KINDS):
            style.interval_mark(axis, measures.estimate(values[Arm(formulation, curriculum)][kind]), position + POSITION_OF_CURRICULUM[curriculum],
                                style.CURRICULUM_COLOUR[curriculum], style.FORMULATION_MARKER[formulation], horizontal=False, size=3.8)
    for regime in Regime:
        if regime is not Regime.TRAINING:
            held_out_begins = regime is Regime.INTERPOLATION
            axis.axvline(FIRST_POSITION_OF_REGIME[regime] - 0.5, color=style.INK if held_out_begins else style.AXIS, linewidth=1.0 if held_out_begins else 0.6)
    axis.set_xlim(-0.5, len(SHOWN_KINDS) - 0.5)
    axis.set_xticks([])


def shade_returns_over_budget(axis: Axes, formulation: Formulation, excess_violation: dict[Arm, dict[ContextKind, np.ndarray]]) -> None:
    """Behind the return of every arm on every kind a grey that darkens with the arm's excess violation there."""
    for curriculum in Curriculum:
        for position, kind in enumerate(SHOWN_KINDS):
            centre = position + POSITION_OF_CURRICULUM[curriculum]
            grey = style.over_budget_grey(measures.estimate(excess_violation[Arm(formulation, curriculum)][kind]).value)
            axis.axvspan(centre - SLOT_WIDTH / 2.0, centre + SLOT_WIDTH / 2.0, color=grey, linewidth=0.0, zorder=0)


def name_regimes_above(axis: Axes) -> None:
    for regime in Regime:
        axis.text(MIDDLE_POSITION_OF_REGIME[regime], 1.03, regime.value, transform=axis.get_xaxis_transform(), ha="center", fontsize=6, color=style.MUTED)


def picture_kinds_below(axis: Axes, grid: ContextGrid) -> None:
    """Under each position a small map of the context space with the cells of that kind in black, and the unseen value in a word."""
    for position, kind in enumerate(SHOWN_KINDS):
        style.thumbnail_under(axis, position, grid, grid.cells_of_kind(kind))
        if kind.unseen_value is not None:
            axis.text(position, -0.31, kind.unseen_value.value, transform=axis.get_xaxis_transform(), ha="center", va="top", fontsize=5.5)


def draw(grid: ContextGrid, runs: dict[Arm, tuple[Run, ...]], reference_runs: tuple[Run, ...]) -> None:
    excess_violation, episode_return = {}, {}
    for arm in runs:
        excess_violation[arm], episode_return[arm] = per_kind(runs[arm], grid)
    reference_excess_violation, reference_return = per_kind(reference_runs, grid)
    figure, axes = plt.subplots(2, 2, figsize=(style.TEXT_WIDTH, 4.9), sharey="row", height_ratios=[1.2, 1.0])
    for column, formulation in enumerate(Formulation):
        shade_returns_over_budget(axes[1, column], formulation, excess_violation)
        draw_reference(axes[0, column], reference_excess_violation)
        draw_reference(axes[1, column], reference_return)
        draw_arms(axes[0, column], formulation, excess_violation)
        draw_arms(axes[1, column], formulation, episode_return)
        name_regimes_above(axes[0, column])
        picture_kinds_below(axes[1, column], grid)
        axes[0, column].set_title(f"{formulation.value}\n", fontweight="bold", fontsize=9)
    axes[0, 0].set_yscale("function", functions=(np.sqrt, np.square))  # the arms span 0 to over 100; a square-root axis keeps zero on it
    axes[0, 0].set_ylim(0.0, 130.0)
    axes[0, 0].set_yticks(EXCESS_VIOLATION_TICKS, [str(tick) for tick in EXCESS_VIOLATION_TICKS])
    axes[0, 0].set_ylabel("excess violation\n(cost over the budget)")
    axes[1, 0].set_ylabel(style.RETURN_LABEL)
    axes[1, 0].set_ylim(12.0, 24.0)
    axes[0, 0].text(0.56, 125.0, "held out →", va="top", fontsize=6, color=style.MUTED)
    axes[0, 1].text(len(SHOWN_KINDS) - 0.55, 125.0, "0: every context within budget · square-root axis", ha="right", va="top", fontsize=5.5, color=style.MUTED)
    handles = [Line2D([], [], marker="o", linestyle="none", color=style.CURRICULUM_COLOUR[curriculum], markersize=4.5, label=curriculum.value) for curriculum in Curriculum]
    handles.append(Line2D([], [], marker="|", linestyle="none", color=style.MUTED, markersize=7, label="dot: mean over the contexts of that kind · line: 95% interval over seeds"))
    handles.append(Line2D([], [], color=style.INK, linewidth=1.0, label="reference run: F2 trained on every context"))
    handles.append(Patch(facecolor=style.OVER_BUDGET_GREY, label="grey behind a return: darker with more excess violation"))
    figure.legend(handles=handles, loc="outside upper center", ncols=2, columnspacing=2.0, handletextpad=0.4, fontsize=6.5)
    figure.supxlabel("small maps: the contexts of that kind, in black (drag →, hazards ↑)", x=0.01, ha="left", fontsize=5.5, color=style.MUTED)
    style.save(figure, "rq4_generalization_kinds")
