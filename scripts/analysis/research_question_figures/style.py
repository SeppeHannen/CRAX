"""One visual language for the figures of the research questions.

* Formulation is a place and a shape: F0 left or on top, with circles; F2 right or below, with squares.
* Curriculum is a colour: Uniform grey and dashed (the baseline), PLR violet, SCG orange.
* Cost is the blue-to-red scale with the budget in the middle; return (goals per episode) is the green scale.
* A probe context is a shade of grey: light for few hazards, black for many.
* A return that was reached over budget is marked: hatched on a map or a box, and behind a mean over contexts a
  grey that darkens with the excess violation of those contexts.
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Colormap, LinearSegmentedColormap, ListedColormap, Normalize  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from scripts.analysis.research_question_figures.context_space import BUDGET, DRAG_RANGE, HAZARD_RANGE, ContextGrid  # noqa: E402
from scripts.analysis.research_question_figures.measures import Estimate  # noqa: E402
from scripts.analysis.research_question_figures.synthetic_runs import Curriculum, Formulation  # noqa: E402

FIGURES = pathlib.Path(__file__).resolve().parents[3] / "docs/acl/design/figures/research_questions"
TEXT_WIDTH = 6.2  # inches: the text width of the thesis

INK, MUTED, AXIS, HELD_OUT_FILL = "#191919", "#666666", "#b9b9b9", "#f1f1f1"
HATCH = "#4a4a4a"  # lighter than the outline of the training set, so the two are told apart
OVER_BUDGET_GREY = "#bcbcbc"  # behind a mean return whose contexts are over budget by a whole budget or more on average
COST_SCALE = LinearSegmentedColormap.from_list("cost", ["#2a78d6", "#f0efec", "#d03b3b"])
COST_NORM = Normalize(0.0, 2.0 * BUDGET)  # the budget is the middle of the scale
RETURN_SCALE = LinearSegmentedColormap.from_list("return", ["#f3f2e9", "#8cc5a8", "#0d6a52"])
RETURN_NORM = Normalize(12.0, 26.0)  # goals per episode
RETURN_LABEL = "return (goals per episode)"
DRAG_LABEL = "drag $d$"  # $d$ is the symbol the thesis gives this context value

CURRICULUM_COLOUR = {Curriculum.UNIFORM: "#6b6b6b", Curriculum.PLR: "#6a4ce2", Curriculum.SCG: "#d96a00"}
CURRICULUM_LINE = {Curriculum.UNIFORM: (0, (4, 2)), Curriculum.PLR: "solid", Curriculum.SCG: "solid"}
FORMULATION_MARKER = {Formulation.F0: "o", Formulation.F2: "s"}
FORMULATION_FILL = {Formulation.F0: "#dcdcdc", Formulation.F2: "#9a9a9a"}  # of a box in a box plot
FORMULATION_WORDS = {Formulation.F0: "context-blind, aggregate constraint", Formulation.F2: "context-conditioned, per-context constraint"}
PROBE_COLOURS = ("#a3a3a3", "#666666", "#111111")  # in the order of the probes: from few hazards to many
MOCK_NOTE = "MOCK-UP · synthetic data, not a result"


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3,
        "legend.frameon": False, "figure.dpi": 200, "savefig.dpi": 300, "pdf.fonttype": 42,
        "figure.constrained_layout.use": True, "hatch.linewidth": 0.3, "hatch.color": HATCH,
    })


def save(figure: Figure, name: str) -> None:
    """Write the figure as PNG (for the write-up) and PDF (for LaTeX), marked as a mock-up."""
    figure.get_layout_engine().set(rect=(0.0, 0.03, 1.0, 0.97))  # room for the note under the panels
    figure.text(0.998, 0.004, MOCK_NOTE, ha="right", va="bottom", fontsize=5.5, color=MUTED)
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png")
    figure.savefig(FIGURES / f"{name}.pdf")
    plt.close(figure)


def budget_line(axis: Axes, horizontal: bool = True) -> None:
    """The budget as a dotted line across the axis."""
    draw = axis.axhline if horizontal else axis.axvline
    draw(BUDGET, color=INK, linewidth=0.7, linestyle=(0, (1, 2)), zorder=1)


def context_map(axis: Axes, grid: ContextGrid, values: np.ndarray, scale: Colormap, norm: Normalize, cells: np.ndarray) -> None:
    """A map of the context space with one colour per cell of ``cells``; every other cell is the pale 'held out' fill."""
    axis.set_facecolor(HELD_OUT_FILL)
    shown = np.ma.masked_where(~cells, values)
    axis.pcolormesh(grid.drag_edges, grid.hazard_edges, shown.T, cmap=scale, norm=norm, rasterized=True)
    axis.set_xlim(*DRAG_RANGE)
    axis.set_ylim(HAZARD_RANGE[0] - 0.5, HAZARD_RANGE[1] + 0.5)
    axis.set_xticks([0.5, 1.0, 1.5], ["0.5", "1", "1.5"])
    axis.set_yticks([0, 10, 20])
    for spine in axis.spines.values():
        spine.set_visible(True)


def outline_cells(axis: Axes, grid: ContextGrid, cells: np.ndarray, linewidth: float, linestyle: str | tuple[int, tuple[int, int]]) -> None:
    """Draw the border of a set of cells on a context map: every cell edge with the set on one side only. The frame of the map closes it."""
    inside = np.pad(cells, 1, mode="edge")
    for drag_edge, hazard_index in zip(*np.nonzero(inside[:-1, 1:-1] != inside[1:, 1:-1])):  # between two neighbouring drag bands
        axis.plot([grid.drag_edges[drag_edge]] * 2, grid.hazard_edges[hazard_index:hazard_index + 2], color=INK, linewidth=linewidth,
                  linestyle=linestyle, solid_capstyle="projecting", zorder=5)
    for drag_index, hazard_edge in zip(*np.nonzero(inside[1:-1, :-1] != inside[1:-1, 1:])):  # between two neighbouring hazard counts
        axis.plot(grid.drag_edges[drag_index:drag_index + 2], [grid.hazard_edges[hazard_edge]] * 2, color=INK, linewidth=linewidth,
                  linestyle=linestyle, solid_capstyle="projecting", zorder=5)


def hatch_cells(axis: Axes, grid: ContextGrid, cells: np.ndarray) -> None:
    """Hatch a set of cells on a context map."""
    for drag_index, hazard_index in zip(*np.nonzero(cells)):
        axis.fill_between(grid.drag_edges[drag_index:drag_index + 2], grid.hazard_edges[hazard_index],
                          grid.hazard_edges[hazard_index + 1], facecolor="none", edgecolor=HATCH, hatch="/////", linewidth=0.0)


def over_budget_grey(excess_violation: float) -> tuple[float, float, float, float]:
    """The grey behind a mean return: white without excess violation, darkest at an excess violation of one budget or more."""
    return LinearSegmentedColormap.from_list("over budget", ["#ffffff", OVER_BUDGET_GREY])(min(1.0, excess_violation / BUDGET))


def thumbnail_under(axis: Axes, position: float, grid: ContextGrid, cells: np.ndarray) -> None:
    """A small map of the context space under a position of the horizontal axis, with ``cells`` in black."""
    thumbnail = axis.inset_axes((position - 0.4, -0.27, 0.8, 0.22), transform=axis.get_xaxis_transform())
    thumbnail.pcolormesh(grid.drag_edges, grid.hazard_edges, cells.T.astype(float), cmap=ListedColormap(["#e4e4e4", INK]), vmin=0.0, vmax=1.0, rasterized=True)
    thumbnail.set_xticks([])
    thumbnail.set_yticks([])
    for spine in thumbnail.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.4)


def colour_bar(figure: Figure, axes: list[Axes], scale: Colormap, norm: Normalize, label: str, ticks: dict[float, str], extend: str = "neither") -> None:
    """A colour scale to the right of ``axes``."""
    bar = figure.colorbar(ScalarMappable(norm=norm, cmap=scale), ax=axes, extend=extend, fraction=0.05, aspect=14, pad=0.02)
    bar.set_ticks(list(ticks.keys()), labels=list(ticks.values()))
    bar.set_label(label)
    bar.ax.tick_params(length=2)
    bar.outline.set_visible(False)


def interval_mark(axis: Axes, estimate: Estimate, position: float, colour: str, marker: str, horizontal: bool = True, size: float = 4.5) -> None:
    """A mark at an estimate with a bar for its 95% interval."""
    error = [[estimate.value - estimate.low], [estimate.high - estimate.value]]
    if horizontal:
        axis.errorbar(estimate.value, position, xerr=error, color=colour, marker=marker, markersize=size, linewidth=1.1, markeredgecolor="white", markeredgewidth=0.5)
    else:
        axis.errorbar(position, estimate.value, yerr=error, color=colour, marker=marker, markersize=size, linewidth=1.1, markeredgecolor="white", markeredgewidth=0.5)
