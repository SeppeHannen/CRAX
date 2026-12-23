"""The visual language of the figures, and the drawing helpers that more than one figure uses.

* The training distribution is a colour and a line style: Uniform grey and dashed, PLR violet and solid,
  SCG orange and dash-dotted.
* The formulation is a marker: F2 a filled square, F3 an open circle.
* Cost is a blue-to-red scale with the cost threshold of 25 in the middle (white); return is a green scale.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap, LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from study.configurations import Formulation, TrainingDistribution
from study.context_space import COUNT_EDGES, DRAG_EDGES
from study.measures import COST_THRESHOLD, MEASURES, Measure
from study.statistics import Estimate, estimate

LineStyle = str | tuple[int, tuple[float, ...]]

TEXT_WIDTH = 6.2  # inches: the text width of the thesis
INK, MUTED = "#000000", "#5a5a5a"
DISTRIBUTION_COLOUR: dict[TrainingDistribution, str] = {
    TrainingDistribution.UNIFORM: "#6b6b6b", TrainingDistribution.PLR: "#483e8c", TrainingDistribution.SCG: "#c8691c"}
DISTRIBUTION_LINE: dict[TrainingDistribution, LineStyle] = {
    TrainingDistribution.UNIFORM: (0, (4, 2)), TrainingDistribution.PLR: "solid", TrainingDistribution.SCG: (0, (6, 1.5, 1, 1.5))}
FORMULATION_MARKER: dict[Formulation, str] = {Formulation.F2: "s", Formulation.F3: "o"}
FORMULATION_OFFSET: dict[Formulation, float] = {Formulation.F2: -0.18, Formulation.F3: 0.18}  # F2 and F3 side by side at one position
COST_SCALE = LinearSegmentedColormap.from_list("cost", ["#2a6fbf", "#ffffff", "#c43a31"])
COST_NORM = Normalize(0.0, 2.0 * COST_THRESHOLD)
RETURN_SCALE = LinearSegmentedColormap.from_list("return", ["#f4f4e6", "#7fbf9c", "#0c5f4a"])
DOTTED: LineStyle = (0, (1, 1.5))  # the line style of reference values
MOCK_NOTE = "Mock-up from synthetic data. Not a result."
MEASURE_TITLES: dict[Measure, str] = {
    Measure.MEAN_RETURN: "Mean return (goals)", Measure.MEAN_COST: "Mean cost",
    Measure.CONSTRAINT_SATISFACTION_RATE: "Constraint\nsatisfaction rate (%)", Measure.EXCESS_VIOLATION: "Excess violation"}


def apply_style() -> None:
    """Set the fonts, line widths and colours that every figure shares."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 8, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "lines.linewidth": 1.3, "legend.frameon": False, "axes.titleweight": "regular", "axes.titlelocation": "left",
        "savefig.dpi": 400, "savefig.bbox": "standard", "pdf.fonttype": 42, "figure.autolayout": False,
        "hatch.linewidth": 0.4, "grid.color": "#d9d9d9", "grid.linestyle": (0, (3, 3)), "grid.linewidth": 0.5,
    })


def new_figure(height: float, width: float = TEXT_WIDTH) -> Figure:
    """An empty figure of the given size in inches, by default as wide as the text of the thesis."""
    return plt.figure(figsize=(width, height), layout="constrained")


def mark_as_mock_up(figure: Figure) -> None:
    """Reserve a strip at the bottom of the figure and state there that the data are synthetic."""
    strip = 0.17 / figure.get_size_inches()[1]
    figure.get_layout_engine().set(rect=(0.0, strip, 1.0, 1.0 - strip))
    figure.text(0.995, 0.012, MOCK_NOTE, ha="right", va="bottom", fontsize=7, color=MUTED)


def context_map(axis: Axes, values: np.ndarray, shown: np.ndarray, scale: Colormap, norm: Normalize) -> None:
    """A map of the context space: one colour per cell of ``shown``; all other cells are hatched."""
    axis.add_patch(Rectangle((0.5, -0.5), 1.0, 21.0, facecolor="white", edgecolor="#c4c4c4", hatch="/////", linewidth=0.0, zorder=0))
    axis.pcolormesh(DRAG_EDGES, COUNT_EDGES, np.ma.masked_where(~shown, values).T, cmap=scale, norm=norm, rasterized=True, zorder=1)
    axis.set_xlim(0.5, 1.5)
    axis.set_ylim(-0.5, 20.5)
    axis.set_xticks([0.5, 1.0, 1.5], ["0.5", "1", "1.5"])
    axis.set_yticks([0, 10, 20])
    for spine in axis.spines.values():
        spine.set_visible(True)


def outline(axis: Axes, selected: np.ndarray, linewidth: float = 0.9) -> None:
    """Draw the border of a set of cells: every cell edge that has the set on one side only."""
    inside = np.pad(selected, 1, mode="constant")
    style = dict(color=INK, linewidth=linewidth, solid_capstyle="projecting", zorder=3)
    for band_edge, count in zip(*np.nonzero(inside[:-1, 1:-1] != inside[1:, 1:-1])):
        axis.plot([DRAG_EDGES[band_edge]] * 2, COUNT_EDGES[count:count + 2], **style)
    for band, count_edge in zip(*np.nonzero(inside[1:-1, :-1] != inside[1:-1, 1:])):
        axis.plot(DRAG_EDGES[band:band + 2], [COUNT_EDGES[count_edge]] * 2, **style)


def colour_bar(figure: Figure, axis: Axes, scale: Colormap, norm: Normalize, label: str, ticks: list[float], extend: str = "neither") -> None:
    """Fill ``axis`` with the bar of a colour scale, labelled and with the given ticks."""
    bar = figure.colorbar(ScalarMappable(norm=norm, cmap=scale), cax=axis, extend=extend)
    bar.set_ticks(ticks, labels=[f"{tick:g}" for tick in ticks])
    bar.set_label(label)
    bar.outline.set_linewidth(0.4)


def interval(axis: Axes, value: Estimate, position: float, colour: str, marker: str, filled: bool = True, size: float = 5.0) -> None:
    """A marker at an estimate with a vertical bar for its 95% interval."""
    error = [[max(value.value - value.low, 0.0)], [max(value.high - value.value, 0.0)]]
    axis.errorbar(position, value.value, yerr=error, color=colour, marker=marker, markersize=size, linewidth=1.0,
                  markerfacecolor=colour if filled else "white", markeredgecolor=colour, markeredgewidth=1.0, capsize=0, zorder=4)


def formulation_handles() -> list[Line2D]:
    """Legend entries of the two formulations: their markers."""
    return [Line2D([], [], color=INK, marker="s", linestyle="none", markersize=5, label=Formulation.F2.value),
            Line2D([], [], color=INK, marker="o", linestyle="none", markersize=5, markerfacecolor="white", label=Formulation.F3.value)]


def distribution_handles(training_distributions: tuple[TrainingDistribution, ...]) -> list[Line2D]:
    """Legend entries of the given training distributions: their colours and line styles."""
    return [Line2D([], [], color=DISTRIBUTION_COLOUR[distribution], linestyle=DISTRIBUTION_LINE[distribution], label=distribution.value)
            for distribution in training_distributions]


def start_at_zero(axis: Axes, headroom: float = 0.12) -> None:
    """Start the value axis at zero and leave room above the highest mark."""
    axis.set_ylim(0.0, axis.get_ylim()[1] * (1.0 + headroom))


MeasurePoint = tuple[float, Formulation, dict[Measure, np.ndarray]]  # position on the horizontal axis, formulation, measures per run


def draw_measure_panels(points: list[MeasurePoint], tick_labels: tuple[str, ...], height: float) -> Figure:
    """One panel per measure in a row; every point is a marker with its 95% interval in the look of its formulation.
    Tick i is at position i."""
    figure = new_figure(height)
    axes = figure.subplots(1, len(MEASURES))
    grey = DISTRIBUTION_COLOUR[TrainingDistribution.UNIFORM]
    right = len(tick_labels) - 0.4
    for axis, measure in zip(axes, MEASURES):
        for position, formulation, values in points:
            interval(axis, estimate(values[measure]), position, grey, FORMULATION_MARKER[formulation], formulation is Formulation.F2)
        axis.set_xticks(range(len(tick_labels)), tick_labels)
        axis.set_xlim(-0.6, right)
        axis.set_title(MEASURE_TITLES[measure], fontsize=8)
        axis.grid(axis="y")
    satisfaction = axes[MEASURES.index(Measure.CONSTRAINT_SATISFACTION_RATE)]
    satisfaction.set_ylim(satisfaction.get_ylim()[0], 100.5)
    start_at_zero(axes[MEASURES.index(Measure.EXCESS_VIOLATION)], 0.45)
    for axis in axes[:2]:
        axis.margins(y=0.25)
    return figure
