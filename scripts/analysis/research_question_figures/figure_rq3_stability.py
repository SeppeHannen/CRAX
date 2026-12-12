"""RQ3: the curriculum, the multiplier and the cost at three probes on one time axis, and two stability numbers per arm."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

from scripts.analysis.research_question_figures import measures, style
from scripts.analysis.research_question_figures.context_space import BUDGET, HAZARD_INTERPOLATION, ContextGrid, Probe
from scripts.analysis.research_question_figures.figure_training_strip import MOMENTS
from scripts.analysis.research_question_figures.synthetic_runs import ARMS, WARM_UP_STEPS, Arm, Curriculum, Formulation, Run

SHOWN_CURRICULUM = Curriculum.PLR
SHOWN_SEED = 0
SAMPLING_SCALE = LinearSegmentedColormap.from_list("sampling", ["#ffffff", style.CURRICULUM_COLOUR[SHOWN_CURRICULUM]])
PROBE_OFFSETS = (0.22, 0.0, -0.22)  # in the order of the probes, so three marks on one row do not hide each other


def at_probe(values: np.ndarray, probe: Probe) -> np.ndarray:
    return values[..., probe.drag_index, probe.hazard_index]


def draw_time_series(axes: np.ndarray, run: Run, grid: ContextGrid) -> None:
    """One run, three rows on one time axis: where the curriculum sampled, the multiplier, the cost at the probes."""
    steps = run.environment_steps
    sampling_axis, multiplier_axis, cost_axis = axes
    hazard_share = run.sampling.sum(axis=1)  # [T, H]: the share of the sampled contexts at each hazard count
    step_edges = np.append(steps - (steps[1] - steps[0]), steps[-1])
    sampling_axis.pcolormesh(step_edges, grid.hazard_edges, hazard_share.T, cmap=SAMPLING_SCALE, norm=Normalize(0.0, 0.25), rasterized=True)
    sampling_axis.set_ylim(-0.5, 17.5)
    sampling_axis.set_yticks([0, 8, 16])
    sampling_axis.axhspan(HAZARD_INTERPOLATION[0] - 0.5, HAZARD_INTERPOLATION[1] + 0.5, color=style.HELD_OUT_FILL, linewidth=0.0)
    sampling_axis.text(steps[-1] / 2.0, float(np.mean(HAZARD_INTERPOLATION)), "held out", ha="center", va="center", fontsize=5, color=style.MUTED)
    for probe, colour in zip(grid.probes, style.PROBE_COLOURS, strict=True):
        sampling_axis.plot(1.0, grid.hazards[probe.hazard_index], marker="<", markersize=3.5, color=colour, markeredgecolor=style.INK,
                           markeredgewidth=0.3, transform=sampling_axis.get_yaxis_transform(), clip_on=False)

    evaluations = run.evaluation_rounds
    for probe, colour in zip(grid.probes, style.PROBE_COLOURS, strict=True):
        if run.arm.formulation is Formulation.F2:
            multiplier_axis.plot(steps, at_probe(run.multiplier, probe), color=colour)
        cost_axis.plot(steps[evaluations], at_probe(run.cost, probe)[evaluations], color=colour, marker="o", markersize=1.8)
    if run.arm.formulation is Formulation.F0:
        multiplier_axis.plot(steps, at_probe(run.multiplier, grid.probes[0]), color=style.INK)
    multiplier_axis.set_ylim(0.0, 6.6)
    style.budget_line(cost_axis)
    cost_axis.set_ylim(0.0, 75.0)
    cost_axis.set_yticks([0, BUDGET, 50], ["0", "budget 25", "50"])
    for axis in axes:
        axis.axvspan(0.0, WARM_UP_STEPS, color="#000000", alpha=0.05, linewidth=0)
        axis.set_xlim(0.0, steps[-1])
        axis.set_xticks([0, 250, 500])
    cost_axis.set_xlabel("environment steps (millions)")
    cost_axis.plot(MOMENTS, np.zeros(len(MOMENTS)), marker="^", markersize=3, linestyle="none", color=style.INK, transform=cost_axis.get_xaxis_transform(), clip_on=False)


def multiplier_variation_at(probe: Probe, seeds: tuple[Run, ...]) -> measures.Estimate:
    """S(lambda) of the multiplier at a probe after warm-up, over the seeds of an arm."""
    return measures.estimate(np.array([measures.multiplier_variation(at_probe(run.multiplier, probe)[run.environment_steps > WARM_UP_STEPS]) for run in seeds]))


def excess_violation_at(probe: Probe, seeds: tuple[Run, ...]) -> measures.Estimate:
    """The mean over the checkpoints after warm-up of the cost above the budget at a probe, over the seeds of an arm."""
    per_seed = []
    for run in seeds:
        checkpoints = run.evaluation_rounds[run.environment_steps[run.evaluation_rounds] > WARM_UP_STEPS]
        per_seed.append(measures.excess_violation_over_checkpoints(at_probe(run.cost, probe)[checkpoints]))
    return measures.estimate(np.array(per_seed))


def draw_per_arm(axis: Axes, grid: ContextGrid, per_probe: dict[Arm, dict[str, measures.Estimate]], one_value_under_f0: bool) -> None:
    """One row per arm with a mark per probe. ``one_value_under_f0``: the number is the same at every probe under F0, so it gets one mark."""
    for position, arm in enumerate(ARMS):
        row = -position - 0.6 * (arm.formulation is Formulation.F2)
        if one_value_under_f0 and arm.formulation is Formulation.F0:
            style.interval_mark(axis, per_probe[arm][grid.probes[0].name], row, style.INK, "D")
            continue
        for probe, offset, colour in zip(grid.probes, PROBE_OFFSETS, style.PROBE_COLOURS, strict=True):
            style.interval_mark(axis, per_probe[arm][probe.name], row + offset, colour, "o")
    axis.set_yticks([-position - 0.6 * (arm.formulation is Formulation.F2) for position, arm in enumerate(ARMS)], [arm.label.replace(" · ", " ") for arm in ARMS])
    axis.tick_params(axis="y", length=0, labelcolor=style.INK)
    axis.set_ylim(-6.1, 0.6)


def draw(grid: ContextGrid, runs: dict[Arm, tuple[Run, ...]]) -> None:
    figure = plt.figure(figsize=(style.TEXT_WIDTH, 4.3))
    time_series, per_arm = figure.subfigures(1, 2, width_ratios=[2.25, 1.0])
    time_axes = time_series.subplots(3, 2, height_ratios=[0.8, 1.0, 1.2])
    for column, formulation in enumerate(Formulation):
        axes = time_axes[:, column]
        draw_time_series(axes, runs[Arm(formulation, SHOWN_CURRICULUM)][SHOWN_SEED], grid)
        axes[0].set_title(f"{formulation.value} with {SHOWN_CURRICULUM.value}, one seed", fontsize=8, fontweight="bold")
        for axis in axes[:2]:
            axis.set_xticklabels([])
        if column == 0:
            axes[0].set_ylabel("hazards of the\nsampled contexts")
            axes[1].set_ylabel("multiplier $\\lambda$")
            axes[2].set_ylabel("cost at the probes")
            axes[1].text(4.0, 6.4, "warm-up", va="top", fontsize=6, color=style.MUTED)
            axes[1].text(490.0, 0.3, "one $\\lambda$ for every context", ha="right", fontsize=6)
        else:
            for axis in axes:
                axis.set_yticklabels([])
            axes[1].text(490.0, 0.3, "$\\lambda(x)$ at each probe", ha="right", fontsize=6)

    variation_axis, violation_axis = per_arm.subplots(2, 1)
    draw_per_arm(variation_axis, grid, {arm: {probe.name: multiplier_variation_at(probe, runs[arm]) for probe in grid.probes} for arm in ARMS}, one_value_under_f0=True)
    variation_axis.set_title("All arms, after warm-up", fontsize=8, fontweight="bold", loc="right")
    variation_axis.set_xlabel("multiplier variation $S(\\lambda)$")
    variation_axis.set_xlim(left=-0.001)
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=4, color=colour, label=probe.name) for probe, colour in zip(grid.probes, style.PROBE_COLOURS, strict=True)]
    handles.append(Line2D([], [], marker="D", linestyle="none", markersize=4, color=style.INK, label="the one $\\lambda$ of F0"))
    handles.append(Line2D([], [], marker="^", linestyle="none", markersize=3.5, color=style.INK, label="a moment of the strip"))
    time_series.legend(handles=handles, loc="outside lower center", ncols=5, title="probe context (drag 1.275)", title_fontsize=6.5, fontsize=6.5, columnspacing=0.5, handletextpad=0.2)
    draw_per_arm(violation_axis, grid, {arm: {probe.name: excess_violation_at(probe, runs[arm]) for probe in grid.probes} for arm in ARMS}, one_value_under_f0=False)
    violation_axis.set_xlabel("excess violation at the probe\n(cost over the budget)")
    violation_axis.set_xlim(left=-1.5)
    style.save(figure, "rq3_stability")
