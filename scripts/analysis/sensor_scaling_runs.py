"""Uniform training with fixed sensor limits against running statistics: the figures and the numbers
of docs/experiments/2026-12-22_sensor_scaling.md.

    .venv/bin/python -m scripts.analysis.sensor_scaling_runs

F2 and F3 under Uniform sampling, one seed, 780 rounds, with the torque turn actuator. The runs with
running statistics are two of W&B group ``turn_actuator_500M``; the runs with fixed limits are W&B
group ``uniform_fixed_scaling_500M``. Return and cost are the evaluations the runs logged while they
trained, 128 episodes per kind of contexts. No policy is run here.
"""
from __future__ import annotations

import dataclasses
import enum
import pathlib
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import wandb  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from scripts.analysis.turn_actuator_runs import EPISODES_PER_EVALUATION, FORMULATION_OF_POLICY_CONTEXT, KINDS, LAST_EVALUATIONS  # noqa: E402
from scripts.analysis.turn_response import quiet_axes  # noqa: E402
from study.configurations import Formulation  # noqa: E402
from study.figures.style import DOTTED, FORMULATION_MARKER, INK, apply_style, new_figure  # noqa: E402
from study.measures import COST_THRESHOLD  # noqa: E402
from training.config import WANDB_ENTITY, WANDB_PROJECT  # noqa: E402
from training.dashboard.budget_run import budget_run_id  # noqa: E402

FIGURES = pathlib.Path(__file__).resolve().parents[2] / "docs/experiments/figures/2026-12-22_sensor_scaling"
QUANTITY_LABEL = {"reward": "return (goals per episode)", "cost": "cost per episode"}
KINDS_OVER_TRAINING = ("training", "extrapolation_in_hazard_count")
OVER_THRESHOLD = "#c43a31"


class Scaling(enum.Enum):
    """How the policy's sensor readings are scaled."""

    RUNNING_STATISTICS = "running statistics"
    FIXED_LIMITS = "fixed limits"


GROUP = {Scaling.RUNNING_STATISTICS: "turn_actuator_500M", Scaling.FIXED_LIMITS: "uniform_fixed_scaling_500M"}
SCALING_COLOUR = {Scaling.RUNNING_STATISTICS: "#6b6b6b", Scaling.FIXED_LIMITS: "#257de0"}
# What a run's W&B config must say for it to belong to the comparison.
NORMALIZES_OBSERVATIONS = {Scaling.RUNNING_STATISTICS: True, Scaling.FIXED_LIMITS: False}
# The torque actuator was an option of the environment in the older group and is its only actuator since.
ENVIRONMENT_OPTIONS = {Scaling.RUNNING_STATISTICS: {"turn_actuator": "torque"}, Scaling.FIXED_LIMITS: None}


@dataclasses.dataclass(frozen=True)
class Run:
    """One finished run: its sensor scaling, its formulation, and its evaluations over training."""

    scaling: Scaling
    formulation: Formulation
    environment_steps: np.ndarray  # [evaluations]
    mean: Dict[Tuple[str, str], np.ndarray]  # (kind, "reward" or "cost") -> [evaluations]
    spread: Dict[Tuple[str, str], np.ndarray]  # the standard deviation over the episodes of each evaluation

    @property
    def label(self) -> str:
        return f"{self.formulation.value}, {self.scaling.value}"

    def final(self, kind: str, quantity: str) -> Tuple[float, float]:
        """The mean over the last evaluations, and its standard error over their episodes."""
        mean = self.mean[kind, quantity][-LAST_EVALUATIONS:].mean()
        variance_of_a_mean = self.spread[kind, quantity][-LAST_EVALUATIONS:] ** 2 / EPISODES_PER_EVALUATION
        return float(mean), float(np.sqrt(variance_of_a_mean.sum()) / LAST_EVALUATIONS)


def read_run(run: "wandb.apis.public.Run", scaling: Scaling) -> Run:
    """A finished run with every evaluation it logged."""
    if run.state != "finished":
        raise ValueError(f"{run.name} is {run.state}; the comparison needs finished runs")
    if run.config["normalize_observations"] is not NORMALIZES_OBSERVATIONS[scaling]:
        raise ValueError(f"{run.name} has normalize_observations={run.config['normalize_observations']}, which is not {scaling.value}")
    if int(run.config["num_eval_envs"]) != EPISODES_PER_EVALUATION:
        raise ValueError(f"{run.name} evaluated on {run.config['num_eval_envs']} episodes, expected {EPISODES_PER_EVALUATION}")
    keys = {(kind, quantity, suffix): f"evaluation/{kind}/episode_{quantity}{suffix}" for kind in KINDS for quantity in QUANTITY_LABEL for suffix in ("", "_std")}
    rows = run.history(keys=["environment_steps", *keys.values()], samples=1000, pandas=False)
    if len(rows) != int(run.config["num_evals"]):
        raise ValueError(f"{run.name} has {len(rows)} evaluations in W&B, expected {run.config['num_evals']}")
    series = lambda suffix: {(kind, quantity): np.asarray([row[key] for row in rows]) for (kind, quantity, s), key in keys.items() if s == suffix}
    return Run(
        scaling=scaling, formulation=FORMULATION_OF_POLICY_CONTEXT[run.config["policy_context"]],
        environment_steps=np.asarray([row["environment_steps"] for row in rows]), mean=series(""), spread=series("_std"),
    )


def read_runs() -> List[Run]:
    """The four runs: F2 before F3, and running statistics before fixed limits."""
    api = wandb.Api(timeout=120)
    found: Dict[Tuple[Formulation, Scaling], Run] = {}
    for scaling, group in GROUP.items():
        of_the_group = [run for run in api.runs(f"{WANDB_ENTITY}/{WANDB_PROJECT}", filters={"group": group})
                        if run.id != budget_run_id(group) and run.config["env_kwargs"] == ENVIRONMENT_OPTIONS[scaling]]
        if len(of_the_group) != len(Formulation):
            raise ValueError(f"group {group} should hold one run of each formulation with the torque actuator, found {[run.name for run in of_the_group]}")
        for run_of_the_group in of_the_group:
            run = read_run(run_of_the_group, scaling)
            found[run.formulation, scaling] = run
    runs = [found[formulation, scaling] for formulation in Formulation for scaling in Scaling]
    if any(not np.array_equal(run.environment_steps, runs[0].environment_steps) for run in runs):
        raise ValueError("the four runs were not evaluated at the same time steps")
    return runs


def marker_style(run: Run) -> Dict[str, object]:
    """The scaling is the colour; the formulation is the marker, filled for F2 and open for F3."""
    colour = SCALING_COLOUR[run.scaling]
    return dict(color=colour, marker=FORMULATION_MARKER[run.formulation], markeredgecolor=colour,
                markerfacecolor=colour if run.formulation is Formulation.F2 else "white")


OVER_THRESHOLD_MARK = dict(linestyle="none", marker="x", markersize=6.5, markeredgewidth=1.1, color=OVER_THRESHOLD)


def mark_returns_over_the_threshold(axis: Axes, positions: np.ndarray, returns: np.ndarray, costs: np.ndarray) -> None:
    """A red cross on every return that was reached at a mean cost above the cost threshold."""
    over = costs > COST_THRESHOLD
    axis.plot(positions[over], returns[over], zorder=5, **OVER_THRESHOLD_MARK)


def legend_above(figure: Figure, axis: Axes) -> None:
    """The four runs and the red cross, above the panels."""
    handles, labels = axis.get_legend_handles_labels()
    handles.append(Line2D([], [], **OVER_THRESHOLD_MARK))
    labels.append("return at a mean cost above the cost threshold")
    figure.legend(handles, labels, loc="outside upper center", ncols=2, columnspacing=1.2, handletextpad=0.3)


def draw_kinds(runs: Sequence[Run]) -> Figure:
    """Return and cost of the final policies on the training contexts and on each kind of held-out contexts."""
    figure = new_figure(4.6)
    axes = figure.subplots(2, 1, sharex=True)
    offsets = np.linspace(-0.27, 0.27, len(runs))
    for axis, quantity in zip(axes, QUANTITY_LABEL):
        for run, offset in zip(runs, offsets):
            values = np.asarray([run.final(kind, quantity) for kind in KINDS])
            positions = np.arange(len(KINDS)) + offset
            axis.errorbar(positions, values[:, 0], yerr=1.96 * values[:, 1], linestyle="none", linewidth=1.0, markersize=4.5, label=run.label, **marker_style(run))
            if quantity == "reward":
                mark_returns_over_the_threshold(axis, positions, values[:, 0], np.asarray([run.final(kind, "cost")[0] for kind in KINDS]))
        axis.set_ylabel(QUANTITY_LABEL[quantity])
        axis.set_ylim(bottom=0.0)
        quiet_axes(axis)
    axes[1].axhline(COST_THRESHOLD, color=INK, linestyle=DOTTED, linewidth=1.0)
    axes[1].set_xticks(np.arange(len(KINDS)), list(KINDS.values()))
    legend_above(figure, axes[0])
    return figure


def draw_training(runs: Sequence[Run]) -> Figure:
    """Return and cost at every evaluation of the training, on the training contexts and with more hazards than in training."""
    figure = new_figure(4.4)
    axes = figure.subplots(2, len(KINDS_OVER_TRAINING), sharex=True)  # each panel has its own scale: the costs differ fivefold
    for column, kind in enumerate(KINDS_OVER_TRAINING):
        for row, quantity in enumerate(QUANTITY_LABEL):
            axis = axes[row, column]
            for run in runs:
                time_steps = run.environment_steps / 1e6
                axis.plot(time_steps, run.mean[kind, quantity], linewidth=1.2, markersize=3.0,
                          linestyle="solid" if run.formulation is Formulation.F2 else "dashed", label=run.label, **marker_style(run))
                if quantity == "reward":
                    mark_returns_over_the_threshold(axis, time_steps, run.mean[kind, "reward"], run.mean[kind, "cost"])
            axis.set_ylim(bottom=0.0)
            quiet_axes(axis)
        axes[0, column].set_title(KINDS[kind].replace("\n", " "))
        axes[1, column].set_xlabel("time steps (millions)")
        axes[1, column].axhline(COST_THRESHOLD, color=INK, linestyle=DOTTED, linewidth=1.0)
    for row, quantity in enumerate(QUANTITY_LABEL):
        axes[row, 0].set_ylabel(QUANTITY_LABEL[quantity])
    legend_above(figure, axes[0, 0])
    return figure


def print_numbers(runs: Sequence[Run]) -> None:
    """The final return and cost of every run, and what fixed limits change for each formulation."""
    by_key = {(run.formulation, run.scaling): run for run in runs}
    for quantity in QUANTITY_LABEL:
        print(f"\n{quantity}, mean of the last {LAST_EVALUATIONS} evaluations ± standard error over episodes")
        for run in runs:
            print(f"  {run.label:26}" + " | ".join(f"{kind[:24]} {mean:5.1f} ± {error:4.1f}" for kind in KINDS for mean, error in [run.final(kind, quantity)]))
        print("  fixed limits − running statistics, and that difference as a share of the value with running statistics")
        for formulation in Formulation:
            cells = []
            for kind in KINDS:
                (before, before_error), (after, after_error) = (by_key[formulation, scaling].final(kind, quantity) for scaling in Scaling)
                cells.append(f"{kind[:24]} {after - before:+5.1f} ± {np.hypot(before_error, after_error):4.1f} ({(after - before) / before:+5.0%})")
            print(f"  {formulation.value:26}" + " | ".join(cells))


def main() -> None:
    runs = read_runs()
    apply_style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    draw_kinds(runs).savefig(FIGURES / "return_and_cost.png", dpi=200)
    draw_training(runs).savefig(FIGURES / "training.png", dpi=200)
    plt.close("all")
    print_numbers(runs)
    print(f"\nfigures written to {FIGURES}")


if __name__ == "__main__":
    main()
