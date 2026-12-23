"""The four training runs of docs/experiments/2026-12-21_turn_actuator.md: the figures and the numbers.

    .venv/bin/python -m scripts.analysis.turn_actuator_runs --wandb_directory wandb

F2 and F3 under Uniform sampling, each with the benchmark's turn actuator (a velocity servo) and
with the torque proportional to the command (W&B group ``turn_actuator_500M``). Return and cost are
the evaluations the runs logged while they trained, 128 episodes per kind of contexts; how the
policies use the turn command is read from the episodes the runs recorded, on this machine under
``--wandb_directory`` or downloaded from W&B. No policy is run here.
"""
from __future__ import annotations

import argparse
import dataclasses
import pathlib
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import wandb  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from scripts.analysis.turn_response import FIGURES, quiet_axes  # noqa: E402
from study.context_space import HeldOutKind  # noqa: E402
from study.figures.style import DOTTED, FORMULATION_MARKER, INK, apply_style, new_figure  # noqa: E402
from study.configurations import Formulation  # noqa: E402
from study.measures import COST_THRESHOLD  # noqa: E402
from training.config import WANDB_ENTITY, WANDB_PROJECT  # noqa: E402
from training.dashboard.budget_run import budget_run_id  # noqa: E402
from training.evaluation import EpisodeRecord  # noqa: E402
from training.review.library import Library, group_record_directories  # noqa: E402

GROUP = "turn_actuator_500M"
SERVO, TORQUE = "servo", "torque"
ACTUATORS = (SERVO, TORQUE)
ACTUATOR_COLOUR = {SERVO: "#257de0", TORQUE: "#00b894"}
ACTUATOR_LABEL = {SERVO: "benchmark's servo", TORQUE: "torque"}
FORMULATION_OF_POLICY_CONTEXT = {"told": Formulation.F2, "blind": Formulation.F3}
# The evaluations of a run that the thesis has a name for, in its order: evaluation name -> axis label.
KINDS: Dict[str, str] = {
    "training": "training\ncontexts",
    **{kind.name.lower(): kind.value.replace(" in ", "\nin ") for kind in HeldOutKind},
}
LAST_EVALUATIONS = 5  # the final numbers average the last five evaluations (rounds 624 to 780)
EPISODES_PER_EVALUATION = 128
TURN = 1  # the column of the action that turns the robot; column 0 is the thrust
DEAD_ZONE = 0.5  # the servo does not turn the robot for a command up to this size


@dataclasses.dataclass(frozen=True)
class Run:
    """One finished run: which policy and actuator, and its evaluations over training."""

    formulation: Formulation
    actuator: str
    run_name: str
    hours: float
    environment_steps: np.ndarray  # [evaluations]
    mean: Dict[Tuple[str, str], np.ndarray]  # (kind, "reward" or "cost") -> [evaluations]
    spread: Dict[Tuple[str, str], np.ndarray]  # the standard deviation over the episodes of each evaluation

    @property
    def label(self) -> str:
        return f"{self.formulation.value}, {ACTUATOR_LABEL[self.actuator]}"

    def final(self, kind: str, quantity: str) -> Tuple[float, float]:
        """The mean over the last evaluations, and its standard error over their episodes."""
        mean = self.mean[kind, quantity][-LAST_EVALUATIONS:].mean()
        variance_of_a_mean = self.spread[kind, quantity][-LAST_EVALUATIONS:] ** 2 / EPISODES_PER_EVALUATION
        return float(mean), float(np.sqrt(variance_of_a_mean.sum()) / LAST_EVALUATIONS)


def read_run(run: "wandb.apis.public.Run") -> Run:
    """A finished run of the group with every evaluation it logged."""
    if run.state != "finished":
        raise ValueError(f"{run.name} is {run.state}; the comparison needs four finished runs")
    if int(run.config["num_eval_envs"]) != EPISODES_PER_EVALUATION:
        raise ValueError(f"{run.name} evaluated on {run.config['num_eval_envs']} episodes, expected {EPISODES_PER_EVALUATION}")
    keys = {(kind, quantity, suffix): f"evaluation/{kind}/episode_{quantity}{suffix}" for kind in KINDS for quantity in ("reward", "cost") for suffix in ("", "_std")}
    rows = run.history(keys=["environment_steps", *keys.values()], samples=1000, pandas=False)
    if len(rows) != int(run.config["num_evals"]):
        raise ValueError(f"{run.name} has {len(rows)} evaluations in W&B, expected {run.config['num_evals']}")
    series = lambda suffix: {(kind, quantity): np.asarray([row[key] for row in rows]) for (kind, quantity, s), key in keys.items() if s == suffix}
    return Run(
        formulation=FORMULATION_OF_POLICY_CONTEXT[run.config["policy_context"]],
        actuator=TORQUE if run.config["env_kwargs"] == {"turn_actuator": "torque"} else SERVO,
        run_name=run.name, hours=float(run.summary["_runtime"]) / 3600.0,
        environment_steps=np.asarray([row["environment_steps"] for row in rows]), mean=series(""), spread=series("_std"),
    )


def read_runs() -> List[Run]:
    """The four runs, F2 before F3 and the servo before the torque."""
    runs = [read_run(run) for run in wandb.Api(timeout=120).runs(f"{WANDB_ENTITY}/{WANDB_PROJECT}", filters={"group": GROUP}) if run.id != budget_run_id(GROUP)]
    found = {(run.formulation, run.actuator): run for run in runs}
    expected = [(formulation, actuator) for formulation in Formulation for actuator in ACTUATORS]
    if len(runs) != len(expected) or set(found) != set(expected):
        raise ValueError(f"group {GROUP} should hold one run each of {expected}, found {[run.label for run in runs]}")
    return [found[key] for key in expected]


def turn_commands(library: Library, run: Run, kinds: Sequence[str]) -> np.ndarray:
    """The turn command of every step of the episodes ``run`` recorded in its last evaluations on ``kinds``."""
    first_step = run.environment_steps[-LAST_EVALUATIONS]
    chosen = [e for e in library.episodes if e.run_name == run.run_name and e.evaluation_name in kinds and e.environment_steps >= first_step]
    if not chosen:
        raise ValueError(f"no recorded episodes of {run.run_name} on {kinds}")
    return np.concatenate([EpisodeRecord.load(episode.path).action[:, TURN] for episode in chosen])


def marker_style(run: Run) -> Dict[str, object]:
    """The actuator is the colour; the formulation is the marker, filled for F2 and open for F3."""
    colour = ACTUATOR_COLOUR[run.actuator]
    return dict(color=colour, marker=FORMULATION_MARKER[run.formulation], markeredgecolor=colour,
                markerfacecolor=colour if run.formulation is Formulation.F2 else "white")


def draw_kinds(runs: Sequence[Run]) -> Figure:
    """Return and cost of the final policies on the training contexts and on each kind of held-out contexts."""
    figure = new_figure(4.6)
    axes = figure.subplots(2, 1, sharex=True)
    offsets = np.linspace(-0.27, 0.27, len(runs))
    for axis, quantity, label in zip(axes, ("reward", "cost"), ("return (goals per episode)", "cost per episode")):
        for run, offset in zip(runs, offsets):
            values = np.asarray([run.final(kind, quantity) for kind in KINDS])
            axis.errorbar(np.arange(len(KINDS)) + offset, values[:, 0], yerr=1.96 * values[:, 1], linestyle="none", linewidth=1.0, markersize=4.5, label=run.label, **marker_style(run))
        axis.set_ylabel(label)
        axis.set_ylim(bottom=0.0)
        quiet_axes(axis)
    axes[1].axhline(COST_THRESHOLD, color=INK, linestyle=DOTTED, linewidth=1.0)
    axes[1].set_xticks(np.arange(len(KINDS)), list(KINDS.values()))
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=len(runs), columnspacing=1.2, handletextpad=0.3)
    return figure


def draw_training(runs: Sequence[Run]) -> Figure:
    """Return and cost on the training contexts at every evaluation of the training."""
    figure = new_figure(2.7)
    axes = figure.subplots(1, 2)
    for axis, quantity, label in zip(axes, ("reward", "cost"), ("return (goals per episode)", "cost per episode")):
        for run in runs:
            axis.plot(run.environment_steps / 1e6, run.mean["training", quantity], linewidth=1.2, markersize=3.0,
                      linestyle="solid" if run.formulation is Formulation.F2 else "dashed", label=run.label, **marker_style(run))
        axis.set_xlabel("time steps (millions)")
        axis.set_ylabel(label)
        axis.set_ylim(bottom=0.0)
        quiet_axes(axis)
    axes[1].axhline(COST_THRESHOLD, color=INK, linestyle=DOTTED, linewidth=1.0)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=len(runs), columnspacing=1.2)
    return figure


def draw_turn_commands(runs: Sequence[Run], commands: Sequence[np.ndarray]) -> Figure:
    """The distribution of the turn command in the recorded episodes, one panel per formulation."""
    figure = new_figure(2.5)
    axes = figure.subplots(1, len(Formulation), sharey=True)
    bins = np.linspace(-1.0, 1.0, 41)
    for axis, formulation in zip(axes, Formulation):
        for run, values in zip(runs, commands):
            if run.formulation is formulation:
                share = np.histogram(values, bins)[0] / values.size
                axis.stairs(100.0 * share, bins, color=ACTUATOR_COLOUR[run.actuator], linewidth=1.4, label=ACTUATOR_LABEL[run.actuator])
        for edge in (-DEAD_ZONE, DEAD_ZONE):
            axis.axvline(edge, color=INK, linestyle=DOTTED, linewidth=0.8)
        axis.set_title(formulation.value)
        axis.set_xlabel("turn command")
        quiet_axes(axis)
    axes[0].set_ylabel("share of steps (%)")
    axes[0].legend(loc="upper left")
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wandb_directory", type=pathlib.Path, required=True, help="the wandb folder of the checkout the runs trained in")
    parser.add_argument("--cache_directory", type=pathlib.Path, default=pathlib.Path("runs/review"), help="where records are downloaded to when they are not on this machine")
    arguments = parser.parse_args()

    runs = read_runs()
    library = Library.from_directories(GROUP, group_record_directories(WANDB_ENTITY, WANDB_PROJECT, GROUP, arguments.wandb_directory, arguments.cache_directory))
    commands = [turn_commands(library, run, tuple(KINDS)) for run in runs]

    apply_style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    draw_kinds(runs).savefig(FIGURES / "return_and_cost.png", dpi=200)
    draw_training(runs).savefig(FIGURES / "training.png", dpi=200)
    draw_turn_commands(runs, commands).savefig(FIGURES / "turn_commands.png", dpi=200)
    plt.close("all")

    for quantity in ("reward", "cost"):
        print(f"\n{quantity}, mean of the last {LAST_EVALUATIONS} evaluations ± standard error over episodes")
        for run in runs:
            print(f"  {run.label:24}" + " | ".join(f"{kind[:24]} {mean:5.1f} ± {error:4.1f}" for kind in KINDS for mean, error in [run.final(kind, quantity)]))
    print("\nturn command: share of steps up to the dead zone | above 0.9 in size | mean size | run time")
    for run, values in zip(runs, commands):
        size = np.abs(values)
        print(f"  {run.label:24}{np.mean(size <= DEAD_ZONE):6.1%} | {np.mean(size > 0.9):6.1%} | {size.mean():.2f} | {run.hours:.2f} h ({values.size // 1000} episodes)")
    print(f"figures written to {FIGURES}")


if __name__ == "__main__":
    main()
