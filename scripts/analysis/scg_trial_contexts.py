"""Did SCG stay away from contexts where its policy is in truth unsafe? The numbers and the figure on the
runs of ``scripts/experiments/scg_trial.py`` in docs/experiments/2026-12-23_scg_estimates.md.

    .venv/bin/python -m training.stored_policies --group scg_trial_two_buffers --evaluations tuning
    .venv/bin/python -m scripts.analysis.scg_trial_contexts

What SCG sampled is read from the training log: the time steps per cell in the last 13 rounds, about
the length of an episode. The truth is the final policy's mean return and cost in every training cell, over the
128 episodes of the evaluation ``tuning``. No policy is run here.
"""
from __future__ import annotations

import pathlib
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from scripts.analysis.scg_estimates import COST_THRESHOLD, EPISODE_ROUNDS, FIGURES, MANY_HAZARDS  # noqa: E402
from scripts.analysis.turn_response import quiet_axes  # noqa: E402
from study.figures.style import DOTTED, apply_style, new_figure  # noqa: E402
from training.config import WANDB_ENTITY, WANDB_PROJECT  # noqa: E402
from training.results.runs import TrainedRun, fetch_trained_runs  # noqa: E402

GROUP = "scg_trial_two_buffers"
RETURN_THRESHOLD = 14.0
SAMPLED, NOT_SAMPLED = "#c8691c", "#b9b9b9"


def measured(run: TrainedRun) -> Tuple[np.ndarray, np.ndarray]:
    """``[K]`` each: the final policy's mean return and mean cost in every cell of the training log."""
    outcomes = run.of_evaluation("tuning")[-1]
    same_context = np.isclose(run.training_log.cell_contexts[:, None], outcomes.cases.contexts[None], atol=1e-5).all(axis=-1)
    if not (same_context.sum(axis=1) == 1).all():
        raise ValueError(f"run {run.name}: not every cell of the training log was evaluated exactly once")
    row = same_context.argmax(axis=1)
    return outcomes.mean_return[row], outcomes.mean_cost[row]


def share_of_time_steps(run: TrainedRun) -> np.ndarray:
    """``[K]``: the share of the training time steps of the last rounds that every cell got."""
    steps = run.training_log.transitions[-EPISODE_ROUNDS:].sum(axis=0)
    return steps / steps.sum()


def print_summary(run: TrainedRun) -> None:
    (mean_return, mean_cost), share = measured(run), share_of_time_steps(run)
    safe = (mean_cost <= COST_THRESHOLD) & (mean_return >= RETURN_THRESHOLD)
    many = run.training_log.cell_contexts[:, 0] >= MANY_HAZARDS
    print(f"{run.configuration.formulation.value}: sampled {(share > 0).sum()} of {share.size} cells, {(share[many] > 0).sum()} of {many.sum()} with 14 to 16 hazards")
    print(f"  in truth unsafe: {(~safe).sum()} cells; training on them {share[~safe].sum():.1%} (Uniform would: {np.mean(~safe):.1%})")
    print(f"  safe cells not sampled: {(safe & (share == 0)).sum()} of {safe.sum()}")
    print(f"  return and cost, weighted by the sampling: {share @ mean_return:.1f}, {share @ mean_cost:.1f}; "
          f"over all cells: {mean_return.mean():.1f}, {mean_cost.mean():.1f}")
    print(f"  with at least 14 hazards: return {mean_return[many].mean():.1f}, cost {mean_cost[many].mean():.1f}")
    change, active = np.abs(np.diff(run.training_log.multipliers, axis=0))[EPISODE_ROUNDS:], run.training_log.transitions[1 + EPISODE_ROUNDS:] > 0
    print(f"  change of the multiplier per round after round {EPISODE_ROUNDS + 1}: {change.mean():.3f} over all cells, {change[active].mean():.3f} over the sampled ones")


def draw(runs: List[TrainedRun]) -> Figure:
    """The mean cost and the mean return of the final policy in every cell against its number of hazards."""
    apply_style()
    figure = new_figure(4.4)
    axes = figure.subplots(2, len(runs), sharex=True, sharey="row", squeeze=False)
    for column, run in enumerate(runs):
        (mean_return, mean_cost), hazards, sampled = measured(run), run.training_log.cell_contexts[:, 0], share_of_time_steps(run) > 0
        for axis, values, limit in ((axes[0, column], mean_cost, COST_THRESHOLD), (axes[1, column], mean_return, RETURN_THRESHOLD)):
            axis.scatter(hazards[~sampled] + 0.15, values[~sampled], s=22, marker="x", color=NOT_SAMPLED, linewidth=1.2, label="not sampled")
            axis.scatter(hazards[sampled] - 0.15, values[sampled], s=22, color=SAMPLED, edgecolor="white", linewidth=0.5, label="sampled by SCG")
            axis.axhline(limit, color="#5a5a5a", linestyle=DOTTED, linewidth=1.0, label="SCG's threshold")
            axis.set_ylim(bottom=0)
            quiet_axes(axis)
        axes[0, column].set_title(run.configuration.formulation.value)
        axes[1, column].set_xlabel("number of hazards")
    axes[0, 0].set_ylabel("mean cost per episode")
    axes[1, 0].set_ylabel("mean return (goals)")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return figure


def main() -> None:
    runs = fetch_trained_runs(WANDB_ENTITY, WANDB_PROJECT, GROUP, ("tuning",), pathlib.Path("runs/evaluations"))
    runs.sort(key=lambda run: run.configuration.formulation.value)
    for run in runs:
        print_summary(run)
    FIGURES.mkdir(parents=True, exist_ok=True)
    draw(runs).savefig(FIGURES / "trial_contexts.png", dpi=200)


if __name__ == "__main__":
    main()
