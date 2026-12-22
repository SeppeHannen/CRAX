"""Evaluate the stored policies of a W&B group.

    .venv/bin/python -m training.stored_policies --group <wandb_group>

Every finished run of the group (``group.py``) gets the evaluations that cover it (``evaluations.py``; by default
E1 to E4). The outcomes of each checkpoint are one file, ``evaluations/<evaluation>_<step>.npz``,
which is added to the W&B files of the run whose policy it is. A file the run already has is not
made again, so an interrupted job is continued by starting it again.

Actions are sampled from the policy, as in training. Checkpoint and networks are restored as in a
replay (``training/replay.py``), which refuses when this checkout changes the code the policy is
made of.
"""
from __future__ import annotations

import argparse
import pathlib
import time
from typing import Sequence

import wandb

from training import replay
from training.agents.ppo import networks as ppo_networks
from training.config import WANDB_ENTITY, WANDB_PROJECT
from training.stored_policies.evaluations import EVALUATIONS, RESULT_EVALUATIONS, evaluations_of
from training.stored_policies.group import finished_runs
from training.stored_policies.outcomes import CaseOutcomes
from training.stored_policies.rollout import CaseRollout

CHECKPOINT_CACHE = pathlib.Path("runs/checkpoints")
OUTCOMES_CACHE = pathlib.Path("runs/evaluations")


def evaluate_run(run: wandb.apis.public.Run, names: Sequence[str], parallel_episodes: int) -> None:
    """Make every outcome file the run lacks and add it to the run's W&B files."""
    run_config = argparse.Namespace(**run.config)
    present = {file.name for file in run.files(per_page=10_000)}
    rollout = None
    for evaluation, environment_steps in evaluations_of(run.config, [EVALUATIONS[name] for name in names]):
        name = CaseOutcomes.file_name(evaluation.name, environment_steps)
        if name in present:
            print(f"{run.name}: has {name}")
            continue
        learner = replay.learner_from_checkpoint(replay.fetch_checkpoint(run, environment_steps, CHECKPOINT_CACHE), run_config)
        if rollout is None:  # the networks are the same for every checkpoint of a run, so one compiled program plays them all
            rollout = CaseRollout(replay.environment_of(run_config), ppo_networks.make_inference_fn(learner.network), run_config.episode_length, parallel_episodes)
        started = time.time()
        outcomes = rollout.play(learner.policy_tuple, evaluation.cases(), evaluation.episodes, evaluation.seed, evaluation.name, environment_steps)
        directory = OUTCOMES_CACHE / run.id
        run.upload_file(str(outcomes.save(directory)), root=str(directory))
        print(f"{run.name}: {name}, {outcomes.cases.count} cases x {outcomes.episodes} episodes in {time.time() - started:.0f} s; "
              f"mean return {outcomes.mean_return.mean():.2f}, mean cost {outcomes.mean_cost.mean():.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", required=True, help="W&B group of context runs trained with --store_model true")
    parser.add_argument("--run", help="the name of one run; the default is every finished run of the group")
    parser.add_argument("--evaluations", nargs="+", choices=tuple(EVALUATIONS), default=RESULT_EVALUATIONS,
                        help="which evaluations; the default is E1 to E4, 'tuning' is the evaluation of a tuning run")
    parser.add_argument("--parallel_episodes", type=int, default=8192, help="episodes simulated at once; what fits on the GPU")
    parser.add_argument("--entity", default=WANDB_ENTITY)
    parser.add_argument("--project", default=WANDB_PROJECT)
    arguments = parser.parse_args()

    runs = finished_runs(arguments.entity, arguments.project, arguments.group)
    if arguments.run is not None:
        runs = [run for run in runs if run.name == arguments.run]
        if len(runs) != 1:
            raise ValueError(f"group {arguments.group!r} has {len(runs)} finished runs named {arguments.run!r}; expected one")
    for run in runs:
        replay.require_the_runs_policy_code(run.commit, pathlib.Path(__file__).resolve().parents[2])
        evaluate_run(run, arguments.evaluations, arguments.parallel_episodes)


if __name__ == "__main__":
    main()
