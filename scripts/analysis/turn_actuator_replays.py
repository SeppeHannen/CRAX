"""The two final policies trained with the torque actuator, played again in all 420 contexts.

    JAX_PLATFORMS=cpu .venv/bin/python -m scripts.analysis.turn_actuator_replays --outcomes runs/replays/turn_actuator_500M

The evaluations a run logs while it trains have 128 episodes per kind of contexts, too few for the
mean cost of a policy that now and then gets stuck against a hazard. Here every context gets the
same number of episodes (``--episodes``), on the same layouts for both policies. The outcomes are
kept in the folder, and played only when they are not there: 32 episodes take about 70 minutes on
16 CPU cores.
"""
from __future__ import annotations

import argparse
import pathlib
from typing import Dict

import numpy as np
import wandb

from scripts.analysis.turn_actuator_runs import TORQUE, read_runs
from study.context_space import ALL_CELLS, HELD_OUT_KINDS, TRAINING_CONTEXTS
from study.measures import COST_THRESHOLD, violated
from training import replay
from training.agents.ppo import networks as ppo_networks
from training.config import WANDB_ENTITY, WANDB_PROJECT
from training.stored_policies import CaseOutcomes, CaseRollout
from training.stored_policies.cases import true_input_cases

CHECKPOINT = 511_180_800  # environment steps: the final policy
EVALUATION = "true_input"
CONTEXT_SETS: Dict[str, np.ndarray] = {"training contexts": TRAINING_CONTEXTS, **{kind.value: contexts for kind, contexts in HELD_OUT_KINDS.items()}}


def play(run_name: str, episodes: int, directory: pathlib.Path) -> CaseOutcomes:
    """The outcomes of the final policy of a run in every cell, saved to ``directory``."""
    (run,) = wandb.Api().runs(f"{WANDB_ENTITY}/{WANDB_PROJECT}", filters={"display_name": run_name})
    run_config = argparse.Namespace(**run.config)
    learner = replay.learner_from_checkpoint(replay.fetch_checkpoint(run, CHECKPOINT, pathlib.Path("runs/checkpoints")), run_config)
    rollout = CaseRollout(replay.environment_of(run_config), ppo_networks.make_inference_fn(learner.network), run_config.episode_length, int(ALL_CELLS.sum()))
    outcomes = rollout.play(learner.policy_tuple, true_input_cases(ALL_CELLS), episodes, 0, EVALUATION, CHECKPOINT)
    outcomes.save(directory)
    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outcomes", type=pathlib.Path, required=True, help="the folder that keeps the outcomes, one folder per formulation")
    parser.add_argument("--episodes", type=int, default=32, help="per context")
    arguments = parser.parse_args()
    for run in (run for run in read_runs() if run.actuator == TORQUE):
        directory = arguments.outcomes / run.formulation.value
        kept = directory / CaseOutcomes.file_name(EVALUATION, CHECKPOINT)
        outcomes = CaseOutcomes.load(kept) if kept.exists() else play(run.run_name, arguments.episodes, directory)
        if outcomes.episodes != arguments.episodes:
            raise ValueError(f"{kept} has {outcomes.episodes} episodes per context, not {arguments.episodes}")
        print(f"\n{run.label}, {outcomes.episodes} episodes in each context")
        print(f"{'contexts':32}return  cost  median cost  episodes above d  episodes above 10 d  their share of the cost  contexts violated")
        flagged = violated(outcomes.mean_cost, outcomes.cost_spread, outcomes.episodes)
        for name, contexts in CONTEXT_SETS.items():
            chosen = contexts[ALL_CELLS]  # the cases are in the order of the cells
            costs = outcomes.episode_costs[chosen]
            extreme = costs > 10.0 * COST_THRESHOLD
            print(f"{name:32}{outcomes.episode_returns[chosen].mean():6.1f}{costs.mean():6.1f}{np.median(costs):13.1f}{(costs > COST_THRESHOLD).mean():18.1%}"
                  f"{extreme.mean():21.2%}{costs[extreme].sum() / costs.sum():25.0%}{flagged[chosen].mean():19.0%}")


if __name__ == "__main__":
    main()
