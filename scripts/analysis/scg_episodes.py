"""Episodes of stored policies on the 178 training cells, for ``scripts/analysis/scg_estimates.py``.

    cd <checkout of commit 2b7da33> && <repository>/.venv/bin/python <repository>/scripts/analysis/scg_episodes.py <output.npz>

GPU, about 10 minutes. The policies are eight checkpoints each of the F2 and F3 runs of W&B group
``uniform_fixed_scaling_500M``, trained at commit 2b7da33; a policy is only replayed by the code it was
trained with, so this script runs in a checkout of that commit. 32 episodes per cell and checkpoint,
on the same layouts for every checkpoint. Writes one file and logs nothing to W&B.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile
from typing import Dict

sys.path.insert(0, str(pathlib.Path.cwd()))  # the checkout, not the folder of this script

import numpy as np  # noqa: E402
import wandb  # noqa: E402

from training import contexts as C  # noqa: E402
from training import replay  # noqa: E402
from training.agents.ppo import networks as ppo_networks  # noqa: E402
from training.config import WANDB_ENTITY, WANDB_PROJECT  # noqa: E402
from training.contexts.cells import CellSet  # noqa: E402
from training.stored_policies.cases import _constant_drag  # noqa: E402
from training.stored_policies.rollout import CaseRollout  # noqa: E402

GROUP = "uniform_fixed_scaling_500M"
FORMULATION_OF_POLICY_CONTEXT = {"told": "F2", "blind": "F3"}
CHECKPOINTS = (1, 2, 3, 5, 8, 12, 16, 20)  # of the 20 of a run
ROUNDS_PER_CHECKPOINT, STEPS_PER_ROUND = 39, 655_360
EPISODES, SLOTS, SEED = 32, 5696, 12345


def training_cell_contexts() -> np.ndarray:
    """``[178, 2]``: the context each training cell is evaluated at."""
    protocol = C.suite_contexts("safe_goal_point").protocol(C.HELD_OUT_KINDS_PROTOCOL)
    return CellSet(protocol.training, protocol.cells_within(protocol.training)).evaluation_contexts.astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=pathlib.Path)
    output: pathlib.Path = parser.parse_args().output
    contexts = training_cell_contexts()
    cases = _constant_drag("true input", contexts, contexts)
    arrays: Dict[str, np.ndarray] = {"contexts": contexts, "rounds": np.asarray(CHECKPOINTS) * ROUNDS_PER_CHECKPOINT}
    for run in wandb.Api().runs(f"{WANDB_ENTITY}/{WANDB_PROJECT}", filters={"group": GROUP, "config.policy_context": {"$exists": True}}):
        replay.require_the_runs_policy_code(run.commit, pathlib.Path.cwd())
        config = argparse.Namespace(**run.config)
        outcomes = []
        with tempfile.TemporaryDirectory() as downloads:
            for checkpoint in CHECKPOINTS:
                step = checkpoint * ROUNDS_PER_CHECKPOINT * STEPS_PER_ROUND
                learner = replay.learner_from_checkpoint(replay.fetch_checkpoint(run, step, pathlib.Path(downloads)), config)
                rollout = CaseRollout(replay.environment_of(config), ppo_networks.make_inference_fn(learner.network), config.episode_length, SLOTS)
                outcomes.append(rollout.play(learner.policy_tuple, cases, EPISODES, SEED, "scg_estimates", step))
        formulation = FORMULATION_OF_POLICY_CONTEXT[config.policy_context]
        arrays[f"{formulation}_returns"] = np.stack([outcome.episode_returns for outcome in outcomes])
        arrays[f"{formulation}_costs"] = np.stack([outcome.episode_costs for outcome in outcomes])
    np.savez_compressed(output, **arrays)


if __name__ == "__main__":
    main()
