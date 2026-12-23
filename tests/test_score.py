"""A trained policy is scored on every cell of its evaluation protocol, in one rollout.

Run with: JAX_PLATFORMS=cpu pytest tests/test_score.py -v  (several minutes)
"""
from __future__ import annotations

import argparse
import collections
import csv
import pathlib

import jax
import numpy as np
import pytest

from crax import envs
from study import context_space
from training import contexts, replay, score
from training.agents.ppo_lag.train import train as train_ppo_lag

ENV_NAME = "safe_goal_point"
TINY = dict(num_envs=8, batch_size=8, num_minibatches=2, unroll_length=5, num_updates_per_batch=1, episode_length=20,
            num_eval_envs=4, num_evals=2, learning_rate=1e-3, normalize_observations=True)
NUM_TIMESTEPS = 8 * 5 * 2 * 4
EPISODES = 2  # per cell; the 420 cells are rolled out at once


def _region_in_the_study(band: int, hazard_count: int) -> str:
    """What ``study/context_space.py`` makes of the cell: ``training``, a kind of held-out contexts, or ``other``."""
    if context_space.TRAINING_CONTEXTS[band, hazard_count]:
        return "training"
    kinds = [kind.name.lower() for kind, cells in context_space.HELD_OUT_KINDS.items() if cells[band, hazard_count]]
    return kinds[0] if kinds else "other"


def test_a_checkpointed_policy_is_scored_on_every_cell_of_its_protocol(tmp_path: pathlib.Path) -> None:
    """A tiny run of F2 under Safe Goal Point's ``held_out_kinds`` protocol: one score per cell, each
    from episodes with exactly the cell's hazard count, labelled with the region the cell lies in
    (the training contexts, a kind of held-out contexts, or the held-out cells of no kind); the
    table carries the run's facts and the cell's coordinates as columns."""
    learner_spec = contexts.Learner(constraint="network", policy_context="told")
    setup = contexts.context_training_setup(
        ENV_NAME, "uniform", learner_spec, curriculum_settings=contexts.CurriculumSettings(), protocol_name=contexts.HELD_OUT_KINDS_PROTOCOL, reference=False,
        environment_overrides={}, num_timesteps=NUM_TIMESTEPS, num_evals=TINY["num_evals"], num_envs=8, batch_size=8, unroll_length=5, num_minibatches=2,
    )
    train_ppo_lag(environment=envs.get_environment(ENV_NAME, level=1), num_timesteps=NUM_TIMESTEPS, seed=0,
                  progress_fn=lambda *_: None, safety_bound=25.0, initial_lambda_lagr=0.1, **TINY, **setup.train_kwargs(training_log=None),
                  save_checkpoint_path=str(tmp_path / "checkpoints"))
    run_config = argparse.Namespace(
        env_name=ENV_NAME, difficulty=1, env_kwargs={}, episode_length=TINY["episode_length"], safety_bound=0.5,
        constraint=learner_spec.constraint, policy_context=learner_spec.policy_context,
        evaluation_protocol=contexts.HELD_OUT_KINDS_PROTOCOL, reference=False, seed=0, **{
            key: setup.wandb_config()[key] for key in ("arm", "training_distribution")
        },
    )
    checkpoint_directory = sorted(p for p in (tmp_path / "checkpoints").iterdir() if p.is_dir())[-1]
    learner = replay.learner_from_checkpoint(checkpoint_directory, run_config)

    scores = score.score_cells(run_config, learner, deterministic=False, episodes=EPISODES, seed=0)
    # 21 hazard counts x 20 drag bands of width 0.05, hazard count by hazard count
    assert [dict(s.cell.coordinates)["hazard_count"] for s in scores] == [float(count) for count in range(21) for _ in range(20)]
    np.testing.assert_allclose([dict(s.cell.coordinates)["drag"] for s in scores], [0.525 + 0.05 * band for _ in range(21) for band in range(20)])
    # A cell is (hazard count, drag band). Every cell has the region the study gives it; the numbers of cells and one
    # cell of each region are those of the thesis (thesis/notes/DESIGN.md, section 2).
    region_of_cell = {(index // 20, index % 20): s.region for index, s in enumerate(scores)}
    assert region_of_cell == {(hazard_count, band): _region_in_the_study(band, hazard_count) for hazard_count in range(21) for band in range(20)}
    assert collections.Counter(region_of_cell.values()) == {
        "training": 178, "interpolation_in_drag": 33, "extrapolation_in_drag": 33, "interpolation_in_hazard_count": 24,
        "extrapolation_in_hazard_count": 32, "combination": 18, "other": 102,
    }
    assert (region_of_cell[(10, 8)], region_of_cell[(5, 12)], region_of_cell[(16, 19)]) == ("training",) * 3
    assert (region_of_cell[(10, 9)], region_of_cell[(0, 2)]) == ("interpolation_in_drag", "extrapolation_in_drag")
    assert (region_of_cell[(11, 12)], region_of_cell[(20, 19)]) == ("interpolation_in_hazard_count", "extrapolation_in_hazard_count")
    assert (region_of_cell[(14, 8)], region_of_cell[(14, 9)], region_of_cell[(17, 0)]) == ("combination", "other", "other")
    assert all(s.episodes == EPISODES and np.isfinite([s.return_mean, s.cost_mean, s.cost_median]).all() for s in scores)
    assert all(0.0 <= s.share_over_budget <= 1.0 and s.share_outside_arena == 0.0 for s in scores)
    assert all(s.cost_mean == 0.0 and s.share_over_budget == 0.0 for s in scores[:20]), "no hazard, no cost"
    again = score.score_cells(run_config, learner, deterministic=False, episodes=EPISODES, seed=0)
    assert [s.cost_mean for s in again] == [s.cost_mean for s in scores], "the same seed scores the same contexts with the same keys"

    path = tmp_path / "scores" / "tiny_run.csv"
    score.write_scores(path, "tiny_run", run_config, int(checkpoint_directory.name), scores)
    with path.open() as file:
        rows = list(csv.DictReader(file))
    combination_row = rows[14 * 20 + 8]
    assert len(rows) == 420 and combination_row["region"] == "combination"
    assert float(combination_row["hazard_count"]) == 14.0 and float(combination_row["drag"]) == pytest.approx(0.925)
    assert rows[0]["run"] == "tiny_run" and rows[0]["arm"] == "uniform network told" and rows[0]["reference"] == "False"
    assert rows[0]["evaluation_protocol"] == contexts.HELD_OUT_KINDS_PROTOCOL and float(rows[0]["budget"]) == 0.5
    assert {"env_name", "constraint", "policy_context", "seed", "environment_steps", "return_mean", "cost_median", "share_over_budget"} <= set(rows[0])


def test_assigned_contexts_give_slot_i_context_i_in_every_episode() -> None:
    """What the scoring rests on: the evaluation stack under :class:`AssignedContexts` runs slot
    ``i`` in ``contexts[i]``, also after its episode has ended and restarted."""
    suite = contexts.suite_contexts(ENV_NAME)
    assigned = suite.space.sample_uniform(jax.random.PRNGKey(0), 4)
    env = contexts.wrap_for_context_evaluation(
        envs.get_environment(ENV_NAME, level=1), contexts.AssignedContexts(suite.space, assigned), episode_length=3
    )
    state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(1), 4))
    step = jax.jit(env.step)
    for _ in range(5):  # past the end of the first episode
        np.testing.assert_array_equal(np.asarray(state.info[contexts.CONTEXT_KEY]), np.asarray(assigned))
        state = step(state, np.zeros((4, env.action_size), np.float32))
    with pytest.raises(ValueError, match="one per slot"):
        env.reset(jax.random.split(jax.random.PRNGKey(1), 3))
    training_contexts = suite.protocol(contexts.HELD_OUT_KINDS_PROTOCOL).training
    held_out_context = suite.space.encode(hazard_count=20.0, drag=0.6)[None]
    with pytest.raises(ValueError, match="outside the space"):
        contexts.AssignedContexts(training_contexts, held_out_context)
