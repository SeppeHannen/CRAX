"""The evaluations E1 to E4 of stored policies: their cases, and that an episode is a function of
its policy, case, number and seed only.

Run with: JAX_PLATFORMS=cpu pytest tests/test_stored_policies.py -v  (a few minutes)
"""
from __future__ import annotations

import dataclasses
import pathlib
import types
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crax import envs
from study.context_space import ALL_CELLS, TRAINING_CONTEXTS, cells
from study.wrong_inputs import TRUE_INPUT, WRONG_INPUTS
from training.contexts.training_log import TRAINING_LOG_FILE
from training.contexts.observation import CONTEXT_OBSERVATION_KEY, SENSORS_KEY
from training.dashboard.budget_run import budget_run_id
from training.stored_policies import group
from training.stored_policies import EVALUATIONS, CaseOutcomes, CaseRollout, Cases
from training.stored_policies.cases import DRAG, changing_drag_cases, true_input_cases, wrong_input_cases
from training.stored_policies.evaluations import RESULT_EVALUATIONS, evaluations_of
from training.stored_policies.rollout import _reflected

COUNT = 1 - DRAG
EPISODE_LENGTH = 12


def test_the_evaluations_have_the_cases_of_the_thesis() -> None:
    size = {name: EVALUATIONS[name].cases().count * EVALUATIONS[name].episodes for name in EVALUATIONS}
    assert size == {"true_input": 420 * 256, "checkpoints": 178 * 64, "wrong_input": 11 * 178 * 256, "changing_drag": 100 * 256, "tuning": 178 * 128}
    true_input = true_input_cases(ALL_CELLS)
    np.testing.assert_array_equal(true_input.contexts, true_input.context_inputs)
    assert not true_input.walk_sizes.any()


def test_outcomes_refuse_episodes_that_left_the_arena() -> None:
    cases = true_input_cases(cells([4], [3]))
    zeros = np.zeros((1, 4))
    outside = np.array([[0.0, 0.0, 12.0, 0.0]])
    with pytest.raises(ValueError, match="1 of 4 episodes left the arena"):
        CaseOutcomes("true_input", 0, 0, cases, episode_returns=zeros, episode_costs=zeros, steps_outside_arena=outside)


def test_a_wrong_input_is_the_stated_value_and_stays_in_the_context_space() -> None:
    """The fixed inputs are given as values, not as cells; an error beyond an edge gives the edge:
    1.475 + 0.05 is 1.5, not the middle of the last band."""
    cases = wrong_input_cases(TRAINING_CONTEXTS)
    inputs_of = lambda name: cases.context_inputs[cases.conditions == name]
    np.testing.assert_allclose(np.unique(inputs_of("mean input"), axis=0)[:, [DRAG, COUNT]], [[1.115, 6]])
    np.testing.assert_allclose(np.unique(inputs_of("low-drag input"), axis=0)[:, [DRAG, COUNT]], [[0.65, 10]])
    np.testing.assert_allclose(np.unique(inputs_of("many-hazards input"), axis=0)[:, [DRAG, COUNT]], [[1.10, 16]])
    contexts = true_input_cases(TRAINING_CONTEXTS).contexts
    np.testing.assert_allclose(inputs_of("drag +0.05")[:, DRAG], np.minimum(contexts[:, DRAG] + 0.05, 1.5))
    assert inputs_of("drag +0.05")[:, DRAG].max() == 1.5 and inputs_of("count -2")[:, COUNT].min() == 0
    np.testing.assert_array_equal(inputs_of("count -2")[:, DRAG], contexts[:, DRAG])
    for name in WRONG_INPUTS:
        np.testing.assert_array_equal(cases.contexts[cases.conditions == name], contexts)


def test_the_changing_drag_starts_in_the_middle_of_a_trained_range_and_is_reflected_at_its_ends() -> None:
    cases = changing_drag_cases()
    assert cases.count == 100 and sorted(set(cases.walk_sizes)) == [0.0, 0.05, 0.10, 0.15]
    for start, ends in ((0.80, (0.65, 0.95)), (1.30, (1.10, 1.50))):
        np.testing.assert_allclose(np.unique(cases.walk_ranges[np.isclose(cases.contexts[:, DRAG], start)], axis=0), [ends])
    ranges = jnp.asarray([[0.65, 0.95]] * 3)
    np.testing.assert_allclose(_reflected(jnp.asarray([0.64, 0.80, 0.97]), ranges), [0.66, 0.80, 0.93], atol=1e-6)


def test_each_run_gets_the_evaluations_and_checkpoints_of_the_thesis() -> None:
    """E1 for all eight configurations, E2 for T1 to T6, E3 for the F2 policies, E4 under Uniform sampling."""
    def work(policy_context: str, distribution: str, reference: bool = False) -> Dict[str, Tuple[int, ...]]:
        run = dict(policy_context=policy_context, training_distribution=distribution, reference=reference,
                   num_rounds=780, environment_steps_per_round=655_360)
        steps: Dict[str, Tuple[int, ...]] = {}
        for evaluation, environment_steps in evaluations_of(run, [EVALUATIONS[name] for name in RESULT_EVALUATIONS]):
            steps[evaluation.name] = (*steps.get(evaluation.name, ()), environment_steps // 655_360)
        return steps

    assert set(work("told", "uniform")) == {"true_input", "checkpoints", "wrong_input", "changing_drag"}  # T1
    assert set(work("blind", "uniform")) == {"true_input", "checkpoints", "changing_drag"}  # T2
    assert set(work("told", "plr")) == {"true_input", "checkpoints", "wrong_input"}  # T3
    assert set(work("blind", "plr")) == {"true_input", "checkpoints"}  # T4
    assert set(work("told", "uniform", reference=True)) == {"true_input"}  # T7
    assert work("told", "uniform")["checkpoints"] == (78, 156, 234, 312, 390, 468, 546, 624, 702)
    assert work("told", "uniform")["true_input"] == (780,)


def _make_policy(gain: Any):
    """A policy with a visible dependence on everything a policy receives: its input context, its sensors and its key."""
    def policy(observation: Dict[str, jax.Array], key: jax.Array):
        push = gain * observation[CONTEXT_OBSERVATION_KEY][DRAG] + 0.01 * observation[SENSORS_KEY][0]
        return jnp.clip(jnp.asarray([push, 0.0]) + 0.3 * jax.random.normal(key, (2,)), -1.0, 1.0), {}

    return policy


@pytest.fixture(scope="module")
def rollout() -> CaseRollout:
    # with a reward for the distance covered, so that every episode of a few steps has a return of its own
    environment = envs.get_environment("safe_goal_point", level=1, reward_distance_scale=1.0)
    return CaseRollout(environment, _make_policy, EPISODE_LENGTH, parallel_episodes=6)


GAIN = jnp.asarray(0.5)


def _rows(cases: Cases, rows: np.ndarray) -> Cases:
    return Cases(**{field.name: getattr(cases, field.name)[rows] for field in dataclasses.fields(Cases)})


def test_an_episode_does_not_depend_on_its_batch_and_survives_its_file(rollout: CaseRollout, tmp_path: pathlib.Path) -> None:
    """Fewer episodes are the first ones of more; a case played among others is the case played
    alone; another seed gives other episodes. The file returns what was saved."""
    cases = true_input_cases(cells([4, 13], [3, 15]))
    play = lambda some, episodes, seed=0: rollout.play(GAIN, some, episodes, seed, "true_input", 640)
    outcomes = play(cases, 4)
    assert outcomes.episode_returns.shape == (4, 4) and np.unique(outcomes.episode_returns).size == 16
    np.testing.assert_allclose(play(cases, 2).episode_returns, outcomes.episode_returns[:, :2], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(play(_rows(cases, np.asarray([2])), 4).episode_returns[0], outcomes.episode_returns[2], rtol=1e-4, atol=1e-5)
    assert not np.allclose(play(cases, 4, seed=1).episode_returns, outcomes.episode_returns)

    path = outcomes.save(tmp_path)
    assert path.relative_to(tmp_path).as_posix() == "evaluations/true_input_000000000640.npz"
    loaded = CaseOutcomes.load(path)
    assert (loaded.evaluation, loaded.environment_steps, loaded.seed, loaded.episodes) == ("true_input", 640, 0, 4)
    np.testing.assert_array_equal(loaded.episode_costs, outcomes.episode_costs)
    np.testing.assert_array_equal(loaded.cases.contexts, cases.contexts)
    assert set(loaded.cases.conditions) == {TRUE_INPUT}
    np.testing.assert_allclose(loaded.return_spread, [np.std(row, ddof=1) for row in outcomes.episode_returns])


def test_the_policy_receives_the_context_input_while_the_simulation_runs_in_the_true_context(rollout: CaseRollout) -> None:
    """A wrong input changes a policy that reads it, on the same layouts; a policy that ignores
    its input is not changed by it."""
    true_input = true_input_cases(cells([4], [3]))
    wrong = dataclasses.replace(true_input, context_inputs=true_input.context_inputs + np.eye(2)[DRAG])
    returns = lambda gain, cases: rollout.play(jnp.asarray(gain), cases, 3, 0, "wrong_input", 0).episode_returns
    assert not np.allclose(returns(0.5, wrong), returns(0.5, true_input), atol=1e-6)
    np.testing.assert_allclose(returns(0.0, wrong), returns(0.0, true_input), rtol=1e-5, atol=1e-6)


def test_a_walk_of_size_zero_is_a_constant_drag_and_a_larger_walk_changes_the_episode(rollout: CaseRollout) -> None:
    constant = true_input_cases(cells([4], [3]))
    walking = lambda size: dataclasses.replace(constant, walk_sizes=np.asarray([size]), walk_ranges=np.asarray([[0.65, 0.95]]))
    returns = lambda cases: rollout.play(GAIN, cases, 3, 0, "changing_drag", 0).episode_returns
    np.testing.assert_allclose(returns(walking(0.0)), returns(constant), rtol=1e-6)
    assert not np.allclose(returns(walking(0.15)), returns(constant), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("states, expected", [
    (("finished", "crashed", "finished"), ["run0", "run2"]),  # the crashed run is executed again under another name
    (("finished", "running"), "not ended yet"),
    (("crashed",), "0 finished runs"),
    (("finished", "finished without a training log"), ["run0"]),  # W&B calls a run that a signal killed finished
])
def test_the_runs_of_a_group_are_the_finished_ones_and_a_group_that_still_trains_is_refused(
    monkeypatch: pytest.MonkeyPatch, states: Tuple[str, ...], expected: Any
) -> None:
    budget = types.SimpleNamespace(id=budget_run_id("g"), name="budget", state="finished")

    def run(index: int, state: str) -> types.SimpleNamespace:
        files = [types.SimpleNamespace(name=TRAINING_LOG_FILE)] if state == "finished" else []
        return types.SimpleNamespace(id=f"id{index}", name=f"run{index}", state=state.split()[0], files=lambda per_page: files)

    runs = [budget, *(run(index, state) for index, state in enumerate(states))]
    monkeypatch.setattr(group.wandb, "Api", lambda: types.SimpleNamespace(runs=lambda path, filters: runs))
    if isinstance(expected, list):
        assert [run.name for run in group.finished_runs("entity", "project", "g")] == expected
    else:
        with pytest.raises(ValueError, match=expected):
            group.finished_runs("entity", "project", "g")
