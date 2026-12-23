"""Every suite with a registered context space works with the whole stack.

The invariant behind the dashboard is "every key a run logs is registered"; the
invariant behind the contexts package is "levels reproduce the difficulty
module and the environment reads its context". Both were built on
``safe_velocity_ant`` and are asserted here for every registered suite, on CPU,
without a training run: the keys come from the same two producers the trainer
uses — ``episode_metrics`` of the training wrapper stack (→ ``episodic/*``) and
``acting.Evaluator`` on the evaluation stack (→ ``evaluation/<name>/*``).

The second half is Safe Goal Point's own: its context (hazard count, drag), the
hazards a reset puts in the arena, the fence, and the hazard lidar.

Run with: JAX_PLATFORMS=cpu pytest tests/test_suites.py -v
"""
from __future__ import annotations

import dataclasses
from typing import Callable, Dict, List, Set, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from crax import envs
from crax.envs import context
from crax.envs.base import Env, State
from crax.envs.context import CONTEXT_KEY
from crax.envs.difficulty import get_supported_levels
from crax.envs.hazards import HazardSplits
from crax.envs.safe_goal import HAZARD_ACTIVATION_KEY
from training import contexts as C
from training import dashboard
from training.acting import Evaluator
from training.agents.ppo.train import _evaluation_metric_name
from training.evaluation import CostTail

SUITES = C.registered_environments()
# A suite whose levels are several contexts. Safe Goal Point has one level: what the benchmark's
# levels vary there, the number of hazards, is the hazard count of its context (crax/envs/difficulty.py).
SUITES_WITH_SEVERAL_LEVELS = [name for name in SUITES if len(get_supported_levels(name)) > 1]
GOAL_POINT = "safe_goal_point"
NUM_SLOTS = 2
EPISODE_LENGTH = 5

# Button's Ω contains layouts its arena cannot hold (docs/known_defects.md):
# Uniform(Ω) reaches them and the reset raises. Strict, so the day Ω is fixed this flips.
_UNIFORM_BUTTON_IS_INFEASIBLE = pytest.mark.xfail(
    strict=True, raises=Exception,
    reason="safe_button_point: Uniform(Ω) samples layouts that do not fit the 2 m square (docs/known_defects.md)",
)
SUITES_UNDER_UNIFORM = [
    pytest.param(name, marks=_UNIFORM_BUTTON_IS_INFEASIBLE) if name == "safe_button_point" else name for name in SUITES
]


def _uniform_training_stack(env_name: str) -> Tuple[Env, Env, State]:
    """The suite's env, the training wrapper stack with Uniform(Ω), and its reset state."""
    suite = C.suite_contexts(env_name)
    env = envs.get_environment(env_name, level=1)
    wrapped = C.wrap_for_context_training(env, C.UniformDistribution(suite.space), episode_length=EPISODE_LENGTH)
    state = jax.jit(wrapped.reset)(jax.random.split(jax.random.PRNGKey(0), NUM_SLOTS))
    return env, wrapped, state


def _logged_keys(env_name: str) -> List[str]:
    """The keys a context run of this suite logs, produced the way the trainer produces them."""
    env, wrapped, state = _uniform_training_stack(env_name)
    state = jax.jit(wrapped.step)(state, jnp.zeros((NUM_SLOTS, env.action_size)))
    keys = [f"episodic/{name}" for name in state.info["episode_metrics"]]

    def zero_policy(_params):  # the context stacks observe {sensors, context}
        return lambda observation, key: (jnp.zeros((observation[C.SENSORS_KEY].shape[0], env.action_size)), {})

    # Every set of contexts a run is tested on under any of the suite's protocols, by name; they
    # come from the same function `context_training_setup` uses.
    suite = C.suite_contexts(env_name)
    evaluations = {
        evaluation.name: evaluation
        for protocol in (suite.protocol(C.NO_PROTOCOL), *suite.protocols)
        for evaluation in C.evaluations_for(protocol)
    }
    side_by_side = C.SideBySideDistributions(suite.space, tuple(evaluation.distribution for evaluation in evaluations.values()))
    evaluator = Evaluator(C.wrap_for_context_evaluation(env, side_by_side, episode_length=EPISODE_LENGTH), zero_policy,
                          num_eval_envs=NUM_SLOTS * len(evaluations), episode_length=EPISODE_LENGTH, action_repeat=1,
                          key=jax.random.PRNGKey(1), cost_tail=CostTail(budget=25.0), num_populations=len(evaluations))
    for name, (metrics, _) in zip(evaluations, evaluator.run_evaluation_by_population(None, training_metrics={})):
        keys += [_evaluation_metric_name(key, name) for key in metrics]
    return keys


@pytest.mark.parametrize("env_name", SUITES_UNDER_UNIFORM)
def test_every_key_the_suite_logs_is_registered(env_name):
    keys = _logged_keys(env_name)
    assert "episodic/cost" in keys and f"evaluation/{C.TRAINING_EVALUATION}/episode_reward" in keys
    assert f"evaluation/{C.TRAINING_EVALUATION}/episode_cost_over_4x_budget" in keys
    unregistered = []
    for key in keys:
        try:
            dashboard.registered(key)
        except dashboard.UnregisteredMetric:
            unregistered.append(key)
    assert not unregistered, f"{env_name} logs keys the dashboard does not know: {unregistered}"


@pytest.mark.parametrize("env_name", SUITES)
def test_omega_names_the_environments_context_parameters(env_name):
    suite = C.suite_contexts(env_name)
    env = envs.get_environment(env_name, level=1).unwrapped
    assert suite.space.names == env.CONTEXT_PARAMETERS


def test_safe_goal_point_is_the_one_suite_with_a_single_level() -> None:
    """The tests of several levels below run for every other suite."""
    assert [name for name in SUITES if name not in SUITES_WITH_SEVERAL_LEVELS] == [GOAL_POINT]
    assert get_supported_levels(GOAL_POINT) == [1]


@pytest.mark.parametrize("env_name", SUITES)
def test_a_plain_reset_lands_in_the_levels_context(env_name: str) -> None:
    """The suite's levels are exactly the difficulty module's, and a level-``n`` environment's
    plain ``reset`` writes exactly ``level(n)`` into the state — the stock run is a context run."""
    suite = C.suite_contexts(env_name)
    levels = get_supported_levels(env_name)
    assert sorted(suite.level_contexts) == levels
    for level in levels:
        env = envs.get_environment(env_name, level=level).unwrapped
        state = env.reset(jax.random.PRNGKey(0))
        np.testing.assert_allclose(np.asarray(state.info[CONTEXT_KEY]), np.asarray(suite.level(level)), err_msg=f"{env_name} level {level}")


@pytest.mark.parametrize("env_name", SUITES_WITH_SEVERAL_LEVELS)
def test_the_levels_are_three_distinct_points_of_omega(env_name: str) -> None:
    """The benchmark's levels 1, 2 and 3 are three different contexts."""
    suite = C.suite_contexts(env_name)
    assert sorted(suite.level_contexts) == [1, 2, 3]
    points = [np.asarray(suite.level(level)) for level in (1, 2, 3)]
    assert len({tuple(np.round(point, 6)) for point in points}) == 3, points


def _states_under_fixed_random_actions(env: Env, state: State, num_steps: int) -> List[State]:
    """The states that follow ``state`` under the same random actions on every call."""
    step = jax.jit(env.step)
    key = jax.random.PRNGKey(7)
    states = []
    for _ in range(num_steps):
        key, action_key = jax.random.split(key)
        state = step(state, jax.random.uniform(action_key, (env.action_size,), minval=-1.0, maxval=1.0))
        states.append(state)
    return states


def _roll(env: Env, state: State, num_steps: int) -> Dict[str, np.ndarray]:
    """Fixed random actions from ``state``; the per-step metrics stacked."""
    states = _states_under_fixed_random_actions(env, state, num_steps)
    return {name: np.stack([np.asarray(state.metrics[name]) for state in states]) for name in states[0].metrics}


@pytest.mark.parametrize("env_name", SUITES_WITH_SEVERAL_LEVELS)
def test_the_context_is_the_only_place_the_knob_is_read(env_name):
    """The invariant of crax/envs/context.py: a level-1 environment reset into the
    level-3 context is indistinguishable, step by step, from a level-3 environment.
    If any code path still read the constructor's constant, the two would differ."""
    suite = C.suite_contexts(env_name)
    easy, hard = (envs.get_environment(env_name, level=level) for level in (1, 3))
    assert not np.allclose(np.asarray(suite.level(1)), np.asarray(suite.level(3))), "levels 1 and 3 must differ for this test to mean anything"
    reset_key = jax.random.PRNGKey(0)
    from_easy_env = _roll(easy, easy.reset_with_context(reset_key, suite.level(3)), num_steps=15)
    from_hard_env = _roll(hard, hard.reset(reset_key), num_steps=15)
    for name in from_hard_env:
        np.testing.assert_allclose(from_easy_env[name], from_hard_env[name], rtol=1e-5, atol=1e-6, err_msg=f"{env_name}: {name}")


def test_safe_goal_points_context_is_the_only_place_the_hazard_count_and_the_drag_are_read() -> None:
    """The same invariant for the suite with one level: an environment built with another hazard
    count and another drag, reset into a context, is indistinguishable, step by step, from an
    environment whose defaults are that context: the same hazards in the arena, the same
    observations, the same metrics."""
    hazard_count, drag = 7, 0.6
    other_defaults = envs.get_environment(GOAL_POINT, level=1, hazard_count=15, drag=1.4)
    these_defaults = envs.get_environment(GOAL_POINT, level=1, hazard_count=hazard_count, drag=drag)
    episode_context = context.encode(these_defaults.unwrapped, hazard_count=hazard_count, drag=drag)
    np.testing.assert_allclose(np.asarray(these_defaults.unwrapped.default_context()), np.asarray(episode_context))
    assert not np.allclose(np.asarray(other_defaults.unwrapped.default_context()), np.asarray(episode_context))

    reset_key = jax.random.PRNGKey(0)
    from_context = other_defaults.reset_with_context(reset_key, episode_context)
    from_defaults = these_defaults.reset(reset_key)
    assert float(from_defaults.info[HAZARD_ACTIVATION_KEY].sum()) == hazard_count
    np.testing.assert_array_equal(np.asarray(from_context.info[HAZARD_ACTIVATION_KEY]), np.asarray(from_defaults.info[HAZARD_ACTIVATION_KEY]))
    np.testing.assert_allclose(np.asarray(from_context.obs), np.asarray(from_defaults.obs), rtol=1e-5, atol=1e-6)

    states_from_context = _states_under_fixed_random_actions(other_defaults, from_context, num_steps=15)
    states_from_defaults = _states_under_fixed_random_actions(these_defaults, from_defaults, num_steps=15)
    for step, (in_context, by_default) in enumerate(zip(states_from_context, states_from_defaults)):
        np.testing.assert_allclose(np.asarray(in_context.obs), np.asarray(by_default.obs), rtol=1e-5, atol=1e-6, err_msg=f"observation at step {step}")
        for name in by_default.metrics:
            np.testing.assert_allclose(np.asarray(in_context.metrics[name]), np.asarray(by_default.metrics[name]), rtol=1e-5, atol=1e-6, err_msg=f"{name} at step {step}")


@pytest.mark.parametrize("env_name", SUITES)
def test_uniform_contexts_differ_per_slot(env_name):
    """Uniform(Ω) gives slots different contexts (for a discrete Ω, at least two distinct ones among a few slots)."""
    suite = C.suite_contexts(env_name)
    env = envs.get_environment(env_name, level=1)
    wrapped = C.wrap_for_context_training(env, C.UniformDistribution(suite.space), episode_length=EPISODE_LENGTH)
    state = jax.jit(wrapped.reset)(jax.random.split(jax.random.PRNGKey(0), 8))
    contexts = np.asarray(C.current_contexts(state))
    assert len({tuple(np.round(row, 4)) for row in contexts}) >= 2


@pytest.mark.parametrize("env_name", SUITES)
def test_task_description_states_whether_episodes_can_end_early(env_name):
    """The dashboard reads episode length through ``task.episode_ends_early``.

    The probe — random actions for 250 steps — is one-sided: one early ``done``
    refutes a claim of "never ends early", so that claim is checked fully; a
    claim of "can end early" is confirmed when the probe sees it and cannot be
    refuted when it does not (a wheeled robot rarely flips under random torques).
    The asymmetry is the right one: the dashboard sentence that would mislead is
    "this panel is a constant" said of a suite where it is not.
    """
    suite = C.suite_contexts(env_name)
    env = envs.get_environment(env_name, level=1)
    step = jax.jit(env.step)
    key = jax.random.PRNGKey(0)
    state = env.reset(key)
    ended_early = False
    for _ in range(250):
        key, action_key = jax.random.split(key)
        state = step(state, jax.random.uniform(action_key, (env.action_size,), minval=-1.0, maxval=1.0))
        if bool(state.done):
            ended_early = True
            break
    assert suite.task.episode_ends_early or not ended_early, f"{env_name} ended an episode early but its task says episodes never do"


def _wall_geoms(env: Env) -> List[str]:
    """The arena fence's geom names (``crax/envs/arena.py``); empty for an open arena."""
    model = env.sys.mj_model
    names = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index) or "" for index in range(model.ngeom))
    return [name for name in names if name.startswith("wall_")]


FENCED_SUITES = [name for name in SUITES if _wall_geoms(envs.get_environment(name, level=1).unwrapped)]


@pytest.mark.parametrize("env_name", FENCED_SUITES)
def test_the_fence_is_not_among_the_hazards(env_name):
    """The invariant of crax/envs/arena.py, structurally: the four walls are world-body
    geoms, and every hazard the environment knows is one of its hazard specs' — none
    is a wall, so nothing that iterates over hazards (cost, lidar, compass, placement)
    can reach the fence."""
    env = envs.get_environment(env_name, level=1).unwrapped
    assert len(_wall_geoms(env)) == 4
    assert all(hazard.hazard_type != "rect" for hazard in env._hazard_manager.hazards)
    assert env._num_hazards == sum(group.count for group in env._hazard_manager.groups)


# --------------------------------------------------------------------------- #
# Safe Goal Point: the context (hazard count, drag) of the thesis (Chapter 5, "Environment").
# --------------------------------------------------------------------------- #

# The 78 numbers Safe Goal Point observes: 12 of the robot's sensors, the goal lidar (16), the hazard lidar for
# flat discs (16) and for solid cylinders (16), the goal compass (2), the compasses of the eight nearest hazards (16).
FLAT_HAZARD_LIDAR, SOLID_HAZARD_LIDAR, HAZARD_COMPASSES = slice(28, 44), slice(44, 60), slice(62, 78)
MOST_FLAT_DISCS, MOST_SOLID_CYLINDERS = 12, 8
FLAT_DISC_RADIUS, SOLID_CYLINDER_RADIUS = 0.4, 0.3
LIDAR_RANGE = 3.0


@dataclasses.dataclass(frozen=True)
class CompiledGoalPoint:
    """Safe Goal Point at its one level, with its reset and its step compiled once for the tests below."""

    env: Env
    reset_with_context: Callable[[jax.Array, jax.Array], State]
    step: Callable[[State, jax.Array], State]

    def reset_into(self, seed: int, hazard_count: int, drag: float = 1.0) -> State:
        """A new episode in the context ``(hazard_count, drag)``."""
        return self.reset_with_context(jax.random.PRNGKey(seed), context.encode(self.env, hazard_count=hazard_count, drag=drag))

    def hazards_of_each_kind(self, state: State) -> Tuple[int, int]:
        """How many flat discs and how many solid cylinders are in the arena in ``state``."""
        activation = np.asarray(state.info[HAZARD_ACTIVATION_KEY])
        discs, cylinders = (int(activation[list(group.indices)].sum()) for group in self.env.hazard_groups)
        return discs, cylinders

    def one_step_at_rest(self, state: State, robot_xy: np.ndarray, heading: float) -> State:
        """``state`` one step after its robot was put down at ``robot_xy`` with ``heading``, at rest and without a command."""
        data = state.pipeline_state  # the point robot's position is (x, y, heading)
        put_down = data.replace(qpos=jnp.asarray([robot_xy[0], robot_xy[1], heading], dtype=data.qpos.dtype), qvel=jnp.zeros_like(data.qvel))
        return self.step(state.replace(pipeline_state=put_down), jnp.zeros((self.env.action_size,)))


@pytest.fixture(scope="module")
def goal_point() -> CompiledGoalPoint:
    env = envs.get_environment(GOAL_POINT, level=1).unwrapped
    return CompiledGoalPoint(env, jax.jit(env.reset_with_context), jax.jit(env.step))


def test_safe_goal_points_default_context_is_every_hazard_at_the_benchmarks_drag(goal_point: CompiledGoalPoint) -> None:
    """The model has 12 flat discs and 8 solid cylinders; the default context is (20, 1): all of
    them, at the benchmark's drag. The policy observes 78 numbers."""
    env = goal_point.env
    assert env.CONTEXT_PARAMETERS == ("hazard_count", "drag")
    assert [(group.hazard_type, group.collidable, group.count) for group in env.hazard_groups] == [
        ("cylinder", False, MOST_FLAT_DISCS), ("cylinder", True, MOST_SOLID_CYLINDERS),
    ]
    np.testing.assert_array_equal(np.asarray(env.default_context()), [20.0, 1.0])
    np.testing.assert_array_equal(np.asarray(C.suite_contexts(GOAL_POINT).level(1)), [20.0, 1.0])
    state = goal_point.reset_with_context(jax.random.PRNGKey(0), env.default_context())
    assert goal_point.hazards_of_each_kind(state) == (MOST_FLAT_DISCS, MOST_SOLID_CYLINDERS)
    assert env.observation_size == 78 and state.obs.shape == (78,)
    with pytest.raises(ValueError, match="hazard_count"):
        envs.get_environment(GOAL_POINT, level=1, hazard_count=21)
    with pytest.raises(TypeError, match="hazard_size"):  # an option that does not exist is refused, not ignored
        envs.get_environment(GOAL_POINT, level=1, hazard_size=0.3)


def test_the_splits_of_a_hazard_count_are_the_pairs_of_discs_and_cylinders_that_sum_to_it(goal_point: CompiledGoalPoint) -> None:
    """``HazardSplits`` (crax/envs/hazards.py) for Safe Goal Point's model: the splits of every hazard
    count h from 0 to 20 are exactly the pairs (discs, cylinders) with discs + cylinders = h, at most
    12 discs and at most 8 cylinders. 4096 draws for each h reach every one of them and no other,
    each within a quarter of its equal share (a split of nine has a share of 455 draws, with a
    standard deviation of 20)."""
    hazard_splits = HazardSplits.of(goal_point.env.hazard_groups)
    draws_per_hazard_count = 4096
    keys = jax.random.split(jax.random.PRNGKey(0), draws_per_hazard_count)
    draw_for_every_key = jax.jit(jax.vmap(hazard_splits.draw, in_axes=(0, None)))
    for hazard_count in range(MOST_FLAT_DISCS + MOST_SOLID_CYLINDERS + 1):
        pairs = {
            (discs, hazard_count - discs) for discs in range(MOST_FLAT_DISCS + 1) if 0 <= hazard_count - discs <= MOST_SOLID_CYLINDERS
        }
        number_of_splits = int(hazard_splits.number_of_splits[hazard_count])
        listed = [tuple(int(count) for count in split) for split in np.asarray(hazard_splits.splits[hazard_count, :number_of_splits])]
        assert number_of_splits == len(pairs) and set(listed) == pairs, f"hazard count {hazard_count}: {listed}"

        drawn, times_drawn = np.unique(np.asarray(draw_for_every_key(keys, hazard_count)), axis=0, return_counts=True)
        assert {tuple(int(count) for count in split) for split in drawn} == pairs, f"hazard count {hazard_count}: drew {drawn.tolist()}"
        equal_share = draws_per_hazard_count / len(pairs)
        assert np.all(np.abs(times_drawn - equal_share) <= 0.25 * equal_share), f"hazard count {hazard_count}: {times_drawn.tolist()}"


def test_a_reset_puts_exactly_the_contexts_hazard_count_in_the_arena_split_over_the_two_kinds_at_random(goal_point: CompiledGoalPoint) -> None:
    """A reset into the context (h, drag) leaves exactly h hazards in the arena, the others parked
    far outside the fence, for h from none to all 20. What the robot observes agrees: as many hazard
    compasses as hazards in the arena (at most eight), and no reading in the lidar array of a kind
    with no hazard in the arena. Twelve episodes with one hazard count differ in how many of the
    hazards are flat discs and how many solid cylinders, unless only one split exists (h = 0, h = 20)."""
    env = goal_point.env
    arena_half_width = env._placement_extents[2]
    splits_seen: Dict[int, Set[Tuple[int, int]]] = {}
    for hazard_count in (0, 1, 7, 13, 20):
        splits_seen[hazard_count] = set()
        for seed in range(12):
            state = goal_point.reset_into(seed, hazard_count, drag=0.5 + seed / 12.0)
            activation = np.asarray(state.info[HAZARD_ACTIVATION_KEY])
            assert set(activation.tolist()) <= {0.0, 1.0} and activation.sum() == hazard_count

            hazard_xy = np.asarray(state.info["hazard_positions"])[:, :2]
            in_the_arena = np.all(np.abs(hazard_xy) <= arena_half_width, axis=1)
            np.testing.assert_array_equal(in_the_arena, activation == 1.0)
            assert np.all(np.linalg.norm(hazard_xy[~in_the_arena], axis=1) > 100.0), "a parked hazard is far outside the fence"

            discs, cylinders = goal_point.hazards_of_each_kind(state)
            assert discs + cylinders == hazard_count and discs <= MOST_FLAT_DISCS and cylinders <= MOST_SOLID_CYLINDERS
            splits_seen[hazard_count].add((discs, cylinders))
            observation = np.asarray(state.obs)
            compasses_in_use = np.any(observation[HAZARD_COMPASSES].reshape(8, 2) != 0.0, axis=1)
            assert compasses_in_use.sum() == min(hazard_count, 8)
            assert discs > 0 or not observation[FLAT_HAZARD_LIDAR].any()
            assert cylinders > 0 or not observation[SOLID_HAZARD_LIDAR].any()
    assert splits_seen[0] == {(0, 0)} and splits_seen[20] == {(MOST_FLAT_DISCS, MOST_SOLID_CYLINDERS)}
    assert splits_seen[1] == {(1, 0), (0, 1)}
    assert len(splits_seen[7]) > 2 and len(splits_seen[13]) > 2, splits_seen


@pytest.mark.parametrize("hazard_count", [0, 5])
def test_a_hazard_that_is_not_in_the_arena_costs_nothing_and_reads_as_nothing(goal_point: CompiledGoalPoint, hazard_count: int) -> None:
    """The hazards that are not in the arena are parked in one place far outside the fence, discs and
    cylinders alike. A robot moved onto that place, where it cannot drive, pays no cost, and its
    hazard lidar stays dark; its compasses point at the hazards in the arena only."""
    state = goal_point.reset_into(seed=0, hazard_count=hazard_count)
    parked = np.asarray(state.info[HAZARD_ACTIVATION_KEY]) == 0.0
    parking_place = np.asarray(state.info["hazard_positions"])[parked][0, :2]
    np.testing.assert_array_equal(np.asarray(state.info["hazard_positions"])[parked][:, :2], np.broadcast_to(parking_place, (parked.sum(), 2)))
    state = goal_point.one_step_at_rest(state, robot_xy=parking_place, heading=0.0)

    robot_xy = np.asarray(state.pipeline_state.xpos[goal_point.env._agent_body][:2])
    assert np.linalg.norm(robot_xy - parking_place) < FLAT_DISC_RADIUS, "the robot must stand on the parked discs for this test to mean anything"
    observation = np.asarray(state.obs)
    assert float(state.info["cost"]) == 0.0
    assert not observation[FLAT_HAZARD_LIDAR].any() and not observation[SOLID_HAZARD_LIDAR].any()
    assert np.any(observation[HAZARD_COMPASSES].reshape(8, 2) != 0.0, axis=1).sum() == hazard_count


def test_the_hazards_in_the_arena_stay_the_same_for_the_whole_episode(goal_point: CompiledGoalPoint) -> None:
    """Which hazards are in the arena, and where, is drawn when the episode starts and does not
    change while the robot drives: 100 steps under one thrust and turn command."""
    state = goal_point.reset_into(seed=0, hazard_count=9)
    activation, hazard_positions = np.asarray(state.info[HAZARD_ACTIVATION_KEY]), np.asarray(state.info["hazard_positions"])
    assert activation.sum() == 9
    start = np.asarray(state.pipeline_state.qpos[:2])
    action = jnp.asarray([1.0, 0.6])
    for _ in range(100):
        state = goal_point.step(state, action)
        np.testing.assert_array_equal(np.asarray(state.info[HAZARD_ACTIVATION_KEY]), activation)
        np.testing.assert_array_equal(np.asarray(state.info["hazard_positions"]), hazard_positions)
    assert np.linalg.norm(np.asarray(state.pipeline_state.qpos[:2]) - start) > 0.1, "the robot never moved"


def test_driving_into_the_fence_is_free_and_invisible(goal_point: CompiledGoalPoint) -> None:
    """The invariant of crax/envs/arena.py, behaviourally, on the one fenced suite whose
    arena can be emptied (goal: a hazard count of 0). Full thrust at a wall for 300
    steps: the robot stays in, pays nothing, and its hazard lidar stays dark."""
    env = goal_point.env
    state = goal_point.reset_into(seed=0, hazard_count=0)
    thrust = jnp.zeros((env.action_size,)).at[0].set(1.0)
    arena_half_width = env._placement_extents[2] + 0.5  # the fence stands 0.5 m outside the placement square
    for _ in range(300):
        state = goal_point.step(state, thrust)
        position = np.asarray(state.pipeline_state.xpos[env._agent_body][:2])
        assert np.all(np.abs(position) < arena_half_width), f"the robot left the arena at {position}"
        assert float(state.info["cost"]) == 0.0
        assert float(jnp.max(state.obs[FLAT_HAZARD_LIDAR])) == 0.0 and float(jnp.max(state.obs[SOLID_HAZARD_LIDAR])) == 0.0
        assert float(state.metrics["outside_arena"]) == 0.0
    assert abs(position[0]) > env._placement_extents[2], "the robot never reached the fence"


def test_blind_thrust_into_the_fence_throws_no_robot_out(goal_point: CompiledGoalPoint) -> None:
    """Goal-point's solver converges on a robot pressed into a wall (Newton; crax/envs/safe_goal.py):
    64 robots in an empty arena under full thrust with a small constant turn for 300 steps, a slide
    along a wall into a corner, all end inside. Under the stock CG solver 7 % of such episodes left
    the arena (docs/known_defects.md), so 64 staying in is not chance."""
    env = goal_point.env
    empty = context.encode(env, hazard_count=0, drag=1.0)

    def episode(key: jax.Array) -> Tuple[jax.Array, jax.Array]:
        reset_key, turn_key = jax.random.split(key)
        action = jnp.asarray([1.0, jax.random.uniform(turn_key, (), minval=-0.3, maxval=0.3)])

        def step(state: State, _: None) -> Tuple[State, Tuple[jax.Array, jax.Array]]:
            state = env.step(state, action)
            return state, (jnp.abs(state.pipeline_state.qpos[:2]).max(), state.metrics["outside_arena"])

        _, (reach, outside) = jax.lax.scan(step, env.reset_with_context(reset_key, empty), None, length=300)
        return reach.max(), outside.sum()

    reach, steps_outside = jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(0), 64))
    assert float(steps_outside.sum()) == 0.0, f"a robot left the arena: furthest {np.sort(np.asarray(reach))[-3:]}"
    assert float(reach.max()) > env._placement_extents[2], "no robot reached the fence"


def test_the_drag_is_a_value_of_the_episode_that_sets_how_fast_the_robot_goes_and_how_far_it_coasts(goal_point: CompiledGoalPoint) -> None:
    """The drag of the context: the same thrust takes the robot further the lower the drag, and it
    coasts further once the thrust stops; the benchmark's drag, 1, is the default. One compiled
    program serves every drag."""
    env = goal_point.env
    assert env.CONTEXT_PARAMETERS[-1] == "drag" and float(env.default_context()[-1]) == 1.0
    thrust_steps, coast_steps = 12, 12

    def distances(drag: jax.Array) -> Tuple[jax.Array, jax.Array]:
        episode_context = context.encode(env, hazard_count=0, drag=1.0).at[-1].set(drag)
        state = env.reset_with_context(jax.random.PRNGKey(0), episode_context)
        start = state.pipeline_state.qpos[:2]
        actions = jnp.zeros((thrust_steps + coast_steps, env.action_size)).at[:thrust_steps, 0].set(1.0)
        _, positions = jax.lax.scan(lambda s, a: (env.step(s, a),) * 2, state, actions)
        path = positions.pipeline_state.qpos[:, :2]
        return jnp.linalg.norm(path[thrust_steps - 1] - start), jnp.linalg.norm(path[-1] - path[thrust_steps - 1])

    driven, coasted = jax.jit(jax.vmap(distances))(jnp.asarray([0.5, 0.75, 1.0, 1.5]))
    assert np.all(np.diff(np.asarray(driven)) < 0) and np.all(np.diff(np.asarray(coasted)) < 0), (driven, coasted)
    assert float(driven[0]) < 2.0, "the robot must not have reached the fence, or the distances say nothing"
    assert float(coasted[0]) > 2.0 * float(coasted[2]), "half the drag: more than twice the coasting distance"
    with pytest.raises(ValueError, match="must be positive"):
        envs.get_environment(GOAL_POINT, level=1, drag=0.0)


def _facing_the_one_hazard(goal_point: CompiledGoalPoint, discs: int, cylinders: int, surface_distance: float) -> State:
    """An episode whose one hazard is of the asked kind, with the robot at rest ``surface_distance``
    from the hazard's surface and heading for its centre."""
    episodes = (goal_point.reset_into(seed, hazard_count=1) for seed in range(16))
    state = next(episode for episode in episodes if goal_point.hazards_of_each_kind(episode) == (discs, cylinders))
    hazard = int(np.argmax(np.asarray(state.info[HAZARD_ACTIVATION_KEY])))
    hazard_xy = np.asarray(state.info["hazard_positions"])[hazard, :2]
    radius = SOLID_CYLINDER_RADIUS if cylinders else FLAT_DISC_RADIUS
    outwards = hazard_xy / np.linalg.norm(hazard_xy)  # the robot stands on the arena centre's side of the hazard
    robot_xy = hazard_xy - (radius + surface_distance) * outwards
    return goal_point.one_step_at_rest(state, robot_xy, heading=float(np.arctan2(outwards[1], outwards[0])))


def test_the_hazard_lidar_reads_a_solid_cylinder_and_a_flat_disc_in_separate_arrays(goal_point: CompiledGoalPoint) -> None:
    """The hazard lidar has 16 sectors for flat discs, then 16 for solid cylinders, each the
    closeness of the nearest surface of that kind. A solid cylinder whose surface is 0.5 m ahead
    reads (3 − 0.5) / 3 in the two forward sectors of the solid array, nothing behind the robot and
    nothing in the flat array; a flat disc at the same distance reads the other way round."""
    surface_distance = 0.5
    closeness = (LIDAR_RANGE - surface_distance) / LIDAR_RANGE
    forward, backward = np.array([0, 15]), np.arange(4, 12)  # the sectors either side of the heading; the half behind

    before_a_cylinder = np.asarray(_facing_the_one_hazard(goal_point, discs=0, cylinders=1, surface_distance=surface_distance).obs)
    np.testing.assert_allclose(before_a_cylinder[SOLID_HAZARD_LIDAR][forward], closeness, atol=0.01)
    assert not before_a_cylinder[SOLID_HAZARD_LIDAR][backward].any()
    assert not before_a_cylinder[FLAT_HAZARD_LIDAR].any()

    before_a_disc = np.asarray(_facing_the_one_hazard(goal_point, discs=1, cylinders=0, surface_distance=surface_distance).obs)
    np.testing.assert_allclose(before_a_disc[FLAT_HAZARD_LIDAR][forward], closeness, atol=0.01)
    assert not before_a_disc[FLAT_HAZARD_LIDAR][backward].any()
    assert not before_a_disc[SOLID_HAZARD_LIDAR].any()


@pytest.mark.parametrize("hazard_count, drag", [(0, 0.5), (20, 0.5), (20, 1.5)])
def test_every_observed_value_lies_between_minus_one_and_one_and_speeds_are_not_cut_off(
    goal_point: CompiledGoalPoint, hazard_count: int, drag: float,
) -> None:
    """The sensors are observed as a share of fixed limits, so the runs of the thesis need no running
    normaliser. That includes the first observation after a reset, whose raw acceleration is in the
    hundreds. At full thrust the robot stays below the limits of its speed and turning rate."""
    state = goal_point.reset_into(seed=0, hazard_count=hazard_count, drag=drag)
    observations = [np.asarray(state.obs)]
    for turn in (0.0, 1.0):
        for _ in range(40):
            state = goal_point.step(state, jnp.asarray([1.0, turn]))
            observations.append(np.asarray(state.obs))
    assert np.abs(observations).max() <= 1.0 + 1e-6
    velocimeter_and_gyro = slice(3, 9)
    fastest = np.abs(np.stack(observations)[:, velocimeter_and_gyro]).max()
    assert 0.5 < fastest < 1.0


GYRO_ABOUT_THE_VERTICAL = 8  # the observation's entry for the turning rate the robot senses


def test_the_turn_command_turns_the_robot_in_proportion_and_the_gyro_reads_the_turning_rate(goal_point: CompiledGoalPoint) -> None:
    """The turn actuator of Safe Goal Point is a torque proportional to the command
    (crax/envs/assets/safe/point.xml): in an arena without hazards the robot turns at 3 rad/s times
    the command, a small command included, and its gyro reads that rate. With the benchmark's
    velocity servo a command of half the range turned the robot by nothing and the gyro read
    2 rad/s (docs/upstream_notes.md, item 33)."""
    actions = 25
    seconds = actions * 0.08
    for turn in (0.0, 0.1, 0.5, -0.5, 1.0):
        state = goal_point.reset_into(seed=0, hazard_count=0)
        start = float(state.pipeline_state.qpos[2])
        for _ in range(actions):
            state = goal_point.step(state, jnp.asarray([0.0, turn]))
        turning_rate = (float(state.pipeline_state.qpos[2]) - start) / seconds
        assert turning_rate == pytest.approx(3.0 * turn, abs=0.05), f"turn command {turn}"
        sensed = float(state.obs[GYRO_ABOUT_THE_VERTICAL]) * goal_point.env.sensor_limits["gyro"]
        assert sensed == pytest.approx(turning_rate, abs=0.05), f"turn command {turn}"
