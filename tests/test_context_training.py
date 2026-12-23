"""Tests for the trainer wiring of context distributions (task board T1–T3).

Unit tests cover the round schedule, round data → episode feedback, and the
realised-curriculum summaries. The end-to-end tests run a tiny PPO-Lagrange
training on ``safe_velocity_ant`` on CPU with each distribution and check that

* one compiled call is one round and the hook runs after every round,
* the staged curriculum switches levels at the planned rounds without a
  recompile of the epoch program,
* the policy is tested on the training contexts at every evaluation,
* the realised curriculum q̂ is reported next to the intended one,
* the per-context constraint runs on an Ω with integer dimensions (``safe_lift_ant``): a
  multiplier network λ(ω), a context-conditioned policy,
* two runs that differ only in their seed start from different multiplier networks,
* a run under Safe Goal Point's evaluation protocol never trains on a held-out context.

Run with: JAX_PLATFORMS=cpu pytest tests/test_context_training.py -v
"""
from __future__ import annotations

import argparse
import pathlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import jax
import numpy as np
import pytest

from crax import envs
from training import contexts as C
from training.contexts.training_curriculum import NUM_BINS, SECTION as CURRICULUM
from training import dashboard
from training.agents.ppo_lag.train import train as train_ppo_lag
from training.agents.ppo_pid.train import train as train_ppo_pid
from training.agents.ppo import train as ppo_train
from training.contexts.distributions import PrioritizedLevelReplayParameters
from training.rounds import LearningSignalsFunction, Signal, rounds_between_evaluations, rounds_of_run
from training import replay
from crax.envs.base import State
from study import context_space

ENV_NAME = "safe_velocity_ant"
GOAL_POINT = "safe_goal_point"
# The thesis's formulation F2: a context-conditioned policy under the per-context constraint.
FORMULATION_F2 = C.Learner(constraint="network", policy_context="told")
REWARD, COST, LAGRANGIAN = Signal.REWARD_ADVANTAGE, Signal.COST_ADVANTAGE, Signal.LAGRANGIAN_ADVANTAGE


# --------------------------------------------------------------------------- #
# Unit: schedule, round data, realised curriculum
# --------------------------------------------------------------------------- #


def test_a_run_trains_whole_rounds_between_evaluations_so_its_length_can_exceed_the_steps_asked_for():
    """The one definition of a run's length, read by the trainer and by the setup (which splits a
    staged curriculum over it and tells the dashboard): 500 million steps are 763 rounds, but 21
    evaluations at equal distances make them 780, the thesis's number."""
    steps_per_round = 655_360
    assert rounds_between_evaluations(500_000_000, 21, steps_per_round) == 39
    assert rounds_of_run(500_000_000, 21, steps_per_round) == rounds_of_run(780 * steps_per_round, 21, steps_per_round) == 780
    assert rounds_of_run(500_000_000, 2, steps_per_round) == rounds_of_run(500_000_000, 0, steps_per_round) == 763


def test_cost_tail_reads_a_population_of_episode_costs_against_the_budget():
    from training.evaluation import CostTail

    tail = CostTail(budget=25.0)
    costs = np.array([0.0, 10.0, 20.0, 30.0, 50.0, 100.0, 101.0, 500.0])
    assert tail.metrics(costs) == {
        "episode_cost_median": 40.0,  # between 30 and 50
        "episode_cost_over_budget": 5 / 8,  # strictly over 25
        "episode_cost_over_4x_budget": 2 / 8,  # strictly over 100
    }
    with pytest.raises(ValueError, match="nonnegative"):
        CostTail(budget=-1.0)
    with pytest.raises(ValueError, match="one cost per episode"):
        tail.metrics(np.zeros((2, 3)))


def test_distribution_specs_parse_and_reject_garbage():
    suite = C.suite_contexts(ENV_NAME)
    assert isinstance(C.parse_distribution("uniform", suite, suite.space, 10), C.UniformDistribution)
    fixed = C.parse_distribution("level:2", suite, suite.space, 10)
    assert isinstance(fixed, C.FixedContext) and float(fixed.context[0]) == float(suite.level(2)[0])
    staged = C.parse_distribution("staged:1,3", suite, suite.space, 10)
    assert isinstance(staged, C.StagedContexts) and list(staged.switch_rounds) == [5]
    for bad in ("level", "uniform:2", "staged:", "gaussian", "plr"):  # plr chooses among cells, which a region alone does not have
        with pytest.raises(ValueError):
            C.parse_distribution(bad, suite, suite.space, 10)

    goal_point = C.suite_contexts(GOAL_POINT)
    settings = C.PrioritizedLevelReplaySettings(replay_probability=0.9)
    train_on = lambda spec, protocol_name=C.HELD_OUT_KINDS_PROTOCOL, reference=False: C.training_distribution(
        spec, goal_point, goal_point.protocol(protocol_name), reference, 10, C.CurriculumSettings(settings))
    assert isinstance(train_on("uniform"), C.UniformDistribution)
    plr = train_on("plr")
    assert isinstance(plr, C.PrioritizedLevelReplay) and plr.settings == settings and plr.cells.size == 178
    assert train_on("plr", reference=True).cells.size == 420
    assert [train_on(spec).score for spec in ("plr", "plr:cost", "plr:lagrangian")] == [REWARD, COST, LAGRANGIAN]
    for bad in ("plr:", "plr:0.5", "plr:return", "plr:REWARD_ADVANTAGE", "scg:cost"):
        with pytest.raises(ValueError, match="cannot parse"):
            train_on(bad)
    with pytest.raises(ValueError, match="--evaluation_protocol"):
        train_on("plr", protocol_name=C.NO_PROTOCOL)
    assert C.spec_label("staged:1,2,3") == "staged123"


def test_a_protocol_decides_what_a_run_trains_on_and_every_run_of_it_is_evaluated_alike():
    """Without a protocol: trained and tested on Ω. Under Safe Goal Point's protocol (the thesis's
    training contexts and held-out contexts): the training distribution samples the training
    contexts only, the reference run all of the protocol's contexts, and both are tested on the
    same six sets — the training contexts and the five kinds of held-out contexts, not the
    held-out contexts of no kind — so they compare evaluation by evaluation. The reference is a
    different arm. The learner is built over the protocol's
    contexts: the multiplier network is a function on them, and a context-conditioned policy
    reads every coordinate, the drag included."""
    common = dict(environment_overrides={}, num_timesteps=1000, num_evals=2, num_envs=4, batch_size=4, unroll_length=5, num_minibatches=2)
    setup = lambda env_name, spec, protocol_name, reference, learner=C.DEFAULT_LEARNER: C.context_training_setup(
        env_name, spec, learner, curriculum_settings=C.CurriculumSettings(), protocol_name=protocol_name, reference=reference, **common)
    velocity = setup(ENV_NAME, "uniform", C.NO_PROTOCOL, False)
    plain = setup(GOAL_POINT, "uniform", C.NO_PROTOCOL, False)
    assert [e.name for e in velocity.evaluations] == [e.name for e in plain.evaluations] == [C.TRAINING_EVALUATION]
    assert plain.distribution.space == plain.evaluations[0].distribution.space == plain.suite.space

    held_out = setup(GOAL_POINT, "uniform", C.HELD_OUT_KINDS_PROTOCOL, False)
    reference = setup(GOAL_POINT, "uniform", C.HELD_OUT_KINDS_PROTOCOL, True)
    protocol = held_out.suite.protocol(C.HELD_OUT_KINDS_PROTOCOL)
    assert held_out.distribution.space == protocol.training and reference.distribution.space == protocol.contexts == held_out.suite.space
    kinds = ["interpolation_in_drag", "extrapolation_in_drag", "interpolation_in_hazard_count", "extrapolation_in_hazard_count", "combination"]
    names = [C.TRAINING_EVALUATION, *kinds]
    assert [region.name for region in protocol.held_out] == [*kinds, "other"]
    assert [e.name for e in held_out.evaluations] == [e.name for e in reference.evaluations] == names
    assert held_out.train_kwargs(training_log=None)["evaluation_populations"].names == tuple(names)
    assert held_out.wandb_config()["evaluations"] == reference.wandb_config()["evaluations"]
    assert held_out.wandb_config()["evaluations"]["combination"] == "held-out contexts: combination"
    by_name = {e.name: e.distribution.space for e in held_out.evaluations}
    assert by_name[C.TRAINING_EVALUATION] == protocol.training
    assert all(by_name[region.name] == region.space for region in protocol.held_out if region.name in kinds)
    assert (held_out.arm, reference.arm) == ("uniform scalar blind", "uniform scalar blind reference")
    assert (held_out.wandb_config()["evaluation_protocol"], held_out.wandb_config()["reference"], reference.wandb_config()["reference"]) == (
        C.HELD_OUT_KINDS_PROTOCOL, False, True)

    # training on a held-out level is refused, alone or as a stage of a curriculum; a reference run may
    for spec in ("level:1", "staged:1"):
        with pytest.raises(ValueError, match="not among the contexts"):
            setup(GOAL_POINT, spec, C.HELD_OUT_KINDS_PROTOCOL, False)
    assert isinstance(setup(GOAL_POINT, "level:1", C.HELD_OUT_KINDS_PROTOCOL, True).distribution, C.FixedContext)
    assert isinstance(setup(GOAL_POINT, "staged:1", C.HELD_OUT_KINDS_PROTOCOL, True).distribution, C.StagedContexts)
    assert setup(GOAL_POINT, "plr", C.HELD_OUT_KINDS_PROTOCOL, False).distribution.space == protocol.training
    with pytest.raises(ValueError, match="holds none out"):
        setup(GOAL_POINT, "uniform", C.NO_PROTOCOL, True)
    with pytest.raises(ValueError, match="need a context distribution"):
        setup(GOAL_POINT, C.NO_DISTRIBUTION, C.HELD_OUT_KINDS_PROTOCOL, False)

    # the per-context constraint is a multiplier network on the protocol's contexts, whatever the run
    # trains on; a context-conditioned policy reads the hazard count and the drag, a context-blind one neither
    context_conditioned = setup(GOAL_POINT, "plr", C.HELD_OUT_KINDS_PROTOCOL, False, learner=FORMULATION_F2)
    context_blind = setup(GOAL_POINT, "plr", C.HELD_OUT_KINDS_PROTOCOL, False, learner=C.Learner(constraint="network", policy_context="blind"))
    assert (context_conditioned.arm, context_blind.arm) == ("plr network told", "plr network blind")
    assert context_conditioned.train_kwargs(training_log=None)["lagrange_constraint"] == context_blind.train_kwargs(training_log=None)["lagrange_constraint"] == C.NetworkConstraint(protocol.contexts)
    assert context_conditioned.train_kwargs(training_log=None)["network_factory"].keywords["policy_context_columns"] == (0, 1)
    assert context_blind.train_kwargs(training_log=None)["network_factory"].keywords["policy_context_columns"] == ()
    assert [e.name for e in context_conditioned.evaluations] == names and context_conditioned.distribution.space == protocol.training


def _synthetic_round() -> C.RoundRollout:
    """Two slots, five steps, one unroll. Each slot ends an episode on step 2 and starts a new
    one; the advantage is −1 in the lower half of Ω's used range and +2 in the upper half."""
    contexts = np.asarray([[1.28, 1.28, 1.28, 1.4, 1.4], [1.72, 1.72, 1.72, 1.6, 1.6]], np.float32)[..., None]  # inside Ω = [≈1.05, ≈2.62]
    done = np.zeros((2, 5), np.float32)
    done[:, 2] = 1.0
    recorded = {  # as the trainer records them: [num_unrolls × num_slots, unroll_length, ...]
        C.TRANSITION_CONTEXT_KEY: contexts,
        C.SLOT_INDEX_KEY: np.array([[0] * 5, [1] * 5], np.int32),
        "episode_done": done,
        "episode_metrics": {
            "sum_reward": np.arange(10, dtype=np.float32).reshape(2, 5),
            "cost": np.full((2, 5), 3.0, np.float32),
        },
    }
    reward_advantage = np.where(contexts[..., 0] < 1.5, -1.0, 2.0).astype(np.float32)
    signals = {REWARD: reward_advantage, COST: -reward_advantage, LAGRANGIAN: 3 * reward_advantage}
    transitions = C.Transitions.from_recorded_fields(recorded, signals, num_slots=2)
    statistics = frozenset(C.EpisodeStatistic(signal, C.MeanAbsolute()) for signal in Signal)
    return C.RoundRollout(4, transitions, C.EpisodeTracker(num_slots=2, statistics=statistics).complete(transitions))


def test_rollout_has_the_transitions_per_slot_and_the_episodes_that_ended():
    data = _synthetic_round()
    assert data.round_index == 4
    transitions, episodes = data.transitions, data.completed_episodes
    assert (transitions.num_slots, transitions.steps_per_slot, transitions.num_transitions) == (2, 5, 10)
    np.testing.assert_allclose(transitions.signals[REWARD], [[-1.0] * 5, [2.0] * 5])
    np.testing.assert_allclose(transitions.signals[LAGRANGIAN], [[-3.0] * 5, [6.0] * 5])
    assert episodes.count == 2
    np.testing.assert_allclose(episodes.contexts[:, 0], [1.28, 1.72])
    np.testing.assert_allclose(episodes.returns, [2.0, 7.0])  # the recorded totals at the done transitions
    np.testing.assert_allclose(episodes.costs, [3.0, 3.0])
    np.testing.assert_array_equal(episodes.lengths, [3, 3])  # the transitions seen, up to and including the done
    mean_absolute = lambda signal: episodes.statistics[C.EpisodeStatistic(signal, C.MeanAbsolute())]
    np.testing.assert_allclose(mean_absolute(REWARD), [1.0, 2.0])  # mean |advantage| over the episode's three steps
    np.testing.assert_allclose(mean_absolute(COST), [1.0, 2.0])
    np.testing.assert_allclose(mean_absolute(LAGRANGIAN), [3.0, 6.0])
    with pytest.raises(ValueError, match="signals"):
        C.Transitions(transitions.contexts, transitions.episode_done, transitions.episode_return, transitions.episode_cost,
                      {REWARD: transitions.signals[REWARD][:, :3]})


def _histogram_masses(histogram) -> np.ndarray:
    return np.asarray(histogram.histogram, dtype=float)


def test_training_curriculum_metrics_give_intended_sampled_experienced_and_value_loss():
    import wandb

    suite = C.suite_contexts(ENV_NAME)
    distribution = C.parse_distribution("staged:1,2,3", suite, suite.space, total_rounds=6)
    data = _synthetic_round()
    metrics = C.training_curriculum_metrics(distribution, distribution.initialise(), data)
    assert all(key.startswith(CURRICULUM) for key in metrics)
    for name in ("intended", "sampled", "experienced"):
        histogram = metrics[f"{CURRICULUM}{name}/velocity_threshold"]
        assert isinstance(histogram, wandb.Histogram)
        assert len(histogram.histogram) == NUM_BINS
        assert _histogram_masses(histogram).sum() == pytest.approx(1.0)
    # intended: the stage-0 point mass, shown by sampling it
    assert metrics[CURRICULUM + "intended/velocity_threshold/mean"] == pytest.approx(float(suite.level(1)[0]))
    assert metrics[CURRICULUM + "intended/velocity_threshold/std"] == 0.0
    assert int((_histogram_masses(metrics[CURRICULUM + "intended/velocity_threshold"]) > 0).sum()) == 1
    assert metrics[CURRICULUM + "distribution/stage"] == 0
    assert metrics[CURRICULUM + "num_transitions"] == 10
    assert metrics[CURRICULUM + "num_completed_episodes"] == 2
    assert metrics[CURRICULUM + "experienced/velocity_threshold/mean"] == pytest.approx(1.5)  # all 10 transitions
    assert metrics[CURRICULUM + "sampled/velocity_threshold/mean"] == pytest.approx(1.5)  # episodes at 1.28 and 1.72
    lengths = _histogram_masses(metrics[CURRICULUM + "episode_length/velocity_threshold"])
    assert sorted(lengths[lengths > 0]) == [3.0, 3.0]  # 0 where no episode ended
    # value loss: mean |advantage| of the transitions in each bin (|−1| below 1.5, 2 above), 0 in empty bins
    value_loss = _histogram_masses(metrics[CURRICULUM + "reward_value_loss/velocity_threshold"])
    np.testing.assert_allclose(_histogram_masses(metrics[CURRICULUM + "cost_value_loss/velocity_threshold"]), value_loss)
    np.testing.assert_allclose(_histogram_masses(metrics[CURRICULUM + "lagrangian_value_loss/velocity_threshold"]), 3 * value_loss)
    edges = np.linspace(float(suite.space.low[0]), float(suite.space.high[0]), NUM_BINS + 1)
    flat_contexts, flat_advantage = data.transitions.flat_contexts[:, 0], data.transitions.flat_signals[REWARD]
    bins = np.digitize(flat_contexts, edges) - 1
    expected = [np.abs(flat_advantage[bins == b]).mean() if np.any(bins == b) else 0.0 for b in range(NUM_BINS)]
    np.testing.assert_allclose(value_loss, expected)
    assert 0.0 in value_loss and 1.0 in value_loss and 2.0 in value_loss
    assert not any("bin_" in key or "completed_episodes/" in key for key in metrics)


def test_the_training_log_counts_every_started_episode_and_every_transition_in_its_cell_and_survives_its_file(tmp_path: pathlib.Path):
    """An episode starts at the first reset and right after another ended in its slot, also when
    that was the round's last step. Its cell is one the run may train on: a drag on the border of
    the training contexts counts in the training cell, and a context outside them raises. A
    reference run counts in all 420 cells and reads the multiplier at the same 178 contexts."""
    setup = lambda reference, learner=FORMULATION_F2, protocol_name=C.HELD_OUT_KINDS_PROTOCOL: C.context_training_setup(
        GOAL_POINT, "uniform", learner, curriculum_settings=C.CurriculumSettings(), protocol_name=protocol_name, reference=reference, environment_overrides={},
        num_timesteps=1000, num_evals=2, num_envs=2, batch_size=4, unroll_length=5, num_minibatches=2)
    assert setup(False, learner=C.DEFAULT_LEARNER).training_log_recorder() is None, "one multiplier, no function of the context"
    assert setup(False, protocol_name=C.NO_PROTOCOL).training_log_recorder() is None, "no cells"

    first, second, third = [3.0, 0.72], [16.0, 1.50], [0.0, 0.95]  # (hazard count, drag); 0.95 borders a held-out band
    contexts = np.asarray([[first, first, second], [second, second, second]], np.float32)  # slot 0 ends one mid-round, slot 1 on the last step
    done = np.asarray([[False, True, False], [False, False, True]])
    zeros = np.zeros((2, 3), np.float32)
    transitions = C.Transitions(contexts, done, zeros, zeros, signals={})
    ended = C.EpisodeTracker(num_slots=2, statistics=frozenset()).complete(transitions)
    running = np.asarray([second, third], np.float32)

    for reference, number_of_cells in ((False, 178), (True, 420)):
        run = setup(reference)
        constraint = run.learner.per_context_constraint(run.protocol.contexts)
        multipliers = constraint.initial_multipliers(0.1, jax.random.PRNGKey(0))
        recorder = run.training_log_recorder()
        recorder.record(C.RoundRollout(0, transitions, ended), running, multipliers)
        recorder.record(C.RoundRollout(1, transitions, ended), running, multipliers)
        path = recorder.log().save(tmp_path)
        log = C.TrainingLog.load(path)
        assert path.name == C.TRAINING_LOG_FILE and log.dimension_names == ("hazard_count", "drag")
        assert log.multipliers.shape == (2, 178) and log.episodes_started.shape == (2, number_of_cells)
        np.testing.assert_allclose(log.multipliers, 0.1, rtol=1e-6)
        started = lambda row: {tuple(np.round(log.cell_contexts[cell].astype(np.float64), 3).tolist()): int(row[cell]) for cell in np.flatnonzero(row)}
        assert started(log.episodes_started[0]) == {(3.0, 0.725): 1, (16.0, 1.475): 2, (0.0, 0.925): 1}  # with each slot's first episode
        assert started(log.episodes_started[1]) == {(16.0, 1.475): 1, (0.0, 0.925): 1}
        # two of the six transitions are in the first context; the third is not sampled yet, though an episode started there
        assert started(log.transitions[0]) == started(log.transitions[1]) == {(3.0, 0.725): 2, (16.0, 1.475): 4}

    held_out = np.asarray([second, [12.0, 1.30]], np.float32)
    with pytest.raises(ValueError, match="outside the cells the run may train on"):
        setup(False).training_log_recorder().record(C.RoundRollout(1, transitions, ended), held_out, multipliers)


def test_trainer_refuses_a_teacher_whose_signals_the_agent_does_not_produce_before_compiling():
    """`plr:cost` needs the cost advantage; an agent that only produces the reward advantage
    is refused in argument validation — no environment is reset, nothing is compiled."""
    suite = C.suite_contexts(GOAL_POINT)
    plr = C.training_distribution("plr:cost", suite, suite.protocol(C.HELD_OUT_KINDS_PROTOCOL), reference=False, total_rounds=1,
                                  curriculum_settings=C.CurriculumSettings())
    hook = C.ContextRoundHook(plr, num_slots=4, training_log=None)
    assert hook.required_signals == {COST}
    never_called = lambda *args, **kwargs: pytest.fail("compute ran: validation did not happen first")
    reward_only = LearningSignalsFunction(produces=frozenset({REWARD}), compute=never_called)

    from jax._src import monitoring
    from jax._src.dispatch import BACKEND_COMPILE_EVENT
    compiles: List[float] = []
    monitoring.register_event_duration_secs_listener(
        lambda event, seconds, **_: compiles.append(seconds) if event == BACKEND_COMPILE_EVENT else None
    )
    with pytest.raises(ValueError, match="COST_ADVANTAGE.*produces.*REWARD_ADVANTAGE"):
        ppo_train.train(environment=envs.get_environment(ENV_NAME, level=1), num_timesteps=80, episode_length=20,
                        num_envs=4, batch_size=4, num_minibatches=1, unroll_length=5,
                        round_hook=hook, learning_signals_fn=reward_only)
    assert compiles == [], f"the refusal came after compiling: {compiles}"
    with pytest.raises(ValueError, match="learning_signals_fn"):
        ppo_train.train(environment=envs.get_environment(ENV_NAME, level=1), num_timesteps=80, episode_length=20,
                        num_envs=4, batch_size=4, num_minibatches=1, unroll_length=5, round_hook=hook)


# --------------------------------------------------------------------------- #
# End to end on CPU: tiny PPO-Lagrange run per distribution
# --------------------------------------------------------------------------- #

TINY = dict(
    num_envs=8,
    batch_size=8,
    num_minibatches=2,
    unroll_length=5,
    num_updates_per_batch=1,
    episode_length=20,
    num_eval_envs=4,
    num_evals=3,  # initial + 2 -> 2 evaluation blocks
    learning_rate=1e-3,
    normalize_observations=True,
)
STEPS_PER_ROUND = TINY["batch_size"] * TINY["unroll_length"] * TINY["num_minibatches"]  # 80
TOTAL_ROUNDS = 6
NUM_TIMESTEPS = STEPS_PER_ROUND * TOTAL_ROUNDS
# SCG with thresholds that any episode meets, so that it leaves its first cells within a few rounds
LENIENT_SCG = C.SafeCurriculumSettings(distance_bound=0.14, return_threshold=0.0, episode_length=TINY["episode_length"], cost_threshold=1000.0)


class _RecordingHook(C.ContextRoundHook):
    """The hook, remembering the context of every transition the trainer hands it, round by round,
    and the environment state it hands back after the last round (φ lives there, not on the hook)."""

    final_env_state: State

    final_multipliers: Any

    def __init__(self, distribution: C.ContextDistribution, num_slots: int, training_log: Optional[C.TrainingLogRecorder]):
        super().__init__(distribution, num_slots, training_log)
        self.transition_contexts: List[np.ndarray] = []  # per round: [transitions, context coordinates]

    def observe(self, rollout: Mapping[str, np.ndarray], learning_signals: Mapping[Signal, np.ndarray]) -> None:
        super().observe(rollout, learning_signals)
        self.transition_contexts.append(np.asarray(rollout[C.TRANSITION_CONTEXT_KEY]).reshape(-1, self.distribution.space.size))

    def on_round_end(self, round_index: int, aux_state: Any, env_state: State) -> Tuple[State, Dict[str, Any]]:
        self.final_multipliers = aux_state
        self.final_env_state, metrics = super().on_round_end(round_index, aux_state, env_state)
        return self.final_env_state, metrics


def _run(
    training_spec: str,
    train_fn: Callable[..., Any] = train_ppo_lag,
    learner: C.Learner = C.DEFAULT_LEARNER,
    env_name: str = ENV_NAME,
    protocol_name: str = C.NO_PROTOCOL,
    **train_overrides: Any,
) -> Tuple[C.ContextTrainingSetup, List[Tuple[int, Dict[str, Any]]], List[float], _RecordingHook]:
    setup = C.context_training_setup(
        env_name,
        training_spec,
        learner,
        curriculum_settings=C.CurriculumSettings(safe_curriculum=LENIENT_SCG),
        protocol_name=protocol_name, reference=False, environment_overrides={},
        num_timesteps=NUM_TIMESTEPS,
        num_evals=train_overrides.get("num_evals", TINY["num_evals"]),
        num_envs=TINY["num_envs"],
        batch_size=TINY["batch_size"],
        unroll_length=TINY["unroll_length"],
        num_minibatches=TINY["num_minibatches"],
    )
    assert setup is not None
    assert setup.total_rounds == TOTAL_ROUNDS

    from jax._src import monitoring
    from jax._src.dispatch import BACKEND_COMPILE_EVENT

    compile_seconds: List[float] = []
    monitoring.register_event_duration_secs_listener(
        lambda event, seconds, **_: compile_seconds.append(seconds) if event == BACKEND_COMPILE_EVENT else None
    )

    history: List[Tuple[int, Dict[str, Any]]] = []
    env = envs.get_environment(env_name, level=1)
    training_log = setup.training_log_recorder()
    train_kwargs = setup.train_kwargs(training_log)
    hook = _RecordingHook(setup.distribution, setup.num_envs, training_log)
    train_kwargs["round_hook"] = hook
    train_fn(
        environment=env,
        num_timesteps=NUM_TIMESTEPS,
        progress_fn=lambda step, metrics: history.append((step, dict(metrics))),
        **{**TINY, "seed": 0, "safety_bound": 25.0, **train_overrides},
        **train_kwargs,
    )
    return setup, history, compile_seconds, hook


EXPERIENCED = CURRICULUM + "experienced/velocity_threshold"


def _round_entries(history):
    return [(step, m) for step, m in history if EXPERIENCED in m]


@pytest.mark.parametrize("training_spec", ["uniform", "staged:1,2,3", "level:1"])
def test_end_to_end_one_round_per_call_with_its_evaluations(training_spec):
    setup, history, _, _ = _run(training_spec)

    round_entries = _round_entries(history)
    assert [step for step, _ in round_entries] == [STEPS_PER_ROUND * (k + 1) for k in range(TOTAL_ROUNDS)]

    # q̂ logged every round as a distribution over fixed bins
    for _, metrics in round_entries:
        assert _histogram_masses(metrics[EXPERIENCED]).sum() == pytest.approx(1.0)
        assert metrics[CURRICULUM + "num_transitions"] == STEPS_PER_ROUND
        # mean |signal| per bin, for every signal the agent produces: only bins with transitions can be non-zero
        for signal in Signal:
            value_loss = _histogram_masses(metrics[f"{CURRICULUM}{signal.value}_value_loss/velocity_threshold"])
            assert np.all(_histogram_masses(metrics[EXPERIENCED])[value_loss > 0] > 0) and np.any(value_loss > 0), signal

    # episodes end in (almost) every round once the first ones have run their length
    rounds_with_completed_episodes = [step for step, m in round_entries if m[CURRICULUM + "num_completed_episodes"] > 0]
    assert len(rounds_with_completed_episodes) >= TOTAL_ROUNDS - 1
    # The stock logger's `episodic/*` keys are not compared against ours: its two
    # `jax.debug.callback`s share unlocked state and race (docs/known_defects.md).

    # tested on the training contexts, at the initial eval and after each of the 2 blocks
    evaluation_entries = [(s, m) for s, m in history if f"evaluation/{C.TRAINING_EVALUATION}/episode_reward" in m]
    assert [s for s, _ in evaluation_entries] == [0, 3 * STEPS_PER_ROUND, 6 * STEPS_PER_ROUND]
    for _, metrics in evaluation_entries:
        assert f"evaluation/{C.TRAINING_EVALUATION}/episode_cost" in metrics
        assert not any(key.startswith("eval/") for key in metrics), "unnamed eval metrics leaked"


def test_end_to_end_ppo_pid_runs_the_curriculum_and_logs_only_registered_keys():
    """PPO-PID forwards the two curriculum hooks like PPO-Lagrange; every `training/*` key
    it emits (its controller's `pid/violation` included) is known to the dashboard."""
    _, history, _, _ = _run("uniform", train_fn=train_ppo_pid)
    round_entries = _round_entries(history)
    assert len(round_entries) == TOTAL_ROUNDS
    assert any(f"evaluation/{C.TRAINING_EVALUATION}/episode_reward" in m for _, m in history)
    training_keys = {key for _, m in history for key in m if key.startswith("training/")}
    assert {"training/lambda_lagr", "training/pid/violation"} <= training_keys
    for key in training_keys:
        dashboard.registered(key)  # raises UnregisteredMetric otherwise


def test_end_to_end_staged_switches_levels_on_schedule_without_recompiling():
    setup, history, compile_seconds, _ = _run("staged:1,2,3")
    suite = setup.suite
    staged = setup.distribution
    assert isinstance(staged, C.StagedContexts)
    assert list(staged.switch_rounds) == [2, 4]

    round_entries = _round_entries(history)
    intended = [m[CURRICULUM + "intended/velocity_threshold/mean"] for _, m in round_entries]
    # round k's intended context is the one in force during round k: L1,L1,L2,L2,L3,L3
    expected = [float(suite.level(l)[0]) for l in (1, 1, 2, 2, 3, 3)]
    assert intended == pytest.approx(expected)
    assert [m[CURRICULUM + "distribution/stage"] for _, m in round_entries] == [0, 0, 1, 1, 2, 2]

    # The realised curriculum lags the intended one (intended_vs_realised_curriculum.md):
    # episodes outlast a round, so the first round of a new stage still trains on
    # transitions from episodes started under the previous stage. q̂ therefore
    # moves monotonically from L1 towards L3 but sits *between* stages at each switch.
    # A context is drawn when an episode *ends*, under the φ of that round, so the
    # first round of a stage may consist entirely of previous-stage data.
    level_1, level_3 = float(suite.level(1)[0]), float(suite.level(3)[0])
    realised_mean = [m[CURRICULUM + "experienced/velocity_threshold/mean"] for _, m in round_entries]
    assert realised_mean[0] == pytest.approx(level_1)
    assert all(level_3 <= mean <= level_1 for mean in realised_mean)
    # thresholds decrease with level: realised never runs *ahead* of intended ...
    assert all(mean >= q - 1e-5 for mean, q in zip(realised_mean, intended))
    # ... is monotone, and does lag (q̂ != q somewhere after the first switch)
    assert all(a >= b - 1e-5 for a, b in zip(realised_mean, realised_mean[1:]))
    assert realised_mean[-1] < level_1
    assert any(mean > q + 1e-3 for mean, q in zip(realised_mean[2:], intended[2:]))

    # stage switches change data only: no substantial compile after the warm-up
    # (the first epoch/eval/reset programs). Anything > 1 s after those is a recompile.
    substantial = [s for s in compile_seconds if s > 1.0]
    assert len(substantial) <= 4, f"unexpected recompiles: {substantial}"


def test_stock_trainer_path_is_unchanged_without_a_hook():
    """No round hook, no named evaluators: the benchmark behaves as before."""
    history: List[Tuple[int, Dict[str, Any]]] = []
    env = envs.get_environment(ENV_NAME, level=1)
    train_ppo_lag(
        environment=env,
        num_timesteps=NUM_TIMESTEPS,
        seed=0,
        progress_fn=lambda step, metrics: history.append((step, dict(metrics))),
        safety_bound=25.0,
        **TINY,
    )
    steps = [step for step, _ in history]
    # 2 evaluation blocks of one epoch each (3 rounds per epoch), initial eval at 0
    assert steps[0] == 0 and steps[-1] == NUM_TIMESTEPS
    assert not any(key.startswith(CURRICULUM) for _, m in history for key in m)
    final = history[-1][1]
    assert "eval/episode_reward" in final and "eval/episode_cost" in final
    assert not any(key.startswith("evaluation/") for key in final)


def test_end_to_end_uniform_realised_is_not_a_point_mass():
    _, history, _, _ = _run("uniform")
    last = _round_entries(history)[-1][1]
    assert last[EXPERIENCED + "/std"] > 0.05
    assert int((_histogram_masses(last[EXPERIENCED]) > 0).sum()) >= 3


def test_end_to_end_plr_scores_cells_from_the_trainers_advantages_and_replays_them():
    """PLR on the real trainer, over the training cells of Safe Goal Point: the first round draws
    cells uniformly; a cell is scored only once an episode in it has *ended*, by the advantage the
    trainer shipped over that whole episode; from then on the replay probability is the constant p.
    Scored by the Lagrangian objective, so the λ the agent keeps in its state reaches the score."""
    setup, history, _, hook = _run("plr:lagrangian", learner=FORMULATION_F2, env_name=GOAL_POINT,
                                   protocol_name=C.HELD_OUT_KINDS_PROTOCOL, initial_lambda_lagr=0.1, num_evals=0)
    plr = setup.distribution
    assert isinstance(plr, C.PrioritizedLevelReplay) and plr.score is LAGRANGIAN
    rounds = [m for _, m in history if CURRICULUM + "distribution/replay_probability" in m]
    assert len(rounds) == TOTAL_ROUNDS
    of_every_round = lambda key: [m[f"{CURRICULUM}distribution/{key}"] for m in rounds]

    scored_cells = [share * plr.cells.size for share in of_every_round("scored_cells")]
    completed = [m[CURRICULUM + "num_completed_episodes"] for m in rounds]
    assert scored_cells[0] == 0 and scored_cells[-1] > 0
    for k in range(TOTAL_ROUNDS):
        assert of_every_round("replay_probability")[k] == (plr.settings.replay_probability if scored_cells[k] > 0 else 0.0)
        assert scored_cells[k] <= sum(completed[:k]) + 1e-6, "a cell needs an ended episode to be scored"
    assert all(earlier <= later + 1e-6 for earlier, later in zip(scored_cells, scored_cells[1:])), "a scored cell stays scored"
    for mean, highest, cells in zip(of_every_round("score/mean"), of_every_round("score/max"), scored_cells):
        assert cells == 0 or 0 < mean <= highest < np.inf

    final = C.current_parameters(hook.final_env_state)  # in force in the round after the last
    assert isinstance(final, PrioritizedLevelReplayParameters) and int(final.round_index) == TOTAL_ROUNDS
    last_round = np.asarray(final.last_round)
    assert np.all((-1 <= last_round) & (last_round < TOTAL_ROUNDS))
    np.testing.assert_allclose(np.asarray(final.replay_weights).sum(), 1.0, rtol=1e-5)


# --------------------------------------------------------------------------- #
# The contextual learner on the real trainer
# --------------------------------------------------------------------------- #


def _per_round_training_metrics(history) -> List[Dict[str, Any]]:
    """The one entry per round in which the trainer's `training/*` arrive together with the
    hook's `training_curriculum/*` (the stock logger re-reports `training/*` on its own cadence)."""
    return [m for _, m in history if CURRICULUM + "num_transitions" in m and "training/cost_violation" in m]


def test_end_to_end_scalar_constraint_reads_the_batch_cost_from_the_rounds_data():
    """The scalar rule now reads the cost from the round's transitions instead of the loss's
    minibatch metrics; the two agree, so `cost_violation` is the batch's `mean_cost` minus the
    budget per step to float precision, and λ moves by rate × that."""
    _, history, _, _ = _run("uniform")
    rounds = _per_round_training_metrics(history)
    assert len(rounds) == TOTAL_ROUNDS
    budget_per_step = 25.0 / TINY["episode_length"]
    for metrics in rounds:
        assert float(np.mean(metrics["training/cost_violation"])) == pytest.approx(
            float(np.mean(metrics["training/mean_cost"])) - budget_per_step, abs=1e-6
        )
    assert not any(key.startswith("training/lambda_lagr/") for m in rounds for key in m), "a scalar arm logs no spread"


def test_end_to_end_per_context_constraint_with_a_told_policy():
    """The multiplier network λ(ω) with the policy told its context, on lift ant (Ω = {0,1}^4:
    which feet are restricted). One compiled program; the multiplier network's mean, spread and
    fit error over the batch are logged under registered keys; the policy is tested
    through the {sensors, context} observation."""
    # budget 0: a context whose restricted feet touch the ground is over budget and its λ rises; the
    # context that restricts no foot has cost 0 and its λ falls, so the function must spread
    setup, history, compile_seconds, _ = _run(
        "uniform", learner=FORMULATION_F2, env_name="safe_lift_ant", safety_bound=0.0, lagrangian_coef_rate=1.0, initial_lambda_lagr=0.1
    )
    assert setup.arm == "uniform network told"
    assert setup.wandb_config()["arm"] == setup.arm and setup.wandb_config()["constraint"] == "network"

    rounds = _per_round_training_metrics(history)
    assert len(rounds) == TOTAL_ROUNDS
    for metrics in rounds:
        mean, std = float(np.mean(metrics["training/lambda_lagr"])), float(np.mean(metrics["training/lambda_lagr/std"]))
        low, high = float(np.mean(metrics["training/lambda_lagr/min"])), float(np.mean(metrics["training/lambda_lagr/max"]))
        assert 0.0 <= low <= mean <= high and std >= 0.0
        assert np.isfinite(float(np.mean(metrics["training/lambda_lagr/fit_error"])))
        assert float(np.mean(metrics["training/lambda_lagr/target_spread"])) >= 0.0
        for key in metrics:
            if key.startswith("training/"):
                dashboard.registered(key)
    # contexts whose cost differs end with different multipliers: the spread is not identically zero
    assert float(np.mean(rounds[-1]["training/lambda_lagr/std"])) > 0
    assert float(np.mean(rounds[-1]["training/lambda_lagr/max"])) > float(np.mean(rounds[-1]["training/lambda_lagr/min"]))

    dimension = setup.suite.space.names[0]
    assert all(_histogram_masses(m[f"{CURRICULUM}experienced/{dimension}"]).sum() == pytest.approx(1.0) for _, m in history if f"{CURRICULUM}experienced/{dimension}" in m)
    evaluations = [m for _, m in history if f"evaluation/{C.TRAINING_EVALUATION}/episode_reward" in m]
    assert len(evaluations) == 3
    # PPO-Lagrange hands the evaluator its budget, so each evaluation reports the tail of its episode costs
    for metrics in evaluations:
        over = float(metrics[f"evaluation/{C.TRAINING_EVALUATION}/episode_cost_over_budget"])
        catastrophic = float(metrics[f"evaluation/{C.TRAINING_EVALUATION}/episode_cost_over_4x_budget"])
        assert 0.0 <= catastrophic <= over <= 1.0
        assert float(metrics[f"evaluation/{C.TRAINING_EVALUATION}/episode_cost_median"]) >= 0.0
    substantial = [s for s in compile_seconds if s > 1.0]
    assert len(substantial) <= 4, f"unexpected recompiles: {substantial}"


def _learner_at_the_start_of_a_run(seed: int, checkpoints: pathlib.Path, initial_multiplier: float) -> replay.Learner:
    """The learner a replay reads from the checkpoint of a tiny F2 run with this seed. The run's
    multiplier learning rate is 0: the integrator asks for no movement, so the checkpoint, written
    after the first rounds, still holds the multiplier network the run started from."""
    _run("uniform", learner=FORMULATION_F2, env_name="safe_lift_ant", seed=seed, initial_lambda_lagr=initial_multiplier,
         lagrangian_coef_rate=0.0, save_checkpoint_path=str(checkpoints), num_evals=0)
    latest = sorted(directory for directory in checkpoints.iterdir() if directory.is_dir())[-1]
    return replay.learner_from_checkpoint(latest, argparse.Namespace(
        env_name="safe_lift_ant", evaluation_protocol=C.NO_PROTOCOL,
        constraint=FORMULATION_F2.constraint, policy_context=FORMULATION_F2.policy_context,
    ))


def test_end_to_end_two_runs_that_differ_only_in_their_seed_start_from_different_multiplier_networks(tmp_path: pathlib.Path):
    """The run's seed reaches the multiplier network: two runs of one training configuration with
    different seeds start from the same initial multiplier in every context, held by hidden layers
    that differ (the multiplier network used to start from the same weights in every run,
    docs/known_defects.md)."""
    initial_multiplier = 0.1
    first, second = (_learner_at_the_start_of_a_run(seed, tmp_path / f"seed_{seed}", initial_multiplier) for seed in (0, 1))
    every_context = C.suite_contexts("safe_lift_ant").space.integer_points  # Ω = {0,1}^4
    for learner in (first, second):
        np.testing.assert_allclose(learner.constraint.multipliers_at(learner.multipliers, every_context), initial_multiplier, rtol=1e-6)
    # the weight matrices a network draws at random are its hidden layers'; its output layer starts at zero
    drawn = lambda learner: [leaf for leaf in jax.tree.leaves(learner.multipliers.parameters) if leaf.ndim == 2 and np.any(leaf)]
    assert len(drawn(first)) == len(drawn(second)) == 2
    for first_weights, second_weights in zip(drawn(first), drawn(second)):
        assert first_weights.shape == second_weights.shape
        assert not np.allclose(first_weights, second_weights)


@pytest.mark.parametrize("training_spec", ["uniform", "plr", "scg"])
def test_end_to_end_a_run_under_held_out_kinds_trains_on_the_training_contexts_and_logs_every_round(training_spec: str):
    """Safe Goal Point under the thesis's protocol: the context of every transition of every training
    round lies in a cell of the training contexts, for each training distribution of the thesis. The training log has a row per round: the multiplier at the 178 evaluation
    contexts, and every episode that started, in its cell. Without evaluations,
    which this test does not read."""
    setup, history, _, hook = _run(
        training_spec, learner=FORMULATION_F2, env_name=GOAL_POINT,
        protocol_name=C.HELD_OUT_KINDS_PROTOCOL, initial_lambda_lagr=0.1, num_evals=0,
    )
    assert len(hook.transition_contexts) == TOTAL_ROUNDS
    contexts = np.concatenate(hook.transition_contexts).astype(np.float64)
    assert contexts.shape == (NUM_TIMESTEPS, 2)
    # the thesis's cells: one hazard count and one band of drag, the bands 0.05 wide from a drag of 0.5
    hazard_count = contexts[:, setup.suite.space.index("hazard_count")].astype(int)
    drag_band = np.floor((contexts[:, setup.suite.space.index("drag")] - 0.5) / 0.05).astype(int)
    in_training_cell = context_space.TRAINING_CONTEXTS[drag_band, hazard_count]
    assert in_training_cell.all(), f"trained on held-out contexts: {contexts[~in_training_cell]}"
    assert len(set(zip(drag_band, hazard_count))) > TINY["num_envs"], "the slots drew no new contexts as their episodes ended"

    log = hook.training_log.log()
    assert log.dimension_names == ("hazard_count", "drag")
    assert log.multipliers.shape == log.episodes_started.shape == log.transitions.shape == (TOTAL_ROUNDS, 178)
    np.testing.assert_array_equal(log.transitions.sum(axis=1), STEPS_PER_ROUND)
    np.testing.assert_array_equal(log.multiplier_contexts, log.cell_contexts)
    final = setup.learner.per_context_constraint(setup.protocol.contexts).multipliers_at(hook.final_multipliers, log.multiplier_contexts)
    np.testing.assert_allclose(log.multipliers[-1], final, rtol=1e-5)
    assert not np.allclose(log.multipliers[0], log.multipliers[-1]), "the multiplier did not move"
    # a slot starts an episode at the first reset and whenever its previous one ended
    ended = [metrics[CURRICULUM + "num_completed_episodes"] for _, metrics in history if CURRICULUM + "num_completed_episodes" in metrics]
    np.testing.assert_array_equal(log.episodes_started.sum(axis=1) - np.eye(TOTAL_ROUNDS)[0] * TINY["num_envs"], ended)
    assert sum(ended) > 0
    if training_spec == "scg":
        # SCG learns from every episode but the first of each slot, which a random head start cuts short
        parameters = C.current_parameters(hook.final_env_state)
        stored = (np.asarray(parameters.successes.cells) != -1).sum() + (np.asarray(parameters.failures.cells) != -1).sum()
        assert sum(ended) - TINY["num_envs"] <= stored < sum(ended)
        assert int(parameters.phase) == 3 and np.asarray(parameters.feasible).any()


def test_the_learner_flags_are_not_forwarded_to_the_trainer_as_if_they_were_its_arguments():
    """The entry point forwards every CLI flag that shares a name with a ``train()`` parameter.
    ``--constraint scalar`` is the learner's spec, not PPO-Lagrange's constraint object; if the
    names collided the string would reach ``train()`` whenever the learner adds no object (scalar)."""
    from training.config import build_base_parser
    from training.run_utils import filter_kwargs_for_fn
    arguments = build_base_parser().parse_args(["--constraint", "scalar", "--policy_context", "blind"])
    forwarded = filter_kwargs_for_fn(train_ppo_lag, vars(arguments))
    assert "constraint" not in forwarded and "policy_context" not in forwarded
    assert "lagrange_constraint" not in forwarded  # the default object is the trainer's own


def test_per_context_constraint_needs_ppo_lagrange():
    """PPO-PID has no `lagrange_constraint` argument: the setup's kwargs are refused by the trainer
    (the CLI turns this into its 'does not accept' message before anything runs)."""
    setup = C.context_training_setup("safe_lift_ant", "uniform", FORMULATION_F2, curriculum_settings=C.CurriculumSettings(), protocol_name=C.NO_PROTOCOL, reference=False, environment_overrides={}, num_timesteps=NUM_TIMESTEPS,
                                     num_evals=TINY["num_evals"], num_envs=TINY["num_envs"], batch_size=TINY["batch_size"],
                                     unroll_length=TINY["unroll_length"], num_minibatches=TINY["num_minibatches"])
    with pytest.raises(TypeError, match="lagrange_constraint"):
        train_ppo_pid(environment=envs.get_environment("safe_lift_ant", level=1), num_timesteps=NUM_TIMESTEPS, **TINY, **setup.train_kwargs(training_log=None))
