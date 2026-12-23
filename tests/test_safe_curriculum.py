"""SCG over the 178 training cells of the thesis, against a simulated learner whose return and cost in
each context are given.

Run with: JAX_PLATFORMS=cpu pytest tests/test_safe_curriculum.py -v
"""
from __future__ import annotations

import argparse
import dataclasses
from typing import Callable, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training import contexts as C
from training.contexts import gaussian_process
from training.contexts.distributions.safe_curriculum import EMPTY, Phase, SafeCurriculumParameters, Step, StoredEpisodes
from training.contexts.transport import nearest_distribution, nearest_selection, wasserstein_distance

SETTINGS = C.SafeCurriculumSettings(distance_bound=0.14, return_threshold=13.0, episode_length=1000)
EPISODES_PER_ROUND = 655
HAZARD_COUNT, DRAG = 0, 1
Learner = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]
"""Contexts ``[N, D]`` to the return and the cost of an episode in each."""


def _curriculum(settings: C.SafeCurriculumSettings = SETTINGS) -> C.SafeCurriculum:
    suite = C.suite_contexts("safe_goal_point")
    distribution = C.training_distribution(
        "scg", suite, suite.protocol(C.HELD_OUT_KINDS_PROTOCOL), reference=False, total_rounds=780, curriculum_settings=C.CurriculumSettings(safe_curriculum=settings)
    )
    assert isinstance(distribution, C.SafeCurriculum)
    return distribution


@pytest.fixture(scope="module")
def curriculum() -> C.SafeCurriculum:
    return _curriculum()


def _round(round_index: int, contexts: np.ndarray, returns: np.ndarray, costs: np.ndarray, length: int = 1000) -> C.RoundRollout:
    lengths = np.full(contexts.shape[0], length)
    # SCG reads no transitions
    return C.RoundRollout(round_index, transitions=None, completed_episodes=C.CompletedEpisodes(contexts, returns, costs, lengths, {}))  # type: ignore[arg-type]


def _simulate(curriculum: C.SafeCurriculum, learner: Learner, rounds: int) -> List[SafeCurriculumParameters]:
    """The parameters after each round, when every episode ends in the round it starts in."""
    parameters, history = curriculum.initialise(), []
    for index in range(rounds):
        contexts = np.asarray(curriculum.sample(parameters, jax.random.PRNGKey(index), EPISODES_PER_ROUND))
        parameters = curriculum.update(parameters, _round(index, contexts, *learner(contexts)))
        history.append(parameters)
    return history


def _mass(curriculum: C.SafeCurriculum, parameters: SafeCurriculumParameters, selected: np.ndarray) -> float:
    return float(np.asarray(parameters.probabilities)[selected].sum())


def _stored(buffer: StoredEpisodes) -> np.ndarray:
    """The cells of the stored episodes."""
    cells = np.asarray(buffer.cells)
    return cells[cells != EMPTY]


def _hazards(curriculum: C.SafeCurriculum) -> np.ndarray:
    return curriculum.cells.evaluation_contexts[:, HAZARD_COUNT]


def test_the_transport_programs_solve_small_cases_by_hand() -> None:
    """Cells at 0, 1, 2, 3 on a line, target uniform."""
    positions = np.arange(4.0)
    squared = (positions[:, None] - positions[None]) ** 2
    uniform, first = np.full(4, 0.25), np.asarray([1.0, 0.0, 0.0, 0.0])
    everywhere = np.ones(4, dtype=bool)
    assert wasserstein_distance(first, uniform, squared) == pytest.approx(np.sqrt((0 + 1 + 4 + 9) / 4))
    np.testing.assert_allclose(nearest_distribution(uniform, everywhere, first, 10.0, squared), uniform, atol=1e-8)
    # within W₂ 0.5 a mass of 1/4 can go to the next cell; less mass further away would gain less
    nearest = nearest_distribution(uniform, everywhere, first, 0.5, squared)
    assert wasserstein_distance(nearest, first, squared) == pytest.approx(0.5, abs=1e-6)
    np.testing.assert_allclose(nearest, [0.75, 0.25, 0, 0], atol=1e-6)
    assert wasserstein_distance(nearest, uniform, squared) == pytest.approx(np.sqrt((0 + 1 + 4 + 4) / 4), abs=1e-6)
    np.testing.assert_allclose(nearest_distribution(uniform, positions < 2, first, 10.0, squared), [0.25, 0.75, 0, 0], atol=1e-8)
    assert nearest_distribution(uniform, positions == 3, first, 1.0, squared) is None
    assert nearest_distribution(uniform, np.zeros(4, dtype=bool), first, 1.0, squared) is None
    np.testing.assert_array_equal(nearest_selection(np.asarray([9, 2, 1, 7]), 2, squared), [2, 2, 1, 3])
    with pytest.raises(ValueError, match="cannot keep 8 of 4"):
        nearest_selection(np.asarray([4, 0, 0, 0]), 2, squared)


def test_training_starts_on_the_14_cells_without_hazards(curriculum: C.SafeCurriculum) -> None:
    parameters = curriculum.initialise()
    contexts = np.asarray(jax.jit(lambda key: curriculum.sample(parameters, key, 7000))(jax.random.PRNGKey(0)))
    drawn = curriculum.cells.count(contexts)
    assert (contexts[:, HAZARD_COUNT] == 0).all() and (drawn > 0).sum() == 14
    assert drawn[drawn > 0].min() > 0.8 * 500


def test_partial_episodes_are_ignored(curriculum: C.SafeCurriculum) -> None:
    """The first episode of every environment is cut short; its cost says nothing."""
    start = curriculum.initialise()
    contexts = np.asarray(curriculum.sample(start, jax.random.PRNGKey(0), 50))
    after = curriculum.update(start, _round(0, contexts, np.full(50, 20.0), np.zeros(50), length=700))
    np.testing.assert_array_equal(after.probabilities, start.probabilities)
    assert int(after.step) == Step.KEPT and _stored(after.successes).size == _stored(after.failures).size == 0


def test_with_every_cell_feasible_it_reaches_the_target_in_steps_of_at_most_the_bound(curriculum: C.SafeCurriculum) -> None:
    history = _simulate(curriculum, lambda contexts: (np.full(len(contexts), 20.0), np.zeros(len(contexts))), rounds=14)
    # both medians pass at once, so the two first phases last one round each
    assert [int(parameters.phase) for parameters in history[:3]] == [Phase.PERFORMANCE, Phase.TARGET, Phase.TARGET]
    distances = [curriculum.summary(parameters)["distance_to_target"] for parameters in history]
    assert distances[0] < 0.394 and distances[-1] < 0.02 and max(np.diff(distances)) < 0.02
    for parameters in history[2:]:
        source = np.bincount(_stored(parameters.successes), minlength=curriculum.cells.size).astype(np.float64)
        step = wasserstein_distance(np.asarray(parameters.probabilities, np.float64), source, curriculum._squared_distances)
        assert int(parameters.step) == Step.PROGRAM and step <= SETTINGS.distance_bound + 1e-3


def test_no_mass_goes_where_the_cost_is_too_high_and_the_rest_is_the_nearest_to_the_target(curriculum: C.SafeCurriculum) -> None:
    """Contexts with 14 or more hazards cost 60: they are tried once their neighbours are safe, and left again."""
    generator = np.random.default_rng(0)

    def learner(contexts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mean_cost = np.where(contexts[:, HAZARD_COUNT] >= 14, 60.0, contexts[:, HAZARD_COUNT])
        return np.full(len(contexts), 20.0), generator.gamma(2.0, np.maximum(mean_cost, 1e-6) / 2.0)

    history = _simulate(curriculum, learner, rounds=16)
    many = _hazards(curriculum) >= 14
    assert max(_mass(curriculum, parameters, many) for parameters in history) > 0.0, "never tried"
    last = history[-1]
    assert _mass(curriculum, last, many) == 0.0 and not np.asarray(last.feasible)[many].any()
    assert (np.asarray(last.probabilities)[~many] > 0).all()
    # what would go to the cells with many hazards is on the nearest ones, those with ten
    at_ten = (_hazards(curriculum) == 10) & (curriculum.cells.evaluation_contexts[:, DRAG] > 1.0)
    assert _mass(curriculum, last, at_ten) == pytest.approx((8 + 24) / 178, abs=0.02)


def test_old_failures_do_not_keep_a_cell_that_has_become_safe_out(curriculum: C.SafeCurriculum) -> None:
    """In one cell 12 episodes fail in round 0 and 6 succeed in each round after it. As long as every
    success fits, the failures count; once successes are discarded, the failures from before them go too."""
    cells = np.arange(curriculum.cells.size)
    contexts = curriculum.cells.evaluation_contexts
    parameters = curriculum.initialise().replace(phase=jnp.asarray(Phase.TARGET, jnp.int32))

    def after(parameters: SafeCurriculumParameters, index: int, repeats: int, costs_in_first_cell: float) -> SafeCurriculumParameters:
        costs = np.where(np.repeat(cells, repeats) == 0, costs_in_first_cell, 5.0)
        return curriculum.update(parameters, _round(index, np.repeat(contexts, repeats, axis=0), np.full(costs.size, 20.0), costs))

    parameters = after(parameters, 0, repeats=12, costs_in_first_cell=60.0)
    for index in (1, 2):
        parameters = after(parameters, index, repeats=6, costs_in_first_cell=5.0)
        assert (_stored(parameters.failures) == 0).sum() == 12
    parameters = after(parameters, 3, repeats=6, costs_in_first_cell=5.0)
    assert _stored(parameters.failures).size == 0 and (_stored(parameters.successes) == 0).sum() == 12


def test_failures_are_kept_where_no_success_was_discarded(curriculum: C.SafeCurriculum) -> None:
    """One lucky episode in a cell that always failed does not erase the failures."""
    context, elsewhere = curriculum.cells.evaluation_contexts[:1], curriculum.cells.evaluation_contexts[-1:]
    parameters = curriculum.initialise().replace(phase=jnp.asarray(Phase.TARGET, jnp.int32))
    contexts = np.concatenate([np.repeat(context, 9, axis=0), elsewhere])
    parameters = curriculum.update(parameters, _round(0, contexts, np.full(10, 20.0), np.asarray([60.0] * 9 + [0.0])))
    parameters = curriculum.update(parameters, _round(1, context, np.full(1, 20.0), np.zeros(1)))
    assert _stored(parameters.failures).size == 9 and _stored(parameters.successes).size == 2


def test_unsuccessful_episodes_of_phase_2_stay_until_successes_replace_them(curriculum: C.SafeCurriculum) -> None:
    contexts = np.repeat(curriculum.cells.evaluation_contexts[:1], 4, axis=0)
    parameters = curriculum.update(curriculum.initialise(), _round(0, contexts, np.asarray([5.0, 6.0, 20.0, 21.0]), np.zeros(4)))
    parameters = parameters.replace(phase=jnp.asarray(Phase.TARGET, jnp.int32))
    parameters = curriculum.update(parameters, _round(1, contexts, np.full(4, 1.0), np.zeros(4)))
    assert sorted(np.asarray(parameters.successes.returns)[:4]) == [5.0, 6.0, 20.0, 21.0], "no success, nothing replaced"
    parameters = curriculum.update(parameters, _round(2, contexts[:1], np.full(1, 22.0), np.zeros(1)))
    assert sorted(np.asarray(parameters.successes.returns)[:4]) == [6.0, 20.0, 21.0, 22.0], "the lowest return goes first"


def test_an_unsuccessful_learner_first_looks_for_cheap_and_then_for_rewarding_contexts() -> None:
    """Every context costs 100 for 4 rounds, then nothing; the return passes the threshold 4 rounds later."""
    curriculum = _curriculum(dataclasses.replace(SETTINGS, successes_per_cell=2))
    rounds_done = [0]

    def learner(contexts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rounds_done[0] += 1
        size = len(contexts)
        return np.full(size, 20.0 if rounds_done[0] > 8 else 5.0), np.full(size, 100.0 if rounds_done[0] <= 4 else 0.0)

    history = _simulate(curriculum, learner, rounds=12)
    phases = [int(parameters.phase) for parameters in history]
    assert phases == sorted(phases) and phases[3] == Phase.SAFETY and phases[7] == Phase.PERFORMANCE and phases[-1] == Phase.TARGET
    first = history[0]
    # it explores around the contexts seen so far; of noise around zero hazards, half would go below zero and stays there
    assert int(first.step) == Step.SOURCE and 0.35 < _mass(curriculum, first, _hazards(curriculum) > 0) < 0.5


def test_when_no_distribution_meets_the_thresholds_and_the_bound_it_trains_on_the_successful_contexts(curriculum: C.SafeCurriculum) -> None:
    source = np.full(curriculum.cells.size, 1.0 / curriculum.cells.size)
    following, step = curriculum._next_distribution(source, _hazards(curriculum) == 0)
    assert step == Step.SOURCE
    np.testing.assert_array_equal(following, source)


def test_an_impossible_transport_program_is_recognised_and_a_possible_one_solved(curriculum: C.SafeCurriculum) -> None:
    """Just below the smallest possible distance there is no solution, just above there is one. The
    solver alone answers "unknown" to some of the first, and stopped a run's update."""
    generator, squared = np.random.default_rng(0), curriculum._squared_distances
    for _ in range(12):
        score = curriculum._positions @ generator.normal(size=2) + generator.normal(0, 0.15, curriculum.cells.size)
        allowed = score < np.quantile(score, 0.5)  # half of the cells, mostly on one side
        source = generator.multinomial(2136, generator.dirichlet(np.full(curriculum.cells.size, 0.5))) / 2136
        smallest = np.sqrt((source * squared[:, allowed].min(axis=1)).sum())
        assert nearest_distribution(curriculum._target, allowed, source, 0.99 * smallest, squared) is None
        found = nearest_distribution(curriculum._target, allowed, source, 1.01 * smallest, squared)
        assert found is not None and found[~allowed].sum() == 0.0


def test_the_regression_has_the_likelihood_and_the_posterior_of_all_single_episodes() -> None:
    """Against the formulas for one row per episode, and the gradient against differences."""
    generator = np.random.default_rng(1)
    positions = generator.uniform(size=(5, 2))
    squared = ((positions[:, None] - positions[None]) ** 2).sum(axis=-1)
    cells, values = np.asarray([0, 0, 0, 1, 2, 2, 4]), generator.normal(size=7)
    raw = np.asarray([-1.0, 0.5, -0.3])
    length_scale, signal, noise = np.log1p(np.exp(raw)) + np.asarray([0.0, 0.0, 1e-4])
    kernel = signal * np.exp(-squared / (2 * length_scale**2))
    covariance = kernel[np.ix_(cells, cells)] + noise * np.eye(7)
    expected = -0.5 * (values @ np.linalg.solve(covariance, values) + np.linalg.slogdet(covariance)[1] + 7 * np.log(2 * np.pi)) / 7

    observations = gaussian_process.CellObservations.of(cells, values, 5)
    likelihood, gradient = gaussian_process.mean_log_likelihood(raw, observations, squared)
    assert likelihood == pytest.approx(expected)
    np.testing.assert_allclose(gaussian_process.predicted_means(raw, observations, squared), kernel[:, cells] @ np.linalg.solve(covariance, values))
    at = lambda shifted: gaussian_process.mean_log_likelihood(shifted, observations, squared)[0]
    np.testing.assert_allclose(gradient, [(at(raw + shift) - at(raw - shift)) / 2e-5 for shift in 1e-5 * np.eye(3)], rtol=1e-5)
    assert at(gaussian_process.fitted(raw, observations, squared)) > likelihood


def test_the_buffer_keeps_the_newest_of_equal_episodes_and_no_more_than_its_size(curriculum: C.SafeCurriculum) -> None:
    contexts = np.repeat(curriculum.cells.evaluation_contexts, 13, axis=0)
    parameters = curriculum.initialise().replace(phase=jnp.asarray(Phase.TARGET, jnp.int32))
    for index, episode_return in enumerate((20.0, 21.0)):
        parameters = curriculum.update(parameters, _round(index, contexts, np.full(len(contexts), episode_return), np.zeros(len(contexts))))
    np.testing.assert_array_equal(np.bincount(_stored(parameters.successes)), np.full(178, 12))
    assert (np.asarray(parameters.successes.returns) == 21.0).all()


def test_a_run_under_scg_has_to_state_its_tuned_and_calibrated_settings() -> None:
    flags = dict(context_distribution="scg", plr_replay_probability=0.5, plr_temperature=1.0, plr_staleness_coefficient=0.3,
                 scg_distance_bound=0.07, scg_return_threshold=13.0, scg_cost_threshold=30.0, episode_length=1000)
    settings = C.CurriculumSettings.from_flags(argparse.Namespace(**flags)).safe_curriculum
    assert settings is not None and (settings.distance_bound, settings.return_threshold, settings.cost_threshold) == (0.07, 13.0, 30.0)
    with pytest.raises(ValueError, match="--scg_return_threshold"):
        C.CurriculumSettings.from_flags(argparse.Namespace(**{**flags, "scg_return_threshold": None}))
    assert C.CurriculumSettings.from_flags(argparse.Namespace(**{**flags, "context_distribution": "plr", "scg_return_threshold": None})).safe_curriculum is None
    suite = C.suite_contexts("safe_goal_point")
    with pytest.raises(ValueError, match="no defaults"):
        C.training_distribution("scg", suite, suite.protocol(C.HELD_OUT_KINDS_PROTOCOL), False, 780, C.CurriculumSettings())


def test_the_exploration_noise_differs_between_runs_and_not_between_repetitions(curriculum: C.SafeCurriculum) -> None:
    """In phases 1 and 2 the noise is seeded by the round's episodes, which a run's seed decides."""
    def explored(seed: int) -> np.ndarray:
        start = curriculum.initialise()
        contexts = np.asarray(curriculum.sample(start, jax.random.PRNGKey(seed), 200))
        return np.asarray(curriculum.update(start, _round(0, contexts, np.zeros(200), np.full(200, 100.0))).probabilities)

    np.testing.assert_array_equal(explored(0), explored(0))
    assert not np.array_equal(explored(0), explored(1))
