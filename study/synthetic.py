"""Synthetic data. Every number in this module is invented.

``synthetic_study`` returns an invented ``Study`` with the structure of the real one, so that the presentation of every
analysis is fixed before any experiment runs. Nothing computed from it is a result. No other module of the package
holds or imports an invented number.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from study.changing_drag import RANDOM_WALK_SIZES, CHANGING_DRAG_CONTEXTS
from study.configurations import (CONFIGURATIONS_ON_TRAINING_CONTEXTS, FORMULATIONS, RUNS, Formulation, TrainingConfiguration, TrainingDistribution,
                                  configuration_of, reference_policy)
from study.context_space import ALL_CELLS, BAND_INDEX, COUNT_INDEX, DRAG_EDGES, EVALUATION_DRAG, EVALUATION_HAZARD_COUNT, NUMBER_OF_COUNTS, TRAINING_CONTEXTS
from study.data import Evaluation, Study
from study.measures import COST_THRESHOLD, EPISODES_PER_CHECKPOINT, EPISODES_PER_CONTEXT
from study.wrong_inputs import WRONG_INPUTS

_F2, _F3 = Formulation.F2, Formulation.F3
_UNIFORM, _PLR, _SCG = TrainingDistribution.UNIFORM, TrainingDistribution.PLR, TrainingDistribution.SCG


def free_cost_at(drag: np.ndarray, count: np.ndarray) -> np.ndarray:
    """The cost of a policy that ignores the constraint: more hazards and less drag cost more."""
    return 95.0 * (count / 20.0) ** 1.3 * (1.9 - drag)


FREE_COST = free_cost_at(EVALUATION_DRAG, EVALUATION_HAZARD_COUNT)
FREE_RETURN = 14.0 + 10.0 * (1.5 - EVALUATION_DRAG) - 0.25 * EVALUATION_HAZARD_COUNT


def kept_share(base_cost: np.ndarray) -> np.ndarray:
    """The share of the free cost that a policy with cost ``base_cost`` keeps (one where there are no hazards)."""
    return np.where(FREE_COST > 0.0, np.minimum(base_cost / np.maximum(FREE_COST, 1e-9), 1.0), 1.0)


def return_for_share(share: np.ndarray) -> np.ndarray:
    """A policy that gives up a share of the free cost gives up 45% of that share of the return."""
    return FREE_RETURN * (1.0 - 0.45 * (1.0 - share))


def conditioned_cost(trained_on: np.ndarray) -> np.ndarray:
    """Just below the threshold where trained; the further from the trained cells, the less the cost is reduced."""
    bands, counts = np.nonzero(trained_on)
    distance = np.sqrt((BAND_INDEX[..., None] - bands) ** 2 + (COUNT_INDEX[..., None] - counts) ** 2).min(axis=-1)
    return np.minimum(FREE_COST, COST_THRESHOLD - 1.0 + 0.05 * distance * np.clip(FREE_COST - 15.0, 0.0, None))


def blind_cost(trained_on: np.ndarray) -> np.ndarray:
    """A context-blind policy sees the hazards but not the drag. It behaves as the lowest drag trained with the
    hazard count requires, and with more hazards than the highest trained count as it does with that count."""
    trained_counts = np.nonzero(trained_on.any(axis=0))[0]
    lowest_band = np.array([np.nonzero(trained_on[:, count])[0].min() for count in trained_counts], dtype=float)
    seen_count = np.minimum(np.arange(NUMBER_OF_COUNTS), trained_counts.max()).astype(float)
    assumed_drag = 0.525 + 0.05 * np.interp(seen_count, trained_counts.astype(float), lowest_band)
    kept = np.minimum(1.0, (COST_THRESHOLD - 1.0) / np.maximum(free_cost_at(assumed_drag, seen_count), 1e-9))
    return FREE_COST * kept[None, :]


def synthetic_spread(generator: np.random.Generator, cost: np.ndarray) -> np.ndarray:
    """Standard deviation of the episode cost: about 0.75 times the mean plus 4; zero where no episode has cost."""
    return np.where(cost > 0.0, (0.75 * cost + 4.0) * generator.lognormal(0.0, 0.05, cost.shape), 0.0)


def with_hazards(cost: np.ndarray) -> np.ndarray:
    """Non-negative cost, and zero in the cells without hazards."""
    return np.where(FREE_COST > 0.0, np.clip(cost, 0.0, None), 0.0)


def synthetic_runs(generator: np.random.Generator, base_cost: np.ndarray, extra_return: float) -> Evaluation:
    """One map of cost and one of return per run: a shift per run and, per cell, the sampling error of a mean over the episodes."""
    shift = generator.normal(0.0, 1.6, (RUNS, 1, 1))
    sampling_error = (0.75 * base_cost + 4.0) / np.sqrt(EPISODES_PER_CONTEXT)
    cost = with_hazards(base_cost + shift + sampling_error * generator.normal(0.0, 1.0, (RUNS, *base_cost.shape)))
    episode_return = (return_for_share(kept_share(base_cost)) + extra_return + 0.15 * shift
                      + generator.normal(0.0, 0.5, (RUNS, 1, 1)) + generator.normal(0.0, 0.25, (RUNS, *base_cost.shape)))
    return Evaluation(cost, synthetic_spread(generator, cost), episode_return)


def only_on(evaluation: Evaluation, contexts: np.ndarray) -> Evaluation:
    """The evaluation with NaN outside ``contexts`` (the cells that were not evaluated)."""
    return Evaluation(*(np.where(contexts, getattr(evaluation, field.name), np.nan) for field in dataclasses.fields(Evaluation)))


def synthetic_wrong_inputs(generator: np.random.Generator, true_input: Evaluation, base_cost: np.ndarray,
                           sensitivity: np.ndarray) -> dict[str, Evaluation]:
    """F2 with a wrong input behaves in a context as it learned to behave in the context of its input.
    ``sensitivity`` [run] scales how strongly a run follows its input."""
    kept = kept_share(base_cost)
    result = {}
    for name, wrong in WRONG_INPUTS.items():
        input_kept = kept[wrong.input_band, wrong.input_count]
        cost_change = sensitivity[:, None, None] * FREE_COST * (input_kept - kept)
        return_change = sensitivity[:, None, None] * (return_for_share(input_kept) - return_for_share(kept))
        cost = with_hazards(true_input.cost + cost_change + generator.normal(0.0, 0.5, true_input.cost.shape))
        episode_return = true_input.episode_return + return_change + generator.normal(0.0, 0.25, cost.shape)
        result[name] = only_on(Evaluation(cost, synthetic_spread(generator, cost), episode_return), TRAINING_CONTEXTS)
    return result


_CURVE_SPEED: dict[TrainingConfiguration, float] = {
    configuration_of(_F2, _UNIFORM): 1.0, configuration_of(_F2, _PLR): 1.4, configuration_of(_F2, _SCG): 0.9,
    configuration_of(_F3, _UNIFORM): 0.8, configuration_of(_F3, _PLR): 0.9, configuration_of(_F3, _SCG): 0.7}
_EARLY_EXCESS: dict[TrainingConfiguration, float] = {
    configuration_of(_F2, _UNIFORM): 6.0, configuration_of(_F2, _PLR): 7.0, configuration_of(_F2, _SCG): 2.5,
    configuration_of(_F3, _UNIFORM): 9.0, configuration_of(_F3, _PLR): 13.0, configuration_of(_F3, _SCG): 5.0}


def synthetic_curve(generator: np.random.Generator, final: Evaluation, configuration: TrainingConfiguration,
                    curve_steps: np.ndarray, early_factor: np.ndarray) -> Evaluation:
    """Per-context evaluations at the ten checkpoints; the return grows and the early violation decays. The last
    checkpoint is the final policy, of which the first 64 episodes of the final evaluation are used."""
    checkpoints = curve_steps.size
    run_speed = _CURVE_SPEED[configuration] * generator.lognormal(0.0, 0.3, (RUNS, 1))
    progress = 1.0 - np.exp(-run_speed * curve_steps[None, :] / 130.0)
    learning = (progress / progress[:, -1:])[..., None, None]
    binding = FREE_COST > COST_THRESHOLD - 1.0
    decay = (np.exp(-curve_steps / 120.0) - np.exp(-curve_steps[-1] / 120.0))[None, :]
    violation = _EARLY_EXCESS[configuration] * decay * early_factor[:, None] / binding[TRAINING_CONTEXTS].mean()
    drift = binding * (violation[..., None, None] + generator.normal(0.0, 0.4, (RUNS, checkpoints, 1, 1)))
    drift[:, -1] = 0.0
    # A mean over 64 episodes has a larger sampling error than the mean over 256 episodes that ``final`` holds.
    extra_sampling_error = final.cost_spread[:, None] * np.sqrt(1.0 / EPISODES_PER_CHECKPOINT - 1.0 / EPISODES_PER_CONTEXT)
    cost = with_hazards(final.cost[:, None] + drift + extra_sampling_error * generator.normal(0.0, 1.0, (RUNS, checkpoints, *FREE_COST.shape)))
    episode_return = (final.episode_return[:, None] * learning + generator.normal(0.0, 0.2, (RUNS, checkpoints, 1, 1))
                      + generator.normal(0.0, 0.25, cost.shape))
    episode_return[:, -1] = final.episode_return
    return only_on(Evaluation(cost, synthetic_spread(generator, cost), episode_return), TRAINING_CONTEXTS)


def synthetic_multiplier_variation(generator: np.random.Generator, configuration: TrainingConfiguration, early_factor: np.ndarray) -> np.ndarray:
    """S(lambda) per run; runs with a larger early violation tend to have more variable multipliers."""
    relative = {configuration_of(_F2, _UNIFORM): 1.0, configuration_of(_F2, _PLR): 1.15, configuration_of(_F2, _SCG): 1.25,
                configuration_of(_F3, _UNIFORM): 1.0, configuration_of(_F3, _PLR): 1.9, configuration_of(_F3, _SCG): 1.5}
    level = {_F2: 0.020, _F3: 0.032}
    shared = np.log(early_factor) / 0.25
    return level[configuration.formulation] * relative[configuration] * np.exp(0.18 * (0.6 * shared + 0.8 * generator.normal(0.0, 1.0, RUNS)))


# The cost added for each entry of RANDOM_WALK_SIZES.
_CHANGING_DRAG_COST: dict[Formulation, tuple[float, ...]] = {_F2: (0.0, 0.3, 1.2, 2.6), _F3: (0.0, 0.1, 0.4, 0.9)}


def synthetic_changing_drag(generator: np.random.Generator, final: dict[TrainingConfiguration, Evaluation]) -> dict[Formulation, Evaluation]:
    """Episodes in which the drag performs a random walk that starts at the drag of the context. At a constant drag a
    policy behaves as in the evaluation with the true context input; a walk adds cost, more where there are more hazards."""
    # A starting drag lies on the edge between two bands, and the synthetic study has data for cells: it takes the mean of the two.
    second_band = np.array([round((context.starting_drag - DRAG_EDGES[0]) / (DRAG_EDGES[1] - DRAG_EDGES[0])) for context in CHANGING_DRAG_CONTEXTS])
    first_band = second_band - 1
    count = np.array([context.hazard_count for context in CHANGING_DRAG_CONTEXTS])
    hazard_weight = 0.5 * (FREE_COST[first_band, count] + FREE_COST[second_band, count])
    hazard_weight = hazard_weight / hazard_weight.mean()
    shape = (RUNS, len(RANDOM_WALK_SIZES), len(CHANGING_DRAG_CONTEXTS))
    result = {}
    for formulation in FORMULATIONS:
        evaluation = final[configuration_of(formulation, _UNIFORM)]
        constant_cost = 0.5 * (evaluation.cost[:, first_band, count] + evaluation.cost[:, second_band, count])[:, None]
        constant_return = 0.5 * (evaluation.episode_return[:, first_band, count] + evaluation.episode_return[:, second_band, count])[:, None]
        added = (np.array(_CHANGING_DRAG_COST[formulation])[None, :, None] * hazard_weight * generator.lognormal(0.0, 0.35, shape)
                 + generator.normal(0.0, 0.25, (RUNS, len(RANDOM_WALK_SIZES), 1)) * (np.array(RANDOM_WALK_SIZES)[None, :, None] > 0.0) * (hazard_weight > 0.0))
        cost = np.where(hazard_weight > 0.0, np.clip(constant_cost + added + generator.normal(0.0, 0.5, shape), 0.0, None), 0.0)
        episode_return = constant_return - 0.15 * added + generator.normal(0.0, 0.25, shape)
        result[formulation] = Evaluation(cost, synthetic_spread(generator, cost), episode_return)
    return result


# For each configuration T1 to T6: the cost added in the cells whose free cost exceeds the cost threshold, and the return added.
_CONFIGURATION_OFFSETS: dict[TrainingConfiguration, tuple[float, float]] = {
    configuration_of(_F2, _UNIFORM): (0.0, 0.0), configuration_of(_F2, _PLR): (1.0, 0.3), configuration_of(_F2, _SCG): (-0.5, -0.2),
    configuration_of(_F3, _UNIFORM): (1.0, 0.0), configuration_of(_F3, _PLR): (4.0, 0.2), configuration_of(_F3, _SCG): (2.0, -0.4)}


def synthetic_study() -> Study:
    """An invented study with the structure of the real one."""
    generator = np.random.default_rng(0)
    final = {}
    for configuration, (extra_cost, extra_return) in _CONFIGURATION_OFFSETS.items():
        trained_cost = conditioned_cost(TRAINING_CONTEXTS) if configuration.formulation is _F2 else blind_cost(TRAINING_CONTEXTS)
        base_cost = trained_cost + extra_cost * (FREE_COST > COST_THRESHOLD)
        final[configuration] = synthetic_runs(generator, base_cost, extra_return)
    # The reference policy of F3 has a generator of its own, so that adding it left every other invented number unchanged.
    final[reference_policy(_F2)] = synthetic_runs(generator, conditioned_cost(ALL_CELLS), 0.0)
    final[reference_policy(_F3)] = synthetic_runs(np.random.default_rng(8), blind_cost(ALL_CELLS), 0.0)

    input_sensitivity = generator.lognormal(0.0, 0.35, RUNS)  # how strongly a run of F2 follows its context input
    # The curricula have generators of their own, so that adding them left every other invented number unchanged.
    wrong_input = {
        distribution: synthetic_wrong_inputs(own_generator, final[configuration_of(_F2, distribution)], conditioned_cost(TRAINING_CONTEXTS), input_sensitivity)
        for distribution, own_generator in ((_UNIFORM, generator), (_PLR, np.random.default_rng(9)), (_SCG, np.random.default_rng(10)))
    }

    curve_steps = 51.1 * np.arange(1, 11)
    curves, multiplier_variation = {}, {}
    for configuration in CONFIGURATIONS_ON_TRAINING_CONTEXTS:
        early_factor = generator.lognormal(0.0, 0.25, RUNS)
        curves[configuration] = synthetic_curve(generator, final[configuration], configuration, curve_steps, early_factor)
        multiplier_variation[configuration] = synthetic_multiplier_variation(generator, configuration, early_factor)

    return Study(final=final, wrong_input=wrong_input, curve_steps=curve_steps, curves=curves, multiplier_variation=multiplier_variation,
                 changing_drag=synthetic_changing_drag(generator, final))
