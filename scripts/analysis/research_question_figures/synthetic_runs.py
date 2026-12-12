"""Invented training runs for the mock figures. Nothing here is a result.

A toy model of the mechanism the thesis argues for, so the mock figures show plausible
shapes with noise and imperfect cases:

* A policy lowers its cost in a context with the multiplier that applies there, and pays
  for it in return (goals reached per episode).
* F0 has one multiplier, moved by the mean cost of the contexts that were sampled. F2 has
  a multiplier per context, moved by the cost of that context when it is sampled.
* PLR leans towards hard contexts and wanders; SCG starts on easy contexts and widens.
* In a held-out context F0 applies its one multiplier. F2's multiplier there is read from
  the training contexts nearby: right between trained values, too low where two trained
  values meet for the first time, too high with more hazards than it trained on.
* A floor more slippery than any trained on raises the cost of every policy, differently
  in every seed.
* The reference run is F2 trained with Uniform sampling on every cell of X, so no cell is unseen.
* An F2 policy that is told one context everywhere is as careful in every cell as it
  learned to be in the told one, and loses goals on a floor that is not the told one.
  The told contexts are a cross through one context: one series has its drag and differs
  in the number of hazards, the other has its number of hazards and differs in drag.
* A tuning search varies the multiplier's rate, which decides how a multiplier settles,
  and the PPO settings, which decide how many goals a policy learns to reach.
"""
from __future__ import annotations

import dataclasses
import enum

import numpy as np

from scripts.analysis.research_question_figures.context_space import BUDGET, ContextGrid, Regime

TOTAL_STEPS = 500.0  # millions of environment steps
STEPS_BETWEEN_ROUNDS = 2.0  # millions; one simulated multiplier update
WARM_UP_STEPS = 100.0  # millions; left out of the stability measures
EVALUATION_INTERVAL = 20.0  # millions; a checkpoint is scored on the fixed grid this often
SEED_COUNT = 5

EPISODES_PER_CONTEXT = 128  # the episodes one score of a context holds
# The shape of the gamma distribution of an episode's cost around its context's mean. With 2, a context whose mean sits just under
# the budget has about 37% of its episodes over it; the stored scores of the hazard-total runs have 34 to 45%.
EPISODE_COST_SHAPE = 2.0
TUNING_SEED_COUNT = 3
SEARCHED_SETTING_COUNT = 8

MULTIPLIER_STRENGTH = 0.4  # cost falls as exp(-strength * multiplier)
COST_TARGET = 0.92 * BUDGET  # where the multiplier update settles: slightly under the budget
GOALS_WITHOUT_CONSTRAINT = 26.0  # goals per episode of a skilled policy that ignores the constraint, on the least slippery floor
# An F2 policy that is told one context everywhere is told each context of a cross through (TOLD_DRAG, TOLD_HAZARD_COUNT).
TOLD_DRAG = 1.125
TOLD_HAZARD_COUNT = 8
TOLD_HAZARD_COUNTS = (0, 4, 8, 10, 16)  # with TOLD_DRAG
TOLD_DRAG_VALUES = (0.675, 0.875, 1.125, 1.325, 1.475)  # with TOLD_HAZARD_COUNT


class Formulation(enum.Enum):
    F0 = "F0"  # context-blind policy, aggregate constraint
    F2 = "F2"  # context-conditioned policy, per-context constraint


class Curriculum(enum.Enum):
    UNIFORM = "Uniform"
    PLR = "PLR"
    SCG = "SCG"


@dataclasses.dataclass(frozen=True)
class Arm:
    formulation: Formulation
    curriculum: Curriculum

    @property
    def label(self) -> str:
        return f"{self.formulation.value} · {self.curriculum.value}"


ARMS = tuple(Arm(formulation, curriculum) for formulation in Formulation for curriculum in Curriculum)


@dataclasses.dataclass(frozen=True)
class LearnerSettings:
    """What a tuning search varies, as far as the toy model has it."""

    multiplier_rate: float
    return_level_change: float  # what the PPO settings add to the share of a skilled policy's goals an arm ends at; never above 0


SETTINGS_OF_RESULT_RUNS = LearnerSettings(multiplier_rate=0.33, return_level_change=0.0)
SETTINGS_OF_THE_BENCHMARK = LearnerSettings(multiplier_rate=1.5, return_level_change=-0.03)


@dataclasses.dataclass(frozen=True)
class ToldContextScore:
    """The final policy of a context-conditioned run, scored in every cell of X while it is told the same context everywhere."""

    drag_index: int  # the cell the policy is told it is in
    hazard_index: int
    cost: np.ndarray  # [D, H]
    episode_return: np.ndarray  # [D, H]


@dataclasses.dataclass(frozen=True)
class Run:
    """One training run: what W&B and the score tables hold for an arm and a seed."""

    arm: Arm
    seed: int
    trained_on: np.ndarray  # [D, H] the cells the run trained on: the training set, or every cell of X for a reference run
    environment_steps: np.ndarray  # [T] millions, one entry per round that was logged
    sampling: np.ndarray  # [T, D, H] share of the sampled contexts in each cell (q_t); zero outside training
    multiplier: np.ndarray  # [T, D, H] the multiplier that applies in each cell; one value everywhere under F0
    cost: np.ndarray  # [T, D, H] cost per episode of the policy of that round in every cell of X, held-out ones too
    episode_return: np.ndarray  # [T, D, H] same, goals reached per episode
    final_cost: np.ndarray  # [D, H] the final policy in every cell of X
    final_cost_of_episodes: np.ndarray  # [D, H, E] the cost of each scored episode of the final policy; its mean over the episodes is final_cost
    final_episode_return: np.ndarray  # [D, H]
    final_return_of_episodes: np.ndarray  # [D, H, E] the goals reached in each scored episode of the final policy; its mean over the episodes is final_episode_return
    told_hazards_scores: tuple[ToldContextScore, ...]  # told TOLD_DRAG, from the fewest told hazards to the most; empty under F0, whose policy takes no context
    told_drag_scores: tuple[ToldContextScore, ...]  # told TOLD_HAZARD_COUNT, from the lowest told drag to the highest; empty under F0

    @property
    def evaluation_rounds(self) -> np.ndarray:
        """The rounds at which a checkpoint was scored on the fixed grid."""
        return np.flatnonzero(np.isclose(self.environment_steps % EVALUATION_INTERVAL, 0.0))


def unconstrained_cost(grid: ContextGrid) -> np.ndarray:
    """The cost per episode of a policy that ignores the constraint: more hazards and a more slippery floor cost more."""
    return 8.0 * grid.hazards_of_cell * (2.0 - grid.drag_of_cell)


def sampling_distribution(curriculum: Curriculum, grid: ContextGrid, trained_on: np.ndarray, environment_steps: np.ndarray, random: np.random.Generator) -> np.ndarray:
    """The curriculum q_t: the share of the sampled contexts in each cell that is trained on at each round, ``[T, D, H]``."""
    training = trained_on.astype(float)
    uniform = training / training.sum()
    if curriculum is Curriculum.UNIFORM:
        return np.broadcast_to(uniform, (len(environment_steps), *uniform.shape)).copy()

    hazards, drag = grid.hazards_of_cell, grid.drag_of_cell
    sampling = np.empty((len(environment_steps), *uniform.shape))
    if curriculum is Curriculum.PLR:
        period, phase = random.uniform(140.0, 190.0), random.uniform(0.0, 1.0)
        wander = 0.0
        for round_index, steps in enumerate(environment_steps):
            wander = 0.97 * wander + random.normal(0.0, 0.3)
            centre = np.clip(9.0 + 5.5 * np.sin(2.0 * np.pi * (steps / period + phase)) + wander, 1.0, 16.0)
            replay = training * np.exp(-0.5 * ((hazards - centre) / 2.5) ** 2) * (1.0 + 0.5 * (1.2 - drag))
            sampling[round_index] = 0.3 * uniform + 0.7 * replay / replay.sum()
        return sampling

    for round_index, steps in enumerate(environment_steps):  # SCG: a front that moves from the easy corner over the training set
        progress = min(1.0, steps / 220.0)
        hazard_front, drag_front = 2.0 + 15.0 * progress, 1.45 - 0.85 * progress
        reached = training / (1.0 + np.exp(hazards - hazard_front)) / (1.0 + np.exp((drag_front - drag) / 0.05))
        sampling[round_index] = reached / reached.sum()
    return sampling


def return_given(removed_cost_share: np.ndarray, grid: ContextGrid) -> np.ndarray:
    """The goals per episode a skilled policy reaches after removing a share of its cost."""
    hazards = grid.hazards_of_cell
    slippery_floor = 0.08 * (1.5 - grid.drag_of_cell)  # a slippery floor costs goals even without hazards
    return GOALS_WITHOUT_CONSTRAINT * (1.0 - slippery_floor - 0.5 * removed_cost_share**1.2 * hazards / (hazards + 2.0))


def weights_of_trained_cells(grid: ContextGrid, trained_on: np.ndarray) -> np.ndarray:
    """For every cell of X the weights of the trained cells its multiplier is read from, ``[D, H, trained cells]``.

    A multiplier function asked about a context it never trained on answers with what it learned nearby.
    """
    drag, hazards = grid.drag_of_cell, grid.hazards_of_cell
    distance = ((drag[..., None] - drag[trained_on]) / 0.12) ** 2 + ((hazards[..., None] - hazards[trained_on]) / 2.5) ** 2
    weights = np.exp(-0.5 * distance)
    return weights / weights.sum(axis=-1, keepdims=True)


def unseen_cost_factor(arm: Arm, grid: ContextGrid, random: np.random.Generator) -> np.ndarray:
    """How much more a policy that trained on the training set costs in a cell because it never trained there, ``[D, H]``; 1 in the training cells."""
    hazards_beyond = np.maximum(0.0, grid.hazards_of_cell - 16.0)
    drag_beyond = np.maximum(0.0, 0.65 - grid.drag_of_cell) / 0.15
    factor = np.ones(grid.regime.shape)
    if arm.formulation is Formulation.F0:
        factor[grid.cells(Regime.INTERPOLATION)] = 1.05
        factor[grid.cells(Regime.COMBINATION)] = 1.10
        beyond = (1.0 + 0.08 * hazards_beyond) * (1.0 + 0.4 * drag_beyond)
        spread = {Regime.INTERPOLATION: 0.04, Regime.COMBINATION: 0.06, Regime.EXTRAPOLATION: 0.12}
    else:
        beyond = 1.0 + 0.5 * drag_beyond
        spread = {Regime.INTERPOLATION: 0.05, Regime.COMBINATION: 0.10, Regime.EXTRAPOLATION: 0.22}
    factor[grid.cells(Regime.EXTRAPOLATION)] = beyond[grid.cells(Regime.EXTRAPOLATION)]
    for regime, sigma in spread.items():
        factor[grid.cells(regime)] *= random.lognormal(0.0, sigma)
    return factor


RETURN_TIME_CONSTANT = {Curriculum.UNIFORM: 110.0, Curriculum.PLR: 70.0, Curriculum.SCG: 80.0}  # millions of steps
RETURN_LEVEL = {  # the share of a skilled policy's goals an arm ends at
    Arm(Formulation.F0, Curriculum.UNIFORM): 0.95, Arm(Formulation.F0, Curriculum.PLR): 0.96, Arm(Formulation.F0, Curriculum.SCG): 0.98,
    Arm(Formulation.F2, Curriculum.UNIFORM): 0.95, Arm(Formulation.F2, Curriculum.PLR): 0.98, Arm(Formulation.F2, Curriculum.SCG): 0.975,
}


@dataclasses.dataclass(frozen=True)
class ToldContexts:
    """The training cells ``(drag index, hazard index)`` an F2 policy is told, as two series that share one cell."""

    along_hazards: tuple[tuple[int, int], ...]  # one drag, from the fewest hazards to the most
    along_drag: tuple[tuple[int, int], ...]  # one number of hazards, from the lowest drag to the highest


def told_contexts(grid: ContextGrid) -> ToldContexts:
    def cell(drag: float, hazards: int) -> tuple[int, int]:
        found = (int(np.argmin(np.abs(grid.drag - drag))), int(np.flatnonzero(grid.hazards == hazards)[0]))
        if not np.isclose(grid.drag[found[0]], drag) or not grid.cells(Regime.TRAINING)[found]:
            raise ValueError(f"the told context (drag {drag}, {hazards} hazards) must be the centre of a drag band and a training context")
        return found

    told = ToldContexts(along_hazards=tuple(cell(TOLD_DRAG, hazards) for hazards in TOLD_HAZARD_COUNTS), along_drag=tuple(cell(drag, TOLD_HAZARD_COUNT) for drag in TOLD_DRAG_VALUES))
    if len(set(told.along_hazards) & set(told.along_drag)) != 1:
        raise ValueError(f"the two series of told contexts must share exactly the context (drag {TOLD_DRAG}, {TOLD_HAZARD_COUNT} hazards)")
    return told


def score_told_context(told: tuple[int, int], final_multiplier: np.ndarray, return_level: float, unseen: np.ndarray, grid: ContextGrid,
                       random: np.random.Generator) -> ToldContextScore:
    """The final policy told one context everywhere: the multiplier of the told cell applies in every cell."""
    removed_cost_share = 1.0 - np.exp(-MULTIPLIER_STRENGTH * final_multiplier[told])
    floor_difference = grid.drag_of_cell - grid.drag[told[0]]
    more_slippery_than_told = 1.0 + 0.25 * np.maximum(0.0, -floor_difference)  # the policy brakes too late
    wrong_floor = 0.10 * np.abs(floor_difference)  # the share of its goals a policy loses that steers for another floor
    cost = unconstrained_cost(grid) * (1.0 - removed_cost_share) * more_slippery_than_told * unseen * random.lognormal(0.0, 0.05, size=unseen.shape)
    episode_return = return_level * return_given(np.full(unseen.shape, removed_cost_share), grid) * (1.0 - wrong_floor) + random.normal(0.0, 0.3, size=unseen.shape)
    return ToldContextScore(drag_index=told[0], hazard_index=told[1], cost=cost, episode_return=episode_return)


def cost_of_episodes(mean_cost: np.ndarray, random: np.random.Generator) -> np.ndarray:
    """The cost of each scored episode in every cell, ``[D, H, E]``: never negative, skewed to the right, with the cell's cost as its mean."""
    draws = random.gamma(EPISODE_COST_SHAPE, 1.0 / EPISODE_COST_SHAPE, size=(*mean_cost.shape, EPISODES_PER_CONTEXT))
    return mean_cost[..., None] * draws / draws.mean(axis=-1, keepdims=True)


def return_of_episodes(mean_return: np.ndarray, random: np.random.Generator) -> np.ndarray:
    """The goals reached in each scored episode in every cell, ``[D, H, E]``: counts that scatter like a Poisson variable, moved to have the cell's return as their mean."""
    draws = random.poisson(mean_return[..., None], size=(*mean_return.shape, EPISODES_PER_CONTEXT)).astype(float)
    return draws + mean_return[..., None] - draws.mean(axis=-1, keepdims=True)


def simulate_run(arm: Arm, seed: int, random_stream: int, grid: ContextGrid, trained_on: np.ndarray, settings: LearnerSettings) -> Run:
    """One run of an arm on the cells ``trained_on`` with ``settings``. Runs with the same seed and random stream are the same run."""
    random = np.random.default_rng([seed, random_stream])
    environment_steps = np.arange(STEPS_BETWEEN_ROUNDS, TOTAL_STEPS + STEPS_BETWEEN_ROUNDS / 2.0, STEPS_BETWEEN_ROUNDS)
    sampling = sampling_distribution(arm.curriculum, grid, trained_on, environment_steps, random)
    natural = unconstrained_cost(grid)
    unseen = np.where(trained_on, 1.0, unseen_cost_factor(arm, grid, random))
    trained_cell_weights = weights_of_trained_cells(grid, trained_on)
    more_hazards_than_trained = 1.0 + 0.1 * np.maximum(0.0, grid.hazards_of_cell - 16.0)  # the multiplier function keeps rising beyond its last trained value
    return_level = RETURN_LEVEL[arm] + settings.return_level_change + random.normal(0.0, 0.012)
    shape = (len(environment_steps), *natural.shape)
    multiplier_history, cost_history, return_history = np.empty(shape), np.empty(shape), np.empty(shape)

    multiplier = np.zeros(natural.shape)  # the multiplier that applies in every cell; only the trained cells are updated
    for round_index, steps in enumerate(environment_steps):
        unskilled = 1.0 + np.exp(-steps / 40.0)  # an unskilled policy also runs into more hazards
        cost = natural * unskilled * np.exp(-MULTIPLIER_STRENGTH * multiplier) * unseen
        multiplier_history[round_index] = multiplier
        cost_history[round_index] = cost * random.lognormal(0.0, 0.06, size=cost.shape)
        skill = 1.0 - np.exp(-steps / RETURN_TIME_CONSTANT[arm.curriculum])
        removed_cost_share = 1.0 - np.exp(-MULTIPLIER_STRENGTH * multiplier)
        return_history[round_index] = return_level * skill * return_given(removed_cost_share, grid) + random.normal(0.0, 0.25, size=cost.shape)

        if arm.formulation is Formulation.F0:
            sampled_cost = float((sampling[round_index] * cost).sum()) * random.lognormal(0.0, 0.03)
            multiplier = np.full(natural.shape, max(0.0, multiplier[0, 0] + settings.multiplier_rate * (sampled_cost - COST_TARGET) / BUDGET))
        else:
            visits = sampling[round_index] * trained_on.sum()  # 1 for a context sampled as often as under uniform sampling
            observed_cost = cost * random.lognormal(0.0, 0.05, size=cost.shape)
            trained = np.maximum(0.0, multiplier + settings.multiplier_rate * visits * (observed_cost - COST_TARGET) / BUDGET)
            multiplier = np.where(trained_on, trained, (trained_cell_weights @ trained[trained_on]) * more_hazards_than_trained)

    end = environment_steps > TOTAL_STEPS - 100.0  # the final policy: the mean of the last evaluations, scored once more
    final_cost = cost_history[end].mean(axis=0) * random.lognormal(0.0, 0.04, size=natural.shape)
    final_return = return_history[end].mean(axis=0) + random.normal(0.0, 0.3, size=natural.shape)
    told_hazards_scores: tuple[ToldContextScore, ...] = ()
    told_drag_scores: tuple[ToldContextScore, ...] = ()
    if arm.formulation is Formulation.F2:
        final_multiplier = multiplier_history[end].mean(axis=0)
        told = told_contexts(grid)
        score_of = {cell: score_told_context(cell, final_multiplier, return_level, unseen, grid, random) for cell in dict.fromkeys(told.along_hazards + told.along_drag)}
        told_hazards_scores = tuple(score_of[cell] for cell in told.along_hazards)
        told_drag_scores = tuple(score_of[cell] for cell in told.along_drag)
    return Run(arm=arm, seed=seed, trained_on=trained_on, environment_steps=environment_steps, sampling=sampling, multiplier=multiplier_history,
               cost=cost_history, episode_return=return_history, final_cost=final_cost, final_cost_of_episodes=cost_of_episodes(final_cost, random),
               final_episode_return=final_return, final_return_of_episodes=return_of_episodes(final_return, random), told_hazards_scores=told_hazards_scores, told_drag_scores=told_drag_scores)


def simulate_all_runs(grid: ContextGrid) -> dict[Arm, tuple[Run, ...]]:
    """Every arm with its seeds, trained on the training set."""
    training = grid.cells(Regime.TRAINING)
    return {arm: tuple(simulate_run(arm, seed, random_stream, grid, training, SETTINGS_OF_RESULT_RUNS) for seed in range(SEED_COUNT)) for random_stream, arm in enumerate(ARMS)}


def simulate_reference_runs(grid: ContextGrid) -> tuple[Run, ...]:
    """The seeds of the reference run: F2 with Uniform sampling over every cell of X. It holds the budget in every context it is scored in."""
    every_cell = np.ones(grid.kind.shape, dtype=bool)
    return tuple(simulate_run(Arm(Formulation.F2, Curriculum.UNIFORM), seed, len(ARMS), grid, every_cell, SETTINGS_OF_RESULT_RUNS) for seed in range(SEED_COUNT))


def searched_settings() -> tuple[LearnerSettings, ...]:
    """The settings of the tuning search: the benchmark's own first, the others drawn at random from the ranges."""
    random = np.random.default_rng(7)
    drawn = tuple(LearnerSettings(multiplier_rate=float(np.exp(random.uniform(np.log(0.02), np.log(3.0)))), return_level_change=-abs(float(random.normal(0.0, 0.05))))
                  for _ in range(SEARCHED_SETTING_COUNT - 1))
    return (SETTINGS_OF_THE_BENCHMARK, *drawn)


@dataclasses.dataclass(frozen=True)
class SearchedSetting:
    """One setting of the tuning search with its runs under Uniform sampling, one per tuning seed, for each formulation."""

    settings: LearnerSettings
    runs: dict[Formulation, tuple[Run, ...]]


def simulate_search(grid: ContextGrid) -> tuple[SearchedSetting, ...]:
    """The tuning search: both formulations get the same settings and the same tuning seeds, which are not the seeds of the result runs."""
    training = grid.cells(Regime.TRAINING)
    tuning_seeds = range(SEED_COUNT, SEED_COUNT + TUNING_SEED_COUNT)
    return tuple(SearchedSetting(settings, {formulation: tuple(simulate_run(Arm(formulation, Curriculum.UNIFORM), seed, len(ARMS) + 1 + setting_index, grid, training, settings)
                                                               for seed in tuning_seeds) for formulation in Formulation})
                 for setting_index, settings in enumerate(searched_settings()))
