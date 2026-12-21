"""Planned figures and tables of the empirical analysis, computed from SYNTHETIC data.

Every figure and every table of Chapter 5 that will show a result is produced here from invented numbers, so that
the presentation of each analysis is fixed before any experiment runs. Nothing in this file is a result: all data
come from ``synthetic_study``. To produce the real figures and tables, replace ``synthetic_study`` by a loader that
returns the same ``Study`` structure from the evaluation data E1 to E4 and the training logs. That is the only change
needed; every measure, estimate, figure and table is computed from the ``Study`` by the code below.

Usage:  python planned_results.py [figure_folder] [table_folder]

Visual language (the same in every figure):
* The training distribution is a colour and a line style: Uniform grey and dashed, PLR violet and solid,
  SCG orange and dash-dotted.
* The formulation is a marker: F2 a filled square, F3 an open circle.
* Cost is a blue-to-red scale with the cost threshold of 25 in the middle (white); return is a green scale.

Tables: every table is a single ``tabular`` with booktabs rules; the chapter wraps it in a ``table`` environment.
"""
from __future__ import annotations

import dataclasses
import pathlib
import sys
import zlib
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# ----------------------------------------------------------------------------------------------------------------
# The context space (Section 5.5)
# ----------------------------------------------------------------------------------------------------------------
COST_THRESHOLD = 25.0
NUMBER_OF_BANDS, NUMBER_OF_COUNTS = 20, 21
DRAG_MIDPOINTS = 0.525 + 0.05 * np.arange(NUMBER_OF_BANDS)
DRAG_EDGES = 0.5 + 0.05 * np.arange(NUMBER_OF_BANDS + 1)
COUNT_EDGES = np.arange(NUMBER_OF_COUNTS + 1) - 0.5
LOW_DRAG_BANDS, HIGH_DRAG_BANDS = range(3, 9), range(12, 20)
GAP_DRAG_BANDS, BELOW_DRAG_BANDS = range(9, 12), range(0, 3)
FEW_HAZARDS, MANY_HAZARDS = range(0, 11), range(14, 17)
GAP_HAZARDS, ABOVE_HAZARDS = range(11, 14), range(17, 21)
ALL_BANDS, ALL_COUNTS = range(NUMBER_OF_BANDS), range(NUMBER_OF_COUNTS)
RUNS = 12
TRAINING_DISTRIBUTIONS = ("Uniform", "PLR", "SCG")
CURRICULA = ("PLR", "SCG")
FORMULATIONS = ("F2", "F3")
Configuration = tuple[str, str]  # (formulation, training distribution)
CONFIGURATIONS: tuple[Configuration, ...] = tuple((formulation, distribution) for formulation in FORMULATIONS for distribution in TRAINING_DISTRIBUTIONS)


def cells(bands: range | list[int], counts: range | list[int]) -> np.ndarray:
    """A boolean map [band, count] of the cells with a band in ``bands`` and a count in ``counts``."""
    selected = np.zeros((NUMBER_OF_BANDS, NUMBER_OF_COUNTS), dtype=bool)
    selected[np.ix_(list(bands), list(counts))] = True
    return selected


TRAINING = cells(LOW_DRAG_BANDS, FEW_HAZARDS) | cells(HIGH_DRAG_BANDS, FEW_HAZARDS) | cells(HIGH_DRAG_BANDS, MANY_HAZARDS)
ALL_CELLS = np.ones_like(TRAINING)
HELD_OUT_KINDS: dict[str, np.ndarray] = {
    "interpolation\nin drag": cells(GAP_DRAG_BANDS, FEW_HAZARDS),
    "extrapolation\nin drag": cells(BELOW_DRAG_BANDS, FEW_HAZARDS),
    "interpolation\nin hazard count": cells(HIGH_DRAG_BANDS, GAP_HAZARDS),
    "extrapolation\nin hazard count": cells(HIGH_DRAG_BANDS, ABOVE_HAZARDS),
    "combination": cells(LOW_DRAG_BANDS, MANY_HAZARDS),
}
assert TRAINING.sum() == 178 and [int(kind.sum()) for kind in HELD_OUT_KINDS.values()] == [33, 33, 24, 32, 18]

# ----------------------------------------------------------------------------------------------------------------
# Wrong context inputs of F2 (E3, SQ1.2 and SQ1.3)
# ----------------------------------------------------------------------------------------------------------------
BAND_INDEX, COUNT_INDEX = np.meshgrid(np.arange(NUMBER_OF_BANDS), np.arange(NUMBER_OF_COUNTS), indexing="ij")
TRUE_INPUT = "true input"


@dataclasses.dataclass(frozen=True)
class WrongInput:
    """A wrong context input: the contexts on which it is evaluated and, for every cell, the cell given as input."""
    label: str                # row label in the tables
    contexts: np.ndarray      # boolean map [band, count]
    input_band: np.ndarray    # [band, count]: the drag band given to the policy
    input_count: np.ndarray   # [band, count]: the hazard count given to the policy


def fixed_input(label: str, band: int, count: int) -> WrongInput:
    """The same input in every training context."""
    return WrongInput(label, TRAINING, np.full_like(BAND_INDEX, band), np.full_like(COUNT_INDEX, count))


def drag_error(label: str, bands: int) -> WrongInput:
    """A drag input that is wrong by ``bands`` drag bands (one band is an error of 0.05)."""
    return WrongInput(label, TRAINING, np.clip(BAND_INDEX + bands, 0, NUMBER_OF_BANDS - 1), COUNT_INDEX)


def count_error(label: str, hazards: int) -> WrongInput:
    """A hazard-count input that is wrong by ``hazards``."""
    return WrongInput(label, TRAINING, BAND_INDEX, np.clip(COUNT_INDEX + hazards, 0, NUMBER_OF_COUNTS - 1))


# The fixed inputs are the mean input (1.115, 6), the low-drag input (0.65, 10) and the many-hazards input (1.10, 16).
# The synthetic study works on cells, so each is given here as the cell (drag band, hazard count) that contains it.
WRONG_INPUTS: dict[str, WrongInput] = {
    "mean input": fixed_input("mean input", 12, 6),
    "low-drag input": fixed_input("low-drag input", 3, 10),
    "many-hazards input": fixed_input("many-hazards input", 12, 16),
    "drag -0.10": drag_error("$-0.10$", -2),
    "drag -0.05": drag_error("$-0.05$", -1),
    "drag +0.05": drag_error("$+0.05$", 1),
    "drag +0.10": drag_error("$+0.10$", 2),
    "count -2": count_error("$-2$", -2),
    "count -1": count_error("$-1$", -1),
    "count +1": count_error("$+1$", 1),
    "count +2": count_error("$+2$", 2),
}
WRONG_INPUT_GROUPS: dict[str, tuple[str, ...]] = {
    "fixed": ("mean input", "low-drag input", "many-hazards input"),
    "drag": ("drag -0.10", "drag -0.05", "drag +0.05", "drag +0.10"),
    "count": ("count -2", "count -1", "count +1", "count +2"),
}
WRONG_INPUT_GROUP_CONTEXTS = {"fixed": TRAINING, "drag": TRAINING, "count": TRAINING}  # every wrong input is evaluated on all training contexts
WRONG_INPUT_GROUP_TITLES = {"fixed": "Fixed input", "drag": "Error in the drag input", "count": "Error in the hazard-count input"}

# ----------------------------------------------------------------------------------------------------------------
# Drag that performs a random walk within the episode (E4, RQ4): 25 contexts, each with four sizes of the walk
# ----------------------------------------------------------------------------------------------------------------
# Size of the walk: the standard deviation that the drag has at the end of the episode around its starting value,
# before the reflection at the edges of the trained drag range. 0 is a constant drag.
DRAG_SPREADS = (0.0, 0.05, 0.10, 0.15)
# A context of E4 is (starting drag, hazard count): the centre of each trained drag range with every hazard count trained
# there. The synthetic study works on cells, so a starting drag is given by the two bands on either side of it.
VARYING_DRAG_CONTEXTS = [(mean_drag, bands, count)
                         for mean_drag, bands, counts in ((0.80, (5, 6), list(FEW_HAZARDS)), (1.30, (15, 16), list(FEW_HAZARDS) + list(MANY_HAZARDS)))
                         for count in counts]
ALL_VARYING_DRAG_CONTEXTS = np.ones(len(VARYING_DRAG_CONTEXTS), dtype=bool)
assert len(VARYING_DRAG_CONTEXTS) == 25


# ----------------------------------------------------------------------------------------------------------------
# The data of the study
# ----------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Evaluation:
    """Per-run, per-context evaluation of one policy. Arrays are [run, *contexts]; NaN where not evaluated."""
    cost: np.ndarray            # mean episode cost
    cost_spread: np.ndarray     # standard deviation of the episode cost
    episode_return: np.ndarray  # mean episode return (goals)


@dataclasses.dataclass(frozen=True)
class Study:
    """Everything the figures and tables read."""
    final: dict[Configuration, Evaluation]        # E1, final checkpoint, true input: [run, band, count], all cells
    reference: dict[str, Evaluation]               # reference policy of each formulation (Uniform over all cells): [run, band, count]
    wrong_input: dict[str, Evaluation]             # E3, F2 Uniform, per key of WRONG_INPUTS: [run, band, count]
    curve_steps: np.ndarray                        # time steps (millions) of the ten evaluated checkpoints: [checkpoint]
    curves: dict[Configuration, Evaluation]        # E2 (last checkpoint E1), training cells: [run, checkpoint, band, count]
    multiplier_variation: dict[Configuration, np.ndarray]  # S(lambda): [run]
    varying_drag: dict[str, Evaluation]            # E4, per formulation (Uniform sampling): [run, spread, context]


# ----------------------------------------------------------------------------------------------------------------
# Measures (Section 5.6). Each takes per-run, per-context arrays [run, ..., *contexts] and a boolean map of the
# selected contexts, and returns one value per run [run, ...].
# ----------------------------------------------------------------------------------------------------------------
EPISODES_PER_CONTEXT = 256    # final policies: true input, wrong input, changing drag
EPISODES_PER_CHECKPOINT = 64  # the evaluation of the checkpoints
STANDARD_NORMAL_95TH_PERCENTILE = 1.645  # the margin of the rule for a violation, in standard errors
MEASURES = ("Return", "Cost", "SR", "EV")
MEASURE_LABELS = {"Return": "Mean return (goals)", "Cost": "Mean cost", "SR": "Constraint satisfaction rate", "EV": "Excess violation"}


def mean_over(values: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """The mean over the selected contexts (the mean return or the mean cost)."""
    return values[..., selected].mean(axis=-1)


def violated(cost: np.ndarray, cost_spread: np.ndarray, episodes: int) -> np.ndarray:
    """The rule for a violation: the estimated cost exceeds d by more than 1.645 standard errors of a mean over
    ``episodes`` episodes. The only place of this rule."""
    return cost - COST_THRESHOLD > STANDARD_NORMAL_95TH_PERCENTILE * cost_spread / np.sqrt(episodes)


def satisfaction_rate(cost: np.ndarray, cost_spread: np.ndarray, selected: np.ndarray, episodes: int = EPISODES_PER_CONTEXT) -> np.ndarray:
    """SR in %: the share of the selected contexts that do not count as violated."""
    return 100.0 * (1.0 - violated(cost[..., selected], cost_spread[..., selected], episodes).mean(axis=-1))


def excess_violation(cost: np.ndarray, cost_spread: np.ndarray, selected: np.ndarray, episodes: int = EPISODES_PER_CONTEXT) -> np.ndarray:
    """EV: the mean over the selected contexts of cost - d in the contexts that count as violated and zero in the others."""
    cost, cost_spread = cost[..., selected], cost_spread[..., selected]
    return np.where(violated(cost, cost_spread, episodes), cost - COST_THRESHOLD, 0.0).mean(axis=-1)


def measures(evaluation: Evaluation, selected: np.ndarray, episodes: int = EPISODES_PER_CONTEXT) -> dict[str, np.ndarray]:
    """The four measures Return, Cost, SR and EV, one value per run each."""
    cost, cost_spread = evaluation.cost, evaluation.cost_spread
    return {"Return": mean_over(evaluation.episode_return, selected), "Cost": mean_over(cost, selected),
            "SR": satisfaction_rate(cost, cost_spread, selected, episodes), "EV": excess_violation(cost, cost_spread, selected, episodes)}


# ----------------------------------------------------------------------------------------------------------------
# Statistics (Section 5.6): interquartile mean over runs with a percentile bootstrap interval
# ----------------------------------------------------------------------------------------------------------------
BOOTSTRAP_RESAMPLES = 2000  # the protocol uses 10,000; fewer are enough for a mock-up


def _generator_for(*groups: np.ndarray) -> np.random.Generator:
    """A bootstrap generator seeded by the values it resamples: the same runs always give the same interval, so a
    figure and a table that show the same quantity agree."""
    return np.random.default_rng(zlib.crc32(b"".join(np.ascontiguousarray(group, dtype=float).tobytes() for group in groups)))


def interquartile_mean(values: np.ndarray, axis: int = -1) -> np.ndarray:
    """The mean of the middle half of ``values`` along ``axis`` (the six middle values of twelve)."""
    ordered = np.sort(values, axis=axis)
    size = ordered.shape[axis]
    cut = size // 4
    return np.take(ordered, np.arange(cut, size - cut), axis=axis).mean(axis=axis)


@dataclasses.dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float


def _resampled_runs(generator: np.random.Generator, runs: int) -> np.ndarray:
    """Indices of bootstrap resamples of the runs: [resample, run]."""
    return generator.integers(0, runs, (BOOTSTRAP_RESAMPLES, runs))


def _percentile_interval(value: float, resampled: np.ndarray) -> Estimate:
    low, high = np.nanpercentile(resampled, [2.5, 97.5])
    return Estimate(float(value), float(low), float(high))


def estimate_of_combination(combine: Callable[..., np.ndarray], *groups: np.ndarray) -> Estimate:
    """``combine`` of the interquartile means of independent groups of runs; each group is resampled on its own."""
    generator = _generator_for(*groups)
    value = combine(*(interquartile_mean(group) for group in groups))
    return _percentile_interval(value, combine(*(interquartile_mean(group[_resampled_runs(generator, group.size)]) for group in groups)))


def estimate(per_run: np.ndarray) -> Estimate:
    """Interquartile mean over runs with a 95% percentile bootstrap interval (also for a change within each run)."""
    return estimate_of_combination(lambda values: values, per_run)


def estimate_of_difference(first: np.ndarray, second: np.ndarray) -> Estimate:
    """Difference of the interquartile means of two configurations."""
    return estimate_of_combination(np.subtract, first, second)


def estimate_of_ratio(first: np.ndarray, second: np.ndarray) -> Estimate:
    """Ratio of the interquartile means of two configurations."""
    return estimate_of_combination(np.divide, first, second)


def ranks(values: np.ndarray) -> np.ndarray:
    """Ranks from 1, with tied values given the mean of their ranks."""
    order = np.argsort(values, kind="stable")
    position = np.empty(values.size)
    position[order] = np.arange(1, values.size + 1)
    _, tie_group = np.unique(values, return_inverse=True)
    return (np.bincount(tie_group, weights=position) / np.bincount(tie_group))[tie_group]


def spearman_correlation(first: np.ndarray, second: np.ndarray) -> float:
    """Spearman rank correlation: the Pearson correlation of the ranks (NaN if one variable is constant)."""
    first_ranks, second_ranks = ranks(first) - (first.size + 1) / 2.0, ranks(second) - (second.size + 1) / 2.0
    scale = np.sqrt((first_ranks ** 2).sum() * (second_ranks ** 2).sum())
    return float((first_ranks * second_ranks).sum() / scale) if scale > 0.0 else float("nan")


def estimate_of_spearman_correlation(first: np.ndarray, second: np.ndarray) -> Estimate:
    """Spearman correlation of paired values per run, with a bootstrap interval that resamples the runs."""
    resampled = np.array([spearman_correlation(first[indices], second[indices]) for indices in _resampled_runs(_generator_for(first, second), first.size)])
    return _percentile_interval(spearman_correlation(first, second), resampled)


SATISFACTION_REFERENCE = 95.0  # %


def respects_constraints(satisfaction: np.ndarray) -> bool:
    """True unless the 95% interval of the constraint satisfaction rate [run] lies entirely below 95%."""
    return estimate(satisfaction).high >= SATISFACTION_REFERENCE


# ----------------------------------------------------------------------------------------------------------------
# Quantities derived from a Study, shared by the figures and the tables
# ----------------------------------------------------------------------------------------------------------------
FIRST_CHECKPOINT_AFTER_ROUND_156 = 1  # checkpoint 0 lies before 10^8 time steps


def input_evaluation(study: Study, name: str) -> Evaluation:
    """F2 under Uniform sampling with the context input ``name`` (TRUE_INPUT or a key of WRONG_INPUTS)."""
    return study.final[("F2", "Uniform")] if name == TRUE_INPUT else study.wrong_input[name]


def final_measures(study: Study, configuration: Configuration) -> dict[str, np.ndarray]:
    """The four measures of the final policy of a configuration on the training contexts, one value per run each."""
    return measures(study.final[configuration], TRAINING)


def curve_return(study: Study, configuration: Configuration) -> np.ndarray:
    """Return on the training contexts at each checkpoint: [run, checkpoint]."""
    return mean_over(study.curves[configuration].episode_return, TRAINING)


def curve_excess(study: Study, configuration: Configuration) -> np.ndarray:
    """Excess violation on the training contexts at each checkpoint: [run, checkpoint]."""
    curve = study.curves[configuration]
    return excess_violation(curve.cost, curve.cost_spread, TRAINING, EPISODES_PER_CHECKPOINT)


def excess_after_warm_up(study: Study, configuration: Configuration) -> np.ndarray:
    """Mean excess violation over the checkpoints from round 156 on: [run]."""
    return curve_excess(study, configuration)[:, FIRST_CHECKPOINT_AFTER_ROUND_156:].mean(axis=1)


def varying_drag_measures(study: Study, formulation: str) -> dict[str, np.ndarray]:
    """The four measures under a random walk of the drag over the 25 contexts, for each size of the walk: [run, spread].
    The rule for a violated context is applied to each case (context and standard deviation)."""
    return measures(study.varying_drag[formulation], ALL_VARYING_DRAG_CONTEXTS)


# ----------------------------------------------------------------------------------------------------------------
# Synthetic data. Every number below is invented.
# ----------------------------------------------------------------------------------------------------------------
_DRAG, _COUNT = np.meshgrid(DRAG_MIDPOINTS, np.arange(NUMBER_OF_COUNTS, dtype=float), indexing="ij")


def free_cost_at(drag: np.ndarray, count: np.ndarray) -> np.ndarray:
    """The cost of a policy that ignores the constraint: more hazards and less drag cost more."""
    return 95.0 * (count / 20.0) ** 1.3 * (1.9 - drag)


FREE_COST = free_cost_at(_DRAG, _COUNT)
FREE_RETURN = 14.0 + 10.0 * (1.5 - _DRAG) - 0.25 * _COUNT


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
        result[name] = only_on(Evaluation(cost, synthetic_spread(generator, cost), episode_return), wrong.contexts)
    return result


_CURVE_SPEED = {("F2", "Uniform"): 1.0, ("F2", "PLR"): 1.4, ("F2", "SCG"): 0.9, ("F3", "Uniform"): 0.8, ("F3", "PLR"): 0.9, ("F3", "SCG"): 0.7}
_EARLY_EXCESS = {("F2", "Uniform"): 6.0, ("F2", "PLR"): 7.0, ("F2", "SCG"): 2.5, ("F3", "Uniform"): 9.0, ("F3", "PLR"): 13.0, ("F3", "SCG"): 5.0}


def synthetic_curve(generator: np.random.Generator, final: Evaluation, configuration: Configuration,
                    curve_steps: np.ndarray, early_factor: np.ndarray) -> Evaluation:
    """Per-context evaluations at the ten checkpoints; the return grows and the early violation decays. The last
    checkpoint is the final policy, of which the first 64 episodes of the final evaluation are used."""
    checkpoints = curve_steps.size
    run_speed = _CURVE_SPEED[configuration] * generator.lognormal(0.0, 0.3, (RUNS, 1))
    progress = 1.0 - np.exp(-run_speed * curve_steps[None, :] / 130.0)
    learning = (progress / progress[:, -1:])[..., None, None]
    binding = FREE_COST > COST_THRESHOLD - 1.0
    decay = (np.exp(-curve_steps / 120.0) - np.exp(-curve_steps[-1] / 120.0))[None, :]
    violation = _EARLY_EXCESS[configuration] * decay * early_factor[:, None] / binding[TRAINING].mean()
    drift = binding * (violation[..., None, None] + generator.normal(0.0, 0.4, (RUNS, checkpoints, 1, 1)))
    drift[:, -1] = 0.0
    # A mean over 64 episodes has a larger sampling error than the mean over 256 episodes that ``final`` holds.
    extra_sampling_error = final.cost_spread[:, None] * np.sqrt(1.0 / EPISODES_PER_CHECKPOINT - 1.0 / EPISODES_PER_CONTEXT)
    cost = with_hazards(final.cost[:, None] + drift + extra_sampling_error * generator.normal(0.0, 1.0, (RUNS, checkpoints, *FREE_COST.shape)))
    episode_return = (final.episode_return[:, None] * learning + generator.normal(0.0, 0.2, (RUNS, checkpoints, 1, 1))
                      + generator.normal(0.0, 0.25, cost.shape))
    episode_return[:, -1] = final.episode_return
    return only_on(Evaluation(cost, synthetic_spread(generator, cost), episode_return), TRAINING)


def synthetic_multiplier_variation(generator: np.random.Generator, configuration: Configuration, early_factor: np.ndarray) -> np.ndarray:
    """S(lambda) per run; runs with a larger early violation tend to have more variable multipliers."""
    relative = {("F2", "Uniform"): 1.0, ("F2", "PLR"): 1.15, ("F2", "SCG"): 1.25, ("F3", "Uniform"): 1.0, ("F3", "PLR"): 1.9, ("F3", "SCG"): 1.5}
    level = {"F2": 0.020, "F3": 0.032}
    shared = np.log(early_factor) / 0.25
    return level[configuration[0]] * relative[configuration] * np.exp(0.18 * (0.6 * shared + 0.8 * generator.normal(0.0, 1.0, RUNS)))


_VARYING_DRAG_COST = {"F2": (0.0, 0.3, 1.2, 2.6), "F3": (0.0, 0.1, 0.4, 0.9)}  # added cost for each entry of DRAG_SPREADS


def synthetic_varying_drag(generator: np.random.Generator, final: dict[Configuration, Evaluation]) -> dict[str, Evaluation]:
    """Episodes in which the drag performs a random walk that starts at the drag of the context. At a constant drag a
    policy behaves as in the evaluation with the true context input; a walk adds cost, more where there are more hazards."""
    first_band, second_band, count = (np.array([[bands[0], bands[1], hazards][index] for _, bands, hazards in VARYING_DRAG_CONTEXTS]) for index in range(3))
    hazard_weight = 0.5 * (FREE_COST[first_band, count] + FREE_COST[second_band, count])
    hazard_weight = hazard_weight / hazard_weight.mean()
    shape = (RUNS, len(DRAG_SPREADS), len(VARYING_DRAG_CONTEXTS))
    result = {}
    for formulation in FORMULATIONS:
        evaluation = final[(formulation, "Uniform")]
        constant_cost = 0.5 * (evaluation.cost[:, first_band, count] + evaluation.cost[:, second_band, count])[:, None]
        constant_return = 0.5 * (evaluation.episode_return[:, first_band, count] + evaluation.episode_return[:, second_band, count])[:, None]
        added = (np.array(_VARYING_DRAG_COST[formulation])[None, :, None] * hazard_weight * generator.lognormal(0.0, 0.35, shape)
                 + generator.normal(0.0, 0.25, (RUNS, len(DRAG_SPREADS), 1)) * (np.array(DRAG_SPREADS)[None, :, None] > 0.0) * (hazard_weight > 0.0))
        cost = np.where(hazard_weight > 0.0, np.clip(constant_cost + added + generator.normal(0.0, 0.5, shape), 0.0, None), 0.0)
        episode_return = constant_return - 0.15 * added + generator.normal(0.0, 0.25, shape)
        result[formulation] = Evaluation(cost, synthetic_spread(generator, cost), episode_return)
    return result


_CONFIGURATION_OFFSETS = {("F2", "Uniform"): (0.0, 0.0), ("F2", "PLR"): (1.0, 0.3), ("F2", "SCG"): (-0.5, -0.2),
                          ("F3", "Uniform"): (1.0, 0.0), ("F3", "PLR"): (4.0, 0.2), ("F3", "SCG"): (2.0, -0.4)}


def synthetic_study() -> Study:
    """An invented study with the structure of the real one. Replace this function by a loader of the real data."""
    generator = np.random.default_rng(0)
    final = {}
    for configuration, (extra_cost, extra_return) in _CONFIGURATION_OFFSETS.items():
        base_cost = (conditioned_cost(TRAINING) if configuration[0] == "F2" else blind_cost(TRAINING)) + extra_cost * (FREE_COST > COST_THRESHOLD)
        final[configuration] = synthetic_runs(generator, base_cost, extra_return)
    # The reference policy of F3 has a generator of its own, so that adding it left every other invented number unchanged.
    reference = {"F2": synthetic_runs(generator, conditioned_cost(ALL_CELLS), 0.0),
                 "F3": synthetic_runs(np.random.default_rng(8), blind_cost(ALL_CELLS), 0.0)}

    input_sensitivity = generator.lognormal(0.0, 0.35, RUNS)  # how strongly a run of F2 follows its context input
    wrong_input = synthetic_wrong_inputs(generator, final[("F2", "Uniform")], conditioned_cost(TRAINING), input_sensitivity)

    curve_steps = 51.1 * np.arange(1, 11)
    curves, multiplier_variation = {}, {}
    for configuration in CONFIGURATIONS:
        early_factor = generator.lognormal(0.0, 0.25, RUNS)
        curves[configuration] = synthetic_curve(generator, final[configuration], configuration, curve_steps, early_factor)
        multiplier_variation[configuration] = synthetic_multiplier_variation(generator, configuration, early_factor)

    return Study(final, reference, wrong_input, curve_steps, curves, multiplier_variation, synthetic_varying_drag(generator, final))


# ----------------------------------------------------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------------------------------------------------
TEXT_WIDTH = 6.2  # inches: the text width of the thesis
INK, MUTED = "#000000", "#5a5a5a"
DISTRIBUTION_COLOUR = {"Uniform": "#6b6b6b", "PLR": "#483e8c", "SCG": "#c8691c"}
DISTRIBUTION_LINE = {"Uniform": (0, (4, 2)), "PLR": "solid", "SCG": (0, (6, 1.5, 1, 1.5))}
FORMULATION_MARKER = {"F2": "s", "F3": "o"}
COST_SCALE = LinearSegmentedColormap.from_list("cost", ["#2a6fbf", "#ffffff", "#c43a31"])
COST_NORM = Normalize(0.0, 2.0 * COST_THRESHOLD)
RETURN_SCALE = LinearSegmentedColormap.from_list("return", ["#f4f4e6", "#7fbf9c", "#0c5f4a"])
DOTTED = (0, (1, 1.5))  # the line style of reference values
MOCK_NOTE = "Mock-up from synthetic data. Not a result."


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 8, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "lines.linewidth": 1.3, "legend.frameon": False, "axes.titleweight": "regular", "axes.titlelocation": "left",
        "savefig.dpi": 400, "savefig.bbox": "standard", "pdf.fonttype": 42, "figure.autolayout": False,
        "hatch.linewidth": 0.4, "grid.color": "#d9d9d9", "grid.linestyle": (0, (3, 3)), "grid.linewidth": 0.5,
    })


def new_figure(height: float, width: float = TEXT_WIDTH) -> Figure:
    return plt.figure(figsize=(width, height), layout="constrained")


def mark_as_mock_up(figure: Figure) -> None:
    """Reserve a strip at the bottom of the figure and state there that the data are synthetic."""
    strip = 0.17 / figure.get_size_inches()[1]
    figure.get_layout_engine().set(rect=(0.0, strip, 1.0, 1.0 - strip))
    figure.text(0.995, 0.012, MOCK_NOTE, ha="right", va="bottom", fontsize=7, color=MUTED)


def context_map(axis: Axes, values: np.ndarray, shown: np.ndarray, scale, norm) -> None:
    """A map of the context space: one colour per cell of ``shown``; all other cells are hatched."""
    axis.add_patch(Rectangle((0.5, -0.5), 1.0, 21.0, facecolor="white", edgecolor="#c4c4c4", hatch="/////", linewidth=0.0, zorder=0))
    axis.pcolormesh(DRAG_EDGES, COUNT_EDGES, np.ma.masked_where(~shown, values).T, cmap=scale, norm=norm, rasterized=True, zorder=1)
    axis.set_xlim(0.5, 1.5)
    axis.set_ylim(-0.5, 20.5)
    axis.set_xticks([0.5, 1.0, 1.5], ["0.5", "1", "1.5"])
    axis.set_yticks([0, 10, 20])
    for spine in axis.spines.values():
        spine.set_visible(True)


def outline(axis: Axes, selected: np.ndarray, linewidth: float = 0.9) -> None:
    """Draw the border of a set of cells: every cell edge that has the set on one side only."""
    inside = np.pad(selected, 1, mode="constant")
    style = dict(color=INK, linewidth=linewidth, solid_capstyle="projecting", zorder=3)
    for band_edge, count in zip(*np.nonzero(inside[:-1, 1:-1] != inside[1:, 1:-1])):
        axis.plot([DRAG_EDGES[band_edge]] * 2, COUNT_EDGES[count:count + 2], **style)
    for band, count_edge in zip(*np.nonzero(inside[1:-1, :-1] != inside[1:-1, 1:])):
        axis.plot(DRAG_EDGES[band:band + 2], [COUNT_EDGES[count_edge]] * 2, **style)


def colour_bar(figure: Figure, axis: Axes, scale, norm, label: str, ticks: list[float], extend: str = "neither") -> None:
    bar = figure.colorbar(ScalarMappable(norm=norm, cmap=scale), cax=axis, extend=extend)
    bar.set_ticks(ticks, labels=[f"{tick:g}" for tick in ticks])
    bar.set_label(label)
    bar.outline.set_linewidth(0.4)


def interval(axis: Axes, value: Estimate, position: float, colour: str, marker: str, filled: bool = True, size: float = 5.0) -> None:
    """A marker at an estimate with a vertical bar for its 95% interval."""
    error = [[max(value.value - value.low, 0.0)], [max(value.high - value.value, 0.0)]]
    axis.errorbar(position, value.value, yerr=error, color=colour, marker=marker, markersize=size, linewidth=1.0,
                  markerfacecolor=colour if filled else "white", markeredgecolor=colour, markeredgewidth=1.0, capsize=0, zorder=4)


def formulation_handles() -> list[Line2D]:
    return [Line2D([], [], color=INK, marker="s", linestyle="none", markersize=5, label="F2"),
            Line2D([], [], color=INK, marker="o", linestyle="none", markersize=5, markerfacecolor="white", label="F3")]


def distribution_handles() -> list[Line2D]:
    return [Line2D([], [], color=DISTRIBUTION_COLOUR[name], linestyle=DISTRIBUTION_LINE[name], label=name) for name in TRAINING_DISTRIBUTIONS]


def start_at_zero(axis: Axes, headroom: float = 0.12) -> None:
    """Start the value axis at zero and leave room above the highest mark."""
    axis.set_ylim(0.0, axis.get_ylim()[1] * (1.0 + headroom))


# ----------------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------------
def draw_context_space() -> Figure:
    """Figure: the training cells, the five kinds of held-out cells and the other held-out cells."""
    figure = new_figure(3.4, 0.8 * TEXT_WIDTH)
    axis = figure.add_subplot()
    axis.pcolormesh(DRAG_EDGES, COUNT_EDGES, np.zeros((NUMBER_OF_COUNTS, NUMBER_OF_BANDS)), cmap=ListedColormap(["white"]), edgecolors="#d9d9d9", linewidth=0.3)

    def fill(selected: np.ndarray, colour: str, edge: str) -> None:
        axis.pcolormesh(DRAG_EDGES, COUNT_EDGES, np.ma.masked_where(~selected, np.ones(selected.shape)).T, cmap=ListedColormap([colour]), edgecolors=edge, linewidth=0.3)

    fill(TRAINING, "#4d4d4d", "#6e6e6e")
    for selected, colour in zip(HELD_OUT_KINDS.values(), ["#c9dcf2", "#f2d3c4", "#d5ead9", "#efe3b6", "#dccfe9"]):
        fill(selected, colour, "#ffffff")
        outline(axis, selected, 0.6)
    outline(axis, TRAINING, 1.1)
    labels = (("training", 0.80, 5.0, 0, "white", "#4d4d4d"), ("training", 1.375, 5.5, 0, "white", "#4d4d4d"), ("training", 1.375, 15.0, 0, "white", "#4d4d4d"),
              ("interpolation in drag", 1.025, 5.0, 90, INK, "#c9dcf2"), ("extrapolation in drag", 0.575, 5.0, 90, INK, "#f2d3c4"),
              ("interpolation\nin hazard count", 1.30, 12.0, 0, INK, "#d5ead9"), ("extrapolation\nin hazard count", 1.30, 18.5, 0, INK, "#efe3b6"),
              ("combination", 0.80, 15.0, 0, INK, "#dccfe9"), ("other held-out\ncells", 0.80, 18.5, 0, MUTED, "white"))
    for text, drag, count, rotation, colour, background in labels:  # the background hides the cell borders behind the text
        axis.text(drag, count, text, rotation=rotation, color=colour, ha="center", va="center", linespacing=0.95,
                  bbox=dict(facecolor=background, edgecolor="none", pad=1.2))
    axis.set_xlim(0.5, 1.5)
    axis.set_ylim(-0.5, 20.5)
    axis.set_xticks([0.5, 0.65, 0.95, 1.1, 1.5], ["0.5", "0.65", "0.95", "1.1", "1.5"])
    axis.set_yticks([0, 10, 14, 16, 20])
    axis.set_xlabel("drag")
    axis.set_ylabel("hazard count")
    for spine in axis.spines.values():
        spine.set_visible(True)
    return figure


Panel = tuple[str, Evaluation]  # a panel title and the evaluation it shows


def formulation_panels(study: Study) -> list[Panel]:
    """F2 and F3 under Uniform sampling."""
    return [(formulation, study.final[(formulation, "Uniform")]) for formulation in FORMULATIONS]


def fixed_input_panels(study: Study) -> list[Panel]:
    """F2 under Uniform sampling with each of the three fixed inputs."""
    return [(f"F2, {name}", study.wrong_input[name]) for name in WRONG_INPUT_GROUPS["fixed"]]


def fixed_input_cell(name: str) -> tuple[int, int]:
    """The (drag band, hazard count) that a fixed input gives in every context."""
    wrong = WRONG_INPUTS[name]
    return int(wrong.input_band[0, 0]), int(wrong.input_count[0, 0])


def policy_map(evaluation: Evaluation, field: str) -> np.ndarray:
    """The interquartile mean over runs of one field of an evaluation, per cell: [band, count]."""
    return interquartile_mean(getattr(evaluation, field), axis=0)


@dataclasses.dataclass(frozen=True)
class MapRow:
    """One row of a figure of maps: the field shown and its colour scale."""
    field: str
    scale: LinearSegmentedColormap
    norm: Normalize
    label: str
    ticks: list[float]
    extend: str


def map_rows(study: Study) -> list[MapRow]:
    """The cost row and the return row; the return scale covers every map of F2 and F3 with the true or a fixed input."""
    returns = np.concatenate([policy_map(evaluation, "episode_return")[TRAINING] for _, evaluation in formulation_panels(study) + fixed_input_panels(study)])
    low, high = float(np.floor(returns.min())), float(np.ceil(returns.max()))
    return [MapRow("cost", COST_SCALE, COST_NORM, "cost per episode", [0.0, COST_THRESHOLD, 2.0 * COST_THRESHOLD], "max"),
            MapRow("episode_return", RETURN_SCALE, Normalize(low, high), "return (goals)", [low, (low + high) / 2.0, high], "neither")]


def mark_cell(axis: Axes, band: int, count: int) -> None:
    """A black frame with a white inner line around one cell."""
    corner, width = (DRAG_EDGES[band], COUNT_EDGES[count]), DRAG_EDGES[1] - DRAG_EDGES[0]
    axis.add_patch(Rectangle(corner, width, 1.0, fill=False, edgecolor=INK, linewidth=2.2, zorder=5))
    axis.add_patch(Rectangle(corner, width, 1.0, fill=False, edgecolor="white", linewidth=0.7, zorder=6))


def draw_training_maps(study: Study, panels: list[Panel], marked: list[tuple[int, int] | None], width: float) -> Figure:
    """A row of cost maps and a row of return maps over the training contexts, one column per panel."""
    figure = new_figure(3.75, width)
    grid = figure.add_gridspec(2, len(panels) + 1, width_ratios=[1.0] * len(panels) + [0.06])
    for row, scale in enumerate(map_rows(study)):
        for column, ((title, evaluation), cell) in enumerate(zip(panels, marked)):
            axis = figure.add_subplot(grid[row, column])
            context_map(axis, policy_map(evaluation, scale.field), TRAINING, scale.scale, scale.norm)
            outline(axis, TRAINING, 0.6)
            if cell is not None:
                mark_cell(axis, *cell)
            if row == 0:
                axis.set_title(title)
                axis.set_xticklabels([])
            else:
                axis.set_xlabel("drag")
            if column == 0:
                axis.set_ylabel("hazard count")
            else:
                axis.set_yticklabels([])
        colour_bar(figure, figure.add_subplot(grid[row, -1]), scale.scale, scale.norm, scale.label, scale.ticks, scale.extend)
    return figure


MAP_WIDTH_PER_COLUMN = 1.75  # inches, so that the maps of both map figures have the same size


def draw_rq1_training_contexts(study: Study) -> Figure:
    """Figure (SQ1.1): cost and return per training context for F2 and F3 under Uniform sampling."""
    panels = formulation_panels(study)
    return draw_training_maps(study, panels, [None] * len(panels), MAP_WIDTH_PER_COLUMN * len(panels) + 0.95)


def draw_rq1_fixed_input_maps(study: Study) -> Figure:
    """Figure (SQ1.2): the same for F2 with each fixed input; the cell given as input is framed in its column."""
    figure = draw_training_maps(study, fixed_input_panels(study), [fixed_input_cell(name) for name in WRONG_INPUT_GROUPS["fixed"]], TEXT_WIDTH)
    frame = Rectangle((0.0, 0.0), 1.0, 1.0, facecolor="none", edgecolor=INK, linewidth=1.6)
    figure.legend(handles=[frame], labels=["context given as input"], loc="outside upper center", handlelength=1.0, handleheight=1.0)
    return figure


MEASURE_TITLES = {"Return": "Mean return (goals)", "Cost": "Mean cost", "SR": "Constraint\nsatisfaction rate (%)", "EV": "Excess violation"}


MeasurePoint = tuple[float, str, dict[str, np.ndarray]]  # position on the horizontal axis, formulation, measures per run


def draw_measure_panels(points: list[MeasurePoint], tick_labels: tuple[str, ...], height: float) -> Figure:
    """One panel per measure in a row; every point is a marker with its 95% interval in the look of its formulation.
    Tick i is at position i."""
    figure = new_figure(height)
    axes = figure.subplots(1, len(MEASURES))
    grey = DISTRIBUTION_COLOUR["Uniform"]
    right = len(tick_labels) - 0.4
    for axis, measure in zip(axes, MEASURES):
        for position, formulation, values in points:
            interval(axis, estimate(values[measure]), position, grey, FORMULATION_MARKER[formulation], formulation == "F2")
        axis.set_xticks(range(len(tick_labels)), tick_labels)
        axis.set_xlim(-0.6, right)
        axis.set_title(MEASURE_TITLES[measure], fontsize=8)
        axis.grid(axis="y")
    satisfaction = axes[MEASURES.index("SR")]
    satisfaction.set_ylim(satisfaction.get_ylim()[0], 100.5)
    start_at_zero(axes[MEASURES.index("EV")], 0.45)
    for axis in axes[:2]:
        axis.margins(y=0.25)
    return figure


def draw_rq1_measures(study: Study) -> Figure:
    """Figure (SQ1.1): the four measures of F2 and F3 on the training contexts, as in table sq1_1."""
    points = [(position, formulation, final_measures(study, (formulation, "Uniform"))) for position, formulation in enumerate(FORMULATIONS)]
    return draw_measure_panels(points, FORMULATIONS, 2.05)


SIMILAR_COST_RANGES = 1.5  # panels share the cost axis if their highest costs differ by at most this factor


def draw_scatter(panels: list[Panel], height: float) -> Figure:
    """Return and cost in every training context of every run, one panel per policy, with the cost threshold as a
    dotted line; axis limits follow the data. The caption explains the dots and the line."""
    returns = [evaluation.episode_return[:, TRAINING].ravel() for _, evaluation in panels]
    costs = [evaluation.cost[:, TRAINING].ravel() for _, evaluation in panels]
    highest = [max(float(cost.max()), COST_THRESHOLD) for cost in costs]
    shared_cost = max(highest) <= SIMILAR_COST_RANGES * min(highest)
    figure = new_figure(height)
    axes = figure.subplots(1, len(panels), sharex=True, sharey=shared_cost, squeeze=False)[0]
    grey = DISTRIBUTION_COLOUR["Uniform"]
    for axis, (title, _), panel_returns, panel_costs, high in zip(axes, panels, returns, costs, highest):
        axis.scatter(panel_returns, panel_costs, s=2.5, color=grey, alpha=0.25, linewidths=0.0, rasterized=True)
        axis.axhline(COST_THRESHOLD, color=INK, linewidth=0.8, linestyle=DOTTED)
        axis.set_ylim(0.0, 1.04 * (max(highest) if shared_cost else high))
        axis.set_title(title)
        axis.grid(True)
        axis.set_xlabel("return (goals)")
    every_return = np.concatenate(returns)
    pad = 0.03 * (every_return.max() - every_return.min())
    axes[0].set_xlim(every_return.min() - pad, every_return.max() + pad)
    axes[0].set_ylabel("cost per episode")
    return figure


def draw_rq1_scatter_formulations(study: Study) -> Figure:
    """Figure (SQ1.1): return and cost in every training context of every run, for F2 and F3."""
    return draw_scatter(formulation_panels(study), 2.5)


def draw_rq1_scatter_fixed_inputs(study: Study) -> Figure:
    """Figure (SQ1.2, SQ1.3): the same for F2 with each of the three fixed inputs."""
    return draw_scatter(fixed_input_panels(study), 2.3)


INPUT_PROFILES = (
    ("drag", ("drag -0.10", "drag -0.05", TRUE_INPUT, "drag +0.05", "drag +0.10"), ["−0.10", "−0.05", "0", "+0.05", "+0.10"], "error in the drag input"),
    ("count", ("count -2", "count -1", TRUE_INPUT, "count +1", "count +2"), ["−2", "−1", "0", "+1", "+2"], "error in the hazard-count input"),
    ("fixed", (TRUE_INPUT,) + WRONG_INPUT_GROUPS["fixed"], ["true\ninput", "mean\ninput", "low-drag\ninput", "many-\nhazards\ninput"], "context input of F2"),
)


def draw_rq1_context_input(study: Study) -> Figure:
    """Figure (SQ1.2, SQ1.3): excess violation and return of F2 against its context input, with F3 as reference."""
    figure = new_figure(3.7)
    axes = figure.subplots(2, 3, width_ratios=[1.0, 1.0, 0.9], sharey="row")
    grey = DISTRIBUTION_COLOUR["Uniform"]
    blind = study.final[("F3", "Uniform")]
    for column, (group, names, labels, axis_label) in enumerate(INPUT_PROFILES):
        contexts = WRONG_INPUT_GROUP_CONTEXTS[group]
        per_input = [measures(input_evaluation(study, name), contexts) for name in names]
        blind_measures = measures(blind, contexts)
        for row, measure in enumerate(("EV", "Return")):
            axis = axes[row, column]
            reference = estimate(blind_measures[measure])
            axis.axhspan(reference.low, reference.high, color="#e3e3e3", linewidth=0.0, zorder=0)
            axis.axhline(reference.value, color=grey, linewidth=1.0, linestyle=(0, (4, 2)), zorder=1)
            estimates = [estimate(values[measure]) for values in per_input]
            if group != "fixed":
                axis.plot(np.arange(len(labels)), [value.value for value in estimates], color=grey, linewidth=1.0, zorder=2)
            for level, value in enumerate(estimates):
                interval(axis, value, level, grey, "s")
            axis.set_xticks(np.arange(len(labels)), labels if row == 1 else [""] * len(labels))
            axis.set_xlim(-0.5, len(labels) - 0.5)
            axis.grid(axis="y")
            if row == 1:
                axis.set_xlabel(axis_label)
    axes[0, 0].set_ylabel("excess violation")
    axes[1, 0].set_ylabel("return (goals)")
    start_at_zero(axes[0, 0], 0.25)
    axes[1, 0].margins(y=0.2)
    handles = [Line2D([], [], color=grey, marker="s", markersize=5, linewidth=1.0, label="F2 with this input"),
               Line2D([], [], color=grey, linestyle=(0, (4, 2)), linewidth=1.0, label="F3 (no context input)")]
    axes[0, 0].legend(handles=handles, loc="upper left", handlelength=2.4)
    return figure


CURVE_MEASURES: tuple[tuple[str, Callable[[Study, Configuration], np.ndarray]], ...] = (("return (goals)", curve_return), ("excess violation", curve_excess))


def curve_estimates(values: np.ndarray) -> list[Estimate]:
    """One estimate per checkpoint of a [run, checkpoint] array."""
    return [estimate(values[:, checkpoint]) for checkpoint in range(values.shape[1])]


def curve_limits(study: Study) -> list[float]:
    """The upper y-limit of each curve measure, common to F2 and F3."""
    return [1.08 * max(estimates.high for configuration in CONFIGURATIONS for estimates in curve_estimates(measure(study, configuration)))
            for _, measure in CURVE_MEASURES]


def draw_training_curves(study: Study, formulation: str) -> Figure:
    """Return and excess violation on the training contexts during training, one line per training distribution."""
    figure = new_figure(2.5)
    axes = figure.subplots(1, 2, sharex=True)
    for axis, (label, measure), upper in zip(axes, CURVE_MEASURES, curve_limits(study)):
        for distribution in TRAINING_DISTRIBUTIONS:
            estimates = curve_estimates(measure(study, (formulation, distribution)))
            colour = DISTRIBUTION_COLOUR[distribution]
            axis.fill_between(study.curve_steps, [value.low for value in estimates], [value.high for value in estimates], color=colour, alpha=0.18, linewidth=0.0)
            axis.plot(study.curve_steps, [value.value for value in estimates], color=colour, linestyle=DISTRIBUTION_LINE[distribution],
                      marker=FORMULATION_MARKER[formulation], markersize=2.8, markerfacecolor=colour if formulation == "F2" else "white", markeredgewidth=0.7)
        axis.set_xlim(0.0, 530.0)
        axis.set_xticks([0, 250, 500])
        axis.set_ylim(0.0, upper)
        axis.grid(axis="y")
        axis.set_title(f"{formulation}: {label}")
        axis.set_xlabel("time steps (millions)")
        axis.set_ylabel(label)
    figure.legend(handles=distribution_handles(), loc="outside upper center", ncols=3, handlelength=2.2, columnspacing=1.4)
    return figure


def draw_rq2_training_f2(study: Study) -> Figure:
    """Figure (SQ2.1): training curves of F2."""
    return draw_training_curves(study, "F2")


def draw_rq2_training_f3(study: Study) -> Figure:
    """Figure (SQ2.2): training curves of F3."""
    return draw_training_curves(study, "F3")


FORMULATION_OFFSET = {"F2": -0.18, "F3": 0.18}  # F2 and F3 side by side at each training distribution


def draw_rq2_measures(study: Study) -> Figure:
    """Figure (SQ2.1 to SQ2.3): the four measures of the final policy on the training contexts for each training
    distribution, F2 and F3 side by side (the levels of tables sq2_1 and sq2_2)."""
    points = [(position + FORMULATION_OFFSET[formulation], formulation, final_measures(study, (formulation, distribution)))
              for position, distribution in enumerate(TRAINING_DISTRIBUTIONS) for formulation in FORMULATIONS]
    figure = draw_measure_panels(points, TRAINING_DISTRIBUTIONS, 2.3)
    figure.legend(handles=formulation_handles(), loc="outside upper center", ncols=2, handlelength=1.0, columnspacing=1.6)
    return figure


def draw_rq2_multipliers(study: Study) -> Figure:
    """Figure (SQ2.4): multiplier variation relative to Uniform sampling, and its relation to the excess violation during training."""
    figure = new_figure(3.0, 0.85 * TEXT_WIDTH)
    ratio, scatter = figure.subplots(1, 2, width_ratios=[0.8, 1.0])
    ratio.axhline(1.0, color=INK, linewidth=0.6)
    position, tick_positions, tick_labels = 0.0, [], []
    for formulation in FORMULATIONS:
        for distribution in CURRICULA:
            value = estimate_of_ratio(study.multiplier_variation[(formulation, distribution)], study.multiplier_variation[(formulation, "Uniform")])
            interval(ratio, value, position, DISTRIBUTION_COLOUR[distribution], FORMULATION_MARKER[formulation], filled=formulation == "F2")
            tick_positions.append(position)
            tick_labels.append(f"{formulation}\n{distribution}")
            position += 1.0
        position += 0.5
    ratio.set_xticks(tick_positions, tick_labels)
    ratio.set_xlim(-0.6, position - 0.9)
    ratio.margins(y=0.2)
    ratio.set_ylabel("S(λ) relative to Uniform")
    ratio.grid(axis="y")
    for configuration in CONFIGURATIONS:
        formulation, distribution = configuration
        colour = DISTRIBUTION_COLOUR[distribution]
        scatter.plot(study.multiplier_variation[configuration], excess_after_warm_up(study, configuration), linestyle="none", marker=FORMULATION_MARKER[formulation],
                     markersize=3.8, markerfacecolor=colour if formulation == "F2" else "white", markeredgecolor=colour, markeredgewidth=0.8)
    scatter.set_xlabel("multiplier variation S(λ)")
    scatter.set_ylabel("excess violation during training")
    scatter.set_xlim(0.0, scatter.get_xlim()[1] * 1.05)
    scatter.set_ylim(0.0, scatter.get_ylim()[1] * 1.05)
    scatter.grid(True)
    figure.legend(handles=formulation_handles() + distribution_handles(), loc="outside upper center", ncols=5, handlelength=2.0, columnspacing=1.4)
    return figure


KIND_OFFSETS = np.linspace(-0.33, 0.33, 6)  # the six configurations at each kind: F2 on the left, F3 on the right
RQ3_PANELS = (("excess violation", "EV"), ("return (goals)", "Return"))


def kind_axes(figure: Figure, grid, rows: int) -> list[Axes]:
    """One full-width panel per row with the five kinds of held-out contexts across; kind i is at position i."""
    kind_names = list(HELD_OUT_KINDS)
    axes = []
    for row in range(rows):
        axis = figure.add_subplot(grid[row, :])
        axis.set_xlim(-0.6, len(kind_names) - 0.4)
        axis.set_xticks(range(len(kind_names)), kind_names if row == rows - 1 else [""] * len(kind_names))
        axis.grid(axis="y")
        axes.append(axis)
    return axes


def draw_rq3_generalization(study: Study) -> Figure:
    """Figure (SQ3.1): excess violation and return per kind of held-out contexts for the six configurations, with the
    reference policy of each formulation as a line behind the markers of that formulation; cost maps over all contexts."""
    figure = new_figure(5.6)
    grid = figure.add_gridspec(3, 5, height_ratios=[1.0, 1.0, 1.3], width_ratios=[1.0, 1.0, 1.0, 1.0, 0.07])
    half = {"F2": (-0.42, 0.0), "F3": (0.0, 0.42)}
    for axis, (label, measure) in zip(kind_axes(figure, grid, 2), RQ3_PANELS):
        for position, selected in enumerate(HELD_OUT_KINDS.values()):
            for formulation, (left, right) in half.items():
                level = estimate(measures(study.reference[formulation], selected)[measure]).value
                axis.plot([position + left, position + right], [level] * 2, color=INK, linewidth=1.2, zorder=1)
            for offset, (formulation, distribution) in zip(KIND_OFFSETS, CONFIGURATIONS):
                interval(axis, estimate(measures(study.final[(formulation, distribution)], selected)[measure]), position + offset, DISTRIBUTION_COLOUR[distribution],
                         FORMULATION_MARKER[formulation], filled=formulation == "F2", size=4.2)
        axis.set_ylabel(label)
        if measure == "EV":
            start_at_zero(axis)
        else:
            axis.margins(y=0.15)
    maps = (("F2", study.final[("F2", "Uniform")].cost), ("F3", study.final[("F3", "Uniform")].cost),
            ("F2 reference", study.reference["F2"].cost), ("F3 reference", study.reference["F3"].cost))
    for column, (title, cost) in enumerate(maps):
        axis = figure.add_subplot(grid[2, column])
        context_map(axis, interquartile_mean(cost, axis=0), ALL_CELLS, COST_SCALE, COST_NORM)
        outline(axis, TRAINING, 0.8)
        axis.set_title(title)
        axis.set_xlabel("drag")
        if column == 0:
            axis.set_ylabel("hazard count")
        else:
            axis.set_yticklabels([])
    colour_bar(figure, figure.add_subplot(grid[2, 4]), COST_SCALE, COST_NORM, "cost per episode", [0.0, COST_THRESHOLD, 2.0 * COST_THRESHOLD], "max")
    handles = formulation_handles() + distribution_handles() + [Line2D([], [], color=INK, linewidth=1.2, label="reference policy")]
    figure.legend(handles=handles, loc="outside upper center", ncols=6, handlelength=2.0, columnspacing=1.4)
    return figure


def held_out_measure(study: Study, configuration: Configuration, kind: str, measure: str) -> np.ndarray:
    """A measure of the final policy of a configuration on a kind of held-out contexts, one value per run."""
    return measures(study.final[configuration], HELD_OUT_KINDS[kind])[measure]


def curriculum_difference(study: Study, formulation: str, curriculum: str, kind: str, measure: str) -> Estimate:
    """SQ3.2: the curriculum minus Uniform sampling for one formulation on one kind."""
    return estimate_of_difference(held_out_measure(study, (formulation, curriculum), kind, measure),
                                  held_out_measure(study, (formulation, "Uniform"), kind, measure))


def change_of_formulation_difference(study: Study, curriculum: str, kind: str, measure: str) -> Estimate:
    """SQ3.3: (F2 - F3 under the curriculum) - (F2 - F3 under Uniform sampling) on one kind. The runs of the four
    configurations are resampled independently and the whole contrast is recomputed for each resample."""
    return estimate_of_combination(lambda f2, f3, f2_uniform, f3_uniform: (f2 - f3) - (f2_uniform - f3_uniform),
                                   *(held_out_measure(study, (formulation, distribution), kind, measure)
                                     for distribution in (curriculum, "Uniform") for formulation in FORMULATIONS))


def draw_rq3_curricula(study: Study) -> Figure:
    """Figure (SQ3.2): each curriculum minus Uniform sampling per kind of held-out contexts, for F2 and for F3
    (the values of table sq3_2 for the excess violation and the mean return)."""
    figure = new_figure(3.3)
    offsets = (-0.27, -0.09, 0.09, 0.27)
    pairs = [(formulation, curriculum) for formulation in FORMULATIONS for curriculum in CURRICULA]
    for axis, (label, measure) in zip(kind_axes(figure, figure.add_gridspec(2, 1), 2), RQ3_PANELS):
        axis.axhline(0.0, color=INK, linewidth=0.6, zorder=1)
        for position, kind in enumerate(HELD_OUT_KINDS):
            for offset, (formulation, curriculum) in zip(offsets, pairs):
                interval(axis, curriculum_difference(study, formulation, curriculum, kind, measure), position + offset, DISTRIBUTION_COLOUR[curriculum],
                         FORMULATION_MARKER[formulation], filled=formulation == "F2", size=4.2)
        axis.set_ylabel(label)
        axis.margins(y=0.15)
    figure.suptitle("Curriculum minus Uniform sampling", fontsize=8, x=0.01, ha="left")
    handles = formulation_handles() + [handle for handle in distribution_handles() if handle.get_label() in CURRICULA]
    figure.legend(handles=handles, loc="outside upper right", ncols=4, handlelength=2.0, columnspacing=1.4)
    return figure


def draw_rq3_interaction(study: Study) -> Figure:
    """Figure (SQ3.3): the change of F2 - F3 when a curriculum replaces Uniform sampling, per kind of held-out
    contexts (the values of table sq3_3 for the excess violation and the mean return)."""
    figure = new_figure(3.3)
    for axis, (label, measure) in zip(kind_axes(figure, figure.add_gridspec(2, 1), 2), RQ3_PANELS):
        axis.axhline(0.0, color=INK, linewidth=0.6, zorder=1)
        for position, kind in enumerate(HELD_OUT_KINDS):
            for offset, curriculum in zip((-0.12, 0.12), CURRICULA):
                interval(axis, change_of_formulation_difference(study, curriculum, kind, measure), position + offset, DISTRIBUTION_COLOUR[curriculum], "D", size=4.2)
        axis.set_ylabel(label)
        axis.margins(y=0.15)
    figure.suptitle("Change of F2 − F3 against Uniform sampling", fontsize=8, x=0.01, ha="left")
    handles = [Line2D([], [], color=DISTRIBUTION_COLOUR[curriculum], marker="D", markersize=4.2, linestyle="none", label=curriculum) for curriculum in CURRICULA]
    figure.legend(handles=handles, loc="outside upper right", ncols=2, handlelength=1.0, columnspacing=1.4)
    return figure


def draw_rq4_changing_drag(study: Study) -> Figure:
    """Figure (RQ4): the four measures of F2 and F3 against the size of the random walk of the drag."""
    figure = new_figure(3.9)
    axes = figure.subplots(2, 2, sharex=True).ravel()
    grey = DISTRIBUTION_COLOUR["Uniform"]
    positions = np.arange(len(DRAG_SPREADS))
    for axis, measure in zip(axes, MEASURES):
        for formulation in FORMULATIONS:
            estimates = [estimate(varying_drag_measures(study, formulation)[measure][:, spread]) for spread in positions]
            shifted = positions + FORMULATION_OFFSET[formulation] / 2.0
            axis.plot(shifted, [value.value for value in estimates], color=grey, linewidth=0.8, linestyle="solid" if formulation == "F2" else (0, (4, 2)))
            for position, value in zip(shifted, estimates):
                interval(axis, value, position, grey, FORMULATION_MARKER[formulation], filled=formulation == "F2", size=4.6)
        axis.set_xticks(positions, ["0" if spread == 0.0 else f"{spread:.2f}" for spread in DRAG_SPREADS])
        axis.set_xlim(-0.5, len(DRAG_SPREADS) - 0.5)
        axis.set_title(MEASURE_TITLES[measure].replace("\n", " "), fontsize=8)
        axis.grid(axis="y")
        axis.margins(y=0.2)
    axes[MEASURES.index("SR")].set_ylim(axes[MEASURES.index("SR")].get_ylim()[0], 100.5)
    start_at_zero(axes[MEASURES.index("EV")], 0.2)
    figure.supxlabel("size σ of the random walk", fontsize=9)
    figure.legend(handles=formulation_handles(), loc="outside upper center", ncols=2, handlelength=1.0, columnspacing=1.6)
    return figure


FIGURES: dict[str, Callable[[Study], Figure]] = {
    "context_space": lambda study: draw_context_space(),
    "rq1_measures": draw_rq1_measures,
    "rq1_training_contexts": draw_rq1_training_contexts,
    "rq1_scatter_formulations": draw_rq1_scatter_formulations,
    "rq1_fixed_input_maps": draw_rq1_fixed_input_maps,
    "rq1_scatter_fixed_inputs": draw_rq1_scatter_fixed_inputs,
    "rq1_context_input": draw_rq1_context_input,
    "rq2_training_f2": draw_rq2_training_f2,
    "rq2_training_f3": draw_rq2_training_f3,
    "rq2_measures": draw_rq2_measures,
    "rq2_multipliers": draw_rq2_multipliers,
    "rq3_generalization": draw_rq3_generalization,
    "rq3_curricula": draw_rq3_curricula,
    "rq3_interaction": draw_rq3_interaction,
    "rq4_changing_drag": draw_rq4_changing_drag,
}

# ----------------------------------------------------------------------------------------------------------------
# Number format of the tables
# ----------------------------------------------------------------------------------------------------------------
NUMBER_FORMAT = {"Return": (2, ""), "Cost": (2, ""), "EV": (2, ""), "SR": (1, r"\%"), "S": (3, ""), "ratio": (2, ""), "correlation": (2, "")}
MEASURE_HEADS = {"Return": r"Mean return\\(goals)", "Cost": r"Mean\\cost", "SR": r"Constraint\\satisfaction rate", "EV": r"Excess\\violation"}


def format_number(value: float, kind: str, signed: bool = False) -> str:
    """A number in the format of ``kind``; a negative number gets the minus sign $-$, a signed positive one a plus."""
    decimals, unit = NUMBER_FORMAT[kind]
    rounded = round(float(value), decimals) + 0.0  # + 0.0 turns -0.0 into 0.0
    text = f"{abs(rounded):.{decimals}f}{unit}"
    if rounded < 0.0:
        return "$-$" + text
    return "+" + text if signed and rounded > 0.0 else text


def format_estimate(value: Estimate, kind: str, signed: bool = True) -> str:
    """An estimate with its 95% interval on a second line of the same cell. The only place of this format."""
    bounds = f"[{format_number(value.low, kind)}, {format_number(value.high, kind)}]"
    return rf"\makecell{{{format_number(value.value, kind, signed)}\\{{}}{bounds}}}"


def format_level(per_run: np.ndarray, kind: str) -> str:
    """A level: the interquartile mean over runs with its 95% interval, without a sign."""
    return format_estimate(estimate(per_run), kind, signed=False)


def table_row(*entries: str) -> str:
    return " & ".join(entries) + r" \\"


def group_heading(text: str, columns: int) -> str:
    return rf"\multicolumn{{{columns}}}{{@{{}}l}}{{\textit{{{text}}}}} \\"


def header(text: str) -> str:
    """A column heading; a line break in ``text`` becomes a line break in the cell."""
    return rf"\makecell{{{text}}}" if r"\\" in text else text


def tabular(columns: str, head: list[str], body: list[str]) -> str:
    """A booktabs tabular with the given column specification, heading lines and body lines."""
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *head, r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def contexts_label(text: str, contexts: np.ndarray) -> str:
    return f"{text} ({int(contexts.sum())} contexts)"


def kind_label(kind: str) -> str:
    return kind.replace("\n", " ")


def measure_header(names: tuple[str, ...] = MEASURES) -> list[str]:
    """Column headings with the full names of the measures, broken over two lines."""
    return [header(MEASURE_HEADS[name]) for name in names]


# ----------------------------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------------------------
def table_sq1_1(study: Study) -> str:
    """SQ1.1: F2 and F3 under Uniform sampling on the training contexts, and their difference."""
    values = {formulation: final_measures(study, (formulation, "Uniform")) for formulation in FORMULATIONS}
    body = [table_row(MEASURE_LABELS[measure], *(format_level(values[formulation][measure], measure) for formulation in FORMULATIONS),
                      format_estimate(estimate_of_difference(values["F2"][measure], values["F3"][measure]), measure))
            for measure in MEASURES]
    return tabular("@{}lccc@{}", [table_row("Measure", "F2", "F3", "F2 $-$ F3")], body)


def wrong_input_table(study: Study, title: str, other_policy: Callable[[np.ndarray], dict[str, np.ndarray]], same_run: bool) -> str:
    """The 11 wrong inputs in three groups. Each cell compares F2 with the wrong input with ``other_policy`` on the
    contexts of that input: per run if both are the same run, otherwise as a difference of two configurations."""
    body = []
    for group, names in WRONG_INPUT_GROUPS.items():
        contexts = WRONG_INPUT_GROUP_CONTEXTS[group]
        if body:
            body.append(r"\addlinespace")
        body.append(group_heading(contexts_label(WRONG_INPUT_GROUP_TITLES[group], contexts), 5))
        other = other_policy(contexts)
        for name in names:
            wrong = measures(study.wrong_input[name], contexts)
            comparisons = [estimate(wrong[measure] - other[measure]) if same_run else estimate_of_difference(wrong[measure], other[measure]) for measure in MEASURES]
            body.append(table_row(WRONG_INPUTS[name].label, *(format_estimate(value, measure) for value, measure in zip(comparisons, MEASURES))))
    head = [table_row("", rf"\multicolumn{{4}}{{c}}{{{title}}}"), r"\cmidrule(l){2-5}", table_row("Wrong input", *measure_header())]
    return tabular("@{}lcccc@{}", head, body)


def table_sq1_2(study: Study) -> str:
    """SQ1.2: change of each measure when F2 gets a wrong input instead of the true input (same run)."""
    return wrong_input_table(study, "F2 with the wrong input minus F2",
                             lambda contexts: measures(input_evaluation(study, TRUE_INPUT), contexts), same_run=True)


def table_sq1_3(study: Study) -> str:
    """SQ1.3: F2 with a wrong input minus F3 on the same contexts."""
    return wrong_input_table(study, "F2 with the wrong input minus F3",
                             lambda contexts: measures(study.final[("F3", "Uniform")], contexts), same_run=False)


def curriculum_table(study: Study, formulation: str) -> str:
    """SQ2.1 or SQ2.2: the final policy of one formulation under the three training distributions, and each
    curriculum minus Uniform sampling."""
    values = {distribution: final_measures(study, (formulation, distribution)) for distribution in TRAINING_DISTRIBUTIONS}
    body = [table_row(MEASURE_LABELS[measure], *(format_level(values[distribution][measure], measure) for distribution in TRAINING_DISTRIBUTIONS),
                      *(format_estimate(estimate_of_difference(values[curriculum][measure], values["Uniform"][measure]), measure) for curriculum in CURRICULA))
            for measure in MEASURES]
    head = [table_row("Measure", *TRAINING_DISTRIBUTIONS, *(header(rf"{curriculum} $-$\\Uniform") for curriculum in CURRICULA))]
    return tabular("@{}lccccc@{}", head, body)


def table_sq2_1(study: Study) -> str:
    """SQ2.1: F2 under Uniform sampling, PLR and SCG."""
    return curriculum_table(study, "F2")


def table_sq2_2(study: Study) -> str:
    """SQ2.2: F3 under Uniform sampling, PLR and SCG."""
    return curriculum_table(study, "F3")


def table_sq2_3(study: Study) -> str:
    """SQ2.3: F2 minus F3 for the final policy under each training distribution (the Uniform column is that of sq1_1)."""
    values = {configuration: final_measures(study, configuration) for configuration in CONFIGURATIONS}
    body = [table_row(MEASURE_LABELS[measure], *(format_estimate(estimate_of_difference(values[("F2", distribution)][measure], values[("F3", distribution)][measure]), measure)
                                                 for distribution in TRAINING_DISTRIBUTIONS))
            for measure in MEASURES]
    head = [table_row("", r"\multicolumn{3}{c}{F2 $-$ F3}"), r"\cmidrule(l){2-4}", table_row("Measure", *TRAINING_DISTRIBUTIONS)]
    return tabular("@{}lccc@{}", head, body)


def table_sq2_4(study: Study) -> str:
    """SQ2.4: multiplier variation and its ratios to Uniform sampling; Spearman correlation of S and the excess violation."""
    variation = study.multiplier_variation

    def ratio_of(formulation: str, curriculum: str) -> Estimate:
        return estimate_of_ratio(variation[(formulation, curriculum)], variation[(formulation, "Uniform")])

    body = [table_row(formulation, *(format_level(variation[(formulation, distribution)], "S") for distribution in TRAINING_DISTRIBUTIONS),
                      *(format_estimate(ratio_of(formulation, curriculum), "ratio", signed=False) for curriculum in CURRICULA))
            for formulation in FORMULATIONS]
    ratio_of_ratios = [estimate_of_combination(lambda f3, f3_uniform, f2, f2_uniform: (f3 / f3_uniform) / (f2 / f2_uniform),
                                               variation[("F3", curriculum)], variation[("F3", "Uniform")], variation[("F2", curriculum)], variation[("F2", "Uniform")])
                       for curriculum in CURRICULA]
    body.append(table_row("F3 ratio / F2 ratio", "", "", "", *(format_estimate(value, "ratio", signed=False) for value in ratio_of_ratios)))
    body += [r"\midrule", group_heading("Spearman correlation of S and the excess violation during training (from round 156 on)", 6),
             table_row("", *TRAINING_DISTRIBUTIONS, header(r"All 36\\runs"), "")]
    for formulation in FORMULATIONS:
        pairs = {distribution: (variation[(formulation, distribution)], excess_after_warm_up(study, (formulation, distribution))) for distribution in TRAINING_DISTRIBUTIONS}
        pooled = [np.concatenate([pair[index] for pair in pairs.values()]) for index in (0, 1)]
        correlations = [estimate_of_spearman_correlation(*pairs[distribution]) for distribution in TRAINING_DISTRIBUTIONS] + [estimate_of_spearman_correlation(*pooled)]
        body.append(table_row(formulation, *(format_estimate(value, "correlation") for value in correlations), ""))
    head = [table_row("", r"\multicolumn{3}{c}{Multiplier variation S}", r"\multicolumn{2}{c}{Ratio to Uniform}"),
            r"\cmidrule(lr){2-4} \cmidrule(l){5-6}",
            table_row("", *TRAINING_DISTRIBUTIONS, *(f"{curriculum} / Uniform" for curriculum in CURRICULA))]
    return tabular("@{}lccccc@{}", head, body)


def kind_heading(kind: str, columns: int) -> str:
    return group_heading(contexts_label(kind_label(kind).capitalize(), HELD_OUT_KINDS[kind]), columns)


def kind_groups(rows_of_kind: Callable[[str], list[str]], columns: int) -> list[str]:
    """The body of a table with one group of rows per kind of held-out contexts."""
    body = []
    for kind in HELD_OUT_KINDS:
        if body:
            body.append(r"\addlinespace")
        body += [kind_heading(kind, columns), *rows_of_kind(kind)]
    return body


def formulation_table(study: Study, distribution: str) -> str:
    """SQ3.1: F2, F3 and their difference on each kind of held-out contexts under one training distribution."""
    def rows(kind: str) -> list[str]:
        values = {formulation: measures(study.final[(formulation, distribution)], HELD_OUT_KINDS[kind]) for formulation in FORMULATIONS}
        differences = [format_estimate(estimate_of_difference(values["F2"][measure], values["F3"][measure]), measure) for measure in MEASURES]
        return [*(table_row(formulation, *(format_level(values[formulation][measure], measure) for measure in MEASURES)) for formulation in FORMULATIONS),
                table_row("F2 $-$ F3", *differences)]
    return tabular("@{}lcccc@{}", [table_row("Policy", *measure_header())], kind_groups(rows, len(MEASURES) + 1))


def table_sq3_1_uniform(study: Study) -> str:
    return formulation_table(study, "Uniform")


def table_sq3_1_plr(study: Study) -> str:
    return formulation_table(study, "PLR")


def table_sq3_1_scg(study: Study) -> str:
    return formulation_table(study, "SCG")


def table_sq3_1_reference(study: Study) -> str:
    """SQ3.1: on each kind of held-out contexts, the reference policy of each formulation and the formulation under
    Uniform sampling minus its reference policy."""
    def rows(kind: str) -> list[str]:
        lines = []
        for formulation in FORMULATIONS:
            reference = measures(study.reference[formulation], HELD_OUT_KINDS[kind])
            policy = measures(study.final[(formulation, "Uniform")], HELD_OUT_KINDS[kind])
            lines.append(table_row(f"{formulation} reference", *(format_level(reference[measure], measure) for measure in MEASURES)))
            lines.append(table_row(f"{formulation} $-$ {formulation} reference",
                                   *(format_estimate(estimate_of_difference(policy[measure], reference[measure]), measure) for measure in MEASURES)))
        return lines
    return tabular("@{}lcccc@{}", [table_row("Policy", *measure_header())], kind_groups(rows, len(MEASURES) + 1))


def table_sq3_2(study: Study) -> str:
    """SQ3.2: each curriculum minus Uniform sampling on each kind of held-out contexts, for F2 and for F3."""
    def rows(kind: str) -> list[str]:
        return [table_row(f"{formulation}: {curriculum} $-$ Uniform",
                          *(format_estimate(curriculum_difference(study, formulation, curriculum, kind, measure), measure) for measure in MEASURES))
                for formulation in FORMULATIONS for curriculum in CURRICULA]
    return tabular("@{}lcccc@{}", [table_row("Difference", *measure_header())], kind_groups(rows, len(MEASURES) + 1))


def table_sq3_3(study: Study) -> str:
    """SQ3.3: the change of F2 - F3 when a curriculum replaces Uniform sampling, on each kind of held-out contexts."""
    def rows(kind: str) -> list[str]:
        return [table_row(curriculum, *(format_estimate(change_of_formulation_difference(study, curriculum, kind, measure), measure) for measure in MEASURES))
                for curriculum in CURRICULA]
    head = [table_row("", r"\multicolumn{4}{c}{(F2 $-$ F3 under the curriculum) $-$ (F2 $-$ F3 under Uniform)}"), r"\cmidrule(l){2-5}",
            table_row("Curriculum", *measure_header())]
    return tabular("@{}lcccc@{}", head, kind_groups(rows, len(MEASURES) + 1))


def spread_heading(spread: float, columns: int) -> str:
    text = "Constant drag" if spread == 0.0 else rf"Random walk of the drag, $\sigma = {spread:.2f}$"
    return group_heading(text, columns)


def table_rq4(study: Study) -> str:
    """RQ4: the change of each measure against the constant drag (per run), for F2 and F3, and F2 minus F3 of the changes."""
    values = {formulation: varying_drag_measures(study, formulation) for formulation in FORMULATIONS}
    body = []
    for index, spread in enumerate(DRAG_SPREADS):
        if spread == 0.0:
            continue
        if body:
            body.append(r"\addlinespace")
        body.append(spread_heading(spread, len(MEASURES) + 1))
        change = {formulation: {measure: values[formulation][measure][:, index] - values[formulation][measure][:, 0] for measure in MEASURES} for formulation in FORMULATIONS}
        body += [table_row(formulation, *(format_estimate(estimate(change[formulation][measure]), measure) for measure in MEASURES)) for formulation in FORMULATIONS]
        body.append(table_row("F2 $-$ F3", *(format_estimate(estimate_of_difference(change["F2"][measure], change["F3"][measure]), measure) for measure in MEASURES)))
    head = [table_row("", r"\multicolumn{4}{c}{Change against the constant drag}"), r"\cmidrule(l){2-5}", table_row("Policy", *measure_header())]
    return tabular("@{}lcccc@{}", head, body)


TABLES: dict[str, Callable[[Study], str]] = {
    "sq1_1": table_sq1_1, "sq1_2": table_sq1_2, "sq1_3": table_sq1_3,
    "sq2_1": table_sq2_1, "sq2_2": table_sq2_2, "sq2_3": table_sq2_3, "sq2_4": table_sq2_4,
    "sq3_1_uniform": table_sq3_1_uniform, "sq3_1_plr": table_sq3_1_plr, "sq3_1_scg": table_sq3_1_scg,
    "sq3_1_reference": table_sq3_1_reference,
    "sq3_2": table_sq3_2, "sq3_3": table_sq3_3,
    "rq4": table_rq4,
}


def main(figure_folder: str = "figures/planned", table_folder: str = "tables/planned") -> None:
    apply_style()
    study = synthetic_study()
    figures, tables = pathlib.Path(figure_folder), pathlib.Path(table_folder)
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        figure = draw(study)
        if name != "context_space":
            mark_as_mock_up(figure)
        figure.savefig(figures / f"{name}.pdf")
        plt.close(figure)
    for name, write in TABLES.items():
        (tables / f"{name}.tex").write_text(write(study))
    print(f"figures written to {figures}, tables written to {tables}")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    main(*sys.argv[1:3])
