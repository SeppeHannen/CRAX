"""The ``Study`` of Chapter 5 from the runs of T1 to T8.

Nothing is looked up by position: a value goes to the cell, wrong input or walk its case is labelled
with. A configuration, evaluation or case that is missing raises, so a table is never computed over
fewer contexts or runs than its caption says.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from study.changing_drag import CHANGING_DRAG_CONTEXTS, RANDOM_WALK_SIZES
from study.configurations import (
    CONFIGURATIONS_ON_TRAINING_CONTEXTS, FORMULATIONS, TRAINING_CONFIGURATIONS, Formulation, TrainingConfiguration, TrainingDistribution, configuration_of,
)
from study.context_space import ALL_CELLS, EVALUATION_DRAG, EVALUATION_HAZARD_COUNT, TRAINING_CONTEXTS
from study.data import Evaluation, Study
from study.measures import EPISODES_PER_CHECKPOINT
from study.wrong_inputs import TRUE_INPUT, WRONG_INPUTS
from training.results.runs import TrainedRun
from training.stored_policies.cases import DIMENSION_NAMES
from training.stored_policies.evaluations import EVALUATIONS
from training.stored_policies.outcomes import CaseOutcomes

ROUNDS = 780
WARM_UP_ROUNDS = 156  # k_0: the rounds before the multiplier variation is measured
MATCHING_TOLERANCE = 1e-4  # contexts are compared as decimals; neighbouring ones differ by at least 0.05


def collect_study(runs: Sequence[TrainedRun], runs_per_configuration: int) -> Study:
    """All results, from ``runs_per_configuration`` runs of each of the eight configurations: 12
    for the thesis, one for a trial."""
    of = _runs_by_configuration(runs, runs_per_configuration)
    rounds_evaluated = (*EVALUATIONS["checkpoints"].rounds, ROUNDS)
    steps_per_round = {run.environment_steps_per_round for run in runs}
    if len(steps_per_round) != 1:
        raise ValueError(f"the runs have rounds of different sizes: {steps_per_round}")
    _require_shared_randomness(runs)
    uniform = {formulation: of[configuration_of(formulation, TrainingDistribution.UNIFORM)] for formulation in FORMULATIONS}
    return Study(
        final={configuration: _over_runs([outcomes_on_cells(only_evaluation(run, "true_input"), ALL_CELLS) for run in of[configuration]]) for configuration in TRAINING_CONFIGURATIONS},
        wrong_input={
            distribution: {
                name: _over_runs([outcomes_on_cells(only_evaluation(run, "wrong_input"), TRAINING_CONTEXTS, condition=name) for run in of[configuration_of(Formulation.F2, distribution)]])
                for name in WRONG_INPUTS
            }
            for distribution in TrainingDistribution
        },
        curve_steps=np.asarray(rounds_evaluated) * steps_per_round.pop() / 1e6,
        curves={configuration: _over_runs([_curve(run, rounds_evaluated) for run in of[configuration]]) for configuration in CONFIGURATIONS_ON_TRAINING_CONTEXTS},
        multiplier_variation={configuration: np.asarray([multiplier_variation(run) for run in of[configuration]]) for configuration in CONFIGURATIONS_ON_TRAINING_CONTEXTS},
        changing_drag={formulation: _over_runs([_on_walks(only_evaluation(run, "changing_drag")) for run in uniform[formulation]]) for formulation in FORMULATIONS},
    )


def multiplier_variation(run: TrainedRun) -> float:
    """S(λ): the mean absolute change of the multiplier from one round to the next after the
    warm-up, over the training contexts (Chapter 5, Equation "multiplier variation")."""
    multipliers = run.training_log.multipliers  # row i is the multiplier after round i + 1
    if multipliers.shape != (ROUNDS, int(TRAINING_CONTEXTS.sum())):
        raise ValueError(f"run {run.name}: the training log has multipliers of shape {multipliers.shape}, expected {ROUNDS} rounds of {TRAINING_CONTEXTS.sum()} contexts")
    return float(np.abs(np.diff(multipliers[WARM_UP_ROUNDS - 1:], axis=0)).mean())


def _runs_by_configuration(runs: Sequence[TrainedRun], expected: int) -> Dict[TrainingConfiguration, List[TrainedRun]]:
    """The runs of each configuration by seed; every configuration must have ``expected`` of them."""
    by_configuration = {
        configuration: sorted((run for run in runs if run.configuration == configuration), key=lambda run: run.seed) for configuration in TRAINING_CONFIGURATIONS
    }
    wrong = {
        configuration.code: [run.seed for run in own] for configuration, own in by_configuration.items() if len({run.seed for run in own}) != expected or len(own) != expected
    }
    if wrong:
        raise ValueError(f"every configuration needs {expected} runs with different seeds; these have (seeds): {wrong}")
    return by_configuration


def _require_shared_randomness(runs: Sequence[TrainedRun]) -> None:
    """Every policy is evaluated on the same layouts, so with the same evaluation seed."""
    seeds = {outcomes.seed for run in runs for outcomes in run.outcomes}
    if len(seeds) != 1:
        raise ValueError(f"the evaluations used different seeds {sorted(seeds)}; policies are compared on the same layouts")


def only_evaluation(run: TrainedRun, evaluation: str) -> CaseOutcomes:
    found = run.of_evaluation(evaluation)
    if len(found) != 1 or found[0].environment_steps != ROUNDS * run.environment_steps_per_round:
        raise ValueError(f"run {run.name}: expected one evaluation {evaluation!r} of the checkpoint of round {ROUNDS}, found steps {[o.environment_steps for o in found]}")
    if found[0].episodes != EVALUATIONS[evaluation].episodes:
        raise ValueError(f"run {run.name}: {evaluation!r} has {found[0].episodes} episodes per case, expected {EVALUATIONS[evaluation].episodes}")
    return found[0]


def _curve(run: TrainedRun, rounds_evaluated: Sequence[int]) -> Evaluation:
    """[checkpoint, band, count] on the training contexts; the last checkpoint is the first
    episodes of the evaluation with the true input."""
    earlier = run.of_evaluation("checkpoints")
    found = [outcomes.environment_steps // run.environment_steps_per_round for outcomes in earlier]
    if found != list(rounds_evaluated[:-1]):
        raise ValueError(f"run {run.name}: evaluated checkpoints of rounds {found}, expected {list(rounds_evaluated[:-1])}")
    checkpoints = [*earlier, only_evaluation(run, "true_input")]
    return _stacked([outcomes_on_cells(outcomes, TRAINING_CONTEXTS, episodes=EPISODES_PER_CHECKPOINT) for outcomes in checkpoints])


def outcomes_on_cells(outcomes: CaseOutcomes, cells: np.ndarray, condition: str = TRUE_INPUT, episodes: Optional[int] = None) -> Evaluation:
    """[band, count] for the selected cells, NaN elsewhere: the outcomes under ``condition``,
    of the first ``episodes`` episodes of each case or of all."""
    rows = np.flatnonzero(outcomes.cases.conditions == condition)
    row_of_cell = _row_of_each(np.stack([EVALUATION_HAZARD_COUNT[cells], EVALUATION_DRAG[cells]], axis=1), outcomes, rows)
    result = {}
    for name, per_case in _per_case(outcomes, episodes).items():
        values = np.full(cells.shape, np.nan)
        values[cells] = per_case[row_of_cell]
        result[name] = values
    return Evaluation(**result)


def _on_walks(outcomes: CaseOutcomes) -> Evaluation:
    """[size of the walk, context] of the evaluation with changing drag."""
    contexts = np.asarray([(context.hazard_count, context.starting_drag) for context in CHANGING_DRAG_CONTEXTS], dtype=np.float64)
    per_case = _per_case(outcomes, None)
    rows = np.stack([
        _row_of_each(contexts, outcomes, np.flatnonzero(np.isclose(outcomes.cases.walk_sizes, size))) for size in RANDOM_WALK_SIZES
    ])
    return Evaluation(**{name: values[rows] for name, values in per_case.items()})


def _row_of_each(contexts: np.ndarray, outcomes: CaseOutcomes, rows: np.ndarray) -> np.ndarray:
    """For each of ``contexts`` ``[N, (hazard count, drag)]`` the one of ``rows`` whose case has it as its true context."""
    assert DIMENSION_NAMES == ("hazard_count", "drag")
    matches = np.all(np.isclose(contexts[:, None], outcomes.cases.contexts[rows][None], rtol=0.0, atol=MATCHING_TOLERANCE), axis=-1)
    if not (matches.sum(axis=1) == 1).all():
        missing = contexts[matches.sum(axis=1) != 1]
        raise ValueError(f"{outcomes.evaluation!r} at step {outcomes.environment_steps}: contexts not evaluated exactly once: {missing[:5].tolist()} ({len(missing)} in all)")
    return rows[matches.argmax(axis=1)]


def _per_case(outcomes: CaseOutcomes, episodes: Optional[int]) -> Dict[str, np.ndarray]:
    costs, returns = outcomes.episode_costs[:, :episodes], outcomes.episode_returns[:, :episodes]
    if episodes is not None and costs.shape[1] != episodes:
        raise ValueError(f"{outcomes.evaluation!r} has {costs.shape[1]} episodes per case, fewer than {episodes}")
    return {"cost": costs.mean(axis=1), "cost_spread": costs.std(axis=1, ddof=1), "episode_return": returns.mean(axis=1)}


def _stacked(evaluations: Sequence[Evaluation]) -> Evaluation:
    return Evaluation(**{name: np.stack([getattr(evaluation, name) for evaluation in evaluations]) for name in ("cost", "cost_spread", "episode_return")})


_over_runs = _stacked  # the leading axis is then the run
