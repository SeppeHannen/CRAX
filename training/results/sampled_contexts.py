"""What a run trained on near its end, next to how its final policy does there."""
from __future__ import annotations

from typing import Tuple

import numpy as np

from training.results.runs import TrainedRun
from training.stored_policies.outcomes import CaseOutcomes

ROUNDS_OF_AN_EPISODE = 13  # an episode of 1000 steps spans 12.5 rounds of 80 steps
MATCHING_TOLERANCE = 1e-5  # contexts are compared as decimals; neighbouring ones differ by at least 0.05


def share_of_time_steps(run: TrainedRun, rounds: int = ROUNDS_OF_AN_EPISODE) -> np.ndarray:
    """``[K]``: the share of the training time steps of the last ``rounds`` that every cell got."""
    steps = run.training_log.transitions[-rounds:].sum(axis=0)
    return steps / steps.sum()


def measured_by_cell(run: TrainedRun, outcomes: CaseOutcomes) -> Tuple[np.ndarray, np.ndarray]:
    """``[K]`` each: the mean return and the mean cost of ``outcomes`` in every cell of the run's
    training log. The two list the same contexts in different orders, so they are matched by context."""
    same_context = np.isclose(run.training_log.cell_contexts[:, None], outcomes.cases.contexts[None], atol=MATCHING_TOLERANCE).all(axis=-1)
    if not (same_context.sum(axis=1) == 1).all():
        raise ValueError(f"run {run.name}: not every cell of the training log was evaluated exactly once")
    row = same_context.argmax(axis=1)
    return outcomes.mean_return[row], outcomes.mean_cost[row]
