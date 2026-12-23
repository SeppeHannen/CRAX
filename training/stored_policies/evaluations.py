"""The evaluations of stored policies (Chapter 5, Table "The four evaluations"; Appendix C)."""
from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Sequence, Tuple

from study.context_space import ALL_CELLS, TRAINING_CONTEXTS
from study.measures import EPISODES_PER_CHECKPOINT, EPISODES_PER_CONTEXT
from training.stored_policies.cases import Cases, changing_drag_cases, true_input_cases, wrong_input_cases

EPISODES_PER_CONTEXT_IN_TUNING = 128


RunConfig = Mapping[str, Any]
"""A run's W&B config; read here: ``policy_context``, ``training_distribution``, ``reference``,
``num_rounds`` and ``environment_steps_per_round``."""


@dataclasses.dataclass(frozen=True)
class StoredPolicyEvaluation:
    """One evaluation: which cases, how many episodes in each, of which checkpoints of which runs."""

    name: str
    cases: Callable[[], Cases]
    episodes: int
    covers: Callable[[RunConfig], bool]
    seed: int = 0  # of the layouts, walks and actions: shared by all policies, and by the evaluations that are compared with each other
    rounds: Optional[Tuple[int, ...]] = None  # the training rounds whose checkpoints are evaluated; None is the final one


def _is_conditioned(run: RunConfig) -> bool:
    return run["policy_context"] == "told"


EVALUATIONS: Dict[str, StoredPolicyEvaluation] = {
    evaluation.name: evaluation
    for evaluation in (
        # E1: every final policy in all 420 evaluation contexts
        StoredPolicyEvaluation("true_input", lambda: true_input_cases(ALL_CELLS), EPISODES_PER_CONTEXT, covers=lambda run: True),
        # E2: the nine earlier checkpoints of T1 to T6; the first 64 episodes of E1 complete the curves
        StoredPolicyEvaluation(
            "checkpoints", lambda: true_input_cases(TRAINING_CONTEXTS), EPISODES_PER_CHECKPOINT,
            covers=lambda run: not run["reference"], rounds=tuple(range(78, 703, 78)),
        ),
        # E3: the context-conditioned final policies T1, T3 and T5
        StoredPolicyEvaluation(
            "wrong_input", lambda: wrong_input_cases(TRAINING_CONTEXTS), EPISODES_PER_CONTEXT,
            covers=lambda run: _is_conditioned(run) and not run["reference"],
        ),
        # E4: the final policies T1 and T2
        StoredPolicyEvaluation(
            "changing_drag", changing_drag_cases, EPISODES_PER_CONTEXT,
            covers=lambda run: run["training_distribution"] == "uniform" and not run["reference"],
        ),
        # The final policy of a tuning run, on other layouts than the results
        StoredPolicyEvaluation(
            "tuning", lambda: true_input_cases(TRAINING_CONTEXTS), EPISODES_PER_CONTEXT_IN_TUNING, covers=lambda run: not run["reference"], seed=1,
        ),
    )
}
RESULT_EVALUATIONS: Tuple[str, ...] = ("true_input", "checkpoints", "wrong_input", "changing_drag")  # E1 to E4


def evaluations_of(run: RunConfig, evaluations: Sequence[StoredPolicyEvaluation]) -> Iterator[Tuple[StoredPolicyEvaluation, int]]:
    """Those of ``evaluations`` that a run gets, each with the environment steps of every checkpoint it is made of."""
    for evaluation in evaluations:
        if evaluation.covers(run):
            for training_round in evaluation.rounds or (run["num_rounds"],):
                yield evaluation, training_round * run["environment_steps_per_round"]
