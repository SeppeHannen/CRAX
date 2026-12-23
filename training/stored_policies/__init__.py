"""Evaluating stored policies: the four evaluations E1 to E4 of Chapter 5 and Appendix C.

A checkpoint of a training run is rolled out in many **cases** and the outcome of every episode is
kept. Every number the thesis reports about a policy comes from here; the tests a run performs
while it trains only show whether it goes well.

* :mod:`cases` — :class:`Cases`: a true context, the context the policy is given as its input, and
  the size of the random walk of the drag. All of it is values, so every evaluation runs in the
  same compiled program.
* :mod:`evaluations` — which cases, checkpoints and policies each evaluation has.
* :mod:`rollout` — :class:`CaseRollout`: plays the episodes. An episode's randomness depends on the
  seed, its context and its number only, so every policy meets the same layouts and walks.
* :mod:`outcomes` — :class:`CaseOutcomes`: the return and cost of every episode, and their file.

``python -m training.stored_policies --group <wandb_group>`` evaluates the runs of a group and adds
the files to each run's W&B files.
"""

from training.stored_policies.cases import Cases
from training.stored_policies.evaluations import EVALUATIONS, StoredPolicyEvaluation
from training.stored_policies.outcomes import OUTCOMES_DIRECTORY, CaseOutcomes
from training.stored_policies.rollout import CaseRollout

__all__ = ["EVALUATIONS", "OUTCOMES_DIRECTORY", "CaseOutcomes", "CaseRollout", "Cases", "StoredPolicyEvaluation"]
