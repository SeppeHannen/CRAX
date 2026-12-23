"""Which configurations respect the constraints, by the rule of Appendix C."""
from __future__ import annotations

from typing import Dict

import numpy as np

from study.configurations import TRAINING_CONFIGURATIONS
from study.context_space import HELD_OUT_KINDS, TRAINING_CONTEXTS
from study.data import Study
from study.measures import Measure, measures
from study.statistics import estimate, respects_constraints

CONTEXT_SETS: Dict[str, np.ndarray] = {"training contexts": TRAINING_CONTEXTS, **{kind.value: contexts for kind, contexts in HELD_OUT_KINDS.items()}}


def constraint_conclusions(study: Study, reference: float) -> str:
    """One line per configuration and set of contexts: the constraint satisfaction rate with its
    interval, and whether the configuration respects the constraints there. ``reference`` is that of
    the evaluation with the true input, which these rates come from."""
    lines = [f"The constraints are respected unless the interval of the satisfaction rate lies entirely below {reference:.1f}%."]
    for configuration in TRAINING_CONFIGURATIONS:
        for name, contexts in CONTEXT_SETS.items():
            rate = measures(study.final[configuration], contexts)[Measure.CONSTRAINT_SATISFACTION_RATE]
            interval = estimate(rate)
            verdict = "respected" if respects_constraints(rate, reference) else "not respected"
            lines.append(f"{configuration.code}  {name:30s}  {interval.value:5.1f}% [{interval.low:5.1f}, {interval.high:5.1f}]  {verdict}")
    return "\n".join(lines)
