"""The table of Appendix C on the spread of the episode cost: the margin of the rule for a violated context grows with
it, so it shows whether the rule judges F2 and F3 alike."""
from __future__ import annotations

import numpy as np

from study.configurations import FORMULATIONS, TRAINING_DISTRIBUTIONS, Formulation, TrainingConfiguration, configuration_of, reference_policy
from study.context_space import HELD_OUT_KINDS, TRAINING_CONTEXTS
from study.data import Study
from study.quantities import cost_spread
from study.statistics import estimate_of_difference
from study.tables.layout import OtherQuantity, contexts_label, format_estimate, format_level, group_heading, header, table_row, tabular

# The sets of contexts of the table: the training contexts and each kind of held-out contexts.
CONTEXT_SETS: dict[str, np.ndarray] = {"Training contexts": TRAINING_CONTEXTS, **{kind.value.capitalize(): contexts for kind, contexts in HELD_OUT_KINDS.items()}}


def policies_of(formulation: Formulation) -> tuple[TrainingConfiguration, ...]:
    """The configurations of a formulation in the order of the columns: each training distribution, then the reference policy."""
    return (*(configuration_of(formulation, distribution) for distribution in TRAINING_DISTRIBUTIONS), reference_policy(formulation))


def table_cost_spread(study: Study) -> str:
    """The standard deviation of the episode cost, averaged over the contexts of each set: F2, F3 and their difference
    for the final policy of each training distribution and for the reference policies."""
    body: list[str] = []
    for name, contexts in CONTEXT_SETS.items():
        if body:
            body.append(r"\addlinespace")
        body.append(group_heading(contexts_label(name, contexts), 5))
        spread = {formulation: [cost_spread(study.final[configuration], contexts) for configuration in policies_of(formulation)] for formulation in FORMULATIONS}
        body += [table_row(formulation.value, *(format_level(per_run, OtherQuantity.COST_SPREAD) for per_run in spread[formulation])) for formulation in FORMULATIONS]
        body.append(table_row("F2 $-$ F3", *(format_estimate(estimate_of_difference(f2, f3), OtherQuantity.COST_SPREAD)
                                             for f2, f3 in zip(spread[Formulation.F2], spread[Formulation.F3]))))
    head = [table_row("Policy", *(distribution.value for distribution in TRAINING_DISTRIBUTIONS), header(r"Reference\\policy"))]
    return tabular("@{}lcccc@{}", head, body)
