"""The secondary tables of Appendix C: SQ1.2 and SQ1.3 repeated for the policies trained under a curriculum, and for the
context errors on the training contexts where every erroneous input was itself trained on.

They are not among the tables that the thesis includes, so they are kept apart from ``study.tables.TABLES``.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from study.configurations import TrainingDistribution
from study.data import Study
from study.tables.research_question_1 import ON_ALL_TRAINING_CONTEXTS, wrong_input_minus_f3, wrong_input_minus_true_input
from study.wrong_inputs import interior_contexts

ON_INTERIOR_CONTEXTS: dict[str, np.ndarray] = {group: interior_contexts(group) for group in ("drag", "count")}

SECONDARY_TABLES: dict[str, Callable[[Study], str]] = {
    "sq1_2_plr": lambda study: wrong_input_minus_true_input(study, TrainingDistribution.PLR, ON_ALL_TRAINING_CONTEXTS),
    "sq1_2_scg": lambda study: wrong_input_minus_true_input(study, TrainingDistribution.SCG, ON_ALL_TRAINING_CONTEXTS),
    "sq1_3_plr": lambda study: wrong_input_minus_f3(study, TrainingDistribution.PLR, ON_ALL_TRAINING_CONTEXTS),
    "sq1_3_scg": lambda study: wrong_input_minus_f3(study, TrainingDistribution.SCG, ON_ALL_TRAINING_CONTEXTS),
    "sq1_2_interior": lambda study: wrong_input_minus_true_input(study, TrainingDistribution.UNIFORM, ON_INTERIOR_CONTEXTS),
    "sq1_3_interior": lambda study: wrong_input_minus_f3(study, TrainingDistribution.UNIFORM, ON_INTERIOR_CONTEXTS),
}
