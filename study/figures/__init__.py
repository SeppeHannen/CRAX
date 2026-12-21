"""The figures of Chapter 5: each is drawn from a ``Study`` and named after the file that the thesis includes."""
from __future__ import annotations

from typing import Callable

from matplotlib.figure import Figure

from study.data import Study
from study.figures.context_space import draw_context_space
from study.figures.research_question_1 import (draw_rq1_context_input, draw_rq1_fixed_input_maps, draw_rq1_measures, draw_rq1_scatter_fixed_inputs,
                                               draw_rq1_scatter_formulations, draw_rq1_training_contexts)
from study.figures.research_question_2 import draw_rq2_measures, draw_rq2_multipliers, draw_rq2_training_f2, draw_rq2_training_f3
from study.figures.research_question_3 import draw_rq3_curricula, draw_rq3_generalization, draw_rq3_interaction
from study.figures.research_question_4 import draw_rq4_changing_drag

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
# The figures that show the design and no data of the study. They are the same whatever the study, so they are never a mock-up.
FIGURES_OF_THE_DESIGN: frozenset[str] = frozenset({"context_space"})
