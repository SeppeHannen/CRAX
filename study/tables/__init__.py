"""The tables of Chapter 5 and the table of Appendix C on the spread of the episode cost: each is the LaTeX source of a ``tabular``, written from a ``Study`` and named after the file
that the thesis includes."""
from __future__ import annotations

from typing import Callable

from study.data import Study
from study.tables.cost_spread import table_cost_spread
from study.tables.research_question_1 import table_sq1_1, table_sq1_2, table_sq1_3
from study.tables.research_question_2 import table_sq2_1, table_sq2_2, table_sq2_3, table_sq2_4
from study.tables.research_question_3 import table_sq3_1_plr, table_sq3_1_reference, table_sq3_1_scg, table_sq3_1_uniform, table_sq3_2, table_sq3_3
from study.tables.research_question_4 import table_rq4

TABLES: dict[str, Callable[[Study], str]] = {
    "sq1_1": table_sq1_1, "sq1_2": table_sq1_2, "sq1_3": table_sq1_3,
    "sq2_1": table_sq2_1, "sq2_2": table_sq2_2, "sq2_3": table_sq2_3, "sq2_4": table_sq2_4,
    "sq3_1_uniform": table_sq3_1_uniform, "sq3_1_plr": table_sq3_1_plr, "sq3_1_scg": table_sq3_1_scg,
    "sq3_1_reference": table_sq3_1_reference,
    "sq3_2": table_sq3_2, "sq3_3": table_sq3_3,
    "rq4": table_rq4,
    "cost_spread": table_cost_spread,
}
