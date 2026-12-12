"""Draw every mock figure of the thesis's research questions: ``python -m scripts.analysis.research_question_figures``."""
from __future__ import annotations

from scripts.analysis.research_question_figures import (
    figure_context_space,
    figure_rq1_contexts,
    figure_rq1_cost_distribution,
    figure_rq1_search,
    figure_rq1_tradeoff,
    figure_rq1_within_contexts,
    figure_rq1_told_context,
    figure_rq2_curricula,
    figure_rq3_stability,
    figure_rq4_kinds,
    figure_rq4_maps,
    figure_training_strip,
    style,
)
from scripts.analysis.research_question_figures.context_space import build_context_grid
from scripts.analysis.research_question_figures.synthetic_runs import Curriculum, simulate_all_runs, simulate_reference_runs, simulate_search


def main() -> None:
    style.apply_style()
    grid = build_context_grid()
    runs = simulate_all_runs(grid)
    figure_context_space.draw(grid)
    figure_rq1_contexts.draw(grid, runs)
    figure_rq1_cost_distribution.draw(grid, runs)
    figure_rq1_tradeoff.draw(grid, runs)
    figure_rq1_within_contexts.draw(grid, runs)
    figure_rq1_told_context.draw(grid, runs)
    figure_rq1_search.draw(grid, simulate_search(grid))
    figure_rq2_curricula.draw(grid, runs)
    figure_rq3_stability.draw(grid, runs)
    figure_rq4_maps.draw(grid, runs)
    figure_rq4_kinds.draw(grid, runs, simulate_reference_runs(grid))
    for curriculum in Curriculum:
        figure_training_strip.draw(grid, runs, curriculum)
    print(f"figures written to {style.FIGURES}")


if __name__ == "__main__":
    main()
