# Thesis

LaTeX source of Seppe (Giuseppe) Hannen's TU/e Master's thesis, "Analysis of multi-task constrained reinforcement learning formulations under curricula and distribution shift". On CRAX (Constrained RL Accelerated with JAX) Safe Goal Point, it compares **F2** (context-conditioned policy, per-context constraint) with **F3** (context-blind policy, per-context constraint).

- **Source of truth:** Chapter 1 (Introduction) and Chapter 5 (Empirical analysis) are Seppe's own text. They define the research questions, experimental design, and vocabulary for the whole project. Where any other file disagrees with them, they are right.
- **Agent rules for this folder:** [`AGENTS.md`](AGENTS.md) (plus the repository-wide rules in [`../AGENTS.md`](../AGENTS.md)).
- **Step-by-step plan to finish:** [`../docs/PLAN.md`](../docs/PLAN.md).

## Building

Requires the `mathdesign` font package (on Debian and Ubuntu: `texlive-fonts-extra`).

- **Recommended:** run `latexmk -pdf thesis.tex` (or build on Overleaf with `thesis.tex` as the main file).
- **Manual build:** run `pdflatex`, then `bibtex`, then `pdflatex` four times (bibliography page references take four passes to settle).

## Mock tables and figures

Regenerate all 15 figures and 17 tables from synthetic data (requires NumPy and Matplotlib), from this folder:

```bash
../.venv/bin/python figure_scripts/planned_results.py figures/planned tables/planned
```

How it works:
- The context space, measures, statistics, and all table/figure generators live in the `study/` package at the repository root. `figure_scripts/planned_results.py` invokes it.
- All mock numbers come from `study.synthetic.synthetic_study`.
- Once real experiments run, a loader will build the same `Study` structure from evaluation data and training logs.

## Switches in `thesis.tex`

- `\reviewnotestrue` / `\reviewnotesfalse` — include or omit `appendices/review_notes.tex` in the PDF.
- `\formulation` — controls how formulation names F0 to F3 are formatted.
- `\TODO` — marks open items in the text.

## Status (21 December 2026)

- **Author-owned:** Chapter 1 (Introduction) and Chapter 5 (Empirical analysis).
- **AI-drafted (less certain):** Chapters 2 to 4, Chapter 7 (Future work, to be revised after the results), Appendices A to D, and `notes/`. These were written by an AI model and checked by independent AI review, but have not yet had the author's detailed review. Appendix D (literature mapping, added on 25 December 2026) has not had the independent AI review either.
- **No experiment of this design has been run.** All tables and figures in Sections 5.7 to 5.10 are mock-ups generated from invented data.
- **Not yet written:** results, conclusions, abstract, and preface.

## Files

| Path | Content |
|---|---|
| `thesis.tex` | Main LaTeX file: packages, notation macros, and chapter order |
| `thesis.pdf` | Compiled PDF of the thesis |
| `chapters/` | Abstract, preface, and Chapters 1 to 7 |
| `appendices/proofs.tex`, `implementation.tex`, `protocol.tex`, `literature_mapping.tex` | Appendices A, B, C, and D |
| `appendices/review_notes.tex` | Author notes: open decisions, what the code still needs, and what was verified. Printed at the end of the PDF; not part of the thesis |
| `references.bib` | 129 bibliography entries, each verified against a primary source |
| `figure_scripts/planned_results.py` | Entry point that runs `study/` to generate every mock table and figure in Chapter 5 |
| `figures/planned/`, `tables/planned/` | Generated mock-ups: 15 figures and 17 tables. `cost_spread` is the table of Appendix C. The two `advice_*` tables are for the Conclusions and are not included in a chapter yet |
| `figures/` | TU/e logo and environment diagram |
| `notes/DESIGN.md` | Condensed index of the experimental design, settled decisions, and open points |
| `notes/ownership.md` | Phase R workflow and section-level tracker for Seppe's full rewrite/ownership pass |
| `notes/facts_implementation.md` | Code facts read from commit `3786d1f`, with file paths and line numbers. Out of date: the code has changed since |
| `notes/literature/` | Reading notes on source papers, and the workbook and handover of the literature mapping behind Appendix D |
| `AGENTS.md` | Instructions for coding agents working in `thesis/` |
