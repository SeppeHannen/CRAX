# Thesis

Master's thesis of Seppe (Giuseppe) Hannen, TU/e: "Analysis of multi-task constrained reinforcement learning
formulations under curricula and distribution shift". It compares F2 (context-conditioned policy, per-context
constraint) with F3 (context-blind policy, per-context constraint) on CRAX Safe Goal Point.

The Introduction and the Empirical analysis (Chapter 5) are the author's own and are guiding: they are the source of
truth for the research questions, the experimental design and the vocabulary of the project. The other chapters, the
appendices and the notes were written by an AI model and have not had the author's detailed review, so they are less
certain.

## Status (21 December 2026)

- Chapter 1 (Introduction) and Chapter 5 (Empirical analysis): owned by the author.
- Chapters 2 to 4 and Appendices A to C: written by an AI model and checked by independent AI review, not yet
  reviewed in detail by the author.
- **No experiment of this design has been run.** The tables and figures of Sections 5.7 to 5.10 are mock-ups from
  invented data.
- Not written: results, conclusions, abstract, preface.

## Files

| Path | Content |
|---|---|
| `thesis.tex` | Main file: packages, notation macros, order of the chapters |
| `thesis.pdf` | The built thesis |
| `chapters/` | Abstract, preface, Chapters 1 to 7 |
| `appendices/proofs.tex`, `implementation.tex`, `protocol.tex` | Appendices A to C |
| `appendices/review_notes.tex` | Notes for the author: open decisions, what the code still needs, what was verified. Printed at the end of the PDF; not part of the thesis |
| `references.bib` | 129 entries, each checked against a primary source |
| `figure_scripts/planned_results.py` | Writes every mock table and figure of Chapter 5 from synthetic data. The code is the package `study/` at the root of the repository; the script runs it |
| `figures/planned/`, `tables/planned/` | Its output: 15 figures and 14 tables |
| `figures/` | The TU/e logo and the picture of the environment |
| `notes/DESIGN.md` | Condensed index of the design, the settled decisions and the open points |
| `notes/facts_implementation.md` | Facts read from the code (commit `3786d1f`), with file and line |
| `notes/literature/` | Notes taken while reading the sources |
| `AGENTS.md` | Instructions for coding agents that work in this folder |

## Building

`latexmk -pdf thesis.tex`, or on Overleaf with `thesis.tex` as the main file. By hand: `pdflatex`, `bibtex`, and
then `pdflatex` four times, because the page references in the bibliography settle late. The font package
`mathdesign` is needed (Debian and Ubuntu: `texlive-fonts-extra`).

## Mock tables and figures

```
python figure_scripts/planned_results.py figures/planned tables/planned
```

This needs numpy and matplotlib (from this folder: `../.venv/bin/python`). The context space, the measures, the
statistics and every table and figure are the package `study/` at the root of the repository. All numbers come from
`study.synthetic.synthetic_study`. The real tables and figures come from a loader that returns the same `Study`
structure from the evaluation data and the training logs.

## Switches in `thesis.tex`

- `\reviewnotestrue` or `\reviewnotesfalse`: print or leave out the notes for the author.
- `\formulation`: how the names F0 to F3 are printed.
- `\TODO`: marks the open points in the text.
