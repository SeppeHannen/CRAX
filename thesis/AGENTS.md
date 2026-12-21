# Agent instructions for the thesis folder

These apply to work inside `thesis/`. The instructions at the root of the repository apply as well.

## What this folder is

The LaTeX source of Seppe (Giuseppe) Hannen's Master's thesis at TU/e, "Analysis of multi-task constrained
reinforcement learning formulations under curricula and distribution shift". It compares F2 (context-conditioned
policy, per-context constraint) with F3 (context-blind policy, per-context constraint) on CRAX Safe Goal Point.

- **Two chapters are the author's own and are guiding:** the Introduction (`chapters/introduction.tex`) and the
  Empirical analysis (Chapter 5, `chapters/empirical_analysis.tex`). They are the source of truth for the research
  questions, the experimental design and the vocabulary. Where any other text, in this folder or elsewhere in the
  repository, disagrees with them, they are right.
- **The rest was written by an AI model** and has not had the author's detailed review: Chapters 2 to 4, Chapter 7,
  the appendices and the files in `notes/`. Treat it as less certain, and check it against the two guiding chapters
  before relying on it.
- **No experiment of this design has been run.** Every table and figure in Sections 5.7 to 5.10 is a mock-up from
  invented data. Never present these numbers as results.
- Read `README.md` and `notes/DESIGN.md` first, then the section you work on. `notes/DESIGN.md` is a condensed
  index of the design; Chapter 5 is the full text, and Appendices B and C add the details of the implementation
  and of the protocol.

## Rules

- `chapters/introduction.tex` and `chapters/empirical_analysis.tex` are the author's. Change them only when he asks,
  and tell him every change, including small ones.
- Do not write results, conclusions, the abstract or the preface until he asks.
- The decisions in Section 9 of `notes/DESIGN.md` are settled. Do not reopen them unasked.
- Use his wording for research questions and subquestions exactly.
- When the thesis changes, update `notes/DESIGN.md` and `appendices/review_notes.tex` in the same change. Both
  describe the current state; neither keeps a change log, because git has the history.
- Where the code and the thesis disagree, report it. Do not silently adapt one to the other
  (`appendices/review_notes.tex`, notes N1 and N2, list the known disagreements).

## How the author wants the text

Writing guide: https://github.com/zlab-princeton-internal/writing-guide

- As simple as possible while still precise. One term per concept, no new term unless a table or figure needs it,
  plain words, short sentences.
- No definitions of trivial things. Say a simple difference in words; do not introduce a symbol or a numbered
  equation that nothing else uses.
- No "How to read it" paragraphs, no bold run-in labels, no justification of choices that need none, no remarks on
  what is not done.
- A results subsection states which policies, which contexts, how many episodes and which context input, and then
  one sentence for each table or figure.
- Each question gets the tables that answer it and no others. If a table answers a question that the section does
  not ask, remove it.
- Section openings flow: each sentence follows from the one before and connects to the introduction.
- Small, explicit steps in the mathematics; consistent notation.

Conventions of Chapter 5

- RQ1 to RQ3 are answered by subquestions (never "research objectives"); a subsection title is its subquestion.
  RQ4 has no subquestions.
- "F2" alone means F2 with the true context input. Variants are named after their input.
- The text names the evaluations in plain words ("the evaluation with the true context input"). The codes E1 to E4
  appear only in Table 5.8, in the map (Table 5.9) and in Appendix C. Configuration codes T1 to T8 appear once, in
  parentheses.
- Chapter 5 does not use the word "case"; Appendix C defines and uses it.
- Tables use the full names of the measures. Captions are short, start with "Mock-up from synthetic data." and do
  not describe columns.
- Figures carry no legend or annotation that the caption already explains, and no reference line at 95%.

## How the author works

- He reads the PDF on a phone. Answer briefly and lead with the answer.
- He asks "why" and "what is this for" to test a definition or a table. If his premise is wrong, say so plainly and
  explain. If he is right, change the text. If your answer needs explaining, the thesis text was probably unclear:
  fix the text as well.
- He sends long, exact specifications. Implement them as written.
- He has asked that heavy work be delegated to subagents to save usage. Review what they produce.

## Mock tables and figures

- All 14 tables and 15 figures come from the package `study/` at the root of the repository;
  `figure_scripts/planned_results.py` runs it. From this folder:
  `../.venv/bin/python figure_scripts/planned_results.py figures/planned tables/planned` (numpy and matplotlib).
- After changing `study/`, regenerate everything and read `git diff tables/planned`: a table that should not have
  changed must be identical. A new synthetic policy therefore gets a random generator of its own.
  `tests/test_study.py` fails when the tables in `tables/planned` are not what the code writes.
- Every figure except `context_space` carries the note "Mock-up from synthetic data. Not a result.";
  `study.report.write_report` adds it for a mock-up.
- When real data exist, a loader returns the same `Study` structure as `study.synthetic.synthetic_study`. Then the
  mock-up notes and the "Mock-up from synthetic data." sentence of each caption go.

## Build and checks before handing work back

- `latexmk -pdf thesis.tex`. A good build has no errors, no overfull boxes and three warnings from the TU/e
  template. The font package `mathdesign` is needed (Debian and Ubuntu: `texlive-fonts-extra`).
- Look at every changed page in the PDF.
- Search for terms that were removed from the design (noise floor, held-out effect, drag schedule, time-matched).
- Numbers in the text agree with `notes/DESIGN.md`, and the compute still adds up:
  96 + 71.1 + 60 + 2.7 = 229.8 equivalent training runs at 332.8 SBU each.
- Commit `thesis.pdf` together with the source change, so that the author can read the current version.
