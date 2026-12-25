# Agent instructions for the thesis folder

These rules apply to all work inside `thesis/`. Repository-wide rules in [`../AGENTS.md`](../AGENTS.md) also apply. For thesis overview, build setup, and file descriptions, see [`README.md`](README.md).

## Rules

- **Read first:** Before editing, read [`README.md`](README.md) and [`notes/DESIGN.md`](notes/DESIGN.md), then read the specific section you will edit. (`notes/DESIGN.md` is the condensed index; Chapter 5 is the full text; Appendices B and C give implementation and protocol details.)
- **Protect author-owned chapters:** `chapters/introduction.tex` (Chapter 1) and `chapters/empirical_analysis.tex` (Chapter 5) belong to the author and are the source of truth for research questions, experimental design, and vocabulary. Change them only when the author asks, and report every edit, even small ones.
- **Check AI-drafted text against the guiding chapters:** Chapters 2 to 4, Chapter 7, the appendices, and `notes/` were written by an AI model and have not had the author's detailed review. Treat them as less certain, and check them against Chapters 1 and 5 before relying on them.
- **Never present mock-ups as results:** No experiment of this design has been run. Every table and figure in Sections 5.7 to 5.10 uses invented data.
- **Do not draft unwritten sections unasked:** Do not write results, conclusions, the abstract, or the preface until the author asks.
- **Respect settled decisions:** Do not reopen the settled decisions in Section 9 of `notes/DESIGN.md` unless asked.
- **Keep exact question wording:** Use the author's exact wording for every research question (**RQ**) and subquestion (**SQ**).
- **Keep index docs in sync:** Whenever the thesis changes, update `notes/DESIGN.md` and `appendices/review_notes.tex` in the same change. Both describe the current state only; neither keeps a change log (git tracks history).
- **Report code–thesis disagreements:** Never silently adapt the code or the thesis to match the other. Report the disagreement instead. Known disagreements are listed in `../docs/PLAN.md`, *Corrections*.

## How the author wants the text

Follow the writing guide: https://github.com/zlab-princeton-internal/writing-guide

### General style

- Be as simple as possible while staying precise. Use plain words, short sentences, and one term per concept. Introduce a new term only if a table or figure needs it.
- Do not define trivial things. Express simple differences in words instead of adding a symbol or numbered equation that nothing else uses.
- Avoid "How to read it" paragraphs, bold run-in labels, justifications for obvious choices, and remarks about what was not done.
- Format every results subsection consistently: state which policies, which contexts, how many episodes, and which context input are used, followed by one sentence per table or figure.
- Give each question only the tables that answer it. Remove any table that answers a question the section does not ask.
- Make section openings flow: each sentence should follow from the previous one and connect back to the introduction.
- Write mathematics in small, explicit steps with consistent notation.

### Conventions of Chapter 5

- Answer RQ1 to RQ3 with subquestions (never "research objectives"). Each subsection title is its subquestion. RQ4 has no subquestions.
- "F2" alone always means **F2** (context-conditioned policy, per-context constraint) with the true context input. Name variants after their input.
- Name evaluations in plain words in prose (for example, "the evaluation with the true context input"). Use codes E1 to E4 only in Table 5.8, the map (Table 5.9), and Appendix C. Use training configuration codes T1 to T8 once, in parentheses.
- Do not use the word "case" in Chapter 5. Appendix C defines and uses it.
- Use full measure names in tables. Keep captions short, begin each with `"Mock-up from synthetic data."`, and do not describe table columns in captions.
- Omit legends or annotations already explained in the figure caption, and do not add a 95% reference line.

## Build and checks before handing work back

1. **Build the PDF:** Run `latexmk -pdf thesis.tex` (see [`README.md`](README.md), *Building*, for the required `mathdesign` font package). A clean build has no errors, no overfull boxes, and three warnings from the TU/e template.
2. **Inspect changed pages:** Visually check every modified page in `thesis.pdf`.
3. **Check for removed terms:** Search for terms removed from the design: `noise floor`, `held-out effect`, `drag schedule`, `time-matched`.
4. **Verify numbers and compute totals:** Confirm numbers in the text match `notes/DESIGN.md`, and that the compute total still adds up: `96 + 71.1 + 60 + 2.7 = 229.8` equivalent training runs at `332.8 SBU` each.
5. **Keep `thesis.pdf` committed with source edits:** When the author asks for a commit, commit `thesis.pdf` together with the LaTeX source change, so that it is always the current version.

## Mock tables and figures

- **Regenerate from `thesis/`:**
  ```bash
  ../.venv/bin/python figure_scripts/planned_results.py figures/planned tables/planned
  ```
  (See [`README.md`](README.md), *Mock tables and figures*, for how `study/` produces them.)
- **Verify unchanged tables:** After editing `study/`, regenerate all outputs and inspect `git diff tables/planned`. Tables that should not have changed must be identical; give each new synthetic policy its own random generator. `tests/test_study.py` fails if `tables/planned` does not match what `study/` outputs.
- **Mock-up watermarks:** Every figure except `context_space` displays `"Mock-up from synthetic data. Not a result."` (added by `study.report.write_report`).
- **Switching to real data:** Once real evaluation data replace synthetic data in the `Study` loader, remove both the figure mock-up notes and the `"Mock-up from synthetic data."` caption sentence.

## How the author works

- **Concise replies:** He reads the PDF on a phone. Keep answers brief and lead with the answer.
- **Direct pushback and text fixes:** He tests definitions and tables by asking "why" and "what is this for". If his premise is wrong, say so plainly and explain why. If he is right, update the text. If your answer required extra explanation, the thesis text was probably unclear — clarify the thesis text too.
- **Exact specs:** He sends long, exact specifications. Implement them exactly as written.
- **Phase R (reading and owning the text):** Workflow and section progress live in [`notes/ownership.md`](notes/ownership.md). Read it automatically at the start of any thesis-writing session. Seppe types his own paragraph rewrites; do not ghostwrite paragraphs unless he asks.
- **Subagents:** He asked to delegate heavy work to subagents to save usage. Always review what subagents produce.

## What this folder is

This folder holds the LaTeX source for Seppe (Giuseppe) Hannen's TU/e Master's thesis comparing **F2** and **F3** (context-blind policy, per-context constraint) on CRAX Safe Goal Point. See [`README.md`](README.md) for the full title, current status, and file inventory.
