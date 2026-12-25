# Phase R — Thesis ownership workflow and tracker

Tracks Seppe's paragraph-by-paragraph review, restructuring, and rewrite of the full thesis (`docs/PLAN.md`, Phase R).

## How we work (for every new session)

Start every Phase R session by reading this file and resuming at the first section that is not `owned`. Do not ask Seppe to re-explain this workflow.

### Small-step loop (keep every turn short)

Never dump a full-chapter summary or a long table at once. Work in small steps:

1. **Tiny outline (3–5 paragraphs at a time, only if helpful):**
   Give a brief, 3–5 bullet sketch of just the next short block (a few paragraphs), not the whole chapter.
2. **One paragraph at a time (Seppe writes):**
   - Show **one paragraph** (just the text + at most 2–3 short flags if anything looks off).
   - Seppe decides: agree/disagree, keep/cut/move, and **types his own rewrite**.
   - The agent does **not** ghostwrite paragraphs unless asked; instead it checks clarity, claims, citations, notation, and code consistency, and writes the approved text into `.tex`.
   - Never move to the next paragraph until Seppe explicitly signs off on the current one.
3. **Section close-out:**
   - Build `thesis.pdf` (`latexmk -pdf thesis.tex`), sync `thesis/notes/DESIGN.md` / `thesis/appendices/review_notes.tex` if anything shifted, update this tracker and `docs/PLAN.md`, and add one defence question.

### Multi-session rules

- Target **one chapter or one major section per session** so context stays clean.
- Put deferred lookups (papers to open, proofs to check on paper, code checks) in the **Verify queue** below so writing keeps moving.
- Put terminology, promise, or cross-chapter alignment issues in **Cross-chapter notes** below.
- Use subagents for citation checks (`thesis/references.bib`, `thesis/notes/literature/`) and code checks so the main chat stays focused on the text.
- **Style preferences noted by Seppe:** follow `zlab-princeton-internal/writing-guide` (S.1 single point per paragraph, S.2 5–8 lines single-column, no <3-line stubs); avoid colons (`:`) in prose.

## Progress tracker

Status values: `todo`, `pass-a`, `pass-b (pN done)`, `owned`.

### Before Phase 3 (design-locking chapters and appendices)

| Part | File | Section | Words | Status | Notes |
|---|---|---|---:|---|---|
| R.1 | `chapters/introduction.tex` | Full chapter (9 blocks, 1,174 words) | 1,174 | owned | Original saved in `notes/introduction_north_star.tex`; RQ1/RQ2/RQ4 synced to Ch. 5 & `DESIGN.md` |
| R.2 | `chapters/empirical_analysis.tex` | Opening + 5.1 Environment & context space | ~1,400 | todo | Mostly author-owned |
| R.2 | `chapters/empirical_analysis.tex` | 5.2 Learning setup & experimental design | ~1,300 | todo | |
| R.2 | `chapters/empirical_analysis.tex` | 5.3 Evaluation measures & statistical protocol | ~700 | todo | Look hardest at violated-context rule & measures |
| R.2 | `chapters/empirical_analysis.tex` | 5.4 RQ1 | ~1,400 | todo | |
| R.2 | `chapters/empirical_analysis.tex` | 5.5 RQ2 | ~1,200 | todo | |
| R.2 | `chapters/empirical_analysis.tex` | 5.6 RQ3 | ~1,400 | todo | |
| R.2 | `chapters/empirical_analysis.tex` | 5.7 RQ4 | ~700 | todo | |
| R.3 | `appendices/implementation.tex` | B.1 Environment | ~1,000 | todo | AI-drafted; verify against code |
| R.3 | `appendices/implementation.tex` | B.2 Learner | ~1,000 | todo | AI-drafted; verify against code |
| R.3 | `appendices/implementation.tex` | B.3 Curricula | ~1,100 | todo | AI-drafted; verify against code |
| R.4 | `appendices/protocol.tex` | C.1–C.5 Full appendix | 2,300 | todo | AI-drafted; every promise must be kept |

### Before Phase 6 (theory, proofs, and related work)

| Part | File | Section | Words | Status | Notes |
|---|---|---|---:|---|---|
| R.5 | `chapters/theoretical_background.tex` | 3.1 Constrained RL | ~900 | todo | AI-drafted |
| R.5 | `chapters/theoretical_background.tex` | 3.2 Lagrangian optimization | ~1,900 | todo | AI-drafted |
| R.5 | `chapters/theoretical_background.tex` | 3.3 Curriculum learning (PLR & SCG) | ~1,100 | todo | AI-drafted |
| R.6 | `chapters/problem_formulation_and_analysis.tex` | 4.1 Formulations & constraint scope | ~1,400 | todo | AI-drafted; check survey table |
| R.6 | `chapters/problem_formulation_and_analysis.tex` | 4.2 Duality gaps in Lagrangian optimization | ~1,800 | todo | AI-drafted; work through examples by hand |
| R.6 | `chapters/problem_formulation_and_analysis.tex` | 4.3 Curriculum disturbance | ~1,000 | todo | AI-drafted; work through example by hand |
| R.6 | `chapters/problem_formulation_and_analysis.tex` | 4.4 From theory to experiment | ~500 | todo | AI-drafted |
| R.6 | `appendices/literature_mapping.tex` | D.1–D.7 Full appendix | ~1,400 | todo | AI-drafted; numbers checked against `notes/literature/literature_mapping.xlsx`. See `docs/PLAN.md`, 6.7 |
| R.7 | `appendices/proofs.tex` | A.1–A.4 Convexity & conditioned strong duality | ~1,900 | todo | AI-drafted; redo on paper |
| R.7 | `appendices/proofs.tex` | A.5–A.8 Context-blind characterization & duality-gap examples | ~3,100 | todo | AI-drafted; redo on paper |
| R.7 | `appendices/proofs.tex` | A.9–A.11 Curriculum invariance & shift | ~2,000 | todo | AI-drafted; redo on paper |
| R.8 | `chapters/related_work.tex` | 2.1–2.4 Full chapter | 1,700 | todo | AI-drafted; verify primary papers |

*(Chapters 6–7, Abstract, and Preface belong to Phase 6 after results are in.)*

## Verify queue

Items flagged during Pass A/B that need an external check (paper, proof, or code):

- [ ] **Ch. 1, P3 & Ch. 4 (`tab:survey`):** Survey numbers (`87%` of `n=77` robotics CRL studies adopt F0; `54%` of `n=41` general multi-task CRL) — Appendix D now explains how the studies were found and classified. Still open: the check by Seppe (`docs/PLAN.md`, 6.7). The 87% sentence in Ch. 1 P3 stays as it is (Seppe, 2026-12-25). The two groups overlap: 102 different studies, not 118.
- [ ] **Ch. 1, P1–P2, P7, P10, P15–P16:** Verify AI-filled citations against `thesis/references.bib` and primary papers.

## Cross-chapter notes

Decisions or terminology/promise checks that affect multiple chapters:

- **Stationary mismatch ↔ wrong context input:** Removed the explicit equivalence sentence from Ch. 1 P6 (it is still explained in Ch. 5, Section 5.10, `empirical_analysis.tex:532`). Check `empirical_analysis.tex:532` and `docs/PLAN.md` when reviewing Ch. 5.
- **Contributions bullet list dropped from Ch. 1:** In Phase 6 step 6.5, check that P7 and RQ1–RQ4 match what the thesis delivers (and slot 1–2 sentences of headline empirical findings into P7).
