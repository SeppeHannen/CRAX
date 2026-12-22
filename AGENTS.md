# Agent instructions for this repository

This is Seppe (Giuseppe) Hannen's fork of CRAX (Constrained RL Accelerated with
JAX), extended for his TU/e Master's thesis, "Analysis of multi-task
constrained reinforcement learning formulations under curricula and
distribution shift". On CRAX Safe Goal Point the thesis compares a
context-conditioned policy (F2) with a context-blind policy (F3), both under a
per-context constraint, under three training distributions (Uniform, PLR,
SCG), on training contexts and on held-out contexts.

**No experiment of the thesis design has run yet.** The code for it is built, but
part of it still waits for Seppe's review. `docs/PLAN.md` says what has to happen
until the defence, in which order, and how far we are.

## Before doing anything

1. **Read the thesis design:** `thesis/README.md`, `thesis/AGENTS.md` and
   `thesis/notes/DESIGN.md`. The Introduction
   (`thesis/chapters/introduction.tex`) and Chapter 5
   (`thesis/chapters/empirical_analysis.tex`) are Seppe's own text and the
   source of truth for the research questions, the experimental design and the
   vocabulary. The rest of `thesis/` was written by an AI model and is less
   certain. Where a document, a comment or the code disagrees with those two
   chapters, they are right. Report the disagreement; do not silently adapt
   one to the other.
2. **Read `docs/PLAN.md`, then `docs/README.md`.** The plan is the one list of
   what still has to happen to finish the thesis. The README says how to run the
   code, where things are, and which issues are open. Say at the start which step
   of the plan the work belongs to. If it belongs to none, say so before starting:
   it does not bring the thesis closer, or the plan misses a step.
3. **`docs/archive/` never says what to do.** Every document there was written
   for an earlier design. Read it only to learn what was already tried,
   measured or found broken, and go in through its index,
   `docs/archive/README.md`. A code comment that cites `docs/archive/...`
   marks code written for an earlier design.
4. **Before calling work done, review the whole `git diff` as a stranger.**
   Not the parts you remember writing — all of it, file by file. For every
   line ask: who reads this value, who calls this, does this check guard a
   case that can happen? Dead state, a defensive check on our own data, an
   assumption living in a comment instead of a `raise` — these are found by
   reading, not by tests. Then run the CPU tests.
5. At the end of a piece of work, update `docs/PLAN.md` (the status of the step,
   *Now*) and `docs/README.md` (new docs, open
   issues, commit hash). Then tell Seppe in one or two plain sentences what the
   work changed for finishing the thesis, and what comes next.

## Standing rules

- **Never start a GPU run without asking.** CPU tests are fine:
  `JAX_PLATFORMS=cpu MUJOCO_GL=egl .venv/bin/python -m pytest tests/ -q -p no:cacheprovider`
  (without `MUJOCO_GL` the rendering tests are skipped).
- Use `.venv/bin/python`; bare `python` is not on PATH.
- W&B is mandatory (entity/project pinned in `training/config.py`). Never add a
  way to run without it.
- Contexts are **values on the `num_envs` axis, never shapes**. A new compiled
  program costs ~50 s; a per-slot value costs nothing.
- Vocabulary is the thesis's (`thesis/notes/DESIGN.md`, *Terms*): *context*
  $x = (\delta, h)$ of *drag* and *hazard count*, *cell*, *formulation* (F0 to
  F3), *cost threshold* $d$ (never "budget"), *multiplier*, *training
  distribution*, *training contexts* and *held-out contexts*, *training
  configuration* (T1 to T8), *reference policy*, *run*, *training round*.
  The code still uses older names; `docs/README.md`, *Vocabulary*, maps them.
  New text uses the thesis's terms. Code is renamed as part of a planned
  change, not on the side.
- Anything that changes the upstream benchmark's behaviour (baselines, wrappers,
  models) must be added to `docs/upstream_notes.md` so it can be raised with
  Tristan (upstream author). A bug that affects results goes into
  `docs/known_defects.md`.
- A finding that can change a result and is not settled goes on the task
  board's list of open issues on the day it is found (`docs/README.md`, *Open
  issues to settle before the runs*), with a pointer to where it is recorded.
  No tuning run and no result run starts while an issue on that list is
  undecided.
- A local experiment chain starts each job from the working folder. Do not edit
  code in a folder a chain is running from; use a second checkout
  (`git worktree add`).
- Code is removed, not kept "available and off". What used it stays
  reproducible through a git tag (`docs/README.md`, *Code that was removed*).
- Leave code uncommitted until Seppe has reviewed it; he asks for the
  commit. Then commit in small, described steps. Never push unasked.

## Code quality

Every change must raise the average quality of the repository. Concretely:

- **Fully typed.** Every function signature and every public attribute has a
  type. Prefer `Protocol`s and small dataclasses over dicts of dicts.
- **Encapsulate complexity.** A caller should read as a sentence; the
  machinery lives behind a named function or class with a docstring that says
  what, not how.
- **Intuitive names, no abbreviations.** `environment_steps`, not `env_steps`;
  `performance`, not `perf`. A name should make the comment unnecessary.
- **No fallbacks, no backward compatibility, not defensive.** No
  `if old_format ... else ...`, no `.get(key, default)` to paper over a
  missing value, no `if run is None: return`. Validate once at the boundary
  (CLI, W&B config, file input), then trust the types. When something is not
  as expected, **raise** with a message that says what was expected; a loud
  failure tells us what to improve, a silent default hides it.
- **One door per effect.** For each side effect (a metric reaching W&B, a
  context reaching an environment, a file being written) there is exactly one
  code path, and a component that needs the effect is *handed* that path
  (a callback, a sink) rather than reaching for the global itself. Before
  adding a rule to a path, grep for every other place that produces the same
  effect; a second path makes the rule a lie.
- **State the invariant, then look for its violations.** When a design rests
  on a sentence like "every metric passes the registry", write the sentence
  down and check the whole repository against it before calling the work
  done. Most of our real bugs are a true sentence with one exception.
- **Label data at the source.** If a consumer needs a fact the producer has
  (which slot a row came from, which round a value belongs to), the producer
  writes it into the data. Recovering it downstream from layout, order or
  arithmetic is an assumption about someone else's code.
- **Review a design by stepping back, not by patching.** Before accepting
  one, ask in order: does it remove the root cause or the symptom? Seen from
  the whole system, is this the shape the system wants or the shape the first
  instance needed? Will the next instance slot in without changing this code?
  Is there a limitation I can already name? Is there bookkeeping a missing
  concept would dissolve? A weak answer is not a caveat; it is the next
  iteration.
- **One module per concept** (e.g. one file per training distribution); no
  utility grab-bags.
- Tests are CPU-only and assert behaviour, not implementation.

## Pull-request write-ups

Seppe reviews by following the data through the code, not file by file.
The write-up lives with the PR, not in the repository (the PLR review of
2026-10-09, commit 242f0a6, was the first in this form). Its spine is **the
walk**: a call tree from the entry point (a CLI flag) to the last effect (a
point on the dashboard), through changed and unchanged files alike. Rules,
from program-comprehension and code-review research (Letovsky; Pennington;
Baum et al.; Knuth's literate programming):

- **Call tree, not file list.** Each entry is `file:line — what the line
  does`; what it calls is indented beneath it. "Where does this change enter
  the flow" is always the parent entry.
- **One sentence, one model.** Control flow ("line N calls X") and meaning
  ("X is where the score is computed") in separate sentences, never mixed.
- **Beacon first.** Each phase opens with one sentence saying what the phase
  does for the flow, before any file name.
- **Tags on the callee**: `[changed]` (what, in one line), `[new]`,
  `[unchanged]` (one or two sentences that connect the changed parts; nothing
  to review). A reader of only the `[changed]` entries must understand the
  change.
- **Verified line numbers** (grep them; never from memory), a verification
  table at the top, per-file detail after the walk, "open, not in this
  change" at the end.
- **One logical change per PR.** If the walk has more than one spine, the PR
  should have been split; say so before letting it grow, not after.

## Experiment write-ups

A write-up of a run of the thesis design goes in `docs/experiments/`. Its form
is that of `docs/archive/experiments/2026-10-08_goal_point_uniform_staged_plr_500M.md`
(the form only; that experiment belongs to an earlier design): question →
setup (one table, the exact command) → results as two or three figures, each
followed by a few bullets saying what they show → what this changes in the
plan. About a hundred lines. Figures come from a kept, typed script in
`scripts/analysis/` and live in `figures/<experiment>/`. The document states
the result, not how it was arrived at: no superseded runs, no narration of the
analysis; a bug found on the way goes in `docs/known_defects.md`. Say what a
number means (a motionless policy "satisfies the constraint").

Two rules for the analysis behind it. **Before attributing an effect to a
change, show the change happened in that window** — "the curriculum fed harder
contexts" is a claim about the intended/experienced series at those rounds,
not about the method's name; read them first. **Normalise before comparing
populations that differ in level** — a spread, a loss, a count scales with its
mean; divide it out (coefficient of variation, relative error) or the
comparison is a restatement of the means.
