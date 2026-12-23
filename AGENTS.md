# Agent instructions for this repository

This repository is Seppe (Giuseppe) Hannen's fork of CRAX (Constrained RL Accelerated with JAX). It supports his TU/e Master's thesis, "Analysis of multi-task constrained reinforcement learning formulations under curricula and distribution shift".

On the CRAX Safe Goal Point environment, the thesis compares two formulations that both enforce a per-context constraint:
- **F2:** a context-conditioned policy.
- **F3:** a context-blind policy.

Both are tested under three training distributions — Uniform, **PLR** (Prioritized Level Replay), and **SCG** (Safe Curriculum Generation) — on training contexts and on held-out contexts.

**No experiment of the thesis design has run yet.** The code is built, and parts of it still wait for Seppe's review. See [`docs/PLAN.md`](docs/PLAN.md) for every remaining step until the defence, their order, and current progress.

## Before doing anything

### Starting a task

1. **Read the thesis design.** Read [`thesis/README.md`](thesis/README.md), [`thesis/AGENTS.md`](thesis/AGENTS.md), and [`thesis/notes/DESIGN.md`](thesis/notes/DESIGN.md). The Introduction (`thesis/chapters/introduction.tex`) and Chapter 5 (`thesis/chapters/empirical_analysis.tex`) are Seppe's own text and are the source of truth for the research questions, experimental design, and vocabulary. An AI model wrote the rest of `thesis/`, so treat those parts as less certain. If any document, comment, or code disagrees with those two chapters, the two chapters win. Report the disagreement; never silently change one to match the other.
2. **Read [`docs/PLAN.md`](docs/PLAN.md), then [`docs/README.md`](docs/README.md).** `docs/PLAN.md` is the single list of remaining work to finish the thesis. `docs/README.md` explains how to run the code, where files live, and which issues are open. State at the start of every task which step of `docs/PLAN.md` it belongs to. If it belongs to no step, say so before starting: either it does not move the thesis forward, or the plan is missing a step.
3. **Never take instructions from `docs/archive/`.** Every file there belongs to an earlier design. Read it only to see what was already tried, measured, or found broken, starting from [`docs/archive/README.md`](docs/archive/README.md). A code comment citing `docs/archive/...` indicates code written for an earlier design.

### Finishing a task

4. **Review the entire `git diff` as a stranger before calling work done.** Check every changed file, line by line, not only the lines you remember editing. For each line, ask: who reads this value, who calls this function, and can this guard actually trigger? Reading catches dead state, defensive checks on our own data, and assumptions hidden in comments instead of raised errors; tests do not. Then run the CPU tests.
5. **Update the tracking docs and report status.** Update `docs/PLAN.md` (the step status and *Now*) and `docs/README.md` (new docs, open issues, commit hash). Tell Seppe in one or two plain sentences what this work changed for finishing the thesis and what comes next.

## Standing rules

- **Never start a GPU run without asking Seppe first.** Running CPU tests is allowed:
  ```bash
  JAX_PLATFORMS=cpu MUJOCO_GL=egl .venv/bin/python -m pytest tests/ -q -p no:cacheprovider
  ```
  Without `MUJOCO_GL`, rendering tests are skipped. Two upstream test files fail on their own (39 failures and 20 errors, see `docs/known_defects.md`); any other failure is new.
- **Use `.venv/bin/python`.** Bare `python` is not on `PATH`.
- **W&B (Weights & Biases) is mandatory.** Entity and project are pinned in `training/config.py`. Never add an option to run without W&B.
- **Keep contexts as values on the `num_envs` axis, never as array shapes.** A new compiled JAX program costs about 50 s; a per-slot value costs nothing.
- **Use the thesis's vocabulary in all new text.** The canonical terms are defined in [`thesis/notes/DESIGN.md`](thesis/notes/DESIGN.md) (*Terms*) — for example, always write *cost threshold* $d$, never "budget". The codebase still uses older names; [`docs/README.md`](docs/README.md) (*Vocabulary*) maps code names to thesis terms. Rename code only as part of a planned change, never on the side.
- **Log upstream changes and result-affecting bugs.** Record anything that changes upstream CRAX behaviour (baselines, wrappers, models) in [`docs/upstream_notes.md`](docs/upstream_notes.md) so it can be shared with Tristan (the upstream author). Record any bug that affects results in [`docs/known_defects.md`](docs/known_defects.md).
- **Track open findings immediately.** If you find something unsettled that could change a result, add it the same day to [`docs/README.md`](docs/README.md) (*Open issues to settle before the runs*) with a pointer to where it is recorded. No tuning run and no result run may start while any issue on that list is undecided.
- **Do not edit code in a folder where a local experiment chain is running.** Local chains start each job from the current working directory. Use a second checkout (`git worktree add`) instead.
- **Delete obsolete code instead of keeping it "available and off".** Past work stays reproducible via git tags (see [`docs/README.md`](docs/README.md), *Code that was removed*).
- **Do not commit or push unasked.** Leave code uncommitted until Seppe reviews it and asks for a commit. Then commit in small, clearly described steps. Never push without being asked.

## Code quality

Every change must raise the average quality of the repository:

- **Type everything.** Add types to every function signature and every public attribute. Prefer `Protocol`s and small dataclasses over nested dicts.
- **Encapsulate complexity.** Callers should read like plain sentences. Put the mechanics inside a named function or class with a docstring that explains *what* it does, not *how*.
- **Use full, clear names with no abbreviations.** Write `environment_steps` instead of `env_steps`, and `performance` instead of `perf`. A clear name should make an explanatory comment unnecessary.
- **No fallbacks, no backward compatibility, no defensive code: fail loudly.** Do not write `if old_format ... else ...`, `.get(key, default)` to hide missing keys, or `if run is None: return`. Validate data once at the boundary (CLI, W&B config, file input), then trust the types. When a value is unexpected, raise an error stating what was expected. Silent defaults hide bugs; loud failures reveal them.
- **Keep one code path per side effect ("one door per effect").** Every side effect — logging a metric to W&B, passing a context to an environment, writing a file — must go through a single code path. Hand that path (a callback or sink) to any component that needs it rather than letting it reach for globals. Before adding a rule to a path, grep for every other place that produces the same effect; a second path breaks the rule.
- **State every invariant and check for violations.** When a design depends on a rule such as "every metric passes the registry", write the invariant down and check the entire repository for exceptions before finishing. Most real bugs are a true rule with one unguarded exception.
- **Label data at the source.** If a consumer needs information the producer already has (such as which slot a row came from or which training round a value belongs to), write it into the data at production time. Never infer it downstream from layout, order, or arithmetic.
- **Step back and review the design before patching.** Ask these five questions in order before accepting a design:
  1. Does this remove the root cause, or only the symptom?
  2. Seen from the whole system, is this the shape the system needs, or only what the first instance needed?
  3. Will the next instance fit without changing this code?
  4. Is there a limitation I can already name?
  5. Is there bookkeeping that a missing concept would eliminate?
  Treat any weak answer as a reason to iterate, not as a caveat to accept.
- **Keep one module per concept.** For example, use one file per training distribution. Avoid utility grab-bags.
- **Write CPU-only behavioural tests.** Tests must run on CPU and check behaviour, not internal implementation details.

## Pull-request write-ups

Seppe reviews pull requests (PRs) by tracing data flow through the code, not by reading a file-by-file list. Write the PR summary in the PR itself, not in the repository (the PLR review of 2026-10-09, commit `242f0a6`, set this template).

The spine of the write-up is **the walk**: a call tree from the entry point (such as a CLI flag) to the final effect (such as a dashboard point), covering both changed and unchanged files. These rules follow program-comprehension and code-review research (Letovsky; Pennington; Baum et al.; Knuth's literate programming):

- **Use a call tree, not a file list.** Format each entry as `file:line — what the line does`, and indent whatever it calls underneath it. The parent entry always answers "where does this change enter the flow?"
- **Keep control flow and meaning in separate sentences.** Never mix what a line calls ("line N calls X") with why it matters ("X computes the score") in the same sentence.
- **Open each phase with a beacon sentence.** Before naming any file, state in one sentence what the phase does for the overall flow.
- **Tag every callee:**
  - `[changed]` — one-line summary of the change.
  - `[new]` — new code.
  - `[unchanged]` — one or two sentences connecting the changed parts (nothing to review).
  A reader who scans only `[changed]` entries must still understand the PR.
- **Follow the full layout:** start with a verification table, verify every line number with grep (never from memory), place per-file details after the walk, and end with "open, not in this change".
- **Keep one logical change per PR.** If the walk has more than one spine, the PR should be split. Flag this before the PR grows, not after.

## Experiment write-ups

Write up every run of the thesis design in `docs/experiments/`. Match the format of `docs/archive/experiments/2026-10-08_goal_point_uniform_staged_plr_500M.md` (the format only; that file is from an earlier design):

1. Question.
2. Setup (one table and the exact command).
3. Results (two or three figures, each followed by a few bullets explaining what it shows).
4. What this changes in the plan.

Keep each write-up to about 100 lines. Generate all figures with a kept, typed script in `scripts/analysis/` and save them in `figures/<experiment>/`. Report the result, not how you arrived at it: omit superseded runs and do not narrate the analysis process. Log any bug found along the way in `docs/known_defects.md`. Always state what a number means in practice (for example, a motionless policy "satisfies the constraint").

Follow two rules in the analysis behind every write-up:
- **Verify that a change actually occurred before attributing an effect to it.** Claiming "the curriculum fed harder contexts" is a statement about the intended and experienced series in that window, not about the method's name. Inspect those series first.
- **Normalise before comparing populations at different levels.** Spreads, losses, and counts scale with the mean. Divide the mean out (for example, coefficient of variation or relative error), or the comparison only restates the difference in means.
