# Task board

Seppe (Giuseppe) Hannen's Master's thesis on CRAX. Start with the thesis, then
come here. This file says what is being worked on, how to run the code, and
where things are.

## Where the design is

The research questions, the experimental design and the vocabulary are in
`thesis/`. Read `thesis/README.md`, `thesis/AGENTS.md` and
`thesis/notes/DESIGN.md`. The Introduction and Chapter 5 are the source of
truth; where anything else disagrees with them, they are right.

Nothing in this folder states a research question or a design.

## State (2026-12-21)

- The thesis draft is in the repository. No experiment of its design has run.
- The code implements earlier designs. It trains and evaluates, and its CPU
  tests pass, but it does not have the context space, the context input, the
  training distributions or the evaluations of the thesis.
- Every document written for the earlier designs is in `docs/archive/`.

## What is next

Align the code with the thesis design. This work has no plan yet; writing the
plan is the first step.

What the code needs is listed in `thesis/appendices/review_notes.tex`, section
"What the code needs before the experiments can run" (eight items), with the
code locations in `thesis/notes/facts_implementation.md`. The review
notes also list the decisions that are still Seppe's to take. Four of them come first, because
the code depends on them: N1 (the context has two coordinates in the thesis
and six in the code), N2 (the drag as a context input), N3 (how SCG is
adapted) and N6 (PLR with cells as levels).

Before building an item, look it up in `docs/archive/README.md`. It says which
archived document already holds a finding about it.

## Where things are

| Path | What it is |
|---|---|
| `thesis/` | the thesis: questions, design, vocabulary, mock tables and figures |
| `docs/README.md` | this file |
| `docs/known_defects.md` | faults in code or recorded data that a reader of results must know. Kept current |
| `docs/upstream_notes.md` | upstream bugs, and where this fork changes the benchmark (numbered; for Tristan). Kept current |
| `docs/access.md` | GitHub, W&B and Snellius from a new machine, and how to check each |
| `docs/experiments/` | write-ups of runs of the thesis design (none yet) |
| `docs/archive/` | everything written for earlier designs, with an index. Never says what to do |
| `docs/VISION_TRAINING.md`, `README.md`, `SETUP.md`, `ROADMAP.md` | upstream's documents, not ours |

Not in git: `.venv/`, `models/`, `runs/` (checkpoints, logs, score tables) and
`../crax-data` (replays). Results live in W&B.

## Branches

Every branch is on GitHub (`origin`, SeppeHannen/CRAX).

| Branch | What it holds | Plan |
|---|---|---|
| `generalization` | the current work: the thesis and the code it will be built on. Contains every branch in the last row. | work here; merge into `main` by pull request once reviewed |
| `main` | upstream CRAX plus the episode review | receives `generalization` |
| `replay-checkpoint` | `training.replay` at a W&B checkpoint, rolled out on chosen contexts and handed to the episode reviewer (2026-10-16; its two commits are on no other branch) | parked; the evaluations of stored policies may need it |
| `cost-tail`, `contextual-review`, `contextual-learner`, `experiment/goal_point_learners_500M`, `snellius`, `episode-review` | finished work of October and early November, all contained in `generalization` | nothing left to do; can be deleted |

## How to run

The commands below run the code as it is. The definition files under
`scripts/experiments/` belong to earlier designs; the thesis's training
configurations T1 to T8 are not defined yet.

```bash
# the jobs of a definition, in the order they run
.venv/bin/python -m training.experiments.local scripts/experiments/<definition>.py --list

# all of them, one after another on this machine, detached
setsid nohup .venv/bin/python -m training.experiments.local scripts/experiments/<definition>.py \
  > runs/logs/<definition>_chain.log 2>&1 < /dev/null & disown

# only some jobs
.venv/bin/python -m training.experiments.local scripts/experiments/<definition>.py --only <label> <label>

# Snellius: one job per arm and seed; it runs a pushed commit, never the working folder
.venv/bin/python -m training.experiments.snellius scripts/experiments/<definition>.py --partition gpu_a100 --time 03:00:00
```

A local chain starts each job from the files in its folder at that moment.
**Do not edit code in a folder a chain runs from**; run it from a second
checkout (`git worktree add ../CRAX-run <commit>`).

Score the final policies of a group, watch its recorded episodes, build its
W&B view:

```bash
.venv/bin/python -m training.score --group <wandb_group>       # -> runs/scores/<group>/<run>.csv
.venv/bin/python -m training.review --group <wandb_group>      # http://127.0.0.1:8790/
.venv/bin/python -m training.dashboard --group <wandb_group>
```

Scoring needs the checkout at the commit the runs trained on, or one that
leaves the policy's code untouched.

The flags of a context run (`training/config.py`), in the code's words and
the thesis's:

| Flag | Meaning in the code | In the thesis |
|---|---|---|
| `--context_distribution` | how training contexts are sampled: `uniform`, `level:<n>`, `staged:<n>,<n>`, `plr`, `plr:<signal>` | training distribution. SCG does not exist; PLR keeps a buffer of contexts, not cells |
| `--evaluation_protocol` | which contexts are held out of training: `none`, `hazard_total`, `drag`, `combination` | training contexts and held-out contexts. None of the three is the thesis's context space |
| `--reference` | train on the held-out contexts too | reference policy |
| `--constraint` | `scalar` (one multiplier), `network` or `additive` (a multiplier per context) | `network` is the multiplier network of F2 and F3; `scalar` is the aggregate constraint of F0 and F1; `additive` has no counterpart |
| `--policy_context` | `blind` (sensors only) or `told` (the context too, except the drag) | context-blind and context-conditioned policy. The thesis's context input includes the drag |

CPU tests, about 45 minutes. Two upstream test files fail on their own
(`known_defects.md`):

```bash
JAX_PLATFORMS=cpu MUJOCO_GL=egl .venv/bin/python -m pytest tests/ -q -p no:cacheprovider
```

## Rules

- No GPU run without asking.
- W&B is mandatory.
- Contexts are values, not shapes: a new compiled program costs about 50 s.
- Anything that changes the benchmark's behaviour goes into `upstream_notes.md`.
- A bug that affects results goes into `known_defects.md`.
- Clear names, no abbreviations, one module per concept.

## Code that was removed

Removing code does not remove the evidence it produced. To rerun or replay
something, check out the tag that still holds it. To bring a feature back on
newer code, revert its removal commit.

| Tag | What it keeps reachable |
|---|---|
| `experiments-2026-10` | the code every experiment up to 2026-10-21 ran from |
| `before-thesis-cleanup-2026-12` | the repository before the documents were archived: `docs/acl/` in its old layout, the mock figures of the earlier research questions and the scripts that drew them |

| Removed | Why | Commit |
|---|---|---|
| The memory trace (`--memory_time_constant`) | changed neither the cost tail nor the return (2026-10-19) | `7a9c394` |
| Training a context run from pixels | vision was set aside (2026-10-18) | `7c7d8af` |
| `scripts/analysis/research_question_figures/` and `docs/acl/design/figures/research_questions/` | mock figures of earlier research questions; the thesis has its own (`thesis/figure_scripts/planned_results.py`) | last present at `before-thesis-cleanup-2026-12` |
| `scripts/analysis/progress_update_deck.py`, `progress_update_videos.sh` | built the presentation of 2026-10-21, which is in the archive | last present at `before-thesis-cleanup-2026-12` |

## Vocabulary

New text uses the thesis's terms (`thesis/notes/DESIGN.md`, *Terms*). The code
and the archive use the left column.

| In the code | Meaning in the code | In the thesis |
|---|---|---|
| context ω ∈ Ω | the per-episode parameters of the environment, six coordinates on Safe Goal Point: four hazard counts, goal radius, drag. A value per parallel environment, never an array shape | context x = (drag δ, hazard count h) |
| drag | how strongly the floor brakes the robot, as a multiple of the benchmark's (1). Hidden from every policy | drag δ, part of the context input of F2 |
| budget | the limit on the mean cost per episode (25) | cost threshold d |
| distribution | decides which context each parallel environment gets when its episode starts | training distribution (Uniform, PLR, SCG) |
| evaluation protocol, region | which contexts a run trains on and which named parts are held out | training contexts and the five kinds of held-out contexts |
| cell | a piece of a protocol's contexts with one value of each factor | cell: one drag band of width 0.05 and one hazard count |
| reference run | the same learner trained on the held-out contexts too | reference policy (T7 for F2, T8 for F3) |
| learner | how the constraint is held (`scalar`, `additive`, `network`) and what the policy sees (`blind`, `told`) | formulation: `network` + `told` is F2, `network` + `blind` is F3, `scalar` + `blind` or `told` is F0 or F1 |
| arm | everything that differs between the runs of one experiment | training configuration (T1 to T8) |
| round | one PPO training step; one compiled call | training round |
