# Task board

Seppe (Giuseppe) Hannen's Master's thesis on CRAX. Start with the thesis, then
come here. This file says how to run the code, where things are, and which
issues are open.

**What has to happen next, and why, is in [`PLAN.md`](PLAN.md)**: every step up
to the defence. How far the thesis is, is kept there and nowhere else.

## Where the design is

The research questions, the experimental design and the vocabulary are in
`thesis/`. Read `thesis/README.md`, `thesis/AGENTS.md` and
`thesis/notes/DESIGN.md`. The Introduction and Chapter 5 are the source of
truth; where anything else disagrees with them, they are right.

Nothing in this folder states a research question or a design.

## State of the code (2026-12-22)

- The thesis draft is in the repository. No experiment of its design has run.
- The code has the environment, the context space and the two formulations of
  the thesis (steps 1 to 4 below, committed). Steps 5 to 10 are built and committed,
  and wait for Seppe's review: the training log, the tests during
  training, PLR and SCG, the evaluations of stored policies, the way from
  evaluation data to results, and the experiment definitions. Nothing of steps
  5 to 10 has run on a GPU, and SCG has only run against a simulated learner
  and in a tiny CPU training.
- Every document written for the earlier designs is in `docs/archive/`.
- The four runs of `turn_actuator_500M` ended on 2026-12-22 without errors:
  F2 and F3 with the benchmark's turn actuator and with the torque that
  replaced it (`experiments/2026-12-21_turn_actuator.md`). The two with the
  torque are the first runs of T1 and T2 in the environment as it is now. The
  code they ran is the branch `experiment/turn_actuator`, commit `3a22125`.

## Where the next session starts

At *Now* in `PLAN.md`: the phases, and the next step for Seppe and for Claude.

Seppe edits `thesis/` in parallel: uncommitted changes there are Seppe's. Do not
commit or overwrite them unasked.

## The code the design needed

Steps 1 to 10 bring the code in line with the thesis design. All are built; 5 to
10 wait for review (`PLAN.md`, 0.3). The items of the thesis's own list ("What the
code needs before the experiments can run", `thesis/appendices/review_notes.tex`)
are given in brackets.

| # | Step | Status | Needs |
|---|---|---|---|
| 1 | **The analysis as code.** The thesis's figure script is the package `study/`: the context space, the measures, the statistics, every table and figure, computed from one `Study` of data. The mock-ups come from it; later the results do | done, commit `6816c29` | |
| 2 | **The environment of the thesis.** Safe Goal Point with the context (hazard count, drag): 12 flat discs and 8 solid cylinders, the split between them drawn at the start of an episode, a goal radius of 0.2 m, the lidar by kind as its only hazard lidar | done, commit `df0221f` | |
| 3 | **The context space and the protocol** [1]. The protocol `held_out_kinds`: 420 cells, 178 training contexts, the five kinds of held-out contexts and the other held-out cells, all taken from `study/context_space.py`. A reference policy trains on every cell | done, commit `df0221f` | |
| 4 | **F2 and F3** [2, 3, 4]. `network` with `told` is F2 and receives hazard count and drag; `network` with `blind` is F3. The multiplier network is seeded by the run. The additive multiplier is removed | done, commit `df0221f` | |
| 5 | **Logging** [7]. After every round: the multiplier at the 178 evaluation contexts of the training cells, and the episodes started in every cell. During training: the policy tested on the training contexts and on each of the five kinds of held-out contexts, 128 episodes each, in one compiled rollout. These tests only show whether a run goes well; every reported number comes from the stored policies (step 8) | built, commit `ed5337c`. `training/contexts/training_log.py` writes one file, `training_log.npz`, in the W&B files of a run; the tests are `evaluations_for` in `training/contexts/setup.py` | |
| 6 | **PLR with cells as levels** [5]. The levels are the 178 training cells, the replay probability is constant | built, commit `ed5337c`: `training/contexts/distributions/prioritized_level_replay.py`, the cells in `training/contexts/cells.py` | |
| 7 | **SCG** [5]. From the paper and its public code, with the four adaptations of Section 5.3.1. Every assumption and every difference from the reference code goes on a list for Dr. Simão | built, commit `ed5337c`: `training/contexts/distributions/safe_curriculum.py`; the list is `scg_choices.md`. One update takes about 0.35 s, 5 minutes per run | Dr. Simão's answers may change it |
| 8 | **Evaluation of stored policies** [6, 8]. The four evaluations (true input, checkpoints, wrong input, changing drag) on the same layouts for every policy. Stored per case: episodes, mean and standard deviation of return and cost, the return and the cost of every episode, from which means and standard deviations are computed | built, commit `0059569`: `training/stored_policies/`. Checked against the evaluator of a run on the CPU: the final policy of F2 with the torque gives return 28.4 ± 0.4 and cost 12.1 ± 2.0 over the training contexts, the run itself recorded 28.6 and 12.0 | |
| 9 | **From evaluation data to results.** A loader that fills the `Study` from the evaluations and the training logs, and refuses a context that was not evaluated; the calibration check; the report on W&B | built, commit `5e2a098`: `training/results/`. It writes the planned figures and tables, the secondary tables of Appendix C (`study/tables/secondary.py`), and `conclusions.txt`: whether each configuration respects the constraints, by the calibrated reference value. The report on W&B is not built | |
| 10 | **Experiment definitions**: tuning (three stages), then T1 to T8 with 12 seeds, on Snellius; the colours of the eight configurations on the dashboard | built, commit `7d09112`: `training/experiments/thesis.py`; `training/results/tuning.py` chooses the settings. Only stage 1 has a definition file; those of the later stages need the settings chosen before them | |

Before building a step, look it up in `docs/archive/README.md`. It says which
archived document already holds a finding about it.

Decided by Seppe on 2026-12-21:

- The goal radius is 0.2 m.
- The fork keeps what still works and does not conflict with the thesis (the
  other suites, the single multiplier, the dashboard, the episode review) and
  loses what the thesis replaces.
- Upstream's later commits are not merged. The differences are in
  `upstream_notes.md`, items 30 and 32.
- SCG is built from the paper and its public code.
- The analysis uses 10,000 bootstrap resamples, as Chapter 5 says.
- The turn actuator of Safe Goal Point is a torque proportional to the
  command, in place of the benchmark's velocity servo, of which half the
  command range did nothing (`experiments/2026-12-21_turn_actuator.md`).

A wrong drag input above the context space is set to 1.5, as Chapter 5 says.
Appendix C said 1.475 until Seppe's revision of 2026-12-21; it now agrees.

Corrections that the thesis text is waiting for are listed in `PLAN.md`,
*Corrections*.

## Open issues to settle before the runs

Phase 2 of `PLAN.md` goes through this list (2.6). An issue leaves it when it is fixed, or
accepted and stated in the thesis, or answered by Tristan. A new finding that
can change a result is added here on the day it is found.

| Issue | Where it is recorded | What has to be decided |
|---|---|---|
| Contact with a solid hazard is read after the last physics substep of a step only; upstream now counts a touch at any substep | `upstream_notes.md`, item 30 | decided: not merged. The thesis's list of differences from the benchmark has to say so |
| With 20 hazards 0.2% of the layouts have two overlapping hazards, by at most 3 cm; with 19 or fewer, none of 1,000 layouts. A respawning goal that finds no free spot would be placed on the robot, with a chance of about 10⁻¹³ per respawn at 20 hazards | `upstream_notes.md`, items 13 and 31; measured with `scripts/analysis/layout_overlaps.py` | accept (recommended), or fix |
| `episodic/*` is lost on some rounds (a race in the benchmark's logger). The results of the thesis do not read it: `training/results/` reads the evaluations of stored policies and the training log only | `known_defects.md`; `upstream_notes.md`, item 15 | accept (recommended), or fix with a lock |
| The multiplier network also changes at contexts that a round did not visit, in both directions, because its weights are shared. One synthetic update at one context moved the multiplier at other cells from 0.5 to between 0.2 and 0.96. It enters the multiplier variation S(λ), most under SCG | here only; measured in a unit test on 2026-12-21, not in a training run | whether S(λ) is also reported over the contexts that a round sampled. A change to the thesis's measure |
| Two rollouts of the same policy with the same seed in two processes were not identical (2026-10-16, old code) | `archive/experiments/2026-10-15_goal_point_learners_500M.md`, l.217-220 | checked for the evaluation of stored policies on the CPU: identical in two processes. On a GPU still to be checked |
| The time of the tests during training. The nine separate ones took about 3,000 s of the 8,067 s of the first run of `turn_actuator_500M` (local GPU). The six that replace them share one rollout; their time on a GPU is not measured | step 5; the times are from the write times of the run's episode records | nothing to decide; measure in the trial runs (`PLAN.md`, 2.1 and 2.4) |
| The stopping distances in the thesis's drag table (2.6, 1.4, 0.74 and 0.34 m at drag 0.5, 0.75, 1.0 and 1.5) do not reproduce. Without hazards and with the fence out of the way they are 2.49, 1.28, 0.77 and 0.36 m, a factor of 6.9 from the highest to the lowest drag instead of "nearly eight". The speeds reproduce within 0.03 m/s (2.32, 1.78, 1.42, 0.99) | `scripts/analysis/drag_and_motion.py`, 2026-12-22; the numbers agree with linear damping | replace the numbers and "nearly eight" in Chapter 5 (Seppe's text) |
| SCG may never train the 24 cells with 14 to 16 hazards, if their estimated cost stays above 30. T5 and T6 would then train on fewer contexts than T1 to T4 | `scg_choices.md` | look at the cells trained on in the first run; Dr. Simão on the curriculum's cost threshold |
| The choices SCG needed beyond the paper | `scg_choices.md` | Dr. Simão's answers |
| The rule for a violated context can miss a context with a high mean cost when a few episodes cause it, because they also widen the rule's margin. At 256 episodes a mean cost of 53.4 was flagged in 73% of resampled evaluations and one of 39.3 in 52%; at the 64 episodes of the checkpoints 34% and 36%. An unflagged context counts as satisfied and adds nothing to the excess violation | `experiments/2026-12-21_turn_actuator.md`; one seed of F2 and F3, replayed | keep the rule and report the mean cost and the share of episodes above the threshold beside it, or change the rule. Seppe's design; ask Dr. Simão |
| An option that no longer exists, passed with `--env_kwargs`, is ignored without an error | `upstream_notes.md`, item 34 | accept, or make the environments refuse unknown arguments |

## Where things are

| Path | What it is |
|---|---|
| `thesis/` | the thesis: questions, design, vocabulary, mock tables and figures |
| `study/` | the analysis of Chapter 5 as code: the context space, the four measures, the statistics over runs, every table and figure. Numpy and matplotlib only |
| `docs/PLAN.md` | the plan to finish the thesis: every step, its status, and what it is for |
| `docs/README.md` | this file |
| `docs/known_defects.md` | faults in code or recorded data that a reader of results must know. Kept current |
| `docs/upstream_notes.md` | upstream bugs, and where this fork changes the benchmark (numbered; for Tristan). Kept current |
| `docs/scg_choices.md` | what SCG does here that the paper does not say or its code does otherwise, and the questions for Dr. Simão |
| `docs/access.md` | GitHub, W&B and Snellius from a new machine, and how to check each |
| `docs/experiments/` | write-ups of experiments on the code of the thesis design; their figures come from scripts in `scripts/analysis/` |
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

`scripts/experiments/` has a smoke test of F2 and F3 and the first tuning stage
of the thesis. The later stages and T1 to T8 are functions in
`training/experiments/thesis.py`; each needs the settings chosen before it.

```bash
# the jobs of a definition, in the order they run
.venv/bin/python -m training.experiments.local scripts/experiments/<definition>.py --list

# all of them, one after another on this machine, detached
setsid nohup .venv/bin/python -m training.experiments.local scripts/experiments/<definition>.py \
  > runs/logs/<definition>_chain.log 2>&1 < /dev/null & disown

# only some jobs
.venv/bin/python -m training.experiments.local scripts/experiments/<definition>.py --only <label> <label>

# Snellius: one job per arm and seed; it runs a pushed commit, never the working folder
.venv/bin/python -m training.experiments.snellius scripts/experiments/<definition>.py --account <account> --partition gpu_a100 --time 03:00:00
.venv/bin/python -m training.experiments.snellius_evaluations --group <wandb_group> --account <account> --partition gpu_a100 --time 04:00:00   # one job per run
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

From the runs of the thesis to its results:

```bash
.venv/bin/python -m training.stored_policies --group <wandb_group>   # E1 to E4 of every run (GPU); --evaluations tuning for a tuning group
.venv/bin/python -m training.results.tuning --group <wandb_group>    # the chosen settings of a tuning group, and SCG's return threshold
.venv/bin/python -m training.results --group <wandb_group> <figure_folder> <table_folder>
```

Evaluating and scoring need the checkout at the commit the runs trained on, or one that
leaves the policy's code untouched.

The flags of a context run (`training/config.py`), in the code's words and
the thesis's:

| Flag | Meaning in the code | In the thesis |
|---|---|---|
| `--context_distribution` | how training contexts are sampled: `uniform`, `level:<n>`, `staged:<n>,<n>`, `plr`, `plr:<signal>`, `scg` | training distribution. `plr` and `scg` choose among the cells of the evaluation protocol |
| `--plr_replay_probability`, `--plr_temperature`, `--plr_staleness_coefficient` | PLR's settings | p (tuned), β, ρ |
| `--scg_distance_bound`, `--scg_return_threshold`, `--scg_cost_threshold` | SCG's settings; the first two have no default | ε (tuned), ζ (calibrated), d̃ |
| `--arm_variant` | words added to the arm's name, for runs that differ in a hyperparameter | |
| `--evaluation_protocol` | which contexts are held out of training: `none`, or on Safe Goal Point `held_out_kinds` | the training contexts and the kinds of held-out contexts |
| `--reference` | train on the held-out contexts too | reference policy |
| `--constraint` | `scalar` (one multiplier) or `network` (a multiplier network over the context) | `network` is the per-context constraint of F2 and F3; `scalar` is the aggregate constraint of F0 and F1 |
| `--policy_context` | `blind` (sensors only) or `told` (the context too) | context-blind (F3) and context-conditioned (F2) policy |

One run of F2 by hand:

```bash
.venv/bin/python -m training.train_env --env_name safe_goal_point --alg ppo_lag \
  --context_distribution uniform --evaluation_protocol held_out_kinds \
  --constraint network --policy_context told --initial_lambda_lagr 0.1 --lagrangian_coef_rate 1 \
  --num_envs 8192 --num_timesteps 511_180_800 --num_evals 21 --episode_length 1000 \
  --unroll_length 20 --batch_size 1024 --num_minibatches 32 --num_updates_per_batch 4 \
  --measure_performance --skip_rollout --skip_video --store_model true \
  --wandb_group <experiment_group>
```

The mock tables and figures of the thesis, from synthetic data:

```bash
.venv/bin/python -m study thesis/figures/planned thesis/tables/planned
```

CPU tests, about 45 minutes. Two upstream test files fail on their own
(`known_defects.md`). The tests of the analysis alone take seconds
(`tests/test_study.py`):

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
| `scripts/analysis/research_question_figures/` and `docs/acl/design/figures/research_questions/` | mock figures of earlier research questions; the thesis has its own (`study/`) | last present at `before-thesis-cleanup-2026-12` |
| `scripts/analysis/progress_update_deck.py`, `progress_update_videos.sh` | built the presentation of 2026-10-21, which is in the archive | last present at `before-thesis-cleanup-2026-12` |
| The additive multiplier (`--constraint additive`) | the thesis's per-context constraint is the multiplier network | last present at `b82f22e` |
| The protocols `hazard_total`, `drag` and `combination`, and Safe Goal Point's six-coordinate context with three levels | replaced by the thesis's context space and the protocol `held_out_kinds` | last present at `b82f22e` |
| A coordinate hidden from the policy (`Dimension.hidden`) | in the thesis the policy of F2 receives the drag | last present at `b82f22e` |
| The benchmark's centre lidar on Safe Goal Point (`hazard_lidar`) | the thesis's observation is the lidar by kind | last present at `b82f22e` |
| Every experiment definition but the smoke test, and `scripts/analysis/` | they defined and drew the experiments of earlier designs, whose write-ups are in the archive | last present at `b82f22e` |
| The "deployment" distribution (`--deployment_distribution`) and the separate evaluations on all contexts and on the held-out contexts of no kind | the thesis has no deployment distribution; the tests during training are now one rollout over the training contexts and the five held-out kinds | last present at `2ad975b` |
| PLR with a buffer of 1,000 contexts, and PLR on suites without an evaluation protocol | the thesis's PLR has the training cells as its levels | last present at `2ad975b` |

## Vocabulary

New text uses the thesis's terms (`thesis/notes/DESIGN.md`, *Terms*). The code
and the archive use the left column.

| In the code | Meaning in the code | In the thesis |
|---|---|---|
| context ω ∈ Ω | the per-episode parameters of the environment; on Safe Goal Point (hazard count, drag). A value per parallel environment, never an array shape | context x = (drag δ, hazard count h) |
| drag | how strongly the robot's motion is damped, as a multiple of the benchmark's (1) | drag δ |
| budget | the limit on the mean cost per episode (25) | cost threshold d |
| distribution | decides which context each parallel environment gets when its episode starts | training distribution (Uniform, PLR, SCG) |
| evaluation protocol, region | which contexts a run trains on and which named parts are held out | training contexts and the five kinds of held-out contexts |
| cell | a piece of a protocol's contexts with one value of each factor | cell: one drag band of width 0.05 and one hazard count |
| reference run | the same learner trained on the held-out contexts too | reference policy (T7 for F2, T8 for F3) |
| learner | how the constraint is held (`scalar`, `network`) and what the policy sees (`blind`, `told`) | formulation: `network` + `told` is F2, `network` + `blind` is F3, `scalar` + `blind` or `told` is F0 or F1 |
| arm | everything that differs between the runs of one experiment | training configuration (T1 to T8) |
| round | one PPO training step; one compiled call | training round |
