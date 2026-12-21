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
- The code has the environment, the context space and the two formulations of
  the thesis (steps 1 to 4 below). It does not have PLR with cells as levels,
  SCG, the logging of the multipliers, the four evaluations or the loader from
  evaluation data to results.
- Every document written for the earlier designs is in `docs/archive/`.
- **A chain is running on the local GPU since 2026-12-21 18:18** from the
  second checkout `../CRAX-turn` (branch `experiment/turn_actuator`, commit
  `3a22125`): four runs of about 2.6 hours, W&B group `turn_actuator_500M`,
  F2 and F3 with the benchmark's turn actuator and with a torque proportional
  to the command (`upstream_notes.md`, item 33). The torque is the
  environment's actuator since; the two runs with it are the first runs of T1
  and T2 in the environment as it is now. Its progress is in
  `../CRAX-turn/runs/logs/turn_actuator_500M_chain.log`. Do not edit files in
  that folder while it runs. The measurements of the turn response are
  written up in `experiments/2026-12-21_turn_actuator.md`; the results of
  the four runs are still to be added to it.

## Where the next session starts

1. **The chain's results.** When the four runs of `turn_actuator_500M` have
   ended (about 03:30 on 2026-12-22), read them and add them to
   `experiments/2026-12-21_turn_actuator.md`: return and cost on the training
   contexts and on each kind of held-out context, F2 and F3, with either turn
   actuator; how the policies use the turn command (their recorded episodes);
   the time per run. One seed each: say what cannot be concluded. Then remove
   the second checkout (`git worktree remove ../CRAX-turn`); the branch
   `experiment/turn_actuator` stays.
2. **Step 5 below**, which starts with a decision for Seppe: which evaluations
   a run performs while it trains.

The thesis folder has uncommitted changes that are Seppe's own work in
progress; two sentences of `thesis/appendices/implementation.tex` in it are
the turn actuator's (2026-12-21). Do not commit or overwrite them.

## What is next

Align the code with the thesis design, in the steps below. Each step is one
reviewable change. "Needs" names what a step waits for. The items of the
thesis's own list ("What the code needs before the experiments can run",
`thesis/appendices/review_notes.tex`) are given in brackets.

| # | Step | Status | Needs |
|---|---|---|---|
| 1 | **The analysis as code.** The thesis's figure script is the package `study/`: the context space, the measures, the statistics, every table and figure, computed from one `Study` of data. The mock-ups come from it; later the results do | built, not committed (2026-12-21) | |
| 2 | **The environment of the thesis.** Safe Goal Point with the context (hazard count, drag): 12 flat discs and 8 solid cylinders, the split between them drawn at the start of an episode, a goal radius of 0.2 m, the lidar by kind as its only hazard lidar | built, not committed (2026-12-21) | |
| 3 | **The context space and the protocol** [1]. The protocol `held_out_kinds`: 420 cells, 178 training contexts, the five kinds of held-out contexts and the other held-out cells, all taken from `study/context_space.py`. A reference policy trains on every cell | built, not committed (2026-12-21) | |
| 4 | **F2 and F3** [2, 3, 4]. `network` with `told` is F2 and receives hazard count and drag; `network` with `blind` is F3. The multiplier network is seeded by the run. The additive multiplier is removed | built, not committed (2026-12-21) | |
| 5 | **Logging** [7]. After every round: the multiplier at the 178 evaluation contexts of the training cells, and the episodes started in every cell. Also: which evaluations a run performs while it trains. Today every context run evaluates a "deployment" distribution, which the thesis does not have (its default, `level:3`, does not exist on Safe Goal Point), and one distribution per region, which is nine evaluations under `held_out_kinds`. Each evaluation is a compiled program of its own: on CPU a tiny run compiled for 271 s with the nine against 35 s without | not started | |
| 6 | **PLR with cells as levels** [5] | not started | |
| 7 | **SCG** [5]. From the paper and its public code, with the four adaptations of Section 5.3.1. Every assumption and every difference from the reference code goes on a list for Dr. Simão | not started | |
| 8 | **Evaluation of stored policies** [6, 8]. The four evaluations (true input, checkpoints, wrong input, changing drag) on the same layouts for every policy. Stored per case: episodes, mean and standard deviation of return and cost, the cost of every episode | not started | how a wrong drag input is clipped at the edge (question below) |
| 9 | **From evaluation data to results.** A loader that fills the `Study` from the evaluations and the training logs, and refuses a context that was not evaluated; the calibration check; the report on W&B | not started | 5, 8 |
| 10 | **Experiment definitions**: tuning (three stages), then T1 to T8 with 12 seeds, on Snellius; the colours of the eight configurations on the dashboard | not started | 6, 7 |
| 11 | **Review of the open issues** (the list below): each one is fixed, or accepted and written into the thesis, or raised with Tristan. No tuning run starts before this is done, because a fix after tuning changes what was tuned | not started | 10 |
| 12 | **Trial runs** of one seed of T1 and T2, to measure the time per run on an A100 and to check the whole chain | not started | 11; a GPU |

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

Open question for Seppe: a wrong drag input above the context space. With a
true drag of 1.475 and an error of +0.05 the input would be 1.525. Chapter 5
says it is set to the nearest value inside the context space, which is 1.5.
Appendix C says 1.475, which is the true drag, so that case would have no
error at all.

For the thesis text (not changed from here): Appendix B gives the goal radius
as 0.18 m with a note to confirm it, it describes the turn command as the
target of a velocity controller, and its list of differences from the
benchmark has neither the turn actuator (`upstream_notes.md`, item 33) nor
the contact detection (item 30).
`thesis/thesis.pdf` was built before the mock tables were regenerated with
10,000 resamples.

## Open issues to settle before the runs

Step 11 goes through this list. An issue leaves it when it is fixed, or
accepted and stated in the thesis, or answered by Tristan. A new finding that
can change a result is added here on the day it is found.

| Issue | Where it is recorded | What has to be decided |
|---|---|---|
| Contact with a solid hazard is read after the last physics substep of a step only; upstream now counts a touch at any substep | `upstream_notes.md`, item 30 | decided: not merged. The thesis's list of differences from the benchmark has to say so |
| With many hazards a layout can have overlapping hazards, and a respawning goal that finds no free spot is placed on the robot. Neither is reported, and neither was measured for the 20 hazards of this model | `upstream_notes.md`, items 13 and 31 | measure how often both happen at 16 to 20 hazards; accept or fix |
| `episodic/*` is lost on some rounds (a race in the benchmark's logger) | `known_defects.md`; `upstream_notes.md`, item 15 | fix (a lock), or make sure no result reads `episodic/*` |
| The multiplier network also changes at contexts that a round did not visit, in both directions, because its weights are shared. One synthetic update at one context moved the multiplier at other cells from 0.5 to between 0.2 and 0.96. It enters the multiplier variation S(λ), most under SCG | here only; measured in a unit test on 2026-12-21, not in a training run | whether S(λ) is also reported over the contexts that a round sampled. A change to the thesis's measure |
| Two rollouts of the same policy with the same seed in two processes were not identical (2026-10-16, old code) | `archive/experiments/2026-10-15_goal_point_learners_500M.md`, l.217-220 | check on the current code. The four evaluations rest on the same layouts for every policy (step 8) |
| A run performs nine evaluations while it trains under `held_out_kinds`, each a compiled program of its own, and one of them is a "deployment" distribution the thesis does not have | step 5 | which evaluations a thesis run performs while it trains |
| A wrong drag input above the context space: 1.5 or 1.475 | the question below | Seppe's answer (step 8) |
| The stopping distances at drag 0.5 and 0.75 in the thesis's drag table (2.6 m and 1.4 m) cannot be reproduced in the arena as it is: the robot reaches the fence first. The speeds and the two other distances reproduce | here only; measured in a test on 2026-12-21 | how the table was measured; a caption or other numbers |
| An option that no longer exists, passed with `--env_kwargs`, is ignored without an error | `upstream_notes.md`, item 34 | accept, or make the environments refuse unknown arguments |

## Where things are

| Path | What it is |
|---|---|
| `thesis/` | the thesis: questions, design, vocabulary, mock tables and figures |
| `study/` | the analysis of Chapter 5 as code: the context space, the four measures, the statistics over runs, every table and figure. Numpy and matplotlib only |
| `docs/README.md` | this file |
| `docs/known_defects.md` | faults in code or recorded data that a reader of results must know. Kept current |
| `docs/upstream_notes.md` | upstream bugs, and where this fork changes the benchmark (numbered; for Tristan). Kept current |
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

The one definition under `scripts/experiments/` is a smoke test of F2 and F3;
the thesis's training configurations T1 to T8 are not defined yet (step 10).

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
| `--context_distribution` | how training contexts are sampled: `uniform`, `level:<n>`, `staged:<n>,<n>`, `plr`, `plr:<signal>` | training distribution. SCG does not exist yet; PLR keeps a buffer of contexts, not cells |
| `--evaluation_protocol` | which contexts are held out of training: `none`, or on Safe Goal Point `held_out_kinds` | the training contexts and the kinds of held-out contexts |
| `--reference` | train on the held-out contexts too | reference policy |
| `--constraint` | `scalar` (one multiplier) or `network` (a multiplier network over the context) | `network` is the per-context constraint of F2 and F3; `scalar` is the aggregate constraint of F0 and F1 |
| `--policy_context` | `blind` (sensors only) or `told` (the context too) | context-blind (F3) and context-conditioned (F2) policy |
| `--deployment_distribution` | one more distribution a run is evaluated on while it trains; `level:1` on Safe Goal Point, which has one level | none (step 5) |

One run of F2 by hand:

```bash
.venv/bin/python -m training.train_env --env_name safe_goal_point --alg ppo_lag \
  --context_distribution uniform --evaluation_protocol held_out_kinds --deployment_distribution level:1 \
  --constraint network --policy_context told --initial_lambda_lagr 0.1 --lagrangian_coef_rate 1 \
  --num_envs 8192 --num_timesteps 500_000_000 --num_evals 21 --episode_length 1000 \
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
