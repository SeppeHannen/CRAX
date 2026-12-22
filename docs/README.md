# Task board

Operational reference for Seppe (Giuseppe) Hannen's Master's thesis on CRAX (Constrained RL Accelerated with JAX). Start with the thesis design (`thesis/`), then use this file to run code, find files, and track open issues.

- **What to do next and current progress:** [`PLAN.md`](PLAN.md) (kept there and nowhere else).
- **Standing rules and code quality standards:** [`../AGENTS.md`](../AGENTS.md).

## Where the next session starts

Start at *Now* in [`PLAN.md`](PLAN.md) for the active phase and the next step for Seppe and for Claude.

**Warning:** Seppe edits `thesis/` in parallel. Uncommitted changes inside `thesis/` are Seppe's; never commit or overwrite them without asking.

## Open issues to settle before the runs

Phase 2 of `PLAN.md` works through this list (step 2.6). An issue leaves this table only when it is fixed, accepted and documented in the thesis, or answered by Tristan (the upstream CRAX author). Add any new finding that can change a result here on the day it is found.

| Issue | Where it is recorded | What has to be decided |
|---|---|---|
| Contact with a solid hazard is read only after the last physics substep of a step; upstream CRAX now counts contact at any substep. | `upstream_notes.md`, item 30 | Decided: not merged. The thesis's list of differences from the benchmark must state this. |
| With 20 hazards, 0.2% of layouts have two overlapping hazards (by at most 3 cm); with 19 or fewer hazards, 0 of 1,000 layouts overlap. A respawning goal that finds no free spot is placed on the robot (chance about 10⁻¹³ per respawn at 20 hazards). | `upstream_notes.md`, items 13 and 31; measured with `scripts/analysis/layout_overlaps.py` | Accept (recommended), or fix. |
| `episodic/*` metrics are dropped on some rounds due to a race in the benchmark's logger. Thesis results do not read them: `training/results/` reads only stored-policy evaluations and the training log. | `known_defects.md`; `upstream_notes.md`, item 15 | Accept (recommended), or fix with a lock. |
| Because its weights are shared, the multiplier network also changes at contexts a round did not visit (in both directions). In one synthetic test, an update at one context moved the multiplier at other cells from 0.5 to between 0.2 and 0.96. This enters multiplier variation S(λ), most strongly under **SCG** (Safe Curriculum Generation). | Here only; measured in a unit test on 2026-12-21, not in a training run | Decide whether S(λ) is also reported over only the contexts a round sampled (a change to the thesis's measure). |
| Evaluating the same policy twice does not give identical episodes on a GPU, although it does on the CPU. On Snellius (2026-12-22, E1 of the F3 policy of `snellius_smoke_v3`, two nodes), the return differed in 66% of the 107,520 episodes. The largest difference in a context's mean cost was 34, in line with the standard errors of up to 47 at 14 to 20 hazards (that policy trained for only ten rounds). The layouts and random draws are fixed by the seed; the likely cause is tiny rounding differences that grow during an episode. | `PLAN.md`, step 2.3 | Accept (recommended): the thesis promises the same layouts, not identical episodes, and every outcome is evaluated once and stored. State it in Appendix C. |
| Runtime of in-training tests: the nine separate tests took about 3,000 s out of 8,067 s in the first `turn_actuator_500M` run (local GPU). The six replacement tests share one rollout; the first one took about 30 s on a Snellius A100, compilation not counted (`snellius_smoke_v3`). | Step 5 below; times come from episode-record write timestamps | Nothing to decide; measure in trial runs (`PLAN.md`, 2.1 and 2.4). |
| Stopping distances in the thesis's drag table (2.6, 1.4, 0.74, and 0.34 m at drag 0.5, 0.75, 1.0, and 1.5) do not reproduce. Without hazards and with the fence moved away, measured distances are 2.49, 1.28, 0.77, and 0.36 m — a factor of 6.9 instead of "nearly eight". Speeds reproduce within 0.03 m/s (2.32, 1.78, 1.42, 0.99). | `scripts/analysis/drag_and_motion.py`, 2026-12-22; agrees with linear damping | Replace the numbers and "nearly eight" in Chapter 5 (Seppe's text). |
| SCG may never train the 24 cells with 14 to 16 hazards if their estimated cost stays above 30. Training configurations T5 and T6 would then train on fewer contexts than T1 to T4. | `scg_choices.md` | Check which cells SCG trains on in the first run; ask Dr. Simão about the curriculum's cost threshold. |
| Under SCG, the hazard inputs did not vary until the first hazards appeared, so the observation normaliser divided the first readings by 10⁻⁶. In the trial, return fell from 27 to 10 when the first episodes with hazards ended, and after 78 rounds SCG still trained mostly on 3 hazards or fewer. How much of that comes from the scaling is not known. Uniform and PLR are not affected. | `known_defects.md` (first entry on the normaliser); W&B group `curricula_trial` | Decided (Seppe, 2026-12-22): no running statistics; all sensors have fixed limits (`upstream_notes.md`, item 36). Built. Trial of 78 rounds, one seed (W&B group `curricula_trial_fixed_scaling`): the drop under SCG is gone (return 27 instead of 10 at round 30). Uniform reaches a lower return with fixed limits (`experiments/2026-12-22_sensor_scaling.md`; W&B group `uniform_fixed_scaling_500M`, F2 and F3, one seed, 780 rounds, against the torque runs of `turn_actuator_500M`). On the training contexts the return is 1.4 (F2) and 1.5 (F3) goals lower, about 5%, at a cost of 10.2 and 8.7 against 11.5 and 10.4, all below the threshold; at round 78 it was 1.2 and 3.1. The difference between F2 and F3 there is unchanged. On the two kinds with other drag the return is 1 to 3 goals lower at a similar cost (8 to 15). With more hazards than in training the return is 23% to 35% lower; F3 is above the cost threshold there with either scaling (cost 35 to 60), and F2 is near it (14 to 29). One seed cannot separate 5% from the variation between seeds, and the older runs also differ in other code. **Decided (Seppe, 2026-12-22): accepted.** Fixed limits stay as they are: where the cost is under the threshold, F2 and F3 lose about the same, so the comparison of the thesis does not move, and phase 3 tunes the learner under fixed limits. Still to do: state the lower return in Appendix B (`PLAN.md`, *Corrections*). |
| SCG implementation choices not specified in the paper. | `scg_choices.md` | Seppe decides them in step 1.7 of `PLAN.md`; Dr. Simão is on holiday. |
| The violated-context rule can miss a context with a high mean cost when rare expensive episodes cause it, because those episodes also widen the rule's margin. At 256 episodes, a mean cost of 53.4 was flagged in 73% of resampled evaluations, and 39.3 in 52%. At 64 episodes (checkpoints), those rates dropped to 34% and 36%. An unflagged context counts as satisfied and adds nothing to excess violation. | `experiments/2026-12-21_turn_actuator.md`; one seed of F2 and F3, replayed | Keep the rule and report mean cost and share of episodes above the threshold beside it, or change the rule. Seppe's design; ask Dr. Simão. |
| An obsolete option passed via `--env_kwargs` is silently ignored without raising an error. | `upstream_notes.md`, item 34 | Accept, or make environments reject unknown arguments. |

## How to run

`scripts/experiments/` contains the smoke test for **F2** (context-conditioned policy) and **F3** (context-blind policy), the short trial of PLR and SCG, the two full Uniform runs with fixed sensor limits, and stage 1 of tuning. Later tuning stages and training configurations **T1 to T8** are defined as functions in `training/experiments/thesis.py`, because each stage requires the settings chosen in earlier stages.

### Experiment chains (local and Snellius)

```bash
# List the jobs of a definition in run order
.venv/bin/python -m training.experiments.local scripts/experiments/<definition>.py --list

# Run all jobs sequentially on this machine, detached
setsid nohup .venv/bin/python -m training.experiments.local scripts/experiments/<definition>.py \
  > runs/logs/<definition>_chain.log 2>&1 < /dev/null & disown

# Run only selected jobs
.venv/bin/python -m training.experiments.local scripts/experiments/<definition>.py --only <label> <label>

# Snellius: one job per arm and seed; runs a pushed commit, never the working folder
.venv/bin/python -m training.experiments.snellius scripts/experiments/<definition>.py --account <account> --partition gpu_a100 --time 03:00:00
.venv/bin/python -m training.experiments.snellius_evaluations --group <wandb_group> --account <account> --partition gpu_a100 --time 04:00:00   # one job per run
```

**Warning:** A local chain reads the working folder when starting each job. Never edit code in a folder where a chain is running; use a second checkout instead (`git worktree add ../CRAX-run <commit>`).

### Inspection, evaluation, and results

Score final policies, watch recorded episodes, or build a **W&B** (Weights & Biases) dashboard view:

```bash
.venv/bin/python -m training.score --group <wandb_group>       # -> runs/scores/<group>/<run>.csv
.venv/bin/python -m training.review --group <wandb_group>      # http://127.0.0.1:8790/
.venv/bin/python -m training.dashboard --group <wandb_group>
```

Turn completed thesis runs into evaluations (**E1 to E4**), chosen tuning settings, and thesis tables/figures:

```bash
.venv/bin/python -m training.stored_policies --group <wandb_group>   # E1 to E4 of every run (GPU); --evaluations tuning for a tuning group
.venv/bin/python -m training.results.tuning --group <wandb_group>    # the chosen settings of a tuning group, and SCG's return threshold
.venv/bin/python -m training.results --group <wandb_group> <figure_folder> <table_folder>
```

Evaluating and scoring require checking out the commit the runs trained on (or a commit that leaves the policy code unchanged).

### Context-run CLI flags (`training/config.py`)

| Flag | Meaning in the code | In the thesis |
|---|---|---|
| `--context_distribution` | How training contexts are sampled: `uniform`, `level:<n>`, `staged:<n>,<n>`, `plr`, `plr:<signal>`, `scg` | Training distribution. `plr` (**PLR**, Prioritized Level Replay) and `scg` select among cells of the evaluation protocol |
| `--plr_replay_probability`, `--plr_temperature`, `--plr_staleness_coefficient` | PLR hyperparameters | p (tuned), β, ρ |
| `--scg_distance_bound`, `--scg_return_threshold`, `--scg_cost_threshold` | SCG hyperparameters; the first two have no default | ε (tuned), ζ (calibrated), d̃ |
| `--arm_variant` | Suffix added to the arm name for runs differing in a hyperparameter | |
| `--evaluation_protocol` | Which contexts are held out of training: `none`, or on Safe Goal Point `held_out_kinds` | Training contexts and the five kinds of held-out contexts |
| `--reference` | Also train on the held-out contexts | Reference policy |
| `--constraint` | `scalar` (one multiplier) or `network` (multiplier network over the context) | `network` is the per-context constraint of F2 and F3; `scalar` is the aggregate constraint of F0 and F1 |
| `--policy_context` | `blind` (sensors only) or `told` (sensors plus context) | Context-blind policy (F3) and context-conditioned policy (F2) |

### Single manual run, mock outputs, and CPU tests

Run one F2 training job by hand:

```bash
.venv/bin/python -m training.train_env --env_name safe_goal_point --alg ppo_lag \
  --context_distribution uniform --evaluation_protocol held_out_kinds \
  --constraint network --policy_context told --initial_lambda_lagr 0.1 --lagrangian_coef_rate 1 \
  --num_envs 8192 --num_timesteps 511_180_800 --num_evals 21 --episode_length 1000 \
  --unroll_length 20 --batch_size 1024 --num_minibatches 32 --num_updates_per_batch 4 \
  --measure_performance --skip_rollout --skip_video --store_model true \
  --wandb_group <experiment_group>
```

Regenerate the thesis's mock tables and figures from synthetic data:

```bash
.venv/bin/python -m study thesis/figures/planned thesis/tables/planned
```

Run the CPU test suite (takes about 45 minutes; two upstream test files fail on their own — see `known_defects.md`). Analysis tests alone (`tests/test_study.py`) take only seconds:

```bash
JAX_PLATFORMS=cpu MUJOCO_GL=egl .venv/bin/python -m pytest tests/ -q -p no:cacheprovider
```

## Where things are

| Path | Purpose |
|---|---|
| `thesis/` | Thesis source: research questions, design, vocabulary, mock tables, and figures |
| `study/` | Chapter 5 analysis as code: context space, the four measures, statistics across runs, and every table and figure (NumPy and Matplotlib only). `study/advice.py` holds the rule that turns F2 − F3 into advice |
| `docs/PLAN.md` | Step-by-step plan to finish the thesis, with statuses and purpose of each phase |
| `docs/README.md` | This file |
| `docs/known_defects.md` | Bugs in code or recorded data that readers of results must know (kept current) |
| `docs/upstream_notes.md` | Upstream bugs and fork changes to the benchmark, numbered for Tristan (kept current) |
| `docs/scg_choices.md` | Where our SCG implementation extends the paper or differs from its code, plus questions for Dr. Simão |
| `docs/access.md` | Setting up and verifying GitHub, W&B, and Snellius on a new machine |
| `docs/experiments/` | Experiment write-ups on the thesis-design code; figures come from scripts in `scripts/analysis/` |
| `docs/archive/` | Documents from earlier designs, indexed by `docs/archive/README.md`. Never says what to do |
| `docs/VISION_TRAINING.md`, `README.md`, `SETUP.md`, `ROADMAP.md` | Upstream CRAX documents, not ours |

Not tracked in git: `.venv/`, `models/`, `runs/` (checkpoints, logs, score tables), and `../crax-data` (replays). Experiment results live in W&B.

## Vocabulary

Use the thesis's terms in all new text (`thesis/notes/DESIGN.md`, *Terms*). The code and `docs/archive/` use the older names on the left.

| In the code | Meaning in the code | In the thesis |
|---|---|---|
| context ω ∈ Ω | Per-episode environment parameters; on Safe Goal Point `(hazard count, drag)`. Passed as a value per parallel environment, never an array shape | context x = (drag δ, hazard count h) |
| drag | Strength of robot motion damping, as a multiple of the benchmark default (1) | drag δ |
| budget | Limit on mean cost per episode (25) | cost threshold d |
| distribution | Chooses which context each parallel environment gets at episode start | training distribution (Uniform, PLR, SCG) |
| evaluation protocol, region | Which contexts a run trains on and which named subsets are held out | training contexts and the five kinds of held-out contexts |
| cell | One slice of a protocol's contexts with one value of each factor | cell: one drag band of width 0.05 and one hazard count |
| reference run | Same learner trained on held-out contexts as well | reference policy (T7 for F2, T8 for F3) |
| learner | Constraint type (`scalar`, `network`) plus policy observation (`blind`, `told`) | formulation: `network` + `told` is F2, `network` + `blind` is F3, `scalar` + `blind` or `told` is F0 or F1 |
| arm | Everything that differs between runs in one experiment | training configuration (T1 to T8) |
| round | One PPO (Proximal Policy Optimization) training step; one compiled call | training round |

## Where the design is

All research questions, experimental design details, and vocabulary live in `thesis/`. Read [`thesis/README.md`](../thesis/README.md), [`thesis/AGENTS.md`](../thesis/AGENTS.md), and [`thesis/notes/DESIGN.md`](../thesis/notes/DESIGN.md). The Introduction and Chapter 5 are the source of truth; where anything else disagrees with them, they are right.

Nothing in `docs/` states a research question or an experimental design.

## State of the code (2026-12-22)

- The thesis draft is in the repository. **No experiment of its design has run yet.**
- **Steps 1 to 4** (below) are built and committed: environment, context space, and formulations F2 and F3.
- **Steps 5 to 10** are built and committed, waiting for Seppe's review (`PLAN.md`, 0.3): training log, in-training tests, PLR and SCG, stored-policy evaluations, results pipeline, and experiment definitions. Training under Uniform sampling, with the training log and the in-training tests, ran on a Snellius A100 on 2026-12-22 (`snellius_smoke_v3`, ten rounds). PLR, SCG, and the stored-policy evaluations have not run on a GPU yet. SCG has run only against a simulated learner and in a tiny CPU training test.
- All documents for earlier designs have been moved to `docs/archive/`.
- The four runs of `turn_actuator_500M` finished on 2026-12-22 with no errors (`experiments/2026-12-21_turn_actuator.md`). They compared F2 and F3 with the benchmark's turn actuator against the replacement torque actuator. The two torque runs are the first runs of T1 and T2 in the current environment (branch `experiment/turn_actuator`, commit `3a22125`).
- The two runs of `uniform_fixed_scaling_500M` finished on 2026-12-22 on Snellius with no errors, at commit `2b7da33` (`experiments/2026-12-22_sensor_scaling.md`). They are F2 and F3 under Uniform with fixed sensor limits, compared with the two torque runs above. Seppe accepted the fixed limits on their result (2026-12-22).

## The code the design needed

Steps 1 to 10 bring the codebase in line with the thesis design. All 10 are built; steps 5 to 10 wait for review (`PLAN.md`, 0.3). Bracketed numbers map to the checklist "What the code needs before the experiments can run" in `thesis/appendices/review_notes.tex`.

Before editing any of these components, check `docs/archive/README.md` for archived findings about it.

| # | Step | Status | Needs |
|---|---|---|---|
| 1 | **The analysis as code.** Package `study/`: context space, measures, statistics, and every table and figure computed from one `Study` object. Drives the mock-ups now and real results later. | Done, commit `6816c29` | |
| 2 | **The environment of the thesis.** Safe Goal Point with context `(hazard count, drag)`: 12 flat discs and 8 solid cylinders (split drawn at episode start), goal radius 0.2 m, lidar by kind as the only hazard lidar. | Done, commit `df0221f` | |
| 3 | **The context space and the protocol** [1]. Protocol `held_out_kinds`: 420 cells, 178 training contexts, five kinds of held-out contexts, and remaining held-out cells, all from `study/context_space.py`. Reference policies train on all 420 cells. | Done, commit `df0221f` | |
| 4 | **F2 and F3** [2, 3, 4]. `network` + `told` is F2 (receives hazard count and drag); `network` + `blind` is F3. Multiplier network is seeded by the run. Additive multiplier is removed. | Done, commit `df0221f` | |
| 5 | **Logging** [7]. After every round: logs the multiplier at the 178 training evaluation contexts and the episodes started per cell. During training: evaluates the policy on training contexts and each of the five held-out kinds (128 episodes each) in one compiled rollout. These in-training tests are diagnostic only; all reported numbers come from stored policies (step 8). | Built, commit `ed5337c`. `training/contexts/training_log.py` writes `training_log.npz` to W&B run files; tests live in `evaluations_for` (`training/contexts/setup.py`). | |
| 6 | **PLR with cells as levels** [5]. Uses the 178 training cells as levels with a constant replay probability. | Built, commit `ed5337c`: `training/contexts/distributions/prioritized_level_replay.py`; cells in `training/contexts/cells.py`. | |
| 7 | **SCG** [5]. Implemented from the paper and its public code with the four adaptations of Section 5.3.1. Every assumption and deviation from the reference code is logged for Dr. Simão. | Built, commit `ed5337c`: `training/contexts/distributions/safe_curriculum.py`; choices in `scg_choices.md`. One update takes about 0.35 s (5 minutes per run). | Dr. Simão's answers may change it |
| 8 | **Evaluation of stored policies** [6, 8]. Runs E1 to E4 (true input, checkpoints, wrong input, changing drag) on identical layouts across all policies. Stores per case: episodes, mean and standard deviation of return and cost, plus per-episode return and cost from which means and standard deviations are computed. | Built, commit `0059569`: `training/stored_policies/`. Checked on CPU against the in-run evaluator for the final torque F2 policy: stored evaluation gives return 28.4 ± 0.4 and cost 12.1 ± 2.0 on training contexts, matching the run's recorded 28.6 and 12.0. | |
| 9 | **From evaluation data to results.** Loader that populates `Study` from evaluations and training logs (refusing any unevaluated context); calibration check; W&B report. | Built, commit `5e2a098`: `training/results/`. Writes planned figures and tables, the two advice tables (`study/tables/advice.py`), secondary tables of Appendix C (`study/tables/secondary.py`), and `conclusions.txt` (whether each configuration respects constraints under the calibrated reference value). The W&B report is not built; the thesis does not need it. | |
| 10 | **Experiment definitions.** Three tuning stages, then T1 to T8 with 12 seeds on Snellius, plus dashboard colours for the eight configurations. | Built, commit `7d09112`: `training/experiments/thesis.py`; `training/results/tuning.py` selects settings. Only stage 1 has a definition file; later stages depend on settings chosen earlier. | |

### Decisions by Seppe (2026-12-21)

- Goal radius is 0.2 m.
- Keep fork features that still work and do not conflict with the thesis (other suites, single multiplier, dashboard, episode review); remove what the thesis replaces.
- Do not merge later upstream commits (differences recorded in `upstream_notes.md`, items 30 and 32).
- Implement SCG from the paper and its public code.
- Use 10,000 bootstrap resamples in the analysis, matching Chapter 5.
- Replace Safe Goal Point's turn velocity servo (where half the command range had no effect) with a torque proportional to the command (`experiments/2026-12-21_turn_actuator.md`).

Also settled: a wrong drag input above the context space is set to 1.5, matching Chapter 5 (Appendix C said 1.475 until Seppe's revision on 2026-12-21; both now agree).

Pending fixes to the thesis text are tracked in `PLAN.md`, *Corrections*.

## Branches

The branches in this table are on GitHub (`origin`, `SeppeHannen/CRAX`). `experiment/turn_actuator`, the code of the four `turn_actuator_500M` runs, is only on Seppe's computer.

| Branch | Contents | Plan |
|---|---|---|
| `generalization` | Current work: thesis and thesis-design code. Contains every branch in the last row. | Work here; merge into `main` via pull request once reviewed |
| `main` | Upstream CRAX plus episode review | Receives `generalization` |
| `replay-checkpoint` | `training.replay` at a W&B checkpoint, rolled out on chosen contexts and sent to the episode reviewer (2026-10-16; its two commits exist on no other branch) | Parked; stored-policy evaluations may need it |
| `cost-tail`, `contextual-review`, `contextual-learner`, `experiment/goal_point_learners_500M`, `snellius`, `episode-review` | Completed work from October and early November, all merged into `generalization` | Nothing left to do; safe to delete |

## Code that was removed

Deleting obsolete code does not erase past evidence. To rerun or replay old work, check out the git tag that preserves it. To restore a feature on newer code, revert its removal commit.

| Tag | What it preserves |
|---|---|
| `experiments-2026-10` | Code used by every experiment up to 2026-10-21 |
| `before-thesis-cleanup-2026-12` | Repository before archiving documents: `docs/acl/` in its old layout, plus mock figures and plotting scripts for earlier research questions |

| Removed | Reason | Commit |
|---|---|---|
| Memory trace (`--memory_time_constant`) | Changed neither cost tail nor return (2026-10-19) | `7a9c394` |
| Training a context run from pixels | Vision was set aside (2026-10-18) | `7c7d8af` |
| `scripts/analysis/research_question_figures/` and `docs/acl/design/figures/research_questions/` | Mock figures for earlier research questions; replaced by `study/` | Last present at `before-thesis-cleanup-2026-12` |
| `scripts/analysis/progress_update_deck.py`, `progress_update_videos.sh` | Built the 2026-10-21 presentation, now in `docs/archive/` | Last present at `before-thesis-cleanup-2026-12` |
| Additive multiplier (`--constraint additive`) | The thesis's per-context constraint uses the multiplier network | Last present at `b82f22e` |
| Protocols `hazard_total`, `drag`, and `combination`, plus Safe Goal Point's six-coordinate, three-level context | Replaced by the thesis's context space and `held_out_kinds` | Last present at `b82f22e` |
| Coordinate hidden from the policy (`Dimension.hidden`) | In the thesis, F2's policy receives drag | Last present at `b82f22e` |
| Benchmark centre lidar on Safe Goal Point (`hazard_lidar`) | Replaced by lidar by kind | Last present at `b82f22e` |
| All experiment definitions except the smoke test, and `scripts/analysis/` | Belonged to earlier designs whose write-ups are in `docs/archive/` | Last present at `b82f22e` |
| "Deployment" distribution (`--deployment_distribution`) and separate evaluations on all contexts and unnamed held-out contexts | The thesis has no deployment distribution; in-training tests now run one rollout over training contexts and the five held-out kinds | Last present at `2ad975b` |
| PLR with a 1,000-context buffer, and PLR on suites without an evaluation protocol | Thesis PLR uses the training cells as its levels | Last present at `2ad975b` |
