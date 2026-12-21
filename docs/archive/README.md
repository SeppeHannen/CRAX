# Archive: documents written for earlier designs

Everything in this folder was written before the thesis design
(`thesis/`, 2026-12-21). It is kept so that what was already tried, measured
or found broken is not found again the hard way.

## How to read this folder

- **Nothing here says what to do.** The plans, research questions, hypotheses
  and designs in these documents were replaced by the thesis. Read a document
  for its findings, never for its next steps.
- **Labels collide with the thesis.** RQ1 to RQ4, H1 to H6, F1 to F6, T1 and
  T2, L1 to L3 and cases A to C appear here with other meanings than the
  thesis's RQ1 to RQ4, F0 to F3, T1 to T8 and E1 to E4.
- **The words are older.** ω, budget, learner, told and blind, arm, reference
  run: `docs/README.md`, *Vocabulary*, maps them to the thesis's terms.
- **Most numbers cannot be compared with a run on the current code.** Every
  cost before 2026-11-11 was measured under a contact solver that did not
  converge (`docs/known_defects.md`), most of them with the centre lidar, and
  every experiment has one seed. Only the experiment of 2026-11-12 ran on the
  current solver and lidar.
- **Paths moved on 2026-12-21.** `docs/acl/` became `docs/archive/`; its
  `archive/` became `before_2026-11/`; its `README.md` became
  `task_board_2026-12-12.md`; `thesis.md` became `working_paper_2026-11-12.md`.
  `known_defects.md`, `upstream_notes.md` and `access.md` stayed live and are
  in `docs/`. The old layout is at the git tag `before-thesis-cleanup-2026-12`.

This index was made on 2026-12-21 by reading every document. Statements about
the code were checked by reading the code on that date, at commit `b82f22e`.
Later on the same day Safe Goal Point got the thesis's context, protocol and
formulations (`docs/README.md`, steps 2 to 4); the rows below say where that
changed what a document describes. Measured numbers were
not measured again. Line numbers (l.) are those of the archived files.

## Before you build something

Rows 1 to 4 are built since 2026-12-21; their documents say why the code is
as it is. The rows follow "What the code needs before the experiments can run" in
`thesis/appendices/review_notes.tex`.

| To build | Read | What it tells you |
|---|---|---|
| 1. The context space: cells, training and held-out contexts | `design/generalization_evaluation.md` l.82-110 | Friction does nothing to the point robot; drag is the damping of its slide joints. Speed and stopping distance per drag. The yaw joint is not scaled. Below drag 0.5 the robot cannot stop inside the arena |
| | `decisions/standing_decisions.md` l.37-48 | More than 20 hazards do not fit, and placement fails silently. Overlap rates at the cap. Rounding a uniform float gave the end values of an integer dimension half weight |
| | `design/hazard_activation.md` | How a hazard count is a value: one model with every hazard, an activation per hazard, parking. A count n activates the first n hazards of a group |
| | `design/contexts_package.md`, *What exists* and *How it is wired* | A file-by-file map of `training/contexts` |
| 2. Drag and hazard count as the policy's context input | `design/contextual_learner.md` §2, l.141-149 | The context is a labelled part of the observation. Running statistics on it are wrong when one context is sampled at a time; it is scaled by the bounds of the space |
| 3. Experiment definitions with the multiplier network | `design/contextual_learner.md` §1, l.42-53 | Gradient ascent on the dual diverged within thirty rounds; the network is fitted to integrator targets. Its value at a context it has not seen is arbitrary. It needs `--initial_lambda_lagr` above 0, and the default is 0 |
| | `before_2026-11/README_2026-11-05.md` l.262-284, l.296-299 | The only run notes of `network told`: at 100 M steps the constraint on the hardest contexts was met by standing still, and a multiplier of 8 takes about 350 rounds to come down at rate 1. Why the rate is 1 and not 10 |
| | `experiments/2026-10-15_goal_point_learners_500M.md` l.130-139 | Policies that receive the context first stand still, then recover by 500 M |
| | `design/training_round.md` l.84-123 | The round size sets how often the multiplier moves. When `num_envs` changes, hold `batch_size × num_minibatches` |
| | `docs/upstream_notes.md` items 21 and 25 | The multiplier rate is applied once per round. The surface lidar is not the default |
| 4. A seed for the multiplier network | `docs/known_defects.md`, the entry on the multiplier network's weights | Until 2026-12-21 the run's seed did not reach it |
| 5. SCG, and PLR with cells as levels | `design/prioritized_level_replay.md` l.101-181, l.272-277 | How PLR was fitted to a frozen-per-round distribution. Why a grid of cells was not built then. The score is over a whole episode and is carried per slot for about 12 rounds. Broadcasting PLR's parameters over all slots cost 300 MB per round |
| | `design/learning_signals.md` | How a distribution gets per-episode numbers from the learner. A per-episode statistic must be an associative fold; a median is not possible |
| | `design/intended_vs_realised_curriculum.md`, *Definitions* and *Why they differ* | The contexts a distribution samples and the contexts the transitions of a round came from are different things |
| | `experiments/2026-10-08_…` l.104-112, `experiments/2026-10-11_…` l.104-118, l.165-168 | How PLR behaved: at temperature 1 the ten most replayed contexts hold 0.28 of the mass whatever the score. A collapse on a stationary distribution |
| | `before_2026-11/notebook/4.xml` l.77-83 | A first reading of where SCG should help |
| 6. The evaluations with a wrong context input and with changing drag | `design/what_can_vary_per_slot.md` §2c; `design/per_slot_constraints.md` l.37-49 | A model field such as the joint damping can be written from a value inside `step` without a new compiled program. What costs time and what does not |
| | `crax/envs/safe_goal.py`, `_system_in`; `training/contexts/wrapper.py` | The damping is rebuilt from the context at every step, but the context is written only at a reset. A drag that changes within an episode needs a value that changes per step |
| | `design/episode_review.md` §2 and §4; `training/replay.py` | The existing path that rolls out a stored policy and records it |
| | `experiments/2026-10-15_…` l.217-220 | Rollouts were not bitwise the same across processes with the same seed. Not checked on the current code; it bears on "the same layouts for all policies" |
| 7. Logging the multipliers at fixed contexts and the samples per cell | `design/contextual_learner.md` l.221-223, l.257-259 | `multipliers_at` reads the multiplier anywhere; nothing logs it over contexts |
| | `design/dashboard.md` §7.3, l.45, l.273-279 | Every logged key must be registered or the run raises. W&B cannot draw a constant line and buckets long series |
| | `design/contexts_package.md` l.122-127 | A W&B log call without `step=` silently dropped every other round |
| 8. The spread of the episode cost per evaluation context | `training/score.py`, `CellScore` | The score tables hold means, a median and two shares, no spread, and only the latest checkpoint is scored |
| | `experiments/2026-11-12_…` l.44-47; `experiments/2026-10-19_…` l.118-146 | The standard error of a 128-episode mean cost is 5 to 12 on the hardest contexts. A policy at the threshold is over it in about four episodes of ten. 384 episodes underestimated the tail |
| Planning compute | `before_2026-11/README_2026-11-05.md` l.1043-1055 | Snellius routine. 128 SBU per A100 hour, 192 per H100 (rates of October 2026). A 500 M run took 1 h 50 on an A100 under the old solver |
| | `experiments/2026-11-12_…` l.37-38 | 2.5 to 2.6 hours per run on the local GPU under the current solver. No A100 timing under the current solver exists |
| | `measurements/`, `performance_measurement.md` | Throughput against `num_envs`, where the time goes, how to measure a change |

## Seen once, not checked on the current code

These are recorded only in an archived document. None is in
`docs/known_defects.md`, because none was verified on the code as it is now.

- All eight seed-0 runs of the experiment of 2026-11-12 finished; its write-up
  and the old task board say six. The two missing score tables are in
  `../CRAX-run/runs/scores/goal_point_hazard_total_500M/`, and the two runs
  were never written up.
- With hard contexts held out, a single multiplier sat at exactly 0 for 104 to
  136 rounds (`experiments/2026-11-12_…` l.108-112).
- The final checkpoint can sit in a cost spike: 33.2 against 25.9 over the last
  five evaluations (`working_paper_2026-11-12.md` l.490-496). It bears on note
  N5 of the thesis's review notes.
- The constraint binds from about 14 hazards on; mean cost is under 10 up to
  seven (`working_paper_2026-11-12.md` l.411-414).
- Without an evaluation protocol a Safe Goal Point run trains on every drag
  from 0.5 to 1.5 (`task_board_2026-12-12.md` l.205-209).
- The code written since `main` has not been reviewed
  (`task_board_2026-12-12.md` l.103-104).

## The documents

"Skip" names the sections that are plans and carry no finding.

### `design/`

| Document | What it holds | Skip, and where it no longer matches the code |
|---|---|---|
| `generalization_evaluation.md` (2026-11-10) | the previous design: four learners, three protocols, scoring per cell; the drag measurements | Skip *Curriculum methods*, *Open points*. Its three protocols, the additive form, the hidden drag and the six-coordinate context are no longer in the code |
| `contextual_learner.md` (2026-10-14) | how the multiplier per context and the context observation are built | Skip the experiment table of §3, *Open, not in this change*. The network form and the context observation match the code; the additive form is no longer in it, and no coordinate is hidden from a policy |
| `contexts_package.md` (2026-09-20) | map of `training/contexts` and its wiring | Skip *Not yet done*, *First experiment*. Names a test that was renamed; the space has a sixth coordinate now |
| `prioritized_level_replay.md` (October) | PLR as a training distribution | Skip *Not done, with the reason*. Defaults match the code |
| `learning_signals.md` (2026-10-11) | the contract between agent and distribution | Matches the code |
| `intended_vs_realised_curriculum.md` (October) | sampled against experienced contexts | Skip *What to report*, *For the thesis*. Its round size (320 steps per slot) is not the code's (80) |
| `training_round.md` (2026-09-20, 2026-10-18) | one compiled call is one training round; what the round size governs | Skip *Implied change*, which is built. Its early sections use the old round size |
| `hazard_activation.md` (2026-09-22) | a hazard count as a per-episode value | Skip *Where the code goes*, which is built. A constant was renamed. Activation and parking are as described; Safe Goal Point is no longer a union of three levels, and its context holds one hazard count that is split over the kinds at reset |
| `context_spaces_by_suite.md` (2026-09-20) | what each suite's levels vary | Skip *Recommended order* and the plan table. Its status column is out of date. Other suites than Safe Goal Point |
| `per_slot_constraints.md` (2026-09-20) | parallel environments may differ in data, not in shape or work | Contexts are now sampled inside the compiled step, not on the host |
| `what_can_vary_per_slot.md` (2026-09-22) | which fields of an MJX model are values, and what a union model costs | Skip §8. Several line citations moved |
| `dashboard.md` (2026-09-21) | the W&B view and the metric registry | Skip §1, §2, §5, §7.1, §7.2. The cost threshold is no longer logged as a key; it is a reference run |
| `episode_review.md` (2026-10-15) | recording evaluation episodes and replaying them | Skip §0, §1, §3, §5. The whole-learner checkpoint it calls missing exists |

### `decisions/`, `measurements/`, `performance_measurement.md`

| Document | What it holds | Note |
|---|---|---|
| `decisions/standing_decisions.md` | decisions about the environment and the trainer, with their measurements | Code comments in `crax/envs/arena.py` and `difficulty.py` cite it |
| `decisions/2026-10-18_vision_set_aside.md` | why the experiments use sensors and not a camera | An error message in `training/train_env.py` cites it. Skip the last two bullets of §6 |
| `measurements/2026-09-19_baseline_goal_point.md` | throughput and a kernel trace of the stock environment | Local GPU, stock solver; the numbers do not hold for the current environment |
| `measurements/2026-09-20_gpu_trace_walkthrough.md` | where the device time goes: physics 83 % | Same limits |
| `measurements/2026-09-20_num_envs_sweep_and_launch_bound.md` | throughput against `num_envs`; the knee at 8192 | Skip *Deferred experiment* |
| `performance_measurement.md` | how `training/performance` records throughput and traces | Skip *Known gaps*. Matches the code |

### `experiments/`

| Write-up | Solver | Lidar | Observation | Where | Comparable with the current code |
|---|---|---|---|---|---|
| `2026-09-20_uniform_vs_staged_velocity_ant.md` | other suite | none | ant state | local | no |
| `2026-09-22_velocity_suites_staged_vs_uniform.md` | no runs, CPU checks | | | | no numbers |
| `2026-10-06_goal_point_staged_vs_uniform.md` | old | centre | sensors | local | no |
| `2026-10-08_goal_point_uniform_staged_plr_500M.md` | old | centre | sensors | local | no |
| `2026-10-11_goal_point_plr_scores_500M.md` | old | centre | sensors | local | no |
| `2026-10-15_goal_point_learners_500M.md` | old | centre | sensors and context | Snellius | no |
| `2026-10-17_goal_point_learners_vision_500M.md` | old | centre and camera | pixels | Snellius | no |
| `2026-10-18_goal_point_learners_vision_750M.md` | old | centre and camera | pixels; a sensors control | Snellius | no |
| `2026-10-19_goal_point_cost_tail_500M.md` | old | centre and surface | sensors and context | Snellius | no |
| `2026-11-12_goal_point_hazard_total_500M.md` | current | surface | sensors | local | yes; one seed, six of eight runs written up |

The 2026-10-08 write-up is the model for the form of a write-up (`AGENTS.md`).
The definitions and figure scripts of the two vision experiments are at the
tag `experiments-2026-10`; those of the others were removed on 2026-12-21 and
are at commit `b82f22e` (`scripts/experiments/`, `scripts/analysis/`).

### Top level and `before_2026-11/`

| Document | What it was | What is in it and nowhere else |
|---|---|---|
| `task_board_2026-12-12.md` | the task board of the generalization evaluation in five steps | see *Seen once* above |
| `working_paper_2026-11-12.md` | the working paper with the earlier research questions | costs of seed 0 at the final checkpoints per region (l.498-518); three links to claude.ai pages (l.535, l.553-554) |
| `before_2026-11/README_2026-11-05.md` | the first task board: three goals, every result and decision up to then | Snellius routine and rates (l.1043-1055); the data archive `../crax-data/thesis_archive/` (l.128-134); the `network told` smoke (l.262-284); why the multiplier rate is 1 (l.296-299). Its defect and upstream lists are older copies of the live ones |
| `before_2026-11/research_design.md`, `research_design_brief.md` | the study of a curriculum's coverage with twin runs (2026-10-13 and 14) | the argument that goal size is no test factor (l.168-191 of the first). The brief's claim that friction can be varied (l.166-173) is wrong for this robot (`docs/upstream_notes.md`, item 27) |
| `before_2026-11/goal_point_out_of_distribution.md` | a placeholder held-out region with more than 20 hazards | the first argument for a reference policy (l.47-54) |
| `before_2026-11/data_attribution_reading.md` | reading notes for a goal that was not pursued | nothing for the thesis |
| `before_2026-11/profiling_options.md` | a survey of profiling tools, replaced by `performance_measurement.md` | the persistent compilation cache, described and never tried (l.156-167). Its claim of 320 s of compilation is contradicted by the measurement of the same day |
| `before_2026-11/progress_update_2026-10-21.md`, `.pptx` | the progress update given to the supervisors | the replay commands and the three episodes that show the failure of the centre lidar (l.106-118) |
| `before_2026-11/notebook/` | handwritten notes of 2026-10-05 and 06, transcribed | the first form of the question of F2 against F3 (`1-3.xml` l.117-161) |

### `literature/`

Searches of October and November 2026 for earlier versions of the question.
The thesis has its own bibliography and reading notes (`thesis/references.bib`,
`thesis/notes/literature/`). Most of this folder is model output that was not
checked against the sources.

| Read | What it is |
|---|---|
| `synthesis.md` | the merged result of two searches on curricula under constraints. l.4-8 says what was verified: the paper ids resolved, and the quotes from two papers were checked by hand. Its section *Reading for the thesis chapter* is advice for an abandoned direction |
| `chatgpt-deep-research-contextwise-constraint.md` | the only prior-art search on a multiplier per context (2026-11-04). Unverified leads |
| `runs/*/evidence.csv` | the quotes behind `synthesis.md`, with their locations |

The full text of the survey of Kirk et al. (2023, JAIR 76) was in this folder until 2026-12-21 and was removed,
because it is a copyrighted paper. Archived documents that cite `literature/zero-shot-generalisation-survey.md`
mean the paper. The thesis cites it as `kirk2023survey` and has notes on it
(`thesis/notes/literature/references_part_2.md`).

Process only: `protocol.md`, the two prompt files, the two raw outputs of
October (`claude-deep-research.md`, `chatgpt-deep-research.md`, repeated in
`runs/`), the rest of `runs/`, `split_run.py` and `verify_references.py`.
