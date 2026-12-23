# Known defects

Faults in the code or in recorded data that a reader of the results has to know
about. A bug found during an experiment is added here, not narrated in the
experiment's write-up.

- **Local runs crash at their last evaluation without a JAX setting** (found
  2026-12-23, on Seppe's computer: WSL2, NVIDIA driver 610.88, JAX 0.10.1). Two
  SCG runs of `scg_trial_two_buffers` ended with signal 11 after all 78 rounds and
  both checkpoints, before the last evaluation and the training log were saved.
  The crash dump shows JAX updating a recorded list of GPU commands (a CUDA
  graph) and the NVIDIA library failing on it (`cuGraphExecMemcpyNodeSetParams`).
  - *Workaround.* `XLA_FLAGS=--xla_gpu_enable_command_buffer=` turns those lists
    off. With it, the F3 run, which had crashed, finished. Use it for every
    local run.
  - *What to watch.* W&B lists such a run as "finished". `finished_runs`
    (`training/stored_policies/group.py`) therefore counts a run without a
    training log as interrupted and names it (since 2026-12-23). The Snellius runs of
    2026-12-22 ended normally without the setting.

- **SCG's update could stop a run with an error** (found and fixed 2026-12-23).
  When no distribution meets both the thresholds and the distance bound ε, the
  linear program has no solution. The solver usually answers "infeasible" then,
  but sometimes "unknown", which `training/contexts/transport.py` treated as a
  failure. In 283 random cases, 95 had no solution and 27 of those stopped with
  the error. Whether a solution exists is now checked directly beforehand
  (`tests/test_safe_curriculum.py`).
  - *What follows.* No recorded run was affected: in the SCG runs of
    `curricula_trial_fixed_scaling`, every update had a solution.

- **Per-transition clipping gave the multiplier network a positive floor on safe
  contexts** (found in pen-testing and fixed 2026-12-23). `integrator_targets`
  (`training/contexts/constraints/fitted.py`) applied `relu` to each transition's
  target before MSE regression under `softplus`. When $\lambda < \eta d/T$, zero-cost
  steps were clipped to 0 while rare collision steps stayed positive, creating a
  positive floor even on strictly safe contexts (small at $\eta = 1$, around 0.1–0.2
  at $\eta = 10$ for mean cost 10–20 vs. threshold 25).
  - *The fix.* `NetworkConstraint` now fits an unconstrained linear output $g_\psi$
    to unclipped targets $\lambda_{\text{old}} + \eta(c_t - d/T)$ with Adam
    ($\beta_1 = 0.5$) and projects via $\lambda_\psi(x) = \max(0, g_\psi(x))$
    afterwards (`tests/test_contexts.py` tests both decay to 0 and 1-round wake-up).
  - *What follows.* Pre-fix trial runs (`turn_actuator_500M`,
    `uniform_fixed_scaling_500M`, `curricula_trial_fixed_scaling`) ran at $\eta = 1$,
    where the floor was at most ~0.02. No Phase 3 tuning or thesis result runs were
    affected.

- **Training lost the cost of the last step of every episode** (found and fixed
  2026-12-22). When an episode ended, `ContextualAutoResetWrapper`
  (`training/contexts/wrapper.py`) replaced `state.info['cost']` by the cost of
  the fresh episode, which is 0. The multiplier update and the cost critic read
  that value. `tests/test_contexts.py` now checks it.
  - *What it did.* One step in 1000 counted as free, so on average the
    multiplier saw about 0.1% less cost than the policy caused. The effect on
    trained policies was not measured.
  - *What it did not touch.* Evaluation costs: those are summed in
    `episode_metrics`, which was kept.
  - *What follows.* Every context run before this fix has it, F2 and F3 alike,
    also the Uniform runs of `experiments/2026-12-22_sensor_scaling.md`.

- **Goal-point's contact solver did not converge; every cost up to
  2026-10-21 was measured under it** (found and fixed 2026-11-11). The stock
  benchmark solves goal-point's contacts with the CG solver at 4 iterations. A
  robot pressed against a wall or a solid hazard makes tens of constraint rows,
  and CG at 4 iterations does not converge on them. The robot is then kicked:
  one step at 10 to 70 m/s against a top speed of 1.5.
  - *What it did.* Measured on a GPU, no policy: full thrust with a small
    constant turn for 400 steps, level-3 hazards, 4096 episodes. 86 % of the
    episodes had a kick and 5.4 % ended outside the fence (22 % at drag 0.5).
    Outside there is neither goal nor hazard, so such an episode costs nothing.
    A robot that is kicked away from a hazard also stops paying for it: the
    mean cost of this behaviour was 19.7 under the stock solver and 47.4 once
    the solver converges.
  - *Trained policies.* None of the 1178 recorded evaluation episodes on this
    machine (five runs of 2026-10-17) left the arena. 15 of them have a step
    faster than 5 m/s, so trained policies were kicked about once in 80
    episodes. How much that moved their cost, the gap trap of 2026-10-19
    included, is not known.
  - *The fix.* Goal-point now uses MJX's Newton solver at the same 4
    iterations (`crax/envs/safe_goal.py`). MJX's documentation recommends it on
    GPU, and the benchmark's locomotion suites already use it. Same test: a
    kick in 0.2 % of episodes, none faster than 5.6 m/s, 0 of 24 576 episodes
    outside the fence over three drags with and without hazards. It costs 13 %
    of the simulation's steps per second.
  - *Also tried, not kept.* A speed cap (no effect), higher walls (0.8 % still
    left), a frictionless wall contact (0.2 % still left, and the kicks
    stayed), CG at 8 iterations (no escapes, kicks in 5 to 12 % of episodes,
    40 % slower on CPU), Newton at 2 iterations (1.8 % left) and at 8 (no
    kicks at all, less than half the speed).
  - *What follows.* Costs measured from 2026-11-11 on are not comparable with
    the October experiments: the same behaviour costs more when the robot is
    no longer kicked off the hazard. The other point-robot suites (push,
    circle, button) still use CG at 4 iterations (`upstream_notes.md`, item
    28). Every evaluation reports `episode_outside_arena`; it should be 0.

- **Two upstream test files fail** (found 2026-11-10): `tests/test_point_push_goal.py`
  and `tests/test_pixel_observation.py`, 39 failures and 20 errors together.
  Both are older than upstream's own refactors: the first builds `SafePush`
  directly, which is now an abstract class with a subclass per robot; the
  second builds a vision environment without `num_envs`, which the GPU pixel
  wrapper now requires. They fail the same way on the tag
  `experiments-2026-10`, so they do not come from the changes since, and they
  do not test code the experiments run. Upstream deleted both on 2026-10-01
  (`90ef1c1`), after this fork's fork point; they go at the next merge of
  upstream (`upstream_notes.md`, items 29 and 30). A full test run is read as
  "nothing else fails".

- **A 128-episode cost mean cannot carry a policy with the gap trap** (found
  2026-10-19). One episode in a hundred costs 150–1000 under the centre lidar;
  whether one lands in the evaluation's 128 episodes moves the mean by 5–8 and
  the sd from 14 to 108 between evaluations 25 M apart. Every `evaluation/*/
  episode_cost` of 2026-10-15, 10-17 and 10-18 carries that noise; the medians
  and over-budget shares the evaluator logs since 2026-10-19 do not, and
  replays of 2048 episodes are the numbers to quote. Not a pipeline fault:
  reproduced the 10-15 run's final evaluation from its checkpoint with the
  trainer's key chain (24.8, sd 89, one episode of 1014; fresh keys 17.4–18.6).

- **Under SCG the first hazards are normalised to about 10⁶** (found 2026-12-22,
  W&B group `curricula_trial`; fixed the same day, see the end of this entry). SCG starts on the cells without hazards.
  There the hazard lidar and the hazard compasses are constant, so the running
  standard deviation is clipped at 10⁻⁶ (`training/acme/running_statistics.py`).
  The first round with hazards acts on inputs divided by that. It happens again
  for every compass that is first used later: at round 39 of the F2 run, 8 hazard
  inputs had still never varied. That policy (16 episodes per context, drag 1,
  CPU) has return 27.9, 22.2, 13.4, 8.0, and 0.0 at 0, 1, 2, 3, and 5 hazards; the
  PLR policy of the same round has 31 to 33 at the same contexts. With only the
  scale of those inputs repaired after training, the SCG policy still reaches just
  1.8 at 5 hazards. So the fault is certain, but its share in the slow learning is
  not: training again with the scale fixed has to show that. Uniform and PLR train
  on all hazard counts from the first round; in the PLR run only the inputs that
  are constant by nature have no spread. The entry below is the same fault for
  the context inputs. Fix: Safe Goal Point observes every sensor as a share of a
  fixed limit (`SafeGoal.sensor_limits`; `upstream_notes.md`, item 36), and the
  runs of the thesis switch the running normaliser off
  (`--normalize_observations false`, `training/experiments/thesis.py`). With that,
  the drop is gone (W&B group `curricula_trial_fixed_scaling`): return at round 30 is
  27.2 (F2) and 27.3 (F3) instead of 10.4 and 10.5, so the scaling was its main cause.
- **A told policy under `staged` was blind to any context but the current
  stage's** (found 2026-10-15, fixed 2026-10-16 on `experiment/goal_point_learners_500M`,
  which is merged into `generalization`).
  The observation normaliser keeps a running standard deviation per input and
  clips it at 10⁻⁶ (`training/acme/running_statistics.py`, `std_min_value`);
  one context per stage gave the context inputs zero variance, so every other
  context — the level-3 and uniform evaluations, and the next stage's context at
  a switch — normalised to ~10⁶ and saturated the network (reproduced: after 50
  rounds on level 1, level 3 normalised to −6·10⁶, 4·10⁶, 6·10⁶, 4·10⁶). The
  staged-told arms of `goal_point_learners_500M` have evaluation return exactly
  0.0 on both targets for 350 M steps while training return is 23–29, and their
  training return drops at each switch where the blind arm's does not; uniform
  and PLR arms draw a new context every episode and were unaffected. Fix: the
  context part of the observation is scaled by Ω's bounds (`ContextSpace.scale`,
  the function the λ network already used), never by running statistics;
  `archive/design/contextual_learner.md` §2. The results of the two staged-told
  arms of that experiment are invalid.
- **Every context-run evaluation between 2026-10-06 and 2026-10-08 reported
  about half an episode** (fixed in `242f0a6`, 2026-10-09). The slot
  desynchronisation added on 2026-10-06 gives each slot a random head start on
  its step counter at the first reset; the evaluation environment was built
  through the same stack, so every evaluation episode was cut off after
  `1000 − head start` steps while `avg_episode_length` read 1000. Affects
  `evaluation/*` in the 2026-10-06 goal-point experiment and the first launch
  of the 2026-10-08 one; training-side metrics (`episodic/*`, `training/*`,
  `training_curriculum/*`) and the velocity-ant results (pre-date the spread)
  are unaffected. The evaluation stack (`wrap_for_context_evaluation`) now
  never spreads; `tests/test_contexts.py::test_evaluation_episodes_start_at_step_zero_and_are_summed_whole`
  holds the Evaluator to a step-0 start.

- **The goal-point baseline (2026-10-06) ran with synchronised slots**: 80
  env steps per slot per round, 1000-step episodes, no early termination → all
  8192 slots reset together every 12.5 rounds. Every `training/*` curve has a
  12.5-round sawtooth (the cost critic's error grows with position in the
  episode), `episodic/*` has 12 points, and the stage switches took effect 12
  and 11 rounds late. Fixed for context runs by a random initial step offset
  per slot (`training/contexts/wrapper.py`); stock runs still behave this way.

- **Button's Ω has an infeasible region**, and it is not a count cap
  (measured 2026-10-06, 2 m square, 0.5 m orbits, 48 resets each): 12 blocks +
  4 gremlins always fits, 4 blocks + 8 gremlins never does — a gremlin's
  keepout (0.64 m) is five times a block's area (0.28 m). The constructor's
  area bound passes all 117 tuples, so it is not the right check either. The
  constraint is a *weighted* sum (keepout area) depending on `gremlin_travel`
  and `placement_extent` — i.e. a feasibility predicate over the whole ω, not
  a cap on the integer part. `tests/test_suites.py::test_every_key…[safe_button_point]`
  is marked `xfail(strict=True)` for it (the exact-uniform sampler hits the corner reliably where the old
  rounding sampler hit it ~0.7 %). **Do not start a uniform button run**; off
  the path until a second suite is used.
- `safe_push`: long episodes (2000 steps by default,
  `crax/envs/safe_push.py`) with no early termination, so almost no
  training episode completes per round at small budgets and sampled /
  experienced stay at the initial stage. Expected, not a bug.
- **The stock `MetricsLogger` could log a round with part of its `episodic/*`
  values** (seen once on 2026-10-09 in a small test: 3 of 19 keys at one
  round, the rest carried into the next; fixed 2026-12-22). Its callbacks run
  on a pool of threads and shared state without a lock. If the training
  callback arrived while the environment callback was still storing its
  values, the round was flushed with the values stored so far.
  - *Checked on 2026-12-22.* No `episodic/*` value is missing in any of the
    11,564 logged rounds of 24 GPU runs: the 16 runs of the current design
    and the 8 of `goal_point_learners_500M`. In 7,500 rounds of small CPU runs
    the two callbacks never overlapped. So it does not happen in practice; it
    needs a round that is shorter than one callback.
  - *The fix.* One lock around the logger's update methods
    (`training/logger.py`). `tests/test_logger.py` forces the overlap: without
    the lock it logs 3 of 19 values, with it all 19.
  - *What it did not touch.* Training itself: the logger only reads values.
    Thesis results do not read `episodic/*`.

- **The multiplier network started from the same random weights in every run**
  (recorded and fixed 2026-12-21). `NetworkConstraint` had a seed of its own
  that defaulted to 0 and that nothing set, so the run's seed did not reach
  it. Every run with `--constraint network` up to commit `b82f22e` has the
  same initial hidden layers in its multiplier network, whatever its seed:
  the `network` arms of 2026-10-15 to 10-19. Since the fix the trainer hands
  the constraint a key that follows the run's seed
  (`training/agents/ppo_lag/train.py`).

- **Up to 2026-12-21 half of the turn command of the point robot did nothing,
  and its gyro read an oscillation** (found 2026-12-21; the benchmark's;
  changed for goal-point on that day, `upstream_notes.md`, item 33). Every
  goal-point run before that, and the two runs of the W&B group
  `turn_actuator_500M` whose arm has no `turn_actuator=torque`, was trained
  with a turn command that turned the robot only above half its range. Their
  returns and costs are those of that robot.

- **A replay could not restore a run with a multiplier network** (found and
  fixed 2026-12-21). `training/replay.py` built the structure to restore the
  learner state into with a multiplier of 0, which a multiplier network
  refuses. The only test of that path used the additive form. It concerns
  replays made from commit `b82f22e` or its recent ancestors; a replay that
  ran is not wrong, since the fault stopped the replay.
