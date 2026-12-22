# Notes for the upstream author (Tristan)

Upstream bugs found, and every place where this fork changes the benchmark's
behaviour. Anything that changes a baseline, a wrapper or a model is added
here so that it can be raised with him. The numbers are stable: older
write-ups cite them ("item 25").

"Stock" and "the benchmark's own" mean upstream at this fork's fork point,
`e0c441c` (2026-09-19). Upstream's `main` has moved since (item 30). Paths
that start with `archive/` are documents written for earlier designs
(`docs/archive/`).

1. `get_environment("safe_velocity_*", level=n)` ignored the level since
   upstream `583e7fd` (May 2026): stock level-2/3 velocity results since then
   are level 1. Fixed in `crax/envs/difficulty.py`.
2. `crax/fluid.py` `jp.clip(a_min=)` broke the swimmer on the installed JAX.
   Fixed (`min=`).
3. *Replaced 2026-12-21 by item 32.* Until then goal-point was a union model
   of the benchmark's three levels: hazard size within a group was the union's
   max (level 3's discs 0.4 not 0.35, solid cylinders 0.3 not 0.25), and every
   level carried 30 hazard bodies (12 collidable). Measured cost of that model:
   85 k SPS vs 228 k for the stock level-1 model at 8192 envs (2.7×), the same
   for every layout — parked collidable hazards cost what active ones do. The
   model of item 32 has 20 hazard bodies (8 collidable); not measured yet.
4. Goal's `goal_type` default changed cube → cylinder (the context's
   `goal_size` needs it). `SafeGoal` now raises for any other goal type.
5. Circle level 1 observes 60-d (hazard blocks present, zero-valued); stock
   level 1 observed 28-d. Levels 2–3 were 60-d already.
6. Stock `training/curriculum.py` warm-starting circle L1 → L2 copies a 28-d
   policy onto a 60-d observation (the restore in
   `training/agents/ppo/train.py` checks only the normaliser) and raises.
7. Button's cylinders are `cube` groups under MJX (stock; now visible as
   `active_collidable_cubes`).
8. Stock `AutoResetWrapper` never re-samples a layout: each slot's layout is
   frozen for the whole run. Affects the paper's baselines.
9. Stock `train_curriculum.py` restarts `train()` per level, which resets λ at
   every switch — the paper's curriculum results include that reset.
10. The paper says Point control dt 0.008 s; the code has 0.02 × 4 = 0.08 s.
    The robot's XML has `timestep="0.002"` (× 4 = the paper's 0.008); the
    constructor of `SafeGoal` overrides it with 0.02.
11. Stock goal has `goal_count: 2` but the compass observes only goal 1 (a
    `TODO` in `safe_goal.py`). This fork sets `goal_count: 1`
    (`crax/envs/difficulty.py`; `archive/decisions/standing_decisions.md`); is
    two intended?
12. The arena walls of goal and push were hazards: in the lidar as
    centre-points, compass candidates, 3 per contact step. Now a fence
    (`archive/decisions/standing_decisions.md`). Changes the observation contents and cost of both suites.
13. Goal's hazard placement never fails: when no candidate fits it nudges and
    clips, so overcrowded layouts (hazards overlapping) are silent. Level 3 is
    at the limit — 4 % of its resets have one overlapping pair (with the union
    model's 0.4 m discs; stock L3 has 0.35 m). For the hazards of item 32 it is
    rare. At 20 hazards about 0.06 % of 70,000 layouts have an overlap: 40
    times a solid cylinder over a flat disc, by at most 6 cm, and once two
    cylinders, by 3 mm. None in 40,000 layouts at each of 16 to 19 hazards
    (hazard positions only, 2026-12-22). None in 1,000 layouts at 8 to 15
    hazards (`scripts/analysis/layout_overlaps.py`, 2026-12-21). Hazards are
    fixed bodies, so the simulator does not push overlapping ones apart.
    Accepted by Seppe on 2026-12-22, with the goal of item 31; the thesis does
    not mention either.
14. On every suite whose episodes run to the step limit (goal, push, circle,
    button …), all parallel environments reset together and stay in lockstep,
    so each PPO batch is one slice of the episode rather than a sample of it,
    and `episodic/*` is only ever logged at the common reset. Affects the
    paper's baselines on those suites; the fix is a random initial step offset
    per slot.
15. `training/logger.py` `MetricsLogger` has a data race: its
    `jax.debug.callback`s run on a pool of threads and share unlocked buffers,
    so a round can be flushed with part of its `episodic/*` values (Known
    defects). It was not seen in 11,564 rounds of real runs. Fixed here on
    2026-12-22 with one `threading.Lock` around the three `update_*` bodies.
16. The compiled training round's only per-round input is `env_state`, so a
    curriculum's parameters φ travel in `env_state.info` and the context
    wrapper has to lift them out before the vmapped stack (they have no slot
    axis). A per-round-parameters argument on `training_step` /
    `generate_unroll` would make this by construction.
17. `post_step_fn` (the hook every constrained agent updates its multiplier in)
    now receives the round's `Transition` as a third argument
    (`ppo/train.py`), so PPO-Lagrange reads the batch's cost from the recorded
    transitions rather than from the loss's minibatch metrics; the other four
    agents accept and ignore it. Same numbers; one source.
18. A context run's observation is `{"sensors": o, "context": ω}`, produced by
    a wrapper outside the auto-reset (`training/contexts/observation.py`), and
    its critics always read ω. The environments are untouched; a stock run
    still observes the flat vector. The post-training rollout and video
    (stock environment) cannot feed such a policy, so a context run requires
    `--skip_rollout --skip_video`.
19. *Withdrawn 2026-11-10.* `GpuPixelObservationWrapper` had been changed to
    keep the parts of a dict observation in `pixels+state` mode, for context
    runs from pixels. Those runs were removed, and the wrapper is the
    benchmark's own again (the change is at the tag `experiments-2026-10`).
20. The DrQ random translation is applied per minibatch (`minibatch_step`)
    instead of to the whole round's data (`sgd_step`): the same distribution
    of shifts, one per trajectory per pass, and the translated copy in memory
    is one minibatch rather than the round — at 655 360 transitions of pixels
    the round's copy alone was ~48 GB (2026-10-18). `training/agents/ppo/train.py`.
21. `--lagrangian_coef_rate` is applied once per round, so the same value
    moves λ eight times as far per environment step at 1024 environments and
    4 minibatches as at 8192 and 32 (`archive/design/training_round.md`). Should the
    flag be defined per environment step? We matched by hand (rate ⅛) for now.
22. `checkpoint.load` restored a GPU-trained checkpoint with its saved
    `cuda:0` sharding on a machine without a GPU (Brax 0.12.3 maps the
    restore args over the step metadata, which never matches the tree, and
    falls back); fixed by mapping over `metadata.item_metadata`
    (2026-10-16). `training/checkpoint.py`.
23. `requirements-pinned.txt` pins jax 0.6.0; the working environment is
    jax 0.10.1 (`scripts/snellius/requirements.lock` is what Snellius runs).
24. The goal-point hazard lidar is one array over all hazards, closeness of
    the nearest centre per sector: a flat disc and a solid cylinder give the
    same reading, and the episodes that cost 10× the budget are the agent
    pressing into a gap closed by two solids it cannot distinguish from
    passable ones (`archive/decisions/2026-10-18_vision_set_aside.md` §2). A camera
    did not change the failure (§4). Did he see evaluation-to-evaluation
    swings of 2–5 goals in his vision training? The candidates considered then
    (kind and extent in the lidar; memory; a contact-duration cost) each change
    the benchmark and are his call.
25. **Goal-point's hazard lidar reads surfaces by kind**: two arrays of 16
    sectors, the flat hazards' and the solid hazards', each the closeness of
    the nearest surface over the arc it subtends (78-dimensional observation).
    Built for the cost-tail experiment (2026-10-19) as an option; since
    2026-12-21 it is the only hazard lidar of goal-point here, and the
    benchmark's lidar of item 24 is removed from this fork. Also:
    the evaluator logs the median episode cost and the share of episodes over
    1× and 4× the budget whenever the agent hands it a budget (`CostTail`);
    PPO-Lagrange does, the others could. (A memory trace built for the same
    experiment was removed; tag `experiments-2026-10`.)
26. **Drag** (2026-11-11): goal-point's context has a sixth value, `drag`,
    which multiplies the damping of the robot's two slide joints
    (`crax/envs/safe_goal.py`, `_system_in`). The default is 1, which is the
    benchmark's physics unchanged (checked on CPU: positions identical bit for
    bit over 100 steps of 256 robots, same steps per second), so stock runs are
    as before. Until 2026-12-21 no policy observed it; since then it is
    one of the two values of goal-point's context (item 32), and a
    context-conditioned policy receives it. `PipelineEnv.pipeline_step` takes an optional system to step
    for it (`crax/envs/base.py`); without one it steps `self.sys` as before.
27. The friction coefficients of the goal model have no effect on the point
    robot: it moves on two slide joints and has no vertical freedom, so its
    contact with the floor carries no force (measured 2026-11-11: speed
    unchanged to three decimals from 0.05 to 2 times the friction). The
    `friction="1 0.01 0.01"` on the robot's geom is inert. Is that
    intended? The constructor's `max_velocity` is stored and never read.
28. **Goal-point's solver changed from CG to Newton** (2026-11-11,
    `known_defects.md`). At the stock setting, CG with 4 iterations and a
    0.02 s step, a robot pressed against a wall or a solid hazard is kicked at
    10 to 70 m/s: under blind full thrust 86 % of episodes had a kick and 5 %
    ended outside the fence. With Newton at the same 4 iterations: 0.2 % and
    none, for 13 % fewer steps per second on a GPU. The cost of the same
    behaviour more than doubles, because a kicked robot stops paying for the
    hazard it was pressing on. MJX's documentation recommends Newton on GPU,
    and ant, humanoid, height and lift already use it; push, circle and button
    still use CG at 4 iterations and are untested here. Goal-point also
    reports the steps a robot spends outside the fence as the metric
    `outside_arena`. Was CG a leftover from MJX 3.0, which had no Newton?
29. `tests/test_point_push_goal.py` and `tests/test_pixel_observation.py`
    fail on the code of the fork point (59 failures and errors): the first
    instantiates the abstract `SafePush`, the second calls
    `envs.get_environment(vision=True)` without `num_envs`. Upstream deleted
    both on 2026-10-01 (`90ef1c1`); here they fail until the next merge.
30. **This fork is behind upstream** (checked 2026-12-21 against `upstream/main`
    as last fetched, tip `7c12acd` of 2026-10-10): 44 commits since the fork
    point `e0c441c`. One of them changes the cost of goal-point: upstream
    `51bb031` (2026-10-01) gives `pipeline_step` an `accumulate_contacts`
    argument and goal-point passes it, so a touch of a solid hazard at any of
    the four physics substeps of a step counts. This fork reads the contacts
    after the last substep only (`crax/envs/hazards.py`,
    `compute_hazard_costs`). The difference in cost was not measured. A merge
    will conflict with item 26: the third parameter of `pipeline_step` is
    `sys` here and `accumulate_contacts` upstream.
31. Read from the code on 2026-12-21: when no try finds a free
    spot for a respawning goal, it is placed at the first object's position,
    which is the robot's (`crax/envs/env_utils.py`, `crax/envs/safe_goal.py`;
    stock code). Nothing reports it. In the environment of item 32 it does not
    happen in practice: at 20 hazards a quarter of the arena is free, so all 100
    tries fail with a chance of about 10⁻¹³ (measured as in item 13). (Two other observations recorded here on
    that day were about the union model of item 3 and went with it.)
32. **Goal-point is the environment of the thesis** (2026-12-21;
    `thesis/chapters/empirical_analysis.tex`, "Environment"). Its context is
    (hazard count, drag). The model holds 12 flat discs of radius 0.4 m and 8
    solid cylinders of radius 0.3 m, the sizes and largest counts of the
    benchmark's levels 1 and 2. A hazard count from 0 to 20 is split over the
    two kinds when an episode starts, every split equally likely, and the rest
    are parked. The benchmark's three levels are gone: there is one level,
    whose default context is all 20 hazards at drag 1. There are no flat
    squares and no solid cubes (the benchmark's level 3). The goal radius is
    0.2 m at every hazard count (the benchmark: 0.2, 0.18 and 0.16 by level).
    A stock run of goal-point in this fork (`--context_distribution none`)
    therefore trains on 20 hazards and is not a level of the benchmark.
    Upstream's later commits are not merged (item 30): this fork is kept as
    the code of the thesis. Asking for a level a task does not have now
    raises; stock code printed a warning and built the environment from the
    constructor's defaults, which for goal-point is 8 flat discs of radius
    0.3 m.
33. **Half of the turn action of the point robot does nothing, and the gyro
    reads a limit cycle** (measured 2026-12-21 on CPU, goal-point without
    hazards, 25 steps; the same on the stock code of the fork point). A turn
    command of 0.5 or less in size turns the robot at 0.005 rad/s; 0.6 gives
    0.82 rad/s, 0.8 gives 1.17 and 1 gives 2.99. Inside that dead zone the yaw
    velocity alternates between +1.96 and −1.96 rad/s at every physics step,
    so the heading does not change over the four physics steps of an action,
    and the gyro in the observation reads a constant ±1.96 rad/s while the
    robot does not turn. The yaw actuator is a velocity servo
    (`crax/envs/assets/safe/point.xml`), and the constructor runs the model at
    a time step of 0.02 s where its XML says 0.002 (item 10). Is the servo
    stable at 0.002? Trained policies reach many goals, so they have learnt to
    turn with large commands; what the dead zone and the gyro reading cost
    them is not known. **Changed here on 2026-12-21** (Seppe's decision): the
    turn actuator of goal-point is a torque proportional to the command,
    0.015 N m at a full command, which is the servo's largest torque. The
    robot turns at 3 rad/s times the command, its largest turning rate and
    its forward motion are the benchmark's, and the gyro reads the turning
    rate (`experiments/2026-12-21_turn_actuator.md`). The other suites with
    the point robot use other model files and keep the servo. Seen in the same check and not looked into: at a reset
    the accelerometer in the observation reads about (132, −566, 9.81) m/s².
34. Read from the code on 2026-12-21: the constructors of the environments take
    `**kwargs` and ignore what they do not know (`SafeGoal.__init__`;
    `crax/envs/__init__.py` hands the same arguments to the environment and to
    its adapter). An option that no longer exists, passed with
    `--env_kwargs`, builds without an error and has no effect. Fixed for Safe
    Goal on 2026-12-22: its constructor no longer takes `**kwargs`, so an
    unknown option is a `TypeError`. The other suites still take them; several
    read their options from `kwargs`.
35. **An episode's metrics lose its first step.** `EpisodeWrapper.step`
    (`crax/envs/wrappers/training.py`) adds the step to `episode_metrics` and
    then multiplies by `1 - prev_done`, so the first step after a reset is set to
    zero. Every episode but an environment's first reports a length of 999, and
    its return and cost miss that step. Brax does the same. Not changed here:
    the effect on return and cost is at most one step in a thousand. This fork
    counts an episode's transitions itself (`training/contexts/episodes.py`),
    because SCG has to recognise an episode that ran its full length.
36. **Running observation statistics break when an input starts to vary late, and
    the first acceleration after a reset distorts them.** Brax's normaliser, which
    CRAX uses, has a smallest standard deviation of 10⁻⁶ and no clipping. An input
    that was constant so far is then divided by 10⁻⁶ when it first changes
    (`known_defects.md`). The first acceleration after a reset is in the hundreds
    (item 33), which kept the standard deviation of the acceleration at 13 to 20
    where a trained policy's own is 2 to 3. **Changed here on 2026-12-22** (Seppe's
    decision), for goal-point only: every sensor is observed as its reading divided
    by a fixed limit, cut off at −1 and 1. The limits are 10 m/s² (acceleration),
    3 m/s (speed), 5 rad/s (turning rate), and 0.5 (magnetic field, its strength in
    the model). The lidars and compasses already lie in [−1, 1] and are unchanged.
    Measured over 25 contexts (0 to 20 hazards, drag 0.5 to 1.5), with a trained
    policy (100,000 steps) and with random actions (62,500 steps): speed at most
    2.8 m/s, turning rate at most 4.8 rad/s, 98% of the accelerations within
    ±5 m/s² with spikes up to 153. The runs of the thesis pass
    `--normalize_observations false`; the option and its default are unchanged.
    Kidziński et al. (2018, arXiv:1804.00361, Section 8.1.3) report the same fault
    with PPO and also replaced the statistics by constants. What it costs under
    Uniform sampling, one seed: about 5% of the return on the training contexts
    at a similar cost (`experiments/2026-12-22_sensor_scaling.md`).
37. **The reward critic and the cost critic initialised with identical weights.**
    In `training/agents/ppo/train.py`, `key_cost_value` is split from
    `global_key`, then never used: `cost_value_network.init` received
    `key_value`, the same key as `value_network.init`. Fixed here on 2026-12-22
    to pass `key_cost_value`.
