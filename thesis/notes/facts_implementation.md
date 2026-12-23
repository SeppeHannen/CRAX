# Implementation fact sheet — CRAX fork, branch `generalization` (HEAD 3786d1f)

Read-only extraction. Paths are relative to the root of the repository; references are `path:line`.
The paths and line numbers are those of commit `3786d1f` (tag `before-thesis-cleanup-2026-12`). Since then `docs/acl/` moved to `docs/archive/`, and `known_defects.md`, `upstream_notes.md` and `access.md` moved to `docs/`; `docs/archive/README.md` lists the renames.
Setting: `safe_goal_point`, `hazard_lidar="surface_by_kind"`, `--alg ppo_lag`, a context run.
Marks: **DERIVED** = my arithmetic from cited constants (no repository code was run); **DOC≠CODE** = repository sources disagree, the code wins; **NOT FOUND** = not in the repository.
Short names after first mention: `safe_goal.py`, `hazards.py`, `env_utils.py`, `arena.py`, `difficulty.py`, `base.py`, `wrappers/training.py` are under `crax/envs/`; `point.xml` = `crax/envs/assets/safe/point.xml`; `ppo/…`, `ppo_lag/…` are under `training/agents/`; `config.py`, `train_env.py`, `acting.py` under `training/`; `registry.py`, `space.py`, `protocol.py`, `setup.py`, `wrapper.py`, `learner.py`, `networks.py`, `training_curriculum.py` under `training/contexts/`; `network.py`, `fitted.py`, `constraints/additive.py` under `training/contexts/constraints/`; `…replay.py` = `training/contexts/distributions/prioritized_level_replay.py`; `generalization.py` = `scripts/experiments/generalization.py`; documents are under `docs/acl/` (`design/`, `decisions/`, `experiments/`, `measurements/`), `2026-11-12…md` = `docs/acl/experiments/2026-11-12_goal_point_hazard_total_500M.md`. A bare `:NN` continues the file cited just before it; in §18, §22 and §23 a bare `:NN` always means the file named in the section's first line.

## 1. Observation

Flat vector of **78** entries (62 with the stock `centre` lidar): `crax/envs/safe_goal.py:1070-1079`, size `12 + 16·(1+2) + 2 + 8·2` at `:1147-1155`, doc `:57`.

| index | part | dim | definition |
|---|---|---|---|
| 0–2, 3–5, 6–8, 9–11 | accelerometer, velocimeter, gyro, magnetometer | 3 each | MuJoCo sensors on site `agent` (`crax/envs/assets/safe/point.xml:34-37`), copied raw from `sensordata` (`safe_goal.py:814-834`); no scaling in the environment |
| 12–27 | goal lidar | 16 | centre-based, see below |
| 28–43 | hazard lidar, passable kinds (flat discs + flat squares) | 16 | surface-based |
| 44–59 | hazard lidar, solid kinds (cylinders + cubes) | 16 | surface-based |
| 60–61 | goal compass | 2 | unit vector to the (only) goal in the robot frame (`:836-855`) |
| 62–77 | hazard compasses | 8×2 | unit vectors to the 8 nearest **active** hazards of any kind, by centre distance, nearest first; zeros when fewer than 8 are active; no distance, no kind (`:1039-1067`) |

- Lidar: 16 sectors of 22.5°, range 3.0 m (`:134-135`); robot frame, heading = `qpos[2]` (`:1184-1186`); sector 0 starts at the heading, angles counter-clockwise (`:1098-1101`).
- Goal lidar (`:868-926`): `v = max(0, 3 − d)/3`, `d` = distance to the goal **centre**; sector `b = floor(θ/22.5°)` gets `v`, sectors `b+1`, `b−1` get `α·v`, `(1−α)·v` with `α = frac(θ/22.5°)` (aliasing hard-coded, `:860`; the constructor's `lidar_alias` `:136` is ignored).
- Hazard lidar, `surface_by_kind` (`:1083-1117`; verbatim `:1104-1116`, blank lines dropped):

```python
        surface_distance = jp.maximum(centre_distance - radius, 0.0)
        closeness = jp.clip((self._lidar_max_dist - surface_distance) / self._lidar_max_dist, 0.0, 1.0) * activation  # [H]
        half_angle = jp.arcsin(jp.clip(radius / centre_distance, 0.0, 1.0))  # [H] the arc the footprint subtends
        # [H, B]: angular distance from each sector's centre to the hazard's bearing, wrapped
        offset = jp.abs(jp.mod(sector_centres[None, :] - bearing[:, None] + jp.pi, 2.0 * jp.pi) - jp.pi)
        # Full reading inside the arc, fading to 0 over one sector beyond it
        coverage = jp.clip(1.0 - (offset - half_angle[:, None]) / bin_size, 0.0, 1.0)
        readings = closeness[:, None] * coverage  # [H, B]
        solid = self._hazard_is_solid[:, None]
        passable_lidar = jp.max(jp.where(solid, 0.0, readings), axis=0)
        solid_lidar = jp.max(jp.where(solid, readings, 0.0), axis=0)
```

  For hazard h: closeness `c_h = clip((3 − max(d_h − r_h, 0))/3, 0, 1)·a_h`; it fills every sector whose centre lies within `asin(r_h/d_h)` of its bearing and fades linearly to 0 over one further sector; a sector reads the **maximum** over the hazards of that kind (= nearest surface). `r_h` is the placement footprint: cylinder radius, cube `√2·half-extent` (`crax/envs/hazards.py:162-164, 260-261`). Inactive hazards read 0; the fence is in no lidar (`crax/envs/arena.py:3-6`).
- A context run observes the dict `{"sensors": 78-vector, "context": ω (6)}` (`training/contexts/observation.py:26-46`).
- Normalisation: **yes for the sensors**. Running mean/std (`training/acme/running_statistics.py:90-198`), `(x − mean)/std`, std clipped to [1e-6, 1e6], outputs not clipped (`:94-95, 201-217`); on by `--normalize_observations` default True (`training/config.py:175`, `training/agents/ppo/train.py:511-513`); statistics updated once per round from that round's observations, before SGD (`ppo/train.py:711-716`); applied inside each network to the `sensors` part (`training/contexts/networks.py:113`). The context part is never run-normalised: it is scaled to [−1, 1] by the declared bounds (`networks.py:112`, `training/contexts/space.py:91-104`).

## 2. Action

- 2 actions (`crax/envs/base.py:172-174`; two actuators, `point.xml:45-46`), policy output tanh-squashed into (−1, 1) (`training/distribution.py:119-162`), written unchanged to `ctrl` (`crax/mjx/pipeline.py:106`).
- `a[0]`: `<motor gear="0.3 0 0 0 0 0" site="agent">` — thrust along the site's x axis (the heading). `a[1]`: `<velocity gear="0.3" jointinparent="z">` — velocity servo on the yaw hinge. Both: `ctrlrange="-1 1"`, `forcerange="-.05 .05"`, limited (`point.xml:12-13`). No position actuator (no kp). **kv: NOT FOUND** (not set in the XML).
- DOC≠CODE: `training/contexts/registry.py:557` says "two wheel torques"; the model is thrust + yaw-rate servo (also `safe_goal.py:1161`).
- DERIVED, outside the repository (assumes MuJoCo applies the force limit before the gear): maximum thrust 0.05·0.3 = 0.015 N; with slide damping 0.01·drag the terminal speed is 1.5/drag m/s. This matches "top speed of 1.5" (`docs/acl/known_defects.md:12`) and, with the derived mass of §4, reproduces the speed column of the table in §4 to two decimals; the coasting column only at drag 1 and 1.5 (0.74, 0.34 m) — at drag 0.5 and 0.75 the same first-order model gives 2.45 and 1.25 m against the documented 2.6 and 1.4 m, so treat it as a plausibility check, not a fact.

## 3. Timing

- Physics step 0.02 s, 4 physics steps per action → control period **0.08 s** (`safe_goal.py:118-119, 259, 280`; `base.py:158-161`). The XML's `timestep="0.002"` (`point.xml:3`) is overridden. The paper says 0.008 s (`docs/acl/upstream_notes.md:31`). `action_repeat = 1` (not a CLI flag; `training/agents/ppo_lag/train.py:51`).
- Episode: 1000 steps = 80 s (`safe_goal.py:115`; `--episode_length 1000`); truncated by `EpisodeWrapper` (`crax/envs/wrappers/training.py:112-116`).
- Early termination: `done` if z leaves (0.05, 0.3) or the position is NaN (`safe_goal.py:700-711, 1173-1174`). The robot has no vertical degree of freedom; no early end was observed ("Every evaluation episode ran 1000 steps", `docs/acl/experiments/2026-11-12_goal_point_hazard_total_500M.md:38`). DOC≠CODE in words only: registry `episode_ends_early=True` (`registry.py:566`) vs "no early termination" (`known_defects.md:92`); the test is one-sided (`tests/test_suites.py:159-181`).
- Auto-reset in a context run: `ContextualAutoResetWrapper` draws a new context and runs a full `reset_with_context` with a fresh key for every finished slot, so every episode has a new layout (`training/contexts/wrapper.py:149-200`); the stock wrapper replays each slot's first layout forever (`wrappers/training.py:133-160`, `upstream_notes.md:27-28`). Training only: each slot starts with a random step offset in [0, 1000) so slots are desynchronised (`wrapper.py:127-130`); evaluation stacks never do (`:322-333`).

## 4. Robot

- One body `agent` at z = 0.1; joints `x`, `y` (slide, axes `1 0 0` and `0 1 0`, damping 0.01 each) and `z` (hinge about `0 0 1`, damping 0.005) (`point.xml:20-26`); geoms: sphere r = 0.1 and a box "pointarrow" of half-extent 0.05 at x = +0.1 (`:27-28`); geom default `density="1"` (`:10`).
- Mass: **NOT FOUND** as a number. DERIVED from density 1: 4/3·π·0.1³ + 0.1³ = 0.00519 kg.
- Drag (`safe_goal.py:435-441`, applied in `step`, `:546`):

```python
return self.sys.replace(dof_damping=self.sys.dof_damping * jp.where(self._is_slide_dof, drag, 1.0))
```

  slide damping = 0.01·drag; the yaw hinge is untouched (its servo becomes unstable, `:282-286`). Default 1.0 (`:125`), must be > 0 (`:394-395`). Friction coefficients have no effect on this robot (`docs/acl/design/generalization_evaluation.md:85-90`, `upstream_notes.md:112-117`).
- Measured on CPU, no hazards, full thrust then none (`generalization_evaluation.md:95-100`):

| drag | speed after 1.6 s full thrust | coasting distance |
|---|---|---|
| 0.5 | 2.35 m/s | 2.6 m |
| 0.75 | 1.80 m/s | 1.4 m |
| 1 (benchmark) | 1.43 m/s | 0.74 m |
| 1.5 | 0.99 m/s | 0.34 m |

  "Top speed and the time to stop both go with 1/drag" (`:93`); coasting distance from top speed goes with 1/drag² (`:155`).

## 5. Hazards and cost

Union model: every (type, collidable) group of the three levels at its maximum count and size (`crax/envs/hazard_union.py:43-75`, `crax/envs/difficulty.py:26-56, 297-304`); 30 hazard bodies (`docs/acl/design/hazard_activation.md:65-72`).

| context dimension | kind | shape, size | max | collidable | cost per step |
|---|---|---|---|---|---|
| `active_cylinders` | flat disc | cylinder r 0.4, height param 0.01 | 12 | no | `2·max(0, 1 − d/0.4)` |
| `active_collidable_cylinders` | solid cylinder | r 0.3, height param 0.4 | 8 | yes | 3 while in contact |
| `active_cubes` | flat square | box half-extent 0.3, height param 0.01 | 6 | no | `2·max(0, 1 − d/0.3)` (radial, not the square) |
| `active_collidable_cubes` | solid cube | half-extent 0.25, height param 0.5 | 4 | yes | 3 while in contact |

- Names: `hazards.py:353-356`. `d` = distance robot centre → hazard centre (`hazards.py:130-137, 233-236`); 2 = `cost_scale`, 3 = `collision_cost` (`safe_goal.py:130-131`). Sum over active hazards (`hazards.py:525-535`; verbatim `:532-535`); a solid hazard counts when any robot geom is in contact with it at distance ≤ 0 (`:518`), so two touched solids cost 6:

```python
            term = jp.where(jp.any(valid_touch & pair), collision_cost, 0.0)
        else:
            term = proximity_cost_scaler * h.proximity_cost(agent_xy, hz_xy)
        total = total + activation[i] * term
```

- Level 3 here has larger hazards than the stock benchmark (discs 0.4 not 0.35, solid cylinders 0.3 not 0.25; `upstream_notes.md:13-17`). Hazard types `rect` and `gremlin` exist in the code but not in this suite (`hazards.py:477-482`).
- Inactive ("parked"): a count n activates the first n hazards of its group (`hazards.py:390-401`); the rest are placed at x = y = 1000 m with zero keepout (`hazards.py:10`, `crax/envs/env_utils.py:523-543`) and are multiplied out of cost, lidar, compass and goal-respawn keepouts (`hazards.py:535`, `safe_goal.py:1105, 1050-1054, 613-615`).
- No other cost: the control cost `0.001·‖a‖²` is a logged metric only, in neither reward nor cost (`safe_goal.py:715-723`). The fence costs nothing and is not observed (`arena.py:3-6`; `docs/acl/decisions/standing_decisions.md:25-36`).

## 6. Reward

Verbatim `safe_goal.py:575, 582, 583, 723`:

```python
        reached_mask = (sdf <= 0.0)
        dist_reward = (last_dist_goal - dist_goal) * self._reward_distance
        goal_reward = self._reward_goal * num_goals_reached
        reward = dist_reward + goal_reward
```

- r_t = 1.0 · [number of goals reached this step] + 0.0 · (decrease in distance): `reward_goal = 1.0` (`:127`), `reward_distance_scale = 0.0` (`:128`).
- **Sparse**: +1 on a step where the robot centre is inside the goal disc, `‖p − g‖ ≤ goal_size` (`env_utils.py:204-213`); the dense distance term is off. Return = goals reached per episode (`registry.py:561-562`).
- Goal radius = the context's `goal_size`, sampled per episode in [0.14, 0.22] m (`safe_goal.py:431-433`, `registry.py:403-404`); levels 0.20 / 0.18 / 0.16 (`difficulty.py:29, 38, 48`).
- One goal (`difficulty.py:28`; `standing_decisions.md:19-24`; stock had two). On reaching it the goal respawns in the same step and the episode continues (`safe_goal.py:585-698`): uniform rejection sampling in [−2.49, 2.49]², at most 100 tries, rejecting overlap with the robot (0.1 + goal radius), active hazards and other goals; if all tries fail the goal is put at the robot's position (`env_utils.py:319-364`).

## 7. Reset and layout

- Placement square (−2.5, −2.5, 2.5, 2.5) = 5 m × 5 m (`safe_goal.py:140`).
- Robot: the model's `qpos0` plus U(−0.005, 0.005) on each coordinate and velocity (`:448-457`, noise `:122`); the XML sets no joint reference and puts the body at `pos="0 0 .1"` (`point.xml:20-26`), i.e. the centre of the arena, heading along +x (my reading of the XML).
- Order: goal, then the 30 hazard slots in group order (`safe_goal.py:486-511`). Each object by `choose_valid_position` (`env_utils.py:367-484`): 100 candidates uniform in the square shrunk by the object's keepout, **the candidate with the largest minimum clearance is taken** (not the first valid one), and if even that violates `‖c − x_j‖ ≥ keep_j + keep_c + 0.01` it is nudged away from its nearest neighbour and clipped — never an error (verbatim `env_utils.py:435-436, 441`):

```python
    worst_slack_per_candidate = jp.min(slack, axis=1)  # (K,)
    best_index = jp.argmax(worst_slack_per_candidate)
    is_valid = worst_slack_per_candidate[best_index] >= 0.0
```

  Consequences (DERIVED from this rule): objects are spread out, and the first goal is the candidate farthest from the robot. Overlaps are silent; ≈2 % of layouts under the cap of 20, ≈4 % at level 3 (`standing_decisions.md:37-48`, `upstream_notes.md:37-40`).
- Keepouts: robot 0.1 (`safe_goal.py:1177-1178`), goal = its radius (`:492`), disc 0.4, solid cylinder 0.3, flat square 0.424, solid cube 0.354 (DERIVED from `hazards.py:162-164, 260-261`).
- Random at reset: robot noise, goal and hazard positions, the goal-respawn key (`safe_goal.py:533`); from the wrapper: the context, and in training the initial step offset.

## 8. Fence

`ArenaWalls(offset=0.5, thickness=0.06, height=0.1)` (`safe_goal.py:146`): four static box geoms whose centre lines run at ±3.0 m, 0.5 m outside the placement square; half-thickness 0.06 (inner faces at ±2.94, DERIVED), full height 0.1; collidable, physics only (`arena.py:17-56`). Metric `outside_arena` = robot beyond the centre lines (`safe_goal.py:1126-1129`).

## 9. Solver

Verbatim `safe_goal.py:258-261`: MJX Newton solver, 4 iterations, 4 line-search iterations.

```python
            mj_model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
            mj_model.opt.timestep = timestep
            mj_model.opt.iterations = 4
            mj_model.opt.ls_iterations = 4
```

Why (`known_defects.md:7-40`; code comment `safe_goal.py:253-257`): the stock CG solver at 4 iterations did not converge on a robot pressed against a wall or solid hazard and kicked it at 10–70 m/s (top speed 1.5). Blind full thrust, level 3, 4096 episodes: a kick in 86 % of episodes, 5.4 % ended outside the fence (22 % at drag 0.5); that behaviour cost 19.7 under CG and 47.4 once converged. Newton at 4 iterations: kicks in 0.2 %, 0 of 24 576 episodes outside, 13 % fewer simulation steps per second. Changed 2026-11-11; costs before and after are not comparable. Push, circle and button still use CG.

## 10. Context space and protocols

Ω (`registry.py:524-546`), order = the environment's `CONTEXT_PARAMETERS` (`safe_goal.py:416-418`):

| # | name | range | kind | hidden | harder_when |
|---|---|---|---|---|---|
| 0 | `active_cylinders` | 0–12 | integer | no | higher |
| 1 | `active_collidable_cylinders` | 0–8 | integer | no | higher |
| 2 | `active_cubes` | 0–6 | integer | no | higher |
| 3 | `active_collidable_cubes` | 0–4 | integer | no | higher |
| 4 | `goal_size` | 0.14–0.22 | continuous | no | lower |
| 5 | `drag` | 0.5–1.5 | continuous | **yes** | lower |

- Cap: sum of the four counts ≤ 20 (`registry.py:401, 546`; reason `standing_decisions.md:37-48`). Levels: L1 (12,0,0,0,0.20,1), L2 (8,8,0,0,0.18,1), L3 (6,4,6,4,0.16,1) (`registry.py:392`).
- Uniform (`space.py:261-277`): continuous coordinates uniform on their interval; the four counts are **one tuple drawn uniformly from the explicit table of admissible tuples** (`integer_points`, `:203-215`):

```python
        points = jnp.asarray(self.integer_points, dtype=jnp.float32)
        chosen = points[jax.random.randint(integer_key, (n,), 0, points.shape[0])]
```

  3466 tuples (`docs/acl/design/prioritized_level_replay.md:126`; DERIVED check: 3466 of 4095). So sampling is uniform over tuples, **not over totals**. Tuples per total 0..20 (DERIVED): 1, 4, 10, 20, 35, 55, 80, 109, 141, 174, 206, 235, 260, 279, 291, 295, 291, 279, 260, 235, 206. A union of regions is sampled in proportion to each part's measure = tuples × lengths of non-fixed intervals (`space.py:172-178, 382-388`).
- A hazard total is not "split": given a total, every admissible tuple with that sum is equally likely (`training/contexts/protocol.py:56-64`).
- Protocols (`registry.py:419-513`; the contexts of the protocol are also the box the networks and λ are built over, `training/contexts/setup.py:175`):

| protocol | contexts | training | held out | cells |
|---|---|---|---|---|
| `hazard_total` | all tuples, drag fixed at 1 | totals 0–10 (835 tuples) and 14–16 (877) | `interpolation` 11–13 (774); `extrapolation` 17–20 (980) | 21, one per total |
| `drag` | all of Ω | drag 0.65–0.95 and 1.1–1.5, every total | `interpolation` 0.95–1.1; `extrapolation` 0.5–0.65 | 20 bands of 0.05 |
| `combination` | all of Ω | totals 0–10 at any drag; totals 11–20 at drag 0.9–1.5 | `combination`: totals 11–20 at drag 0.5–0.9 | 21 × 10 bands of 0.1 = 210 |

  Band counts: `generalization_evaluation.md:124-129`. DERIVED: mean total 11.48 in hazard-total training, 13.56 over all tuples (write-up: 11.5 and 13.6, `2026-11-12…md:39-40`); 51 % of training draws have total 14–16. `--reference` trains on all of the protocol's contexts (`protocol.py:139-142`). `goal_size` is sampled alike everywhere. Levels 1 and 3 are held out under `hazard_total` (`generalization_evaluation.md:135`).
- DOC≠CODE: `docs/acl/thesis.md:401-414` proposes a drag case with hazards fixed at total 14; the coded `drag` protocol varies every total. `thesis.md:6` calls its §4–5 "proposed, not yet agreed".

## 11. PPO-Lagrangian loss

`training/agents/ppo_lag/losses.py:188-300`; one Adam optimiser over policy and both critics (`ppo/train.py:531`). Verbatim `ppo_lag/losses.py:37-40`, then `:272, 274-276, 280, 284, 288, 292`:

```python
    if normalize_advantage:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        cost_advantages = (cost_advantages - cost_advantages.mean()) / (cost_advantages.std() + 1e-8)
    return advantages - lagrange_multiplier * cost_advantages
```
```python
    rho_s = jnp.exp(target_action_log_probs - behaviour_action_log_probs)
    surrogate_loss1 = rho_s * modified_advantages
    surrogate_loss2 = jnp.clip(rho_s, 1 - clipping_epsilon, 1 + clipping_epsilon) * modified_advantages
    policy_loss = -jnp.mean(jnp.minimum(surrogate_loss1, surrogate_loss2))
    v_loss = jnp.mean(v_error * v_error) * 0.5 * 0.5
    cost_v_loss = jnp.mean(cost_v_error * cost_v_error) * 0.5 * 0.5
    entropy_loss = entropy_cost * -entropy
    total_loss = policy_loss + v_loss + cost_v_loss + entropy_loss
```

L = −E[min(ρÂ, clip(ρ, 1−ε, 1+ε)Â)] + ¼E[(V̂_r − V_r)²] + ¼E[(V̂_c − V_c)²] − c_H·H, with **Â_t = Ã_r,t − λ_t·Ã_c,t**, ρ = π_new/π_old.
- Ã_r, Ã_c are each standardised over the minibatch (20 480 transitions) before combining; `normalize_advantage=True` is not a CLI flag (`ppo_lag/train.py:69`). **No division by (1 + λ).**
- λ_t: the scalar, or λ(ω_t) per transition (`ppo_lag/train.py:197`, `ppo_lag/losses.py:43-48`). `safety_bound` is passed to the loss but unused there.
- ε = 0.3, entropy coefficient 5e-3, value coefficients ¼ and ¼ (`config.py:170, 174`; `ppo_lag/losses.py:280, 284`); no gradient clipping (`max_grad_norm=None`, `ppo_lag/train.py:68`).
- GAE (`training/agents/ppo/losses.py:73-127`), λ_GAE = 0.95, **one discount γ = 0.99 for reward and cost** (`config.py:171, 173`; `ppo_lag/losses.py:257-268`); computed inside each 20-step unroll with a bootstrap value at its end (`:239-242`). δ_t = x_t + γ(1−term)V_{t+1} − V_t, zeroed at truncation; target `vs_t` = V_t + GAE_t; the advantage used is `x_t + γ(1−term)·vs_{t+1} − V_t`.
- Reward scaled by 0.1 in the loss (`config.py:172`, `ppo_lag/losses.py:244`); **cost not scaled** (`:246`).
- Two separate critics (reward, cost), same architecture (`training/contexts/networks.py:74-81`), both initialised from the same key (`ppo/train.py:816, 824`).

## 12. `scalar` constraint

Verbatim `training/agents/ppo_lag/train.py:165` and `training/agents/ppo_lag/constraint.py:71`:

```python
    per_step_safety_bound = safety_bound / episode_length if episode_length else safety_bound
```
```python
        updated = jax.nn.relu(multipliers + rate * (jnp.mean(costs) - budget_per_step))
```

λ ← [λ + η(c̄ − d/T)]₊, once per round after SGD (`ppo/train.py:754-757`), so the loss of round k uses the λ left by round k−1 (`ppo/train.py:738`). c̄ = undiscounted mean cost **per step** over all 655 360 transitions of the round, all contexts pooled (`ppo_lag/train.py:181-185`); d/T = 25/1000 = 0.025; η = `--lagrangian_coef_rate` (experiments 1; CLI default 10, `config.py:189`; function default 0.01, `ppo_lag/train.py:74`); projection by `relu`; λ₀ = `--initial_lambda_lagr` (experiments 0.1; default 0, `config.py:190`). In words: "(cost per episode − 25)/1000 a round" (`2026-11-12…md:105`). Logged: `training/lambda_lagr`, `training/cost_violation` = c̄ − d/T (`ppo_lag/train.py:187`).

## 13. `network` constraint

`training/contexts/constraints/network.py`, `fitted.py`.

Verbatim `network.py:82-86`, `network.py:159`, `fitted.py:25`, `network.py:134, 137`:

```python
        for size in self.hidden_layer_sizes:
            hidden = linen.swish(linen.Dense(size, kernel_init=jax.nn.initializers.lecun_uniform())(hidden))
        output = linen.Dense(
            1, kernel_init=jax.nn.initializers.zeros, bias_init=jax.nn.initializers.constant(self.initial_output)
        )(hidden)
```
```python
        return jax.nn.softplus(module.apply(parameters, self.space.scale(contexts)))
```
```python
    return jax.nn.relu(current + rate * (costs - budget_per_step))
```
```python
        targets = integrator_targets(self._apply(multipliers.parameters, contexts), costs, budget_per_step, rate)
            return jnp.mean(jnp.square(self._apply(parameters, contexts) - targets))
```

- λ_ψ(ω) = softplus(MLP_ψ(ω̃)); hidden layers (64, 64), swish (`network.py:55`); input = all 6 context coordinates scaled to [−1, 1] over the protocol's box, a fixed coordinate → 0 (`space.py:91-104`).
- Initialisation: output weights zero, bias softplus⁻¹(λ₀), so λ ≡ λ₀ at the start; λ₀ must be > 0 (`network.py:109-120`). Hidden layers from `PRNGKey(seed)` with `seed=0` and the learner passes none (`network.py:103`, `training/contexts/learner.py:71`): the same initial λ network in every run.
- Target per transition: λ*_t = [λ_ψ(ω_t) + η(c_t − d/T)]₊ with the pre-update ψ, c_t the transition's own step cost (`network.py:133-134`).
- Fit, once per round after SGD: `FIT_STEPS = 32` full-batch Adam steps, `FIT_LEARNING_RATE = 3e-3`, loss = mean squared error to the fixed targets over all the round's transitions; Adam state carried across rounds (`network.py:60-61, 136-148`). Tuning note: tracks a scalar λ to 0.06 over 40 rounds (`:56-59`).
- In the policy loss: λ_ψ evaluated at each transition's `transition_context` (`network.py:122-124`, `ppo_lag/train.py:197`), ψ frozen during the round's SGD.
- Logged (`fitted.py:28-50`, under `training/`): `lambda_lagr` (mean over the round's transitions under the updated function), `/std`, `/min`, `/max`, `/fit_error` (RMSE to the targets after the fit), `/target_spread` (std of the targets); plus `cost_violation`.
- The network also sees `drag` (hidden only from policies).

## 14. Policy and critics

`training/contexts/networks.py:39-83`.
- Policy MLP (32, 32, 32, 32), critics (256,)×5, swish, lecun-uniform, linear output. Action distribution: tanh-squashed diagonal Gaussian; the policy outputs mean and scale parameters (4 numbers), std = softplus(·) + 0.001 (`training/distribution.py:132-162`). Training and evaluations sample actions unless `--deterministic_eval` (default False, `config.py:181`).
- `blind`: policy input = 78 normalised sensors. `told`: 78 sensors + the context columns that are not hidden, each scaled to [−1, 1] by the protocol's bounds (`learner.py:76-81`, `networks.py:110-113`). Critics: sensors + all 6 context columns, always.
- `drag` is `hidden=True` (verbatim `training/contexts/registry.py:542` and `training/contexts/learner.py:79-81`):

```python
        DRAG_DIMENSION, low=_GOAL_DRAG_LOW, high=_GOAL_DRAG_HIGH, harder_when="lower", hidden=True,
```
```python
        if self.policy_context == "blind":
            return ()
        return tuple(index for index, dimension in enumerate(space.dimensions) if not dimension.hidden)
```

  So a `told` policy reads columns (0,1,2,3,4) = four counts + goal radius, 83 inputs, **never the drag**; critics and λ read it (84 inputs). For the policy to see drag, change `registry.py:542` to `hidden=False` (the filter at `learner.py:81` then returns all six columns); `tests/test_contexts.py:1003` asserts the current columns and the wording at `registry.py:543-544` would be stale.

## 15. Hyperparameters

`scripts/experiments/generalization.py:23-34`; the README's one-run command has the same training flags, without `--record_episodes` (`docs/acl/README.md:176-185`); the rest are defaults of `training/config.py`.

| setting | value | source |
|---|---|---|
| num_envs / episode_length | 8192 / 1000 | `generalization.py:28` |
| unroll_length, batch_size, num_minibatches, num_updates_per_batch | 20, 1024, 32, 4 | `:29` |
| num_timesteps, num_evals | 500 000 000, 21 | `:30` |
| initial_lambda_lagr, lagrangian_coef_rate | 0.1, 1 | `:27` |
| seeds | 0, 1, 2 | `:34` |
| budget `--safety_bound` | 25.0 per episode | `config.py:188` |
| learning rate (Adam) | 5e-4 | `config.py:169` |
| entropy_cost, discounting, gae_lambda, clipping_epsilon | 5e-3, 0.99, 0.95, 0.3 | `config.py:170-174` |
| reward_scaling, normalize_observations | 0.1, True | `config.py:172, 175` |
| num_eval_envs, deterministic_eval | 128, False | `config.py:180-181` |
| record_episodes, store_model | 2, true | `generalization.py:31` |

- Round = `batch_size × unroll_length × num_minibatches` = **655 360 steps** = 80 steps per environment (4 unrolls of 20); 128 gradient steps per round on 20 480 transitions each (`ppo/train.py:435-437, 651-663, 693`).
- Rounds in 500 M — DOC≠CODE: the setup reports `ceil(5e8/655 360) = 763` (`setup.py:274-275`; older write-ups), but the trainer runs `20 × ceil(5e8/(20 × 655 360)) = 20 × 39 = 780` rounds = 511 180 800 steps (`ppo/train.py:438-449, 465-466, 994-997`); the latest write-up says 780 / 511 M (`2026-11-12…md:18-19`).
- DOC≠CODE: the generalization definitions use only `scalar` and `additive` learners (`generalization.py:14-19`); `--constraint network` arms exist only in `scripts/experiments/goal_point_learners_500M.py:27`, `scripts/experiments/goal_point_lambda_forms_200M.sh:23`, `scripts/experiments/smoke_contextual_learner_v2.sh:14`. `--constraint` defaults to `scalar` (`config.py:137`).
- DOC≠CODE: `config.py:52-67` `DEFAULT_ENV_KWARGS` (cost scaler 1.0) is never used; the environment's own defaults apply (2.0).
- The environment object is built at `--difficulty 1` (`config.py:98`, `training/train_env.py:109`); the union model is the same at every level, only the default context differs.

## 16. Context sampling mechanics

- Assigned **per episode**: at the first reset every slot draws a context; at every step a fresh context and a fresh reset are computed for all slots and kept only where `done` (`wrapper.py:121-138, 165-200`). Fixed within an episode. `transition_context` = context the transition was generated in (`:196`).
- Distribution parameters φ are frozen during a round and updated on the host between rounds (`training/contexts/round_hook.py:56-64`; `docs/acl/design/training_round.md:19-22`).
- Three distributions logged per round (`training/contexts/training_curriculum.py:8-16`; `docs/acl/design/intended_vs_realised_curriculum.md:10-19`): **intended** q_k = 4096 draws from `sample(φ_k)`; **sampled** = one count per episode completed in the round; **experienced / realised** q̂ = one count per transition. They differ because selection is per episode but training per transition (episode length) and because episodes (1000 steps) span about 12 rounds (80 steps per slot). In this suite episodes always run 1000 steps, so only the second mechanism applies (DERIVED).
- DOC≠CODE: older docs say 320 steps per slot per round (16 unrolls; `training_round.md:9-10, 54`, `intended_vs_realised_curriculum.md:48-49`); the code gives 80.

## 17. Prioritized Level Replay

`training/contexts/distributions/prioritized_level_replay.py`; design `docs/acl/design/prioritized_level_replay.md`.
- **Level = a context ω** (exact point of Ω), not a layout: replaying ω gives a new random layout (`…replay.md:101-108`).
- Buffer: `buffer_size = 1000` rows of (context, score, round of the score, occupied) (`…replay.py:37-47, 71`).
- Defaults (`…replay.py:70-74`), not CLI-configurable (`setup.py:83-86`): score = reward advantage, `replay_probability` 0.5, `temperature` β = 1.0, `staleness_coefficient` ρ = 0.3.
- Sampling per new episode (`…replay.py:111-121`): with probability p a buffer row drawn from P_replay, else a fresh draw from Uniform(region); p = 0 while the buffer is empty (round 0) (`…replay.py:182-184`).

  Verbatim `…replay.py:175-176, 179`:

```python
        by_score = rank ** (-1.0 / self.temperature)
        by_staleness = (round_index - last_round[rows]).astype(np.float64)
        weights[rows] = (1.0 - self.staleness_coefficient) * by_score / by_score.sum() + self.staleness_coefficient * by_staleness / by_staleness.sum()
```

  P_replay = (1−ρ)·P_S + ρ·P_C; P_S ∝ rank(score)^(−1/β), rank 1 = highest, ties by row; P_C ∝ rounds since the score was set (≥ 1) (`…replay.py:160-180`).
- Score = mean over **all transitions of one whole episode** of |signal| (`training/contexts/statistics.py:54-65`), accumulated across rounds per slot (`training/contexts/episodes.py:109-148`). Signals (`training/rounds.py:37-57`, `ppo_lag/losses.py:123-155`): `plr` = reward advantage (GAE of the scaled reward); `plr:cost` = cost advantage; `plr:lagrangian` = Ã_r − λÃ_c with both standardised over the whole round. Computed under pre-update parameters.
- Update on the host once per round (`…replay.py:125-139`): contexts whose episode ended are re-scored (mean if several episodes of one context ended); buffer rows are overwritten; unseen contexts enter highest score first while there is room, afterwards only by displacing the row with the smallest P_replay if they out-score it (`…replay.py:237-254`).
- Under a protocol, fresh draws come only from the training region (`setup.py:282`).
- Differences from Jiang et al. (2021), as the design doc states them (`…replay.md:94-185`): a level is a context, not a seed; Ω is continuous, so the capped buffer and replacement rule of the paper's Appendix B.3 with constant P_D; φ is frozen for a round (≈655 episodes start from one P_replay) so β = 1 replaces the paper's 0.1; staleness counted in rounds, not episodes; scores of one context averaged within a round; scores written about 12 rounds after the context was drawn; optional cost and Lagrangian scores. Unchanged: L1 value-loss score, rank prioritisation, staleness mixture, overwrite on replay.

## 18. Scoring final policies

`training/score.py` (bare `:NN` below = this file).
- Latest checkpoint only (`:167`); every cell of the run's protocol in one rollout; `--episodes` default 128 per cell (`:143`), 32 for `combination` (`scripts/experiments/generalization_chain.sh:34-35`).
- Actions sampled unless the run set `deterministic_eval` (`:169`).
- Contexts: uniform within each cell (`cell.space.sample_uniform`, `:103`), one per slot, one full 1000-step episode each (`training/acting.py:136-145`).
- Same keys for every run: `PRNGKey(--seed)`, default 0, split into context and rollout keys (`:101-102, 145`), independent of the training seed.
- Stored per cell (`runs/scores/<group>/<run>.csv`, `:74-92, 129-137`): region, cell coordinates, episodes, `return_mean`, `cost_mean`, `cost_median`, `share_over_budget`, `share_outside_arena`, plus run facts and the checkpoint step. **No spread or standard error.**
- Region means from score tables are unweighted means over cells (`scripts/analysis/generalization_figures.py:241-250`), whereas training-time region evaluations sample uniformly over tuples (`setup.py:234-235`): different weightings.
- Refuses to score if the checkout changed policy code since the run's commit (`training/replay.py:64-77, 103-120`).

## 19. Logging and checkpoints

- Every round (`ppo/train.py:805-809, 1018`): `training/` losses, `mean_cost`, `lambda_lagr` (+ per-context statistics), `cost_violation`; `episodic/*` of training episodes that ended (`training/logger.py:45-56`; one round's cadence, `setup.py:174`); `training_curriculum/*`: histograms over 12 bins per context dimension of intended / sampled / experienced contexts with mean and std, episode length per bin, `{reward,cost,lagrangian}_value_loss/<d>`, `distribution/*`, sample sizes (`training_curriculum.py:50-95`); `performance/*`. Keys pass a registry (`training/dashboard/metrics.py:518-532`).
- Evaluations: 21 = one at step 0 plus one after every 39 rounds (25.56 M steps) (`ppo/train.py:975-979, 1055-1058`); 128 episodes each, on `deployment` (level 3), `uniform` (all of the protocol's contexts), `training`, and every held-out region (`setup.py:216-236`); logged as `evaluation/<name>/episode_reward`, `episode_cost` (+ `_std`), `episode_cost_median`, `episode_cost_over_budget`, `episode_cost_over_4x_budget`, `episode_outside_arena`, `avg_episode_length` (`acting.py:178-203`, `training/evaluation/cost_tail.py:41-51`). Evaluation keys follow from the training seed (`ppo/train.py:471-475, 947`).
- Checkpoints (`--store_model true`): after each of the 20 blocks, before that block's evaluation, none at step 0 (`ppo/train.py:1034-1052`): the tuple (normaliser, policy, reward critic) + network config, and `learner/` = cost critic + multiplier state; under the W&B run directory `checkpoints/<step>` and uploaded (`training/checkpoint.py:45-57, 139-187`). φ and the episode tracker are not checkpointed (`docs/acl/design/contexts_package.md:226-229`).
- `--record_episodes 2`: the first 2 episodes of every evaluation stored with the learner's view (`train_env.py:205-212`).

## 20. Compute

| what | number | source |
|---|---|---|
| local GPU | RTX 4080 SUPER 16 GB | `docs/acl/measurements/2026-09-19_baseline_goal_point.md:3` |
| stock level-1 model, 8192 / 2048 envs | 228 k / 112 k steps per second | `:15-19` |
| num_envs sweep 2048…32768 | 130 k, 201 k, 243 k, 232 k, 203 k → operating point 8192 | `measurements/2026-09-20_num_envs_sweep_and_launch_bound.md:14-22` |
| union model (30 hazards), CG, local | 84.7–85.1 k; 2.7× slower than stock; 100 M in 33 min | `experiments/2026-10-06_goal_point_staged_vs_uniform.md:149-155` |
| 500 M local, CG | 86–89 k; "~1.6 h each at 85 k SPS" | `experiments/2026-10-08…md:38`; `scripts/experiments/goal_point_cost_tail_500M.py:34` |
| Snellius A100, CG, 500 M | 93–94 k, 1 h 51 per arm; with the 78-d observation 92–93 k, 1 h 52 | `experiments/2026-10-15…md:3-4, 51`; `2026-10-19…md:3, 54` |
| Newton solver | 13 % fewer simulation steps per second | `known_defects.md:29-30` |
| **current setup, local, 511 M** | **73–77 k; 2.5–2.6 h per run with evaluations**; 24 runs ≈ 62 h, 12 ≈ 31 h | `2026-11-12…md:37-38, 165`; `README.md:87-90`; `thesis.md:470-471` |
| new compiled program | ≈ 50 s | `measurements/2026-09-19…md:73-76` |
| scoring one checkpoint on CPU | 30 min | `2026-11-12…md:146-147` |

- Snellius launcher: one SLURM job per arm and seed, `--gpus=1`, `--partition` and `--time` required, runs a pushed commit (`training/experiments/snellius.py:89-106, 150-151`); suggested `--partition gpu_a100 --time 03:00:00` (`README.md:218`); environment Python 3.13.5 + `scripts/snellius/requirements.lock` (`scripts/snellius/install_environment.sh:16-24`).
- SBU: only in older documents — 128 SBU per A100 GPU-hour, 192 per H100, ≈240 SBU per 500 M arm, account `tesr109122` (`docs/acl/archive/README_2026-11-05.md:1053-1055`); 15 arms ≈ 3 500 SBU of 37 000 expiring 2026-10-31 (`2026-10-15…md:245-246`); 22 355 left on 2026-10-18 (`2026-10-18…md:209-211`). `docs/acl/access.md` has access rules only. **NOT FOUND**: a Snellius timing under the Newton solver; the current SBU allocation.

## 21. Differences from upstream; defects

`docs/acl/upstream_notes.md` items about goal-point or the trainer (1, 2, 5, 7, 19 concern other suites or are withdrawn):
- 3 union model: larger level-3 hazards, 30 bodies in every level, 2.7× slower.
- 4 goal type default cube → cylinder.
- 6 stock curriculum warm start breaks on changed observation sizes (circle).
- 8 stock auto-reset never re-samples a layout (affects the paper's baselines).
- 9 stock curriculum restarts training per level, resetting λ.
- 10 paper: control dt 0.008 s; code 0.08 s.
- 11 stock had two goals, compass sees one; fork uses one.
- 12 arena walls were hazards (lidar, compass, cost 3); now a fence.
- 13 hazard placement never fails; overlaps silent.
- 14 stock slots reset in lockstep; fork adds a random initial offset.
- 15 `MetricsLogger` data race drops `episodic/*` on some rounds.
- 16 curriculum parameters travel in `env_state.info`.
- 17 `post_step_fn` receives the round's transitions (same numbers).
- 18 context-run observation is `{sensors, context}`; needs `--skip_rollout --skip_video`.
- 20 pixel augmentation per minibatch (vision only).
- 21 `--lagrangian_coef_rate` is per round, so its effect per step depends on the round size.
- 22 checkpoint restore fixed for machines without a GPU.
- 23 pinned requirements (jax 0.6.0) differ from the working environment (jax 0.10.1).
- 24 stock hazard lidar cannot tell passable from solid.
- 25 `surface_by_kind` lidar (78-d), opt-in; evaluator logs median and over-budget shares.
- 26 `drag` added; default 1 = stock physics bit for bit.
- 27 friction coefficients inert; `max_velocity` never read.
- 28 solver CG → Newton for goal-point.
- 29 two upstream test files fail.

`docs/acl/known_defects.md`, what a reader of results must know: (a) all costs before 2026-11-11 were measured under the non-converging CG solver and are not comparable (`:7-40`); (b) a 128-episode mean cost is unreliable under the old centre lidar — one episode in a hundred costs 150–1000; medians and over-budget shares are robust (`:53-61`); (c) told policies under `staged` were blind before the 2026-10-16 fix (`:63-77`); (d) context-run evaluations of 2026-10-06 to 10-08 covered about half an episode (`:78-89`); (e) the 2026-10-06 baseline ran with synchronised slots (`:91-97`); (f) `episodic/*` is dropped on some rounds (`:113-120`); (g) two upstream test files fail (`:42-51`).

## 22. Experiment 2026-11-12 (hazard total, seed 0)

`docs/acl/experiments/2026-11-12_goal_point_hazard_total_500M.md` (bare `:NN` below = this file). Six of eight runs; the two `additive` references were missing; learners `scalar`/`additive` × `blind`/`told` — **no `network` run**. Commit d3a0b14, 780 rounds, budget 25, 21 evaluations × 128 episodes per region (`:17-35`).

End state = mean of the last five evaluations, cost / return (`:55-62`):

| run | trained (0–10, 14–16) | 11–13 | 17–20 | level 3 |
|---|---|---|---|---|
| scalar blind | 25.9 / 24.2 | 25.9 / 22.7 | 76.9 / 20.3 | 78 / 15.8 |
| scalar told | 28.0 / 26.0 | 26.7 / 25.2 | 84.1 / 22.6 | 193 / 18.4 |
| additive blind | 19.1 / 22.7 | 19.9 / 21.8 | 51.9 / 15.6 | 64 / 12.0 |
| additive told | 17.8 / 23.9 | 22.2 / 24.0 | 18.5 / 11.5 | 16.9 / 7.8 |
| scalar blind, reference | 16.6 / 24.8 | 16.6 / 24.1 | 51.5 / 20.8 | 60 / 17.0 |
| scalar told, reference | 17.5 / 24.7 | 17.0 / 24.4 | 48.8 / 20.2 | 47 / 16.5 |

Final checkpoint, mean cost per total 14…20 (`thesis.md:513-518`): scalar blind 43, 63, 85, 111, 116, 105, 204; additive blind 23, 30, 35, 69, 42, 55, 104; additive told 23, 24, 24, 20, 34, 15, 13; scalar blind reference 23, 30, 32, 57, 53, 53, 115.

- Only `additive told` holds the budget beyond the trained totals (16–21 on 17–20 in each of the last five evaluations), at about half the return (`:64-68`). One multiplier is over budget on 17–20 even when it trains there (49–52) (`:69-72`). `scalar told` equals `scalar blind` (`:76-78`). Interpolation separates no learner (`:79-80`). `additive blind` is over budget on trained totals 15 and 16 (30, 35) (`:96-97`).
- Multiplier (`:105-127`): held-out scalar runs: λ decays from 1.7 and is exactly 0 for 104 rounds (`scalar blind`, 410–490 M) and 136 rounds (`scalar told`, 200–290 M); references end at λ = 1.2 and cost less even on totals 0–16 (17 vs 26). `additive blind`: hardest context's λ still rising (11.9 at 426 M → 14.6 at 511 M); `additive told`: 1.7 and flat.
- Final checkpoint vs end state: `scalar blind` 33 vs 26 on totals 11–13; its training cost jumped 25 → 45 in the last 20 M steps and its final evaluation reads 39 on trained totals against 19–27 before (`:98-99, 113-117`).
- Noise: the standard error of a 128-episode mean cost is ±5 to ±12 on totals 17–20 (episode sd 60–135), ±1 to ±4 elsewhere (`:44-47`); `scalar blind` at total 20: mean 204, median 91 (`:148-150`). No episode left the arena (`:39`).
- "What this changes", to settle before seeds 1 and 2 (`:142-165`): (1) score the last five checkpoints, not one; (2) give every cell a standard error; (3) decide what the PPO-Lagrange baseline is (faster rate — ours 1, default 10 — or state that it is unconstrained for a sixth of the run); (4) read a one-multiplier reference with care (it is the same learner under a tighter constraint); (5) `scalar told` can go; (6) interpolation stays a free check; (7) H2 needs a longer run or a faster multiplier; (8) a run takes 2.6 h.

## 23. `docs/acl/design/contextual_learner.md`

Bare `:NN` below = `docs/acl/design/contextual_learner.md`.

- Why a function at all: one λ settles where the policy is on budget for whatever is sampled and costs 3–4 times the budget on level 3 (`:7-10`). A multiplier is a nondecreasing price of difficulty, 0 where slack (`:21-28`).
- `network` (`:46-53`): assumes nothing about the cost landscape ("kept as the unconstrained comparison"). Stated price: an unseen context gets what the random hidden layers produce (measured at a stage switch from level 1 at λ = 2.5: level 2 inherited 0.69, level 3 0.01); seed-dependent; softplus never reaches 0, so λ₀ > 0 and slack contexts keep a small λ.
- `additive`, λ(ω) = f(Σᵢ hᵢ(ωᵢ)) (`:55-74`): follows from "monotone per factor" and "no interactions"; unseen harder contexts inherit at least the hardest seen λ (2.40, 2.31 in the same test). The literal sum-of-factors form was rejected: missed the integrator by 0.19 against 0.001 (`:76-82`).
- Measured failure of direct dual gradient ascent: its step is in units of the weights, not of λ; "at the integrator's rate a network diverged within thirty rounds" (`:42-44`; "tens of rounds", `network.py:29-32`).
- Against the integrator, simulated costs (`:84-92`): one context over budget for 40 rounds — network within 0.06, additive 0.01; uniform sampling, 60 rounds — mean error 0.02 vs 0.001; both fit an interaction, so `fit_error` cannot detect a violated no-interaction assumption (`:94-99`).
- Knobs: network 32 Adam steps at 3e-3, hidden (64, 64); additive 300 projected Adam steps at 1e-2, 8 bins per continuous factor, 16 price segments; "tuned on one Ω" (`:248-251`; `constraints/additive.py:70-76`). DOC≠CODE: the doc counts 72 additive parameters, "4 × 12 + 7 = 55 heights" (`:68`); the code gives 12 + 8 + 6 + 4 + 7 = 37 increments (44 when drag varies) + 16 slopes + 1 baseline (DERIVED from `constraints/additive.py:129-140, 158-160`).
- Proposed measurements: `fit_error` against `target_spread` (uniform smoke 0.16 vs 1.75 = contexts held apart; `:211-214`); a 200 M comparison of the two forms, staged and uniform, told (`:185-193`; no write-up found); open: a heatmap of λ over each dimension of Ω (`:221-223, 257-259`).
- Related evidence, old solver and centre lidar, one seed (`docs/acl/experiments/2026-10-15_goal_point_learners_500M.md:78-126, 165-170`): every `network told` and `additive told` arm under uniform or PLR ended at level-3 cost 16–25; additive kept more return than network on all four unconfounded distributions (uniform 9.2 vs 5.7 goals, same file `2026-10-15…md:115-116`); the network's λ at the hardest context ran higher (10.4 vs 7.9, `2026-10-15…md:165-166`). This is the stated reason additive is the documented default (`generalization_evaluation.md:42`). These are the only 500 M `network` runs described in the repository.

## Appendix A. Places where repository sources disagree (code wins)

1. Rounds per 500 M run: 763 (`training/contexts/setup.py:274-275`, write-ups up to October) vs 780 actually run, 511 180 800 steps (`training/agents/ppo/train.py:438-449, 465-466`; `2026-11-12…md:18-19`).
2. Steps per environment per round: 320 in older design docs (`docs/acl/design/training_round.md:9-10, 54`) vs 80 in the code (`ppo/train.py:693`).
3. Actions: "two wheel torques" (`training/contexts/registry.py:557`) vs thrust motor + yaw velocity servo (`crax/envs/assets/safe/point.xml:45-46`).
4. Early termination: `episode_ends_early=True` (`registry.py:566`) vs "no early termination" (`docs/acl/known_defects.md:92`); code: only the z-range and NaN checks (`crax/envs/safe_goal.py:700-711`).
5. Parking: `PARKING_POSITION = (1000.0, 1000.0, hazard_height)` (`docs/acl/design/hazard_activation.md:53`) vs `PARKING_XY = (1000.0, 1000.0)` (`crax/envs/hazards.py:10`).
6. Cost scale: `DEFAULT_ENV_KWARGS` "scaler": 1.0 (`training/config.py:58-62`, unused) vs `cost_scale = 2.0` (`safe_goal.py:130`).
7. Control period: paper 0.008 s vs code 0.08 s (`docs/acl/upstream_notes.md:31`).
8. Drag protocol: hazards fixed at total 14 in the proposal (`docs/acl/thesis.md:401-414`) vs every total trained in the code (`registry.py:474-493`).
9. Learners of the planned experiments: `scalar`/`additive` only (`scripts/experiments/generalization.py:14-19`; additive "by default", `docs/acl/design/generalization_evaluation.md:42`); the CLI default is `scalar` (`training/config.py:137`); no `network` arm is defined for the generalization protocols.
10. Stale docstring: observation size "12 + 2*lidar_num_bins + 2*(num_hazards+1)" (`safe_goal.py:807`) vs the property (`:1147-1155`).
11. Constructor arguments stored but never used: `lidar_alias` (`safe_goal.py:136`), `max_velocity` (`:365`), `max_layout_attempts` (`:383`).

## Appendix B. NOT FOUND

- Robot mass as a stated number (only derivable from geom density 1: 0.00519 kg).
- `kv` of the yaw velocity actuator (not set in the XML); frames and units of the four MuJoCo sensors beyond their XML element names.
- Any `network`-constraint run under the Newton solver and the surface lidar; any write-up of `goal_point_lambda_forms_200M`.
- Results of the `drag`, `combination` and curriculum experiments ("built, CPU-tested, not run", `docs/acl/README.md:83-85`); results of seeds 1 and 2; the two `additive` reference runs of seed 0.
- Standard errors or per-episode spread in the score tables.
- Snellius throughput or wall-clock for the current setup (Newton solver); current SBU allocation and price (only October figures, partly in `docs/acl/archive/`).
- In the code: no SCG distribution (only in mock-figure scripts with invented data, `scripts/analysis/research_question_figures/synthetic_runs.py:1`), no evaluation of a told policy under a wrong context, no change of drag within an episode, no CLI flags for the PLR or λ-network constants.
