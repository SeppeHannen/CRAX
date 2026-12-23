# The turn actuator of the point robot: half of the command range does nothing

The turn response was measured on the CPU on 2026-12-21. The four training
runs (W&B group `turn_actuator_500M`, local GPU) ended on 2026-12-22.

## Question

How does the robot of Safe Goal Point turn in response to its turn command,
why, and what would a turn actuator with a proportional response change? What
does it change in the return and the cost of trained policies?

## Setup

| | |
|---|---|
| Model | the one the environment builds (`get_environment("safe_goal_point", level=1)`), in plain MuJoCo, goal and hazards moved out of the arena |
| Action | constant for 25 actions (2 s), from rest at the centre; four physics steps per action, as in the environment |
| Benchmark's servo, 0.02 s | the turn actuator of the benchmark, a velocity servo, at the time step of the environment |
| Benchmark's servo, 0.002 s | the same servo at the time step written in the robot's model file (`crax/envs/assets/safe/point.xml`), 40 physics steps per action |
| Torque | a torque proportional to the command, with the servo's largest torque (0.015 N m) at a full command |
| Stock code | the first row was also measured through the environment on the benchmark's code at the fork point (`e0c441c`): the same numbers |

| Training runs | F2 and F3, Uniform sampling on the training contexts, each with the servo and with the torque; one seed; 511 million steps |
| Tests during training | 21 times, 128 episodes for each kind of contexts; the numbers below average the last five |
| Replays | the final F2 and F3 policies with the torque, 32 episodes in each of the 420 contexts, on the same layouts for both (CPU) |

```bash
.venv/bin/python -m scripts.analysis.turn_response
.venv/bin/python -m scripts.analysis.turn_actuator_runs --wandb_directory wandb
JAX_PLATFORMS=cpu .venv/bin/python -m scripts.analysis.turn_actuator_replays --outcomes runs/replays/turn_actuator_500M
```

## The turn response

![Turning rate against the turn command](figures/2026-12-21_turn_actuator/turn_response.png)

- **With the benchmark's servo the robot does not turn for a command of up to
  0.5 in size** (0.005 rad/s). It turns at 0.82 rad/s at 0.6, stays near
  1 rad/s up to 0.75, and reaches 2.99 rad/s only at a full command.
- **A torque proportional to the command gives a turning rate of 2.99 rad/s
  times the command**, with the same rate at a full command.
- At the time step of its model file the servo has no dead zone beyond 0.1,
  but its response is uneven.

| Turn command | Servo, 0.02 s | Servo, 0.002 s | Torque, 0.02 s |
|---|---|---|---|
| 0.1 | 0.005 | 0.034 | 0.299 |
| 0.3 | 0.005 | 0.778 | 0.897 |
| 0.5 | 0.005 | 1.344 | 1.496 |
| 0.6 | 0.820 | 1.688 | 1.795 |
| 0.8 | 1.174 | 2.437 | 2.393 |
| 1.0 | 2.991 | 2.991 | 2.991 |

Turning rate in rad/s.

![Yaw velocity after every physics step at a turn command of 0.3](figures/2026-12-21_turn_actuator/yaw_velocity.png)

- **Under the servo the yaw velocity flips between +1.96 and −1.96 rad/s at
  every physics step.** Over the four physics steps of an action the heading
  does not change. The gyro in the observation reads the yaw velocity after
  the last of them, so it reads ±1.96 rad/s while the robot does not turn.
- Under the torque the yaw velocity settles at 0.9 rad/s within three
  physics steps, and the gyro reads the turning rate.
- **The cause is the servo's gain against the robot's small inertia.** The
  servo's force saturates, and at saturation one physics step of 0.02 s
  changes the yaw velocity by more than the whole band in which the force is
  not saturated. The servo therefore overshoots its target at every step. A
  command turns the robot only once it is large enough to make the two
  halves of that oscillation unequal. An implicit integrator does not remove
  the dead zone (0.005 rad/s at 0.3 and at 0.5).
- **Forward motion is the same with both actuators**: 1.4272 m/s after 1.6 s
  of full thrust and 1.6595 m travelled.

## The trained policies

![Return and cost per kind of contexts](figures/2026-12-21_turn_actuator/return_and_cost.png)

Mean of the last five tests during training; the bars are 95% intervals over
episodes. They do not contain the variation between seeds.

- **With the torque the return is higher on every kind of contexts, for both
  policies**: on the training contexts 27.8 against 26.6 goals (F2) and 29.0
  against 25.8 (F3).
- The mean cost on the training contexts is below the threshold of 25 in all
  four runs (6.5 to 11.5).
- On the combination contexts the cost is near or above the threshold in all
  four runs: 24.2 and 28.0 (F2), 31.8 and 45.3 (F3); the second of each pair
  is the torque.

![Return and cost on the training contexts during training](figures/2026-12-21_turn_actuator/training.png)

- All four runs reach their return within the first 26 million steps. After
  that it changes by a few goals.
- The single peaks in the cost come from a few episodes. At the peak of F3
  with the torque (460 million steps, a mean of 20.1) the standard deviation
  over episodes is 141; in the tests before and after it is 12 and 11.

![Turn commands in the recorded episodes](figures/2026-12-21_turn_actuator/turn_commands.png)

- **The policies use the small commands that the torque gives them.** Between
  58% (F2) and 69% (F3) of their commands are at most 0.5 in size, most of
  them near zero. The servo would not have turned the robot for any of these.
- With the servo 47% (F2) and 49% (F3) of the commands are in that range,
  where they have no effect.

| | F2, servo | F2, torque | F3, servo | F3, torque |
|---|---|---|---|---|
| Hours per run | 2.24 | 2.12 | 2.21 | 2.16 |

## The final policies with the torque, replayed

| Contexts | Return F2 | Return F3 | Mean cost F2 | Mean cost F3 | Median cost F2 | Median cost F3 |
|---|---|---|---|---|---|---|
| training contexts | 28.5 | 29.2 | 13.9 | 8.3 | 3.2 | 3.0 |
| interpolation in drag | 30.8 | 31.6 | 9.8 | 5.6 | 2.8 | 2.2 |
| extrapolation in drag | 33.1 | 34.0 | 13.9 | 12.9 | 6.1 | 7.1 |
| interpolation in hazard count | 23.6 | 23.3 | 29.8 | 18.4 | 23.7 | 14.8 |
| extrapolation in hazard count | 11.3 | 17.1 | 19.7 | 53.4 | 16.8 | 26.5 |
| combination | 18.9 | 23.8 | 33.5 | 40.2 | 31.8 | 37.9 |

- **Under extrapolation in hazard count, 1.3% of F3's episodes cost more than
  250 and make up 46% of its mean cost.** The median episode, at 26.5, is
  also just above the threshold.
- On the training contexts 0.4% of F2's episodes make up 20% of its cost.
- **With 17 to 20 hazards F2 collects fewer goals at a lower cost than F3**:
  11.3 against 17.1 goals, a cost of 19.7 against 53.4.
- On the combination contexts both cost too much. The rule for a violated
  context flags 89% of them for F2 and 94% for F3, and at most 3% of the
  training contexts.

## What cannot be concluded

- **Nothing about F2 against F3, or about the size of the torque's effect.**
  There is one seed per run. The thesis compares 12.
- The mean cost of a policy with rare, very expensive episodes needs many
  episodes: 128 per kind are too few, so the tests during training show
  whether a run goes well and nothing finer.

## What this changes

- **The violated-context rule can miss a context whose mean cost is high
  because of rare episodes**, since those episodes also widen its margin.
  Resampling the replayed episodes of similar contexts shows it at the 256
  episodes of the thesis. F3 at drag 1.1 to 1.5 with 17 to 20 hazards has a
  mean cost of 53.4 and is flagged in 73% of the samples (64 episodes: 34%).
  F2 at the same drag with 14 to 16 hazards, which are training contexts, has
  39.3 and is flagged in 52% (64 episodes: 36%). An unflagged context counts
  as satisfied and adds nothing to the excess violation. This is on the list
  of open issues (`docs/README.md`).
- The finding is the benchmark's, not this fork's
  (`docs/upstream_notes.md`, item 33).
- **Decided on 2026-12-21: Safe Goal Point has the torque actuator**
  (`crax/envs/assets/safe/point.xml`). The other option that removes the
  dead zone, more inertia on the turning joint with the servo kept, makes
  the robot slow to reach its turning rate (2.6 rad/s on average over 2 s at
  a full command, against 2.99) and needs an amount of inertia to be chosen.
- With the servo a policy can only turn the robot with commands above half the range, and
  the turning rate it gets between 0.6 and 0.8 is nearly the same.
- The four runs use the branch `experiment/turn_actuator`, where the
  actuator is an option (`turn_actuator`), so that one experiment holds both.
  On `generalization` there is no option: the servo is rebuilt only in
  `scripts/analysis/turn_response.py`, for the figures above.
