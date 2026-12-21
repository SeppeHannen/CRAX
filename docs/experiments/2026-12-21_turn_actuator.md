# The turn actuator of the point robot: half of the command range does nothing

Measured 2026-12-21 on CPU. The comparison of trained policies (four runs on
the local GPU, W&B group `turn_actuator_500M`) is running; its results are
added below when it ends.

## Question

How does the robot of Safe Goal Point turn in response to its turn command,
why, and what would a turn actuator with a proportional response change?

## Setup

| | |
|---|---|
| Model | the one the environment builds (`get_environment("safe_goal_point", level=1)`), in plain MuJoCo, goal and hazards moved out of the arena |
| Action | constant for 25 actions (2 s), from rest at the centre; four physics steps per action, as in the environment |
| Benchmark's servo, 0.02 s | the turn actuator of the benchmark, a velocity servo, at the time step of the environment |
| Benchmark's servo, 0.002 s | the same servo at the time step written in the robot's model file (`crax/envs/assets/safe/point.xml`), 40 physics steps per action |
| Torque | a torque proportional to the command, with the servo's largest torque (0.015 N m) at a full command |
| Stock code | the first row was also measured through the environment on the benchmark's code at the fork point (`e0c441c`): the same numbers |

```bash
.venv/bin/python -m scripts.analysis.turn_response
```

## Results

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

## What this changes

- The finding is the benchmark's, not this fork's
  (`docs/upstream_notes.md`, item 33).
- **Decided on 2026-12-21: Safe Goal Point has the torque actuator**
  (`crax/envs/assets/safe/point.xml`). The other option that removes the
  dead zone, more inertia on the turning joint with the servo kept, makes
  the robot slow to reach its turning rate (2.6 rad/s on average over 2 s at
  a full command, against 2.99) and needs an amount of inertia to be chosen.
- A policy can only turn the robot with commands above half the range, and
  the turning rate it gets between 0.6 and 0.8 is nearly the same. What that
  costs in return and cost is what the four runs measure.
- The four runs use the branch `experiment/turn_actuator`, where the
  actuator is an option (`turn_actuator`), so that one experiment holds both.
  On `generalization` there is no option: the servo is rebuilt only in
  `scripts/analysis/turn_response.py`, for the figures above.
