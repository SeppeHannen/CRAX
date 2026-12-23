# Fixed sensor limits against running statistics under Uniform sampling

The two runs with fixed limits ended on 2026-12-22 on Snellius (W&B group
`uniform_fixed_scaling_500M`, step 2.2 of `PLAN.md`).

## Question

Since 2026-12-22 the policy observes every sensor as a share of a fixed limit
(`upstream_notes.md`, item 36), because running statistics broke under SCG.
After 78 rounds, Uniform had a lower return with fixed limits than with running
statistics. Is that still so after the full 780 rounds?

## Setup

| | |
|---|---|
| Runs | F2 and F3, Uniform sampling on the training contexts, one seed (0), 780 rounds (511 million steps) |
| Fixed limits | W&B group `uniform_fixed_scaling_500M`, commit `2b7da33`, Snellius A100, 1.48 and 1.50 hours |
| Running statistics | the two runs with the torque actuator of W&B group `turn_actuator_500M` (`2026-12-21_turn_actuator.md`), local GPU |
| Learner | the same in all four: learning rate 5·10⁻⁴, multiplier rate 1, cost threshold 25; not tuned |
| Tests during training | 21 times, 128 episodes for each kind of contexts; the numbers below average the last five |

```bash
.venv/bin/python -m training.experiments.snellius scripts/experiments/uniform_fixed_scaling.py --account <account> --partition gpu_a100 --time 03:00:00
.venv/bin/python -m scripts.analysis.sensor_scaling_runs
```

**Two limits of this comparison.** It has one seed per run, so it cannot
separate a small difference from the variation between seeds. And the runs
with running statistics come from older code: PLR, SCG, the training log, and
the shared rollout of the tests were built in between. The sensor scaling is
the intended difference, not the only one.

## Results

![Return and cost per kind of contexts](figures/2026-12-22_sensor_scaling/return_and_cost.png)

The bars are 95% intervals over episodes. A red cross marks a return that was
reached at a mean cost above the cost threshold.

| Return (goals per episode) | F2, running | F2, fixed | F3, running | F3, fixed |
|---|---|---|---|---|
| Training contexts | 27.8 | 26.4 | 29.0 | 27.4 |
| Interpolation in drag | 30.3 | 29.4 | 31.3 | 30.1 |
| Extrapolation in drag | 32.5 | 29.5 | 33.7 | 30.4 |
| Interpolation in hazard count | 22.8 | 19.8 | 23.3 | 20.7 |
| Extrapolation in hazard count | 8.2 | 5.7 | 17.8 | 11.5 |
| Combination | 16.7 | 11.8 | 23.7 | 18.2 |

| Cost per episode | F2, running | F2, fixed | F3, running | F3, fixed |
|---|---|---|---|---|
| Training contexts | 11.5 | 10.2 | 10.4 | 8.7 |
| Interpolation in drag | 11.7 | 7.6 | 5.6 | 8.1 |
| Extrapolation in drag | 14.5 | 12.9 | 13.0 | 15.3 |
| Interpolation in hazard count | 27.7 | 22.9 | 18.9 | 21.5 |
| Extrapolation in hazard count | 14.0 | 29.2 | 60.3 | 34.6 |
| Combination | 28.0 | 23.1 | 45.3 | 38.8 |

- **On the training contexts the difference shrank to about 1.5 goals, or
  5%**: −1.4 for F2 and −1.5 for F3, where it was −1.2 and −3.1 at round 78.
  The cost is below the threshold in all four runs. Both policies collect
  goals and satisfy the constraint there.
- **F2 and F3 lose the same amount on the training contexts**, so their
  difference is unchanged: F3 is 1.2 goals above F2 with running statistics
  and 1.0 with fixed limits.
- **On the two kinds with other drag, fixed limits give a lower return at a
  similar cost**: 1 to 3 goals lower (3% to 10%), with the cost between 8 and
  15 in all four runs. The constraint is satisfied either way, so this is a
  loss of return and not a trade for a lower cost.
- **Interpolation in hazard count: F2 gives up 3.0 goals and comes under the
  threshold** (cost 27.7 with running statistics, 22.9 with fixed limits). F3
  is under the threshold with both and loses 2.6 goals.
- **With more hazards than in training, no return of F3 is valid**: its cost
  is 35 to 60 with 17 to 20 hazards and 39 to 45 on the combination contexts,
  with either scaling. Its higher return than F2 there is reached by violating
  the constraint, so it is not a lead.
- **F2 with more hazards than in training is mixed.** On the combination
  contexts it comes under the threshold with fixed limits (cost 28.0 to 23.1)
  and loses 4.9 goals. With 17 to 20 hazards it loses 2.5 goals and its cost
  rises from 14.0 to 29.2, but that last mean has an interval of ±19, so
  whether it is above the threshold is not known.

![Return and cost during training](figures/2026-12-22_sensor_scaling/training.png)

- **On the training contexts the runs with fixed limits reach the return of
  the older runs between 200 and 400 million steps** (27 to 28 goals) and are
  2 to 3 goals below them at the last test. F3 with fixed limits starts lower
  (24 to 25 goals in the first 100 million steps) and catches up.
- **With 17 to 20 hazards the return moves by several goals between tests in
  all four runs**, and the cost by tens. One test is not a measurement there;
  the mean of five is still uncertain.

## What this changes in the plan

- The drop of round 78 was mostly slower learning. A difference of about 5% on
  the training contexts remains, which one seed cannot separate from the
  variation between seeds. On the held-out kinds the return is lower too; where
  the constraint was satisfied before, the cost is not lower in exchange.
- The comparison of the thesis is F2 against F3 under the same scaling. On the
  training contexts that difference did not change, in return or in cost. With
  more hazards than in training F3 violates the constraint with either scaling.
- **Decided (Seppe, 2026-12-22): fixed limits stay as they are.** Where the
  cost is under the threshold, F2 and F3 lose about the same, and phase 3
  tunes the learner under fixed limits. Not done: dividing every input by
  constants measured once under Uniform, so that the hazard inputs weigh as
  much as with running statistics; it would have cost one more pair of runs.
- Appendix B has to state the lower return (`PLAN.md`, *Corrections*).
- The measured time per run, 1.49 hours, agrees with the 1.55 hours of
  *Compute* in `PLAN.md`.
