# Which episodes should SCG judge a context by?

A simulation on stored episodes and a short training run each for F2 and F3
(W&B group `scg_trial_two_buffers`), step 1.7 of `PLAN.md`.

## Question

SCG may only train on contexts where it estimates the policy to be safe
(cost ≤ d̃ = 30) and good enough (return ≥ ζ). The paper estimates both from a
buffer of successes and a buffer of failures. Does that work with our noisy
costs, and if not, what is the smallest change that does?

## Setup

| | |
|---|---|
| Paper's text | successes, and the most recent failures however old |
| Authors' code | the same, but successes without room go to the failure buffer |
| All recent episodes | every episode of the last 13 rounds, no buffers |
| **Same period (chosen)** | the paper's two buffers, without the failures of a cell that are older than its oldest stored success |
| Simulation | the real SCG code from round 39 to 780 with ε = 0.07, three seeds. Episodes come from 8 checkpoints each of the F2 and F3 runs of `uniform_fixed_scaling_500M`, 32 per cell and checkpoint |
| Training runs | the chosen version, F2 and F3, one seed, 78 rounds, ε = 0.07, ζ = 14, local GPU; final policies evaluated with 128 episodes in each of the 178 training contexts |

"Unsafe" below means that the policy's measured mean cost is above 30 or its
mean return below ζ.

```bash
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.analysis.scg_estimates
XLA_FLAGS=--xla_gpu_enable_command_buffer= .venv/bin/python -m training.experiments.local scripts/experiments/scg_trial.py
.venv/bin/python -m training.stored_policies --group scg_trial_two_buffers --evaluations tuning
.venv/bin/python -m scripts.analysis.scg_trial_contexts
```

The stored episodes are in `data/2026-12-23_scg_episodes.npz`
(`scripts/analysis/scg_episodes.py`).

## Results of the simulation

![Training on unsafe contexts over training](figures/2026-12-23_scg_estimates/training_on_unsafe.png)

| Rounds 100 to 780 | Training on unsafe contexts | Safe contexts blocked | Unsafe contexts allowed | Cells with 14 to 16 hazards sampled (of 24) |
|---|---|---|---|---|
| Paper's text | 5.5% | 17% | 10% | 11.3 |
| Authors' code | 9.8% | 0.2% | 80% | 20.5 |
| All recent episodes | 4.5% | 1.5% | 21% | 11.2 |
| **Same period (chosen)** | **1.4%** | 8% | 7% | 3.9 |
| Uniform sampling | 10.4% | – | – | 24 |

- **The chosen version trains least on unsafe contexts**, with each of the three
  seeds (1.3% to 1.4%, against 5.4% to 5.6% for the paper's text).
- **The paper's text blocks one safe context in six**, because old failures keep
  counting. In 29% of the rounds no valid distribution is left. SCG then trains
  on the contexts of past successes, some of which are unsafe by now.
- **The authors' code hardly blocks anything** and trains on unsafe contexts
  about as often as Uniform: its stored successes all cost at most 30, so an
  unsafe context looks safe.
- **F3 is less clear than F2.** Up to round 371 the paper's text is better for F3
  (0.0% to 0.2% against 0.8% to 1.0%), and in the last 50 rounds the chosen
  version rises to about 8%, as the paper's text does.
- **The price is coverage**: only about 4 of the 24 cells with 14 to 16 hazards
  are trained on at a time.

## Results of the training runs

![Cost and return per context, sampled or not](figures/2026-12-23_scg_estimates/trial_contexts.png)

| Final policy, round 78 | F2 | F3 |
|---|---|---|
| Training on unsafe contexts, last 13 rounds | 3.9% | 3.8% |
| The same under Uniform sampling | 34% | 39% |
| Return on what SCG sampled / on all training contexts | 27.4 / 24.8 | 27.4 / 25.4 |
| Cost on what SCG sampled / on all training contexts | 10.2 / 27.0 | 10.2 / 37.8 |
| Return and cost with 14 to 16 hazards | 13.3 and 84 | 18.9 and 145 |
| Cells sampled, of 178 (of 24 with 14 to 16 hazards) | 130 (3) | 145 (8) |
| Safe contexts not sampled | 13 of 117 | 2 of 109 |

- **SCG stays where the policy is safe while the policy learns from it.** The
  contexts it sampled cost 10 on average. Every update had a valid distribution.
- **Over all training contexts neither policy satisfies the constraint yet**
  (mean cost 27 and 38, threshold 25). F3's higher return with 14 to 16 hazards
  comes at a cost of 145, so it is not a lead. The runs are a tenth of the
  full length.
- **The multipliers move mostly where SCG does not train.** Their mean change per
  round is 0.030 (F2) and 0.035 (F3) over all 178 contexts, but 0.008 and 0.014
  over the contexts that the round sampled.

## Limits

- The versions were compared, and the chosen one picked, on the same simulation.
  That can flatter it. No other version was trained.
- In the simulation the policy does not learn from what SCG samples.
- One training run per formulation, one ε, and 78 of 780 rounds.

## What this changes in the plan

- **Decided (Seppe, 2026-12-23): the chosen version is SCG in this thesis**, by a
  rule set before the full simulation ran: keep the paper's text unless the
  change trains less on unsafe contexts over the whole run. Appendix B states it.
- SCG will train on few contexts with 14 to 16 hazards. T5 and T6 must be read
  with that in mind; the training log shows the time steps per cell.
- S(λ) depends strongly on which contexts are counted, so the secondary check of
  step 1.4 is worth reporting with SQ2.4.
- The first full SCG runs (tuning stage 3) have to be checked for training on
  unsafe contexts near the end, above all for F3.
