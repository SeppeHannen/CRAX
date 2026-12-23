# Design record of the thesis

A condensed index of the design of the empirical analysis, as it stands on 21 December 2026.
The source of truth is the author's own text: the Introduction and Chapter 5 (`chapters/empirical_analysis.tex`).
Appendix B (`appendices/implementation.tex`), Appendix C (`appendices/protocol.tex`) and this file were written by
an AI model and are less certain. Where any of them differs from the Introduction or Chapter 5, those two are right
and the other must be corrected. No experiment of this design has been run.

## 1. Terms (one term per concept)

- **Context** x = (drag δ, hazard count h). Context space: drag in [0.5, 1.5], hazard count in {0, ..., 20}.
- **Cell**: one drag band (width 0.05) and one hazard count. 20 bands x 21 counts = 420 cells.
  Band i = 0..19 has the midpoint 0.525 + 0.05 i. An **evaluation context** is the midpoint of a cell.
- **Formulations** F0 to F3 (LaTeX macros `\Fzero` to `\Fthree`):
  F0 context-blind policy, aggregate constraint; F1 context-conditioned policy, aggregate constraint;
  F2 context-conditioned policy, per-context constraint; F3 context-blind policy, per-context constraint.
  The experiments compare F2 with F3.
- **Cost threshold** d = 25 per episode (never "budget" or "limit"). **Multiplier** λ(x), **multiplier network** λ_ψ.
- **Training distribution**: Uniform, PLR or SCG. A **curriculum** is PLR or SCG.
  PLR = Prioritized Level Replay (Jiang et al. 2021); SCG = Safe Curriculum Generation (Koprulu et al. 2025).
- **Training contexts**: the 178 cells in which a policy trains. **Held-out contexts**: the other cells.
- **Training configuration** T1 to T8 = (formulation, training distribution, cells). **Reference policy**: a
  formulation trained under Uniform sampling on all 420 cells (T7 for F2, T8 for F3).
- **Run**: one training run with one seed; 12 runs for each configuration. **Training round**: 655,360 time steps;
  a run has 780 rounds = 5.11e8 time steps. **Checkpoint**: every 39 rounds.
- **Return** = goals reached per episode, undiscounted. **Cost** = undiscounted episode cost. Episode length 1000.
- **Context input**: what a policy of F2 receives. "F2" alone always means F2 with the true context input;
  variants are named after their input ("F2, mean input", "F2, drag error +0.05").
- **Wrong context input**: a fixed input (mean input, low-drag input, many-hazards input) or an input error
  (drag error, hazard-count error).
- **The four measures**, always in this order: mean return, mean cost, constraint satisfaction rate, excess violation.
- **Subquestion** SQa.b (never "research objective").
- **Equivalent training run**: 5.11e8 time steps of evaluation.

## 2. Contexts

- Drag bands: low I_low = {3..8} (0.65 <= δ < 0.95), high I_high = {12..19} (1.10 <= δ <= 1.50),
  gap {9, 10, 11}, below {0, 1, 2}.
- Hazard counts: few H_few = {0..10}, many H_many = {14, 15, 16}, gap {11, 12, 13}, above {17..20}.
- Training cells: (I_low x H_few) + (I_high x H_few) + (I_high x H_many) = 66 + 88 + 24 = 178.
- Five kinds of held-out contexts. Each differs from the training contexts in one way.

  | Kind | Cells | Count |
  |---|---|---|
  | Interpolation in drag | gap x H_few | 33 |
  | Extrapolation in drag | below x H_few | 33 |
  | Interpolation in hazard count | I_high x gap | 24 |
  | Extrapolation in hazard count | I_high x above | 32 |
  | Combination | I_low x H_many | 18 |

- The other 102 held-out cells belong to no kind and appear in the maps only.

## 3. Training configurations

| Code | Formulation | Training distribution | Cells | Runs |
|---|---|---|---|---|
| T1 | F2 | Uniform | 178 training cells | 12 |
| T2 | F3 | Uniform | 178 | 12 |
| T3 | F2 | PLR | 178 | 12 |
| T4 | F3 | PLR | 178 | 12 |
| T5 | F2 | SCG | 178 | 12 |
| T6 | F3 | SCG | 178 | 12 |
| T7 | F2 | Uniform | all 420 (reference policy of F2) | 12 |
| T8 | F3 | Uniform | all 420 (reference policy of F3) | 12 |

96 training runs. There is no reference policy under PLR or SCG.

Tuning (Appendix C.1): 60 runs. Stage 1: 6 PPO-Lagrangian settings x {F2, F3} x 3 seeds = 36. Stage 2: 2 PLR
settings x 2 x 3 = 12. Stage 3: 2 SCG settings x 2 x 3 = 12. Evaluation with 128 episodes in each training context.
Selection: among the settings with a median excess violation of at most 0.5, the highest median return; otherwise
the lowest median excess violation. Tuning seeds are separate from the seeds of the results.

## 4. Evaluations

All evaluate stored policies with sampled actions, on the same layouts for all policies. A repeat on a GPU gives the
same layouts but not identical episodes, so each evaluation is run once and stored.

| Code | Name in the text | What | Policies | Contexts | Episodes | Equivalent training runs |
|---|---|---|---|---|---|---|
| E1 | the evaluation with the true context input | final policy, constant drag | T1 to T8 (96) | all 420 | 256 | 20.2 |
| E2 | the evaluation of the checkpoints | checkpoints at rounds 78, 156, ..., 702 | T1 to T6 (72 runs x 9) | 178 training | 64 | 14.4 |
| E3 | the evaluation with a wrong context input | final policy of F2, 11 wrong inputs | T1, T3, T5 (36) | 178 training | 256 | 35.3 |
| E4 | the evaluation with changing drag | final policy, random walk of the drag | T1, T2 (24) | 25, each with 4 sizes | 256 | 1.2 |

- E3 inputs. Fixed inputs: mean input (1.115, 6), low-drag input (0.65, 10), many-hazards input (1.10, 16).
  Drag errors -0.10, -0.05, +0.05, +0.10. Hazard-count errors -2, -1, +1, +2. An input that would leave the context
  space is set to the nearest value inside it.
- E4. The drag starts at the drag of the context. At every time step a normal step with mean zero and standard
  deviation σ / sqrt(1000) is added, so the drag at the end of the episode has the standard deviation σ around its
  start. At an end of the drag range of the training contexts in which it starts, [0.65, 0.95) or [1.10, 1.50], the
  drag is reflected. Starting drag 0.80 with h in H_few and 1.30 with h in H_few or H_many: 25 contexts.
  σ in {0, 0.05, 0.10, 0.15}; σ = 0 is a constant drag. F2 receives the starting drag and the hazard count
  throughout the episode. All policies get the same walks.
- The training logs supply the multipliers at the 178 training contexts after every round (for SQ2.4).

## 5. Measures and statistics

- Estimated return and cost of a policy in a context: the mean over the n episodes. Standard error se = sd / sqrt(n).
- **Violated context** (the only rule): estimated cost > d + 1.645 se. 1.645 is the 95th percentile of the standard
  normal distribution; the rule is a one-sided test at the 5% level.
- **Constraint satisfaction rate** = share of the contexts that do not count as violated. Reference value 95%: a
  policy that satisfies the constraint in every context has an expected rate of at least 95%.
- **Excess violation** = (cost - d) of the violated contexts, averaged over all contexts of the set.
- **Respects the constraints** (on a set of contexts): the 95% interval of the constraint satisfaction rate does not
  lie entirely below 95%.
- **Advice** (F2 or F3, for each situation of a reader): if only one formulation respects the constraints, that one; if
  both do, the one with the higher mean return; if neither does, neither is safe and the one with the lower excess
  violation is named. A difference counts if its 95% interval excludes zero; otherwise there is no clear difference.
- Calibration check of the rule: Appendix C.4. It needs the cost of every episode.
- The margin of the rule grows with the standard deviation of the episode cost. Appendix C reports that standard
  deviation, averaged over the contexts of a set, for every configuration (table `cost_spread`).
- **Multiplier variation** S(λ): mean absolute change of the multiplier per round after round 156, averaged over the
  178 training contexts.
- Final policies are reported for each kind of contexts separately. The ten evaluated checkpoints are shown as
  training curves only.
- Aggregation: every measure is computed for each run; a configuration is summarised by the interquartile mean over
  its 12 runs with a 95% percentile bootstrap interval. A difference between configurations is the difference of
  their interquartile means, with the runs of each configuration resampled independently. A change within a run
  (wrong input against true input, changing drag against constant drag) is computed for each run first.

## 6. Research questions, subquestions and what answers them

Wording as in the introduction and in Chapter 5. The map with tables and figures is Table 5.9 of the thesis.

**RQ1, Training contexts and context estimation error** (Uniform sampling only)
- SQ1.1 F2 against F3 in the training contexts: the four measures, F2 - F3, maps, scatter. T1, T2 / E1.
- SQ1.2 F2 with a wrong context input against F2 with the true input: change of the four measures. T1 / E1, E3.
- SQ1.3 F2 with a wrong context input against F3. T1, T2 / E1, E3.

**RQ2, Curriculum compatibility and multiplier stability**
- SQ2.1 Uniform, PLR and SCG for F2, during training and for the final policy. T1, T3, T5 / E1, E2.
- SQ2.2 The same for F3. T2, T4, T6 / E1, E2.
- SQ2.3 F2 - F3 under Uniform, under PLR and under SCG (levels, no gains). T1 to T6 / E1.
- SQ2.4 Multiplier variation: ratio to Uniform per formulation and ratio of the ratios. T1 to T6 / logs.

**RQ3, Generalization to held-out contexts**: "How do context conditioning and curriculum learning affect return
and per-context constraint satisfaction on held-out contexts?" Everything is reported for each of the five kinds.
- SQ3.1 F2, F3 and F2 - F3, one table for each training distribution. Under Uniform sampling also each reference
  policy and each formulation minus its reference policy (T1 - T7, T2 - T8). If a reference policy does not respect
  the constraints on a kind, a violation of its formulation there is not attributed to holding the kind out.
  T1 to T8 / E1.
- SQ3.2 PLR - Uniform and SCG - Uniform for each formulation (T3 - T1, T5 - T1, T4 - T2, T6 - T2). T1 to T6 / E1.
- SQ3.3 The change of F2 - F3 when a curriculum replaces Uniform sampling: (T3 - T4) - (T1 - T2) and
  (T5 - T6) - (T1 - T2). The runs of the four configurations are resampled independently and the whole expression
  is computed again for every resample. T1 to T6 / E1.

**RQ4, Robustness to unmodeled dynamics mismatch**: "Do context-blind policies (F3) exhibit greater robustness to
dynamics mismatch?" No subquestions. Stationary mismatch is covered by SQ1.2 and SQ1.3. Section 5.10 tests
non-stationary mismatch with E4: the change of the four measures against the constant drag, for F2 and F3, and the
difference between the two changes. The formulation that changes less is the more robust. T1, T2 / E4.

## 7. Compute

- One training run: 2.6 hours on one A100 (planning value) = 332.8 SBU. Evaluation is counted in equivalent
  training runs.
- 96 training runs + 71.1 for E1 to E4 + 60 tuning runs + 2.7 for their evaluation = 229.8 equivalent training
  runs, about 76,500 SBU of the 100,000 SBU available (reserve 24%).
- Episodes: E1 10,321,920; E2 7,382,016; E3 18,044,928; E4 614,400; tuning 1,367,040.
- One more seed for all eight configurations costs about 4,600 SBU.

## 8. Mock results

Every table and figure of Sections 5.7 to 5.10 is a mock-up from invented data, produced by the package `study/`
at the root of the repository through `figure_scripts/planned_results.py` (see `README.md`). After the experiments
only the data change.

Tables (`tables/planned/<name>.tex`, label `tab:<name with hyphens>`): `sq1_1`, `sq1_2`, `sq1_3`, `sq2_1`, `sq2_2`,
`sq2_3`, `sq2_4`, `sq3_1_uniform`, `sq3_1_plr`, `sq3_1_scg`, `sq3_1_reference`, `sq3_2`, `sq3_3`, `rq4`.
For Appendix C: `cost_spread`. For the Conclusions, not included in a chapter yet: `advice_training_contexts`, `advice_held_out_contexts`. Their rule is
in Section 5 above.

Figures (`figures/planned/<name>.pdf`): `context_space`, `rq1_measures`, `rq1_training_contexts`,
`rq1_scatter_formulations`, `rq1_fixed_input_maps`, `rq1_scatter_fixed_inputs`, `rq1_context_input`,
`rq2_training_f2`, `rq2_training_f3`, `rq2_measures`, `rq2_multipliers`, `rq3_generalization`, `rq3_curricula`,
`rq3_interaction`, `rq4_changing_drag`.

## 9. Decisions of the author that are settled

Do not reopen these unasked.

- RQ1 and RQ2 as they stand (19 December). SQ2.3 compares levels; it has no column for the difference of gains.
- RQ3: three subquestions; one reference policy for each formulation and none under a curriculum; the comparison
  with a reference policy is the plain difference on the kind (no "held-out effect", no matched training contexts,
  no equation).
- RQ4: no subquestions; Uniform sampling only; a random walk of the drag that stays inside the drag range of the
  training contexts; one table (the change against the constant drag) and one figure.
- A context counts as violated above 1.645 standard errors (not 3). No noise floor.
- RQ1 and RQ4 are answered for the policies trained under Uniform sampling.

## 10. Open points

1. E3 also covers the F2 policies trained under PLR and SCG (T3, T5). No subquestion uses them. Leaving them out
   saves about 7,800 SBU.
2. 56 of the 1,958 combinations of E3 repeat E1: at the edge of the context space an input error is set to the
   nearest value inside it, which then equals the true input.
3. The thesis and the code disagree on the context: see notes N1 and N2 in `appendices/review_notes.tex`.
4. What the code still needs before the experiments can run: `appendices/review_notes.tex`, section "What the code
   needs before the experiments can run", with the code locations in `notes/facts_implementation.md`.
