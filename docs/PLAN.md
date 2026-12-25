# Plan to finish the thesis

Follow these steps from top to bottom. When the last step is done, the thesis is finished and defended. Every task should belong to a step here. If a task fits no step, it either does not move the thesis closer to completion or this plan is missing a step.

- **How to run the code and where files live:** `docs/README.md`.
- **Full experimental design:** the Introduction and Chapter 5 of the thesis (short version in `thesis/notes/DESIGN.md`).

**How to read this plan:**
- **Status values:** `todo`, `doing`, `waiting` (for the named person or thing), `done`, `dropped` (a decision made it unnecessary).
- **Claude** in this plan means the AI agent that does the work, whichever model it is.
- **File paths** start at the root of the repository.
- **GPU** marks a step that runs on a GPU. Claude must ask Seppe before starting it.
- **Key thesis codes:** **F2** is the context-conditioned policy and **F3** is the context-blind policy (both use a per-context constraint). **T1 to T8** are the eight training configurations. **E1 to E4** are the four evaluations of stored policies. **PLR** (Prioritized Level Replay) and **SCG** (Safe Curriculum Generation) are the two curricula. **RQ** and **SQ** are research questions and subquestions. **SBU** is the compute unit on Snellius.

## Now

Last updated: 2026-12-25.

- **Snellius is closed until after Christmas** (Seppe, 2026-12-23; the reopening date is not known here). Phase 3 waits for it. Decided: stage 1 of tuning does not run on the local GPU, where it would take about 3.5 days without a break.
- **Active now:** Phase R is underway (workflow and section-level tracker in `thesis/notes/ownership.md`; Seppe writes his own paragraphs). **R.1 (Chapter 1, Introduction)** finished on 2026-12-25 (rewritten to 1,174 words, RQ1/RQ2/RQ4 tightened and synced to Chapter 5 and `DESIGN.md`). Next in Phase R: **R.2 (Chapter 5, Empirical analysis)**. Appendix D (how the literature survey was done) is drafted; what is left of it is step 6.7.
- **Next for Seppe (no GPU needed):** continue Phase R (R.1 to R.4 before Phase 3); find out when Snellius reopens; ask when the supervisors want the draft (0.2); settle the corrections that are left (*Corrections*); check the literature survey (6.7); ask about the rules on AI use (7.1).
- **Next for Claude, before Snellius reopens:** draft the three conclusions with Seppe (1.9).
- **Next for Claude, once Snellius is open (ask Seppe before every GPU run):**
  1. The repeated smoke test (2.9).
  2. Phase 3: tune, starting with 3.1. Prepared on 2026-12-23: the job scripts of all three stages were generated and checked, and the checks of 3.3 to 3.5 are built.
- **Done:** 0.3, 1.1, 1.3 to 1.8, 2.1 to 2.4, 2.6 to 2.8, 4.1. 1.2 and 2.5 are dropped. **Phase 3 waits for** 2.9.

| Phase | What it gives the thesis | Status |
|---|---|---|
| 0. Safe start | Work is backed up, and the time left is known | doing |
| 1. Decide what the thesis will conclude | Experiments that can answer the question, whatever the outcome | doing |
| 2. Test everything | Code and settings that need no further changes | doing |
| 3. Tune F2 and F3 | A fair comparison | todo |
| 4. One seed of everything | Proof that the full chain works, from training to tables | todo |
| 5. All seeds | The data for Chapter 5 | todo |
| 6. Write the results | Results, conclusions, limitations, and abstract | todo |
| 7. Hand in and defend | The degree | todo |
| R. Read and own the text | A thesis Seppe can defend line by line | doing |

### Dates

| Milestone | Date |
|---|---|
| Thesis finished (Seppe's goal) | 1 January 2027 |
| Last day to hand in | 5 January 2027 |
| Defence | about 30 January 2027 |
| End of the Snellius budget | 31 October 2027 |

| By | Seppe | Claude |
|---|---|---|
| 22 December | Start phase 1 | 2.1 (done), 2.2, 2.3 |
| 23 December | Phase 1; read R.1 to R.4; 0.3 | 2.4 to 2.6 |
| 24 December until Snellius reopens | 0.2; 1.9; read R.1 to R.8; 6.3 to 6.5 | 1.9; 4.1 (done) |
| From the reopening | | 2.9, then phases 3, 4, and 5 |
| 1 January | Phase 6 done (the goal) | |
| 5 January | 7.6: last day to hand in | |

This schedule is tight. The runs of phases 3 to 5 need at least 51 hours with six jobs at a time, plus waiting and the decisions between stages. When the reopening date is known, decide whether to make a cut from *If time runs short*, before phase 3 starts. It works only if many jobs run in parallel on Snellius (six did in 2.4). If they do not, follow *If time runs short*.

### Two rules

1. **Make all design changes before phase 3.** Any later change to the environment, learner, or measures requires re-tuning, and may require re-running experiments.
2. **From phase 3 onward, do not change the design based on F2 or F3 results.** The thesis states that the protocol was fixed in advance. Record and report any deviation in Appendix C.

## Phase 0. Safe start

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 0.1 | Commit and push everything. | Claude | GitHub has all work. | done |
| 0.2 | Ask for the last day to hand in for a defence around 30 January, and ask when the supervisors want the draft. | Seppe | *Dates* is filled in. The last day to hand in is 5 January 2027. Still to ask: when the supervisors want the draft. | doing |
| 0.3 | Review all changes of `generalization` compared to `main`, with Claude and Gemini as separate reviewers, in a new session (decided 2026-12-22). In parts: (1) the environment and the learner, (2) contexts, Uniform, and PLR, (3) evaluations and measures, (4) results and experiment definitions, (5) SCG, after 2.2. Compare the code with Chapter 5 and Appendices B and C. Nobody edits during the review; fix the checked findings afterwards. Earlier notes: `runs/reviews/2026-12-22_steps_5_to_10.md` (on Seppe's computer, not in git). | Seppe, Claude, Gemini | Every finding is fixed or accepted before phase 3. Every result will come from this code, and Seppe trusts it. Done (2026-12-23): all 5 parts reviewed, pen-tested, and signed off by Seppe; review findings fixed in `bc89271` and `8678526`, and the multiplier-network Jensen floor fixed in `e4c06b5` (unclipped targets, `relu` output, Adam β₁ = 0.5). Merged into `main`. | done |
| 0.4 | Get access to Snellius. | Seppe | Login works and 100,000 SBU are available. | done |

## Phase 1. Decide what the thesis will conclude

The conclusion is **advice on when to use F2 and when to use F3** for each situation a reader can face (decided by Seppe, 2026-12-22). See *The conclusion* below for the planned table.

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 1.1 | Accept the rule that turns numbers into advice (*The conclusion*). | Seppe | Decided (Seppe, 2026-12-23): the thesis does not state the rule. The drafted paragraph is removed from Chapter 5, and Seppe gives the advice in the Conclusions (6.2) once there are results. The rule stays here and in `study/advice.py`, as our own check that the results support a conclusion. | done |
| 1.2 | Choose the smallest difference that still matters. | Seppe | Not needed (Seppe, 2026-12-22): a difference counts when its 95% interval excludes zero. Two consequences for the text: "no clear difference" does not show that F2 and F3 are equal, and a small difference can count, so the text must state its size. | dropped |
| 1.3 | Decide the rule for a violated context. The current rule can miss a context whose mean cost is high due to rare expensive episodes (`docs/README.md`, *Open issues*). Proposed: keep the rule, and also report the share of episodes above 25. | Seppe | Decided (Seppe, 2026-12-23): keep the rule. The standard deviation of the episode cost is reported in one table of Appendix C (`cost_spread`, built with mock data), because the rule's margin grows with it and a high spread is unwanted in itself. Chapter 5 has one sentence that points to the table; Seppe still has to check it. | done |
| 1.4 | Decide whether to report the multiplier variation a second time, over only the contexts that a training round sampled. The multiplier network also moves at contexts it did not sample, so the planned number includes that. SQ2.4 depends on this choice. | Seppe | Decided (Seppe, 2026-12-23): S(λ) over all 178 training contexts stays the primary number of SQ2.4. The training log now also has the time steps generated in every cell in every round, so S(λ) over only the sampled cells can be computed as a secondary check. Appendix C says so. The check itself is not built; it is part of phase 5. | done |
| 1.5 | Decide whether to score only the final checkpoint or the last five checkpoints. Using five makes results depend less on when training stops. Estimated cost: about 600 SBU more (at the speed measured in 2.4), with 64 episodes per context for each of the five instead of 256 for the final one. | Seppe | Decided (Seppe, 2026-12-23): only the final checkpoint, with 256 episodes per context. Appendix C already says this; no change was needed. | done |
| 1.6 | Decide whether to test a larger policy network (*The architecture*). | Seppe | Decided on 2026-12-22: no. The thesis keeps the networks of CRAX. | done |
| 1.7 | Decide the 7 questions in `docs/scg_choices.md`, and whether SCG stays in the design. Dr. Simão is on holiday, so Seppe decides them (decided 2026-12-22). | Seppe | Decided (Seppe, 2026-12-23): SCG stays, and `docs/scg_choices.md` records each choice. One change to the method: failures older than the oldest stored success of a context no longer count in the estimates. Built and tested; the reason and the numbers are in `docs/experiments/2026-12-23_scg_estimates.md`, the text in Appendix B. | done |
| 1.8 | Build the advice table in `study/` using the mock data. | Claude | The last table of the thesis exists before the first run starts. Result (2026-12-22): built in two parts, because one table does not fit on a page: `thesis/tables/planned/advice_training_contexts.tex` and `advice_held_out_contexts.tex`. The rule is in `study/advice.py` only. No chapter includes the tables yet; that is part of 6.2. | done |
| 1.9 | Draft the conclusion three times in advance: (a) F2 is better, (b) no clear difference, and (c) F3 is better. | Seppe, Claude | The planned data can support all three versions. | todo |

## Phase 2. Test everything

Training with F2 and F3 has run on a GPU (2.1). PLR, SCG, and the evaluations have not. Each test catches faults that would otherwise waste a day in phase 3 or phase 5.

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 2.1 | **GPU.** Run a Snellius smoke test: ten rounds of F2 and F3 (`scripts/experiments/snellius_smoke.py`). Limit: at most 40 minutes, about 170 SBU. | Claude | Both runs appear in W&B (Weights & Biases) with a checkpoint and training log, with no errors. Result: W&B group `snellius_smoke_v3`, 2026-12-22, both finished without errors. | done |
| 2.2 | **GPU.** Run short jobs with PLR and with SCG (`scripts/experiments/curricula_trial.py`). Run long enough for SCG to change its contexts: its first change comes after round 13, when the first full episodes end. | Claude | The training log shows that both curricula select contexts as intended. Result (W&B group `curricula_trial`, 2026-12-22): all four runs finished. PLR works as intended. SCG follows its own rules, but the policy loses most of its return when the first hazards appear, partly or wholly through a scaling fault (`docs/README.md`, *Open issues*). The fault is fixed: all sensors now have fixed limits. In the repeat (W&B group `curricula_trial_fixed_scaling`), the drop is gone, and SCG reaches all contexts up to 10 hazards within 78 rounds, but not yet 14 to 16. Two full Uniform runs with fixed limits (W&B group `uniform_fixed_scaling_500M`): the return on the training contexts is about 5% lower than with running statistics at a similar cost (9 to 12, below the threshold), and 23% to 35% lower with more hazards than in training, where F3 is above the threshold with either scaling (`docs/experiments/2026-12-22_sensor_scaling.md`). Decided (Seppe, 2026-12-22): accepted; fixed limits stay as they are. | done |
| 2.3 | **GPU.** Evaluate the same stored policy twice as Snellius jobs (`training.experiments.snellius_evaluations`). | Claude | Both outcomes are compared. Result (2026-12-22): E1, E3, and E4 work on Snellius, with outcomes in W&B. The repeat was not identical (66% of the episode returns differ), but the differences are no larger than normal noise. Accepted (Seppe, 2026-12-22): the thesis promises the same layouts, not identical episodes; Appendix C says so. E2 has not run yet; it needs a full run. | done |
| 2.4 | Measure from steps 2.1 to 2.3: hours per run, hours per evaluation, and how many jobs run at the same time. | Claude | *Compute* and *Dates* contain measured numbers. Six jobs ran at the same time; the maximum is not known. | done |
| 2.5 | Implement the option for a larger policy network. | Claude | Not needed: 1.6 is no. | dropped |
| 2.6 | Settle every item in *Open issues* in `docs/README.md`: fix it, accept and document it in the thesis, or ask Tristan (the upstream CRAX author). Settled on 2026-12-22: overlapping hazards (accepted), the repeat that is not identical (accepted, 2.3), `episodic/*` values (not missing in any real run; the logger now has a lock), unknown `--env_kwargs` (an error on Safe Goal), and the runtime of the in-training tests (measured in 2.4). The rule for a violated context is kept (1.3, 2026-12-23). On 2026-12-23, 1.4 and 1.7 settled three more. The last three were text fixes, now in the thesis (2.7). | Seppe, Claude | The open issues list is empty. | done |
| 2.7 | Apply the design text fixes (*Corrections*) after reading R.1 to R.4. | Seppe | The thesis text matches what the code does. Ten corrections were drafted by Claude and accepted by Seppe on 2026-12-23. The three that are left do not block phase 3 (*Corrections*). | done |
| 2.8 | Run all CPU tests and tag the commit. | Claude | Only the known upstream failures remain (`docs/known_defects.md`). Done on 2026-12-23: 39 failures and 20 errors, all known. All later runs use the tag `thesis-runs-2026-12-23`. | done |
| 2.9 | **GPU.** Repeat the Snellius smoke test on the tag of 2.8, because the multiplier network (`e4c06b5`) and SCG changed after every Snellius run: 20 rounds of F2 under Uniform and of F3 under SCG (`scripts/experiments/snellius_smoke.py`). Limit: at most 40 minutes per job, about 170 SBU in total. | Claude | Both runs finish with a checkpoint and a training log, at the speed of 2.4, and SCG has updated its contexts. | waiting (Snellius) |

## Phase 3. Tune F2 and F3

Appendix C fixes the tuning candidates and the selection rule. Estimated cost: 60 runs, about 12,300 SBU.

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 3.1 | **GPU.** Stage 1: tune learning rate and multiplier rate across 36 runs (`scripts/experiments/thesis_tuning_learner.py`), then evaluate them. The commands are in `docs/README.md` (*Tuning, step by step*). | Claude | 36 evaluated runs. | todo |
| 3.2 | Test the larger policy network. | Claude | Not needed: 1.6 is no. | dropped |
| 3.3 | Check that F2 and F3 respect the constraints and have stopped improving (`training.results.tuning_checks`). | Seppe, Claude | One setting is chosen for each formulation. If no setting of a formulation respects the constraints, stop and discuss. | todo |
| 3.4 | Use the spread between seeds to estimate how large a difference 12 seeds can detect (`training.results.tuning_checks`). | Claude | The size is known, and Seppe has accepted it or the number of seeds is discussed now. | todo |
| 3.5 | **GPU.** Stages 2 and 3: tune PLR and SCG (12 runs each), then evaluate them. | Claude | One setting is chosen for each curriculum under each formulation. Check with `training.results.tuning_checks` how many cells SCG actually trains on, and how much of its training near the end is on contexts whose measured cost is above 30, above all for F3 (`docs/experiments/2026-12-23_scg_estimates.md`). | todo |
| 3.6 | Record the chosen settings and all tested candidates in Appendices B and C. | Claude, Seppe checks | The settings are frozen. | todo |

## Phase 4. One seed of everything

Estimated cost: about 2,300 SBU. The goal is to verify that the full pipeline works, not to see which formulation wins.

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 4.1 | Update the results code to accept one seed when marked as a trial. It currently refuses fewer than 12 seeds. | Claude | The tables can be generated in step 4.4. Done on 2026-12-23: `python -m training.results --trial` takes exactly one run of each configuration and marks every figure, every table, and the conclusions as no result. Tried on synthetic data, up to a built copy of the thesis. | done |
| 4.2 | **GPU.** Train seed 1 of T1 to T8 (8 runs). | Claude | 8 finished runs. | todo |
| 4.3 | **GPU.** Run evaluations E1 to E4 on those 8 policies, plus the calibration check. | Claude | All outcomes are in W&B. The spread of episode costs is compared with Appendix C, and between F2 and F3 (table `cost_spread`): if it differs much, the rule for a violated context is more lenient towards the formulation with the larger spread. | todo |
| 4.4 | Generate every table and figure, and check whether each one answers its question. | Seppe, Claude | Every table is generated without manual edits. | todo |
| 4.5 | Decide whether to proceed or repair. | Seppe | Decision is go. If code and settings did not change, this counts as seed 1 of 12; otherwise re-run it. | todo |

## Phase 5. All seeds

Estimated cost: about 24,800 SBU.

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 5.1 | **GPU.** Train the remaining 11 seeds of T1 to T8 (88 runs). | Claude | 96 finished runs in total. Re-run any crashed run with the same seed; never drop a run because of its result. | todo |
| 5.2 | **GPU.** Run evaluations E1 to E4 on all policies. | Claude | All outcomes are in W&B. | todo |
| 5.3 | Generate all tables, all figures, and the advice table. | Claude | Real outputs replace the mock-ups in the thesis. | todo |
| 5.4 | Copy all evaluation outcomes and training logs from W&B to a second storage location. | Claude | All results can be reproduced after the defence. | todo |

## Phase 6. Write the results

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 6.1 | Write the findings in every subsection of RQ1 to RQ4. | Seppe | No mock-up note remains. | todo |
| 6.2 | Write the Conclusions: one answer per research question, followed by the advice table. Say with the advice that no clear difference does not show that F2 and F3 are equal; that sentence was in the paragraph removed in 1.1. | Seppe | A reader knows when to use F2 and when to use F3. | todo |
| 6.3 | Write the limitations (*Limitations*). | Seppe | Every known weak point is named. | todo |
| 6.4 | Revise Future work: repeat with other architectures, environments, and algorithms. | Seppe | Future work follows directly from the limitations. | todo |
| 6.5 | Check that the Introduction promises only what the thesis delivers. | Seppe | Every listed contribution maps to a section. | todo |
| 6.6 | Write the abstract, then the preface. | Seppe | Both exist. | todo |
| 6.7 | Check the literature survey (Appendix D): classify the 21 papers of the sheet *Verify (20%)* in `literature_mapping.xlsx`, and decide whether arXiv 2010.05150 and 2606.14029 are F2 or F3 (the policy does not observe the layout, so the survey's own rule says F3). Needs no GPU; do it before 7.3. | Seppe, Claude updates the text | The agreement is in Appendix D, and Table 4.1 and the Introduction match the final counts. | todo |

## Phase 7. Hand in and defend

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 7.1 | Check the rules of TU/e and of the supervisors on AI use, and write the AI statement. Most of the first draft was written by an AI model, and AI models screened and classified the papers of the literature survey (Appendix D). The check of 6.7 does not replace this statement. **Ask early.** | Seppe | The AI statement is accepted. | todo |
| 7.2 | Ask what else TU/e requires: forms, committee, plagiarism check, and publication. **Ask early.** | Seppe | Every requirement is added to this phase. | todo |
| 7.3 | Send the full draft to the supervisors and address their comments. Ask Dr. Simão then whether the propositions named in `thesis/appendices/review_notes.tex` are new, and to check the SCG decisions of 1.7. | Seppe | All supervisor comments are answered. | todo |
| 7.4 | Turn off review notes, remove every TODO, delete unused references, and build the PDF. | Claude | A clean PDF build. | todo |
| 7.5 | Read the final PDF from start to end. | Seppe | Nothing left to correct. | todo |
| 7.6 | Hand in the thesis. | Seppe | Thesis is handed in. | todo |
| 7.7 | Make slides, practise the talk, and review *Questions for the defence*. | Seppe | The defence is completed. | todo |
| 7.8 | Share the CRAX findings with Tristan (`docs/upstream_notes.md`). Not required to hand in. | Seppe | Sent to Tristan. | todo |

## Phase R. Read and own the text

Runs in parallel with the other phases. **Workflow and section-level tracker:** `thesis/notes/ownership.md` (read it automatically at the start of any Phase R session). Work in small steps (never dump a full-chapter table): one paragraph at a time, where **Seppe types his own rewrites** and Claude critiques, verifies claims/citations/math/code, and writes clean LaTeX, then builds and syncs at section end.

A part is `done` when Seppe can explain it without notes, state why each claim holds, and answer the hardest question he could get on it. Add that question to *Questions for the defence*.

| # | Part | Words | Read before | Look hardest at | Status |
|---|---|---|---|---|---|
| R.1 | Chapter 1, Introduction | 1,174 | phase 3 | The six advantages; the citations filled in by an AI model | done |
| R.2 | Chapter 5, Empirical analysis | 8,300 | phase 3 | The measures and the rule for a violated context | todo |
| R.3 | Appendix B, Implementation | 2,300 | phase 3 | Whether the text matches what the code does | todo |
| R.4 | Appendix C, Protocol | 2,200 | phase 3 | Every promise made here must be kept | todo |
| R.5 | Chapter 3, Background | 3,900 | phase 6 | Duality, occupancy measures, PLR, and SCG | todo |
| R.6 | Chapter 4, Formulations and theory | 4,800 | phase 6 | Work through the three examples by hand; check the survey table and Appendix D (literature mapping) | todo |
| R.7 | Appendix A, Proofs | 7,000 | phase 6 | Redo every proof on paper | todo |
| R.8 | Chapter 2, Related work | 1,700 | phase 6 | Open the papers that support each claim | todo |

---

The sections below provide background for the steps above.

## The conclusion

**The advice table.** Each row gives a recommendation (*use F2*, *use F3*, or *no clear difference*), along with the differences in return, cost, and excess violation.

| Reader's situation | Comparison | Answered by |
|---|---|---|
| Knows the context, trains without a curriculum, and stays in the training contexts | T1 − T2 | SQ1.1 |
| Wants to train with a curriculum | T3 − T4 (PLR), T5 − T6 (SCG) | SQ2.3 |
| Will encounter contexts outside the training contexts | F2 − F3 for each of the five kinds of held-out contexts, for each training distribution | SQ3.1 |
| Has only an estimate of the context | F2 with a wrong context input − F3 (shows the error size up to which F2 stays better) | SQ1.3 |
| Expects dynamics to change during an episode | F2 − F3 at a constant drag and under each random walk of the drag | RQ4 |

**Proposed decision rule (step 1.1)**, using the same priority order as tuning:

1. If only one formulation respects the constraints, use that one.
2. If both respect the constraints, use the one with the higher return.
3. If neither respects the constraints, name the one with the lower excess violation and state that neither is safe.

A difference in return or excess violation counts when its 95% interval excludes zero, as in Appendix C. Otherwise the advice is *no clear difference*.

**Decided for step 1.1 (Seppe, 2026-12-22):**

- **Respecting the constraints is judged by the 95% interval**, not by whether the estimate lies just above or below the reference. This is the rule that Chapter 5 already has: a formulation fails only if the whole interval of its constraint satisfaction rate lies below the reference value.
- **RQ4 keeps reporting how much F2 and F3 change**, and the difference between the two changes. The advice table shows F2 − F3 at a constant drag and at each size of the random walk, so a reader who knows how much their dynamics change can see which formulation to prefer.

**The six advantages in the Introduction**, and how each is tested:

| Claimed advantage | Comparison | Where |
|---|---|---|
| F2 (1): Can specialise to each context | F2 − F3 on the training contexts (T1 − T2). | SQ1.1 |
| F2 (2): No duality gap | Cannot be separated empirically from advantage 1: both sit inside the same F2 − F3 difference. With partial observations, neither formulation holds the theoretical guarantee anyway. | Theory in Chapter 4 |
| F2 (3): A curriculum disturbs it less | Multiplier variation. Comparing return and cost gains directly would require (T3 − T4) − (T1 − T2) for PLR and (T5 − T6) − (T1 − T2) for SCG on the training contexts. Chapter 5 does not include that comparison, and the advice table does not need it. | SQ2.4 |
| F3 (1): Not misled by a wrong context | F2 with a wrong context input − F3, for each error size. | SQ1.3 |
| F3 (2): Robust to dynamics that differ but stay fixed | Uses the same numbers as F3 (1); the Introduction explains why. | SQ1.2, SQ1.3 |
| F3 (3): Robust to dynamics that change during an episode | Change of F2 − change of F3 under drifting drag. | RQ4 |

Key notes on the conclusion:

- Neither table requires extra training runs.
- Equal mean costs do not mean equal safety. Both formulations train toward the same cost threshold, so excess violation is needed to expose contexts far above it.
- **F2 may not win.** In the first untuned single-seed runs, F3 reached a slightly higher return than F2 on the training contexts (29.2 vs. 28.5, replays with 32 episodes per context) at a lower cost. One seed proves nothing, but the conclusion must still be valuable if F3 performs as well as F2.

## The architecture

The policy network has 4 layers of 32 units. The critics have 5 layers of 256 units. All use swish activations.

**Where they come from** (checked on 2026-12-22): they are the networks of CRAX. Appendix H of the CRAX paper (Tomilin et al., 2026, Table 9) lists the same sizes and activation, and says that they follow Brax's PPO (Freeman et al., 2021). The sizes in our code are unchanged from the CRAX commit we started from.

**Decided (Seppe, 2026-12-22):** keep them. Reasons for the thesis:

- They are the published networks of the benchmark, so we did not choose them to favour F2 or F3.
- F2 and F3 get the same networks and differ only in their input.

**What this reason does not cover:**

- CRAX did not test other network sizes. Its sweeps cover the learning rate, entropy coefficient, discount, GAE λ, clip ε, and the safety settings. So write "the benchmark's networks", not "tuned networks".
- CRAX trains one task at a time. A policy this small may lack capacity to specialise per context, which could hide F2's first advantage. This stays a limitation.
- The **multiplier network** (2 layers of 64 units) is our own addition. CRAX has a single multiplier instead, so this size needs its own reason.

## Limitations

**Decided (Seppe's three):**

- One network architecture for all experiments.
- One environment: Safe Goal Point.
- One algorithm: PPO-Lagrangian.

**Proposed additions:**

- Policies have no memory. A policy with memory could infer the context itself, forming a middle ground between F2 and F3.
- Simulation only: no real robot and no real context estimator.
- One cost threshold and one choice of held-out contexts.
- 12 seeds: confidence intervals may be too narrow.
- F0 and F1 (the aggregate-constraint formulations) are studied in theory only.
- F2's second advantage (no duality gap) is not measured separately from its first advantage.
- Combined difficulties (such as a wrong context input outside the training contexts) are mostly untested.
- SCG is our adaptation; the paper leaves parts of the method unspecified, and we changed which failures count in its estimates. It trains on only a few of the 24 contexts with 14 to 16 hazards (3 for F2 and 8 for F3 in a short trial), so those are nearly held out under SCG.
- The rule for a violated context can miss a context whose mean cost is high through rare, very expensive episodes, because those episodes also widen the rule's margin (1.3; numbers in `docs/experiments/2026-12-21_turn_actuator.md`). Not flagged means no clear evidence of a violation, not proven safe.

## Corrections

Ten corrections are in the text since 2026-12-23. These items still wait to be fixed:

| Where | What to fix |
|---|---|
| Appendix C and a Chapter 5 caption | The standard error range of 0.6 to 2.8 comes from older runs. New runs have rare, very expensive episodes; verify this in step 4.3. |
| Chapter 2 or 3 | Read R. Toonen's TU/e thesis (2024) on curricula in constrained RL (supervised by Dr. Simão), and cite it if relevant. |

## Questions for the defence

Add one hard question after reading each part in Phase R.

1. Why this architecture, and would a larger policy change the answer? (1.6)
2. F2 can represent everything F3 can. How can F3 perform better in your results?
3. Why is a context with a mean cost above 25 not always counted as violated? (1.3)
4. Why did you exclude F0 from the experiments instead of running it as a baseline, given that 87% of robotics CRL studies use it? (R.1)

## Compute

Calculated from the Snellius tests of 2026-12-22 (A100, 128 SBU per hour). They replace the planning estimates of Appendix C, which assumed 2.6 hours per run and 76,500 SBU in total.

- **One training run:** about 1.55 hours. Training is 1.30 hours at the measured 109,000 steps per second; startup and the 21 tests add the rest.
- **Evaluations of one policy:** E1 takes 11.4 minutes, E3 47 minutes, and E4 3 minutes (measured). E2 takes about 11 minutes and a tuning evaluation about 3 minutes (estimated from the speed of E1).

| Phase | Runs | GPU hours | SBU |
|---|---|---|---|
| Phase 3, tuning and its evaluation | 60 | 96 | 12,300 |
| Phase 4, one seed and its evaluations | 8 | 18 | 2,300 |
| Phase 5, 11 seeds and their evaluations | 88 | 194 | 24,800 |
| **Total of the design** | **156** | **308** | **39,400** of 100,000 |

With six jobs at a time, 308 GPU hours take at least 51 hours. Waiting in the queue, crashed runs, and the decisions between the tuning stages come on top. The calibration check of step 4.3 is not included.

## If time runs short

Make cuts in this order, before phase 3 if possible. Report every cut in the thesis.

1. **Drop the larger policy (1.6).** Done on 2026-12-22.
2. **Drop SCG (T5, T6, and its tuning).** Saves 36 runs and removes the least certain part of the design. RQ2 and RQ3 are then answered with PLR alone, and the Introduction must be updated.
3. **Tune only the multiplier rate.** Saves 18 runs.
4. **Drop E3 for policies trained under a curriculum (T3, T5).** Saves about 2,400 SBU. No subquestion uses it; only secondary tables of Appendix C are lost.
5. **Use fewer seeds, never under 6.** This weakens every conclusion.

Rules for cutting scope:

- Do not cut phase 2 or phase 4. They protect everything that follows.
- Fix the number of seeds by a pre-set date, never by looking at intermediate results.
- Run experiments seed by seed so every training configuration has the same number of seeds.

**Fallback if Snellius fails:** The local GPU runs one job at a time. Estimated wall-clock time (running day and night, at 1.56 hours per run, evaluations included):

| Design | Runs | Estimated days |
|---|---|---|
| The full design | 156 | 14.5 |
| After cuts 1 to 3, with 12 seeds | 102 | 9.6 |
| After cuts 1 to 3, with 6 seeds | 66 | 5.8 |
