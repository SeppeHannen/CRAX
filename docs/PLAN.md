# Plan to finish the thesis

Follow the steps from top to bottom. When the last one is done, the thesis is
finished and defended. Work that belongs to no step does not bring the thesis
closer, or a step is missing here.

- How to run the code, and where things are: `docs/README.md`.
- The design (questions, contexts, T1 to T8, E1 to E4): the Introduction and
  Chapter 5 of the thesis; short version in `thesis/notes/DESIGN.md`.

**Status words:** `todo`, `doing`, `waiting` (for the person or thing named),
`done`. **GPU** marks a step that computes on a GPU: Claude asks Seppe before
starting it.

## Now

Last updated: 2026-12-22.

| Phase | What it gives the thesis | Status |
|---|---|---|
| 0. Safe start | no work can be lost, and the time left is known | doing |
| 1. Decide what the thesis will conclude | experiments that can answer the question, whatever comes out | todo |
| 2. Test everything | code and settings that need no more changes | todo |
| 3. Tune F2 and F3 | a fair comparison | todo |
| 4. One seed of everything | proof that the chain works, from training to tables | todo |
| 5. All seeds | the data of Chapter 5 | todo |
| 6. Write the results | results, conclusions, limitations, abstract | todo |
| 7. Hand in and defend | the degree | todo |
| R. Read and own the text | a thesis Seppe can defend line by line | todo |

**Next for Seppe:** 0.2, then 1.1 to 1.7.
**Next for Claude:** 2.1.

### Dates

| What | Date |
|---|---|
| Thesis finished (Seppe's goal) | 1 January 2027 |
| Last day to hand in | not known (0.2) |
| Defence | about 30 January 2027 |
| End of the Snellius budget | 31 October 2027 |

| By | Seppe | Claude |
|---|---|---|
| 22 December | 0.2; send Dr. Simão the questions of 1.7 | 2.1 |
| 23 December | phase 1; read R.1 to R.4; 0.3 | 2.2 to 2.6 |
| 24 December | 2.7 | 2.8, start phase 3 |
| 25 to 31 December | read R.5 to R.8; 6.3 to 6.5 | phases 3, 4 and 5 |
| 1 January | phase 6 done, or a fixed date for the results | |

This is tight. It works only if many jobs run at the same time on Snellius (2.4).
If they do not, see *If time runs short*.

### Two rules

1. **Whatever changes the design comes before phase 3.** A later change to the
   environment, the learner or the measures means tuning again, and perhaps
   running again.
2. **From phase 3 on, the results of F2 and F3 change nothing in the design.** The
   thesis says that its protocol was fixed in advance. A deviation is written down
   and reported (Appendix C).

## Phase 0. Safe start

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 0.1 | Commit and push everything | Claude | GitHub has all work | done |
| 0.2 | Ask for the last day to hand in for a defence around 30 January, and when the supervisors want the draft | Seppe | *Dates* is filled in | todo |
| 0.3 | Review the new code: commits `ed5337c`, `0059569`, `5e2a098` and `7d09112`. Start at `runs/reviews/2026-12-22_steps_5_to_10.md` (on Seppe's computer, not in git) | Seppe | every result will come from this code, and Seppe trusts it | todo |
| 0.4 | Get access to Snellius | Seppe | login works, 100,000 SBU are available | done |

## Phase 1. Decide what the thesis will conclude

The conclusion is **advice on when to use F2 and when F3**, for each situation a
reader can be in (Seppe, 2026-12-22). See *The conclusion* below for the table.

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 1.1 | Accept the rule that turns numbers into advice (*The conclusion*) | Seppe | the rule is in Chapter 5 | todo |
| 1.2 | Say how small a difference still matters, for example 1 goal and 1 cost per episode. Without it "no clear difference" cannot be told from "too few seeds" | Seppe | the two numbers are in Chapter 5 | todo |
| 1.3 | Decide the rule for a violated context. It can miss a context whose cost is high because of rare episodes (`README.md`, *Open issues*). Advice: keep it, and also report the share of episodes above 25 | Seppe | the choice is in Chapter 5 | todo |
| 1.4 | Decide whether the multiplier variation also counts contexts that a round did not sample. SQ2.4 rests on it | Seppe | the choice is in Chapter 5 | todo |
| 1.5 | Decide: score the final checkpoint, or the last five. Five make a result depend less on the moment at which training stops, for about 1,700 SBU more | Seppe | the choice is in Chapter 5 and Appendix C | todo |
| 1.6 | Decide whether to test a larger policy network (*The architecture*). 6 runs, about 2,000 SBU. Not built yet | Seppe | yes or no | todo |
| 1.7 | Ask Dr. Simão: the 7 questions in `scg_choices.md`; steps 1.1, 1.3 and 1.6; whether the propositions named in `thesis/appendices/review_notes.tex` are new | Seppe | the answers are in `scg_choices.md`. No answer before phase 3: decide whether SCG stays | todo |
| 1.8 | Build the advice table in `study/` with the mock data | Claude | the last table of the thesis exists before the first run | todo |
| 1.9 | Write the conclusion three times in advance: F2 is better, no difference that matters, F3 is better | Seppe, Claude | the planned data can carry each of the three | todo |

## Phase 2. Test everything

Nothing of the new code has run on a GPU yet. Each test finds a fault that would
otherwise cost a day in phase 3 or 5.

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 2.1 | **GPU.** Test job on Snellius: ten rounds of F2 and F3 (`scripts/experiments/snellius_smoke.py`), at most 40 minutes, about 170 SBU | Claude | both runs are in W&B with checkpoint and training log, without errors | todo |
| 2.2 | **GPU.** Short runs with PLR and with SCG, long enough for SCG to change its contexts (after round 13) | Claude | the training log shows that both choose contexts as intended | todo |
| 2.3 | **GPU.** Evaluate a stored policy as a Snellius job, twice (`training.experiments.snellius_evaluations`) | Claude | the outcomes are in W&B, and both times are identical | todo |
| 2.4 | Measure from 2.1 to 2.3: hours per run, hours per evaluation, jobs that run at the same time | Claude | *Compute* and *Dates* have measured numbers | todo |
| 2.5 | If 1.6 is yes: build the option for a larger policy | Claude | it runs in a CPU test | todo |
| 2.6 | Settle every line of *Open issues* in `README.md`: fix it, accept it in the thesis, or ask Tristan | Seppe, Claude | the list is empty | todo |
| 2.7 | Correct the design text (*Corrections*) after reading R.1 to R.4 | Seppe | the text says what the code does | todo |
| 2.8 | Run all CPU tests, tag the commit | Claude | all later runs use this tag | todo |

## Phase 3. Tune F2 and F3

Appendix C fixes the candidates and the rule that picks the best one. 60 runs, about
20,900 SBU.

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 3.1 | **GPU.** Stage 1: learning rate and multiplier rate, 36 runs (`scripts/experiments/thesis_tuning_learner.py`), then their evaluation | Claude | 36 evaluated runs | todo |
| 3.2 | If 1.6 is yes, **GPU**: the larger policy, 6 runs with the settings of stage 1 | Claude | the choice of the network has numbers behind it | todo |
| 3.3 | Check that F2 and F3 respect the constraints and have stopped improving | Seppe, Claude | one setting is chosen for each. If none respects the constraints: stop and discuss | todo |
| 3.4 | Check with the spread between seeds that 12 seeds can show the difference of 1.2 | Claude | yes, or the number of seeds is discussed now | todo |
| 3.5 | **GPU.** Stages 2 and 3: PLR and SCG, 12 runs each, then their evaluation | Claude | one setting is chosen for each. Look at how many cells SCG trains on | todo |
| 3.6 | Put the chosen settings and all candidates in Appendices B and C | Claude, Seppe checks | the settings are frozen | todo |

## Phase 4. One seed of everything

About 4,600 SBU. The question is whether everything works, not who wins.

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 4.1 | Let the results code accept one seed, marked as a trial. It now refuses fewer than 12 | Claude | the tables can be made in 4.4 | todo |
| 4.2 | **GPU.** Train the first seed of T1 to T8, 8 runs | Claude | 8 finished runs | todo |
| 4.3 | **GPU.** Run E1 to E4 on them, and the calibration check | Claude | all outcomes are in W&B. The spread of the episode costs is compared with Appendix C | todo |
| 4.4 | Make every table and figure, and read each: does it answer its question? | Seppe, Claude | every table is made without repairs by hand | todo |
| 4.5 | Decide: go, or repair | Seppe | go. If code and settings did not change, this is seed 1 of 12; otherwise it is run again | todo |

## Phase 5. All seeds

About 51,000 SBU.

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 5.1 | **GPU.** Train the other 11 seeds of T1 to T8, 88 runs | Claude | 96 finished runs. A crashed run is run again with the same seed; no run is left out because of its result | todo |
| 5.2 | **GPU.** Run E1 to E4 on all policies | Claude | all outcomes are in W&B | todo |
| 5.3 | Make all tables and figures, and the advice table | Claude | they replace the mock-ups in the thesis | todo |
| 5.4 | Copy the outcomes and training logs from W&B to a second place | Claude | the results can be made again after the defence | todo |

## Phase 6. Write the results

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 6.1 | Write the finding in every subsection of RQ1 to RQ4 | Seppe | no mock-up note is left | todo |
| 6.2 | Write the Conclusions: one answer per research question, then the advice table | Seppe | a reader knows when to use F2 and when F3 | todo |
| 6.3 | Write the limitations (*Limitations*) | Seppe | every known weak point is named | todo |
| 6.4 | Revise Future work: repeat with other architectures, environments and algorithms | Seppe | it follows from the limitations | todo |
| 6.5 | Check that the Introduction promises what the thesis delivers | Seppe | every contribution has a section | todo |
| 6.6 | Write the abstract, then the preface | Seppe | both exist | todo |

## Phase 7. Hand in and defend

| # | Step | Who | Done when | Status |
|---|---|---|---|---|
| 7.1 | Check the rules of TU/e and of the supervisors on the use of AI, and write the statement. Most of the first draft was written by an AI model. **Ask early** | Seppe | the statement is accepted | todo |
| 7.2 | Ask what else TU/e needs: forms, committee, plagiarism check, publication. **Ask early** | Seppe | the list is in this phase | todo |
| 7.3 | Send the full draft to the supervisors, and work in their comments | Seppe | the comments are answered | todo |
| 7.4 | Turn off the review notes, remove every TODO, delete unused references, build the PDF | Claude | a clean build | todo |
| 7.5 | Read the final PDF from start to end | Seppe | nothing left to correct | todo |
| 7.6 | Hand in | Seppe | handed in | todo |
| 7.7 | Make slides, practise the talk, go through *Questions for the defence* | Seppe | the defence | todo |
| 7.8 | Tell Tristan what was found in CRAX (`upstream_notes.md`). Not needed to hand in | Seppe | sent | todo |

## Phase R. Read and own the text

Runs beside the other phases. A part is `done` when Seppe can explain it without
looking, say why each claim is true, and answer the question he would least like to
get. That question goes in *Questions for the defence*.

| # | Part | Words | Read before | Look hardest at | Status |
|---|---|---|---|---|---|
| R.1 | Chapter 1, Introduction | 2,400 | phase 3 | the six advantages; the citations an AI model filled in | todo |
| R.2 | Chapter 5, Empirical analysis | 8,300 | phase 3 | the measures and the rule for a violated context | todo |
| R.3 | Appendix B, Implementation | 2,300 | phase 3 | does it say what the code does | todo |
| R.4 | Appendix C, Protocol | 2,200 | phase 3 | every promise in it has to be kept | todo |
| R.5 | Chapter 3, Background | 3,900 | phase 6 | duality, occupancy measures, PLR and SCG | todo |
| R.6 | Chapter 4, Formulations and theory | 4,800 | phase 6 | the three examples, by hand; the survey table | todo |
| R.7 | Appendix A, Proofs | 7,000 | phase 6 | redo each proof on paper | todo |
| R.8 | Chapter 2, Related work | 1,700 | phase 6 | open the papers that carry a claim | todo |

---

The rest of this file is background for the steps above.

## The conclusion

**The advice table.** Each row ends in *use F2*, *use F3* or *no clear difference*,
with the difference in return, cost and excess violation.

| The reader's situation | Comparison | Answered by |
|---|---|---|
| Knows the context, trains without a curriculum, stays in the training contexts | T1 − T2 | SQ1.1 |
| Wants to train with a curriculum | T3 − T4 (PLR), T5 − T6 (SCG) | SQ2.3 |
| Will meet contexts outside the training contexts | F2 − F3 for each of the five kinds, for each training distribution | SQ3.1 |
| Has only an estimate of the context | F2 with a wrong input − F3; gives the error up to which F2 is the better choice | SQ1.3 |
| Expects the dynamics to change during an episode | change of F2 − change of F3 | RQ4 |

**Proposed rule (1.1)**, in the same order as in tuning:

1. Only one of the two respects the constraints: use that one.
2. Both do: use the one with the higher return.
3. Neither does: name the one with the lower excess violation, and say that neither
   is safe.

**The advantages in the Introduction**, and the number that tests each:

| Advantage | Comparison | Where |
|---|---|---|
| F2 1. It can specialise to each context | F2 − F3 on the training contexts (T1 − T2) | SQ1.1 |
| F2 2. No duality gap | cannot be measured apart from the first: both are inside the same F2 − F3, and with partial observations neither formulation has the guarantee | theory of Chapter 4 |
| F2 3. A curriculum disturbs it less | the multiplier variation. A difference in return and cost would be (T3 − T4) − (T1 − T2) for PLR and (T5 − T6) − (T1 − T2) for SCG on the training contexts; that is not in Chapter 5, and the advice does not need it | SQ2.4 |
| F3 1. Not misled by a wrong context | F2 with a wrong input − F3, for each size of the error | SQ1.3 |
| F3 2. Robust to dynamics that differ but stay fixed | the same numbers as the row above; the Introduction explains why | SQ1.2, SQ1.3 |
| F3 3. Robust to dynamics that change in an episode | change of F2 − change of F3 under a drifting drag | RQ4 |

- No extra training run is needed for either table.
- Equal mean costs do not mean equally safe: both formulations are trained towards the
  same threshold. The excess violation shows contexts that are far above it.
- **F2 may not win.** In the first runs (one seed, untuned) F3 had a slightly higher
  return than F2 on the training contexts (29.2 against 28.5) at a lower cost. One seed
  proves nothing, but the conclusion must also be worth reading if F3 is as good.

## The architecture

The policy has 4 layers of 32 units, the critics 5 of 256. These are the benchmark's
defaults, and F2 and F3 differ only in the input. The weak point: a policy this small
may have no room to specialise, which would hide F2's first advantage. The proposal
(1.6) is to test 4 layers of 128 units for F2 and F3 with 3 seeds each. The default size
is part of tuning anyway. If the answer is no, the architecture stays a limitation.

## Limitations

Seppe's three:

- one architecture for all experiments
- one environment, Safe Goal Point
- one algorithm, PPO-Lagrangian

Proposed additions:

- policies without memory: one with memory could work out the context itself, which is a
  middle way between F2 and F3
- simulation only: no real robot and no real estimator of the context
- one cost threshold, and one choice of which contexts are held out
- 12 seeds: the intervals may be too narrow
- F0 and F1 are studied in theory only
- the second advantage of F2 is not measured apart from the first
- two difficulties at once, such as a wrong context outside the training contexts, are
  mostly not tested
- SCG is our adaptation; the paper leaves parts of the method open

## Corrections

What the thesis text is waiting for.

| Where | What |
|---|---|
| Chapter 5, drag table and the text around it | stopping distances 2.49, 1.28, 0.77 and 0.36 m; "nearly eightfold" becomes about seven |
| Appendix B, environment | the goal radius is 0.2 m, not 0.18 |
| Appendix B, differences from CRAX | add: contact with a solid hazard is read after the last physics step only |
| Chapter 3, SCG | the success buffer keeps the best episodes, not the recent ones; the reason for d̃ > d is not in the paper |
| Chapter 5 and Appendix B, SCG | "adapted from d = 0": 0 is the learner's threshold in the paper, the curriculum's is 0.25 or 1 |
| Appendices B and C, SCG | two TODOs. The answers are in `scg_choices.md`, once Dr. Simão has seen them. "All other defaults" does not exist: they differ per environment |
| Appendix C and a caption in Chapter 5 | the standard error of 0.6 to 2.8 comes from older runs. New runs have rare, very expensive episodes; check it in 4.3 |
| Chapter 4, survey table | how the 118 studies were found and classified, or remove the percentages. The Introduction uses them too |
| Introduction, contributions | the effect of curricula on held-out contexts is missing (SQ3.2, SQ3.3) |
| Introduction, changing dynamics | it says that F2 receives the correct context; in RQ4 F2 keeps the starting drag |
| Chapter 2 or 3 | the TU/e thesis of R. Toonen (2024) on curricula in constrained RL, supervised by Dr. Simão: read it, and cite it if it fits |
| `thesis.pdf` | built before the mock tables were made again with 10,000 resamples; build it again |
| `review_notes.tex` | N1, N2 and "What the code needs" are out of date: the code now does this |

## Questions for the defence

Add one after every part that is read.

1. Why this architecture, and would a larger policy change the answer? (1.6)
2. F2 can do everything F3 can. How can F3 be better in your results?
3. Why is a context with a mean cost above 25 not always counted as violated? (1.3)

## Compute

Planning values of Appendix C, at 2.6 hours per run and 128 SBU per hour. Step 2.4
replaces them.

| | Runs | SBU |
|---|---|---|
| Phase 3, tuning and its evaluation | 60 | 20,900 |
| Phase 4, one seed and its evaluations | 8 | 4,600 |
| Phase 5, 11 seeds and their evaluations | 88 | 51,000 |
| **Total of the design** | **156** | **76,500** of 100,000 |
| Larger policy (1.6), not in the total | 6 | 2,000 |

## If time runs short

Cut in this order, before phase 3 if possible. Each cut is reported in the thesis.

1. The larger policy (1.6).
2. SCG: T5, T6 and its tuning. Saves 36 runs and the least certain part of the design.
   RQ2 and RQ3 are then answered with PLR alone, and the Introduction changes.
3. Tune only the multiplier rate. Saves 18 runs.
4. E3 for the policies trained under a curriculum. The advice for a reader who has both
   a curriculum and an estimated context then rests on policies trained without one.
5. Fewer seeds, never under 6. This weakens every conclusion.

Do not cut phase 2 or 4: they protect everything after them. The number of seeds is
decided by a date set in advance, never by what the results look like; the runs go seed
by seed, so all configurations have the same number.

**If Snellius fails**, the local GPU does one run at a time. Estimates, day and night,
at 1.56 hours per run:

| Design | Runs | Days |
|---|---|---|
| The full design | 156 | 14.5 |
| After cuts 1 to 3, with 12 seeds | 102 | 9.6 |
| After cuts 1 to 3, with 6 seeds | 66 | 5.8 |
