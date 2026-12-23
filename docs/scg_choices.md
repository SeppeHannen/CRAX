# SCG here, and what to ask Dr. Simão

SCG (Koprulu, Simão, Jansen, Topcu, *Safety-Prioritizing Curricula for
Constrained Reinforcement Learning*, ICLR 2025) is implemented in
`training/contexts/distributions/safe_curriculum.py`. The paper leaves several
things open, and its public code differs from its text. This file lists every
choice made here. The implementation is our own: the public code
(`github.com/cevahir-koprulu/safe-curriculum`) was read, not copied, because it
has no licence. It was never run.

The four adaptations of the thesis (contexts scaled to [0, 1] and mapped to
cells; one update per round; the start on the 14 hazard-free cells; d̃ = 30 and
a calibrated ζ) are not repeated here.

## Decisions (step 1.7, Seppe, 2026-12-23)

SCG stays in the design. The rule for every choice: follow the paper; where it is
silent, follow the authors' code; differ only for a reason that holds in our
setting. Dr. Simão checks the decisions with the full draft (7.3).

1. **The update is solved exactly** on the 178 cells.
2. **ε bounds W₂ to the successful contexts**, as in the paper.
3. **Return and cost are estimated from the success and the failure buffer, over
   the same period in every cell.** This is the one deliberate change to the
   method; see below.
4. **d̃ = 30** against the learner's d = 25.
5. **Training starts without hazards**, so phase 1 does nothing.
6. **When no distribution meets all conditions, SCG trains on the successful
   contexts** (q⁺), as the authors' code does.
7. **The suspected mistakes in the authors' code** do not occur in ours. They are
   questions for Dr. Simão, not decisions.

## Choices that change the method

| | Paper | Authors' code | Here | Why |
|---|---|---|---|---|
| Solving the update (Eq. 4) | not stated | moves 100 to 200 points with a nonlinear solver | the exact solution on the 178 cells, a linear program | the thesis's equation on a finite set of cells. No point has to be moved to a cell afterwards, so only cells that were checked are trained on |
| The bound ε | W₂ to the successful contexts at most ε | half the mean squared step from the *current* distribution at most ε | as the paper | with our delay of 12.5 rounds the code's version would reach the target before one episode from the first new distribution has ended |
| Which episodes the estimates use | both buffers | both buffers; good episodes for which the success buffer has no room go to the failure buffer | both buffers, without the failures of a cell that are older than its oldest stored success, once a success of that cell has been discarded | see *The estimates* |
| The model of the estimates | not stated | a Gaussian process | the same model, our own implementation (`training/contexts/gaussian_process.py`) | |
| Nothing within ε meets the thresholds | not stated | points that are not allowed move to the successful contexts | the successful contexts themselves | the same idea on cells |
| Entering phase 3 | not stated | episodes that fail stay in the buffer until replaced | the same | |

### The estimates

The success buffer keeps about 12 successes per cell, so in a cell that is
sampled often they are recent. A failure can be much older. A cell that has become safe
is then still judged by its old failures. The authors use d = 0, where a good policy
probably has few failures; that is our reasoning, not something we tested. Our
costs vary a lot between episodes, so safe cells keep having failures.

Four versions were compared in a simulation on real episodes
(`docs/experiments/2026-12-23_scg_estimates.md`).

## Settings

| Setting | Paper | Authors' code | Here |
|---|---|---|---|
| Success buffer | not reported | 100 or 200 episodes, 2.5 to 5 times the episodes per update | 12 per cell, 2,136 in total, 3.3 times the episodes per round. The failure buffer is as large |
| Noise in phases 1 and 2 | 2 × the share of the largest miss, in the units of each context space, at least 0.001 | up to a quarter of the range | as the code; no minimum, it would be far below the width of a cell |
| Weight of the other quantity in phases 1 and 2 | 0.25, annealed over 10 updates, in two of the four environments; none in the other two | the same | 0.25, over 10 rounds |
| Return and cost | discounted | undiscounted in the two experiments checked | undiscounted |
| Episodes that were cut short | do not occur | do not occur | ignored. The first episode of every environment is one; its cost is too low |

## What follows for the experiments

- **Phase 1 does nothing.** Every cost without hazards is 0, so its test passes
  at once. Only the cost threshold in phase 3 still protects against violations.
- **The first change comes after round 13**, when the first whole episodes end.
- **SCG may never train most of the 24 cells with 14 to 16 hazards**, as long as
  their estimated cost stays above 30. Those contexts are then held out in effect.
  How many cells a run trains on is logged
  (`training_curriculum/distribution/sampled_cells`), and the training log has the
  time steps per cell. The thesis has to report it.

## Questions for Dr. Simão

For step 7.3 of `docs/PLAN.md`: is each decision above acceptable as SCG? In particular:

1. Which bound was meant by the reported ε: the paper's or the code's?
2. Is it right to discard outdated failures (decision 3)? Was the aging of the
   failure buffer seen as a problem?
3. How should the curriculum's cost threshold relate to the learner's when the
   latter is not zero? In the paper it is 0.25 or 1 against 0; here it is 30 against 25.
4. Three places in the code look like mistakes. (a) For a point that was just
   replaced, the constraints are evaluated at its old position. (b) The estimated
   cost must be at least 0, so a prediction slightly below 0 makes a safe context
   infeasible. (c) Points outside the feasible mask can still be moved. Are they
   intended?
5. The paper's text uses ζ and d̃ in phase 3, its Algorithm 2 the medians. Which
   is meant? We follow the text.

## For the thesis text (not changed from here)

- Chapter 3, section "Safe Curriculum Generation": in phases 1 and 2 the success
  buffer is not "recent"; it keeps the best episodes however old. The reason given
  for d̃ > d is not in the paper.
- Chapter 5: SCG no longer "maps proposed contexts to the nearest cell midpoint";
  it chooses among the cells directly. Only the exploration in phase 2 maps to cells.
- `review_notes.tex`: the method is stated for any cost threshold; only the
  experiments use zero.
