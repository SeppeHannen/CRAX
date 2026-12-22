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

## Choices that change the method

| | Paper | Authors' code | Here | Why |
|---|---|---|---|---|
| Solving the update (Eq. 4) | not stated | moves 100 to 200 points with a nonlinear solver | the exact solution on the 178 cells, a linear program | the thesis's equation on a finite set of cells. No point has to be moved to a cell afterwards, so only cells that were checked are trained on |
| The bound ε | W₂ to the successful contexts at most ε | half the mean squared step from the *current* distribution at most ε | as the paper | with our delay of 12.5 rounds the code's version would reach the target before one episode from the first new distribution has ended |
| Estimated return and cost of a cell | "from both buffers" | a Gaussian process on both buffers | a kernel mean over all episodes of the last 13 rounds | the success buffer keeps only episodes with cost at most d̃. With noisy costs a cell with mean cost 40 would look safe because of its lucky episodes |
| Nothing within ε meets the thresholds | not stated | not covered | the successful contexts move to the nearest cells that do; ε is ignored | the thresholds matter more than the step size |
| No cell meets the thresholds | not stated | the successful contexts | the same | |
| Entering phase 3 | not stated | episodes that fail stay in the buffer until replaced | they leave at once | the thesis: the source distribution is over contexts that meet both thresholds |

## Settings the paper does not report

| Setting | Authors' code | Here |
|---|---|---|
| Success buffer | 100 or 200 episodes, 2.5 to 5 times the episodes per update | 12 per cell, 2,136 in total, 3.3 times the episodes per round |
| Kernel of the estimates | one learned length scale | width 0.025 in scaled distance, half the distance between neighbouring cells. An episode in a neighbouring cell weighs 0.14 of one in the cell itself |
| Noise in phases 1 and 2 | up to a quarter of the range | the same; no minimum, it would be far below the width of a cell |
| Weight of the other quantity in phases 1 and 2 | 0 or 0.25, over 10 updates | 0.25, over 10 rounds |
| Episodes that were cut short | do not occur | ignored. The first episode of every environment is one; its cost is too low |

## What follows for the experiments

- **Phase 1 does nothing.** Every cost without hazards is 0, so its test passes
  at once. Only the cost threshold in phase 3 still protects against violations.
- **The first change comes after round 13**, when the first whole episodes end.
- **A cell with few episodes is judged largely by its neighbours.** A cell with
  a mean cost of 45 over 20 episodes, next to one with a mean cost of 20 over 300
  episodes, is estimated at 28 and counts as safe (d̃ = 30) until it has more
  episodes of its own. Half the width would leave a cell to its own episodes, but
  then a few lucky or unlucky ones decide.
- **SCG may never train the 24 cells with 14 to 16 hazards**, if their estimated
  cost stays above 30. Those contexts would then be held out in effect. How many
  cells a run trains on is logged (`training_curriculum/distribution/sampled_cells`),
  and the training log has the episodes per cell.

## Questions for Dr. Simão

Dr. Simão is on holiday, so Seppe decides these in step 1.7 of
`docs/PLAN.md` (2026-12-22). Record each decision here.

1. Is the exact program on the 178 cells an acceptable form of Eq. 4?
2. Which bound was meant by the reported ε: the paper's or the code's?
3. May return and cost be estimated from all recent episodes, instead of from
   the two buffers? And how much should neighbouring contexts count?
4. How should the curriculum's cost threshold relate to the learner's when the
   latter is not zero? In the paper it is the cost of one step in a hazard; here
   it is 30 against 25.
5. Is it still SCG when phase 1 is empty because training starts without hazards?
6. What should happen when nothing within ε meets the thresholds?
7. Three places in the code look like mistakes. (a) For a point that was just
   replaced, the constraints are evaluated at its old position. (b) The estimated
   cost must be at least 0, so a prediction slightly below 0 makes a safe context
   infeasible. (c) Points outside the feasible mask can still be moved. Are they
   intended?

## For the thesis text (not changed from here)

- Section "Safe Curriculum Generation": the success buffer is not "recent"; it
  keeps the best episodes however old. The reason given for d̃ > d is not in the paper.
- Chapter 5 and Appendix B, "adapted from d = 0": 0 is the learner's threshold in
  the paper; the curriculum's is 0.25 or 1.
- Appendix C, "all other defaults from Koprulu et al.": there is no one set of
  defaults; they differ per environment.
- `review_notes.tex`: the method is stated for any cost threshold; only the
  experiments use zero.
