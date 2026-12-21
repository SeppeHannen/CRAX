# Constraint satisfaction and policy comparison in safe RL: established practice

## 1. Deciding "satisfied" when the cost sits at d and the estimate is noisy

- **Convention, not rule:** benchmarks compare the point estimate of mean cost with d. Safety-Gymnasium marks normalized cost J_C/d above or below 1 (Tables 2, 5); DSRL bolds agents below 1 (Table 3). No tolerance, bound or test.
- **Safety Gym** (Ray et al., §5.1) defines normalized violation max(0, J_c − d)/max(ε, J_c^PPO − d) and says average violation should be zero "or within noise of zero". It gives no number for that noise.
- **Violation counted over training.** PID-Lagrangian scores runs with a cost figure of merit: the sum over iterations of (J_C − d)+ (Stooke et al., §6.3.1, Figs. 5–6). It speaks of a "noise floor" informally. Koprulu et al. (§6) use constraint-violation regret in training plus final cost in target contexts. Khattar et al. (Def. 1) use a *signed* task-averaged violation, mean of (J_t − d_t).
- **Margins are a design tool, not an evaluation rule:** CPO adds a safety factor by cost shaping (§6.3).
- **High-confidence tests** appear only in Seldonian work: Thomas et al. (Fig. 1; suppl. Figs. S10, S15) accept a solution only if a one-sided t or Hoeffding upper bound satisfies the constraint.
- **Newest guidance.** Spoor et al. (§3.1, Table 1) define D_norm = (C̄ − d)/d, episode violation rate and violation magnitude, aggregated by IQM; they note (§5) that a cut at D_norm ≤ 0 is sensitive to small overshoots, but propose no noise correction.

**Verdict:** no established rule for deciding violation under noise; any tolerance or test is the author's choice and must be justified.

## 2. Comparing two constrained policies

- **Lexicographic ranking.** Ray et al. (§5.1) rank constraint-violating agents "strictly worse" than all satisfying ones, then use dominance in return and cost rate. DSRL (§4.3) uses the same order: safety first, then reward. Both apply it to whole agents, not to (seed, task) pairs.
- **Reported numbers.** Seed-averaged return and cost against the d line (CPO Fig. 1; PID-Lagrangian Fig. 3). Ray et al. add cost rate over training; Spoor et al. add violation rate, deviation, magnitude and a CDF of (c − d)/d with bootstrap bands (Fig. 2).
- **Statistics.** Agarwal et al. (Table 1, §4): bootstrap CIs, IQM, performance profiles; percentile CIs cover well from about 10 runs (Fig. 6).
- **Plots.** Return-vs-cost Pareto plot (Stooke et al., Fig. 5); cost-reward scatter (DSRL §3.2).
- **Conditional metrics.** I found no paper that criticizes "return among safe runs" for its selection effect. The argument below is my own reasoning, not established literature.

## 3. Recommendation for our setup

Compute each number per run, averaged over the group's contexts; report the mean over 12 runs with a 95% bootstrap CI, and the between-method difference with its CI.

1. **Mean return.**
2. **Mean signed cost deviation, C̄ − d** (or (C̄ − d)/d). Unbiased under noise; as in Khattar et al. and Spoor et al.
3. **Excess violation, mean of max(C̄ − d, 0), with its noise floor.** Safety Gym's measure without PPO normalization.
4. **Share of clear violations.** A (run, context) pair counts as violated if (C̄ − d)/SE > 1.645, a one-sided 5% test; the SE is known per context. A policy exactly at d shows about 5%; state this reference. This is the noise-aware form of (i), following Thomas et al.'s one-sided-bound logic.

**Against the author's candidates:**
- **(i) Raw share with C̄ ≤ d.** For a correct policy at d this is about 50% from noise alone; use (4).
- **(ii) Return over satisfying pairs.** It conditions on cost, which correlates with return, so it drops high-return pairs, and drops by coin flip about half the pairs where a correct policy sits at d. The two methods would also be averaged over different contexts. Report unconditional return next to signed deviation instead.
- **(iii) Mean violation among violators.** For a policy exactly at d this tends to about 0.8·SE (half-normal mean), not 0. Excess violation (3) already equals the violation rate times this conditional mean, so (iii) adds little.

**Plots:**
- A return-vs-cost scatter: one dot per run per method (cost = mean over the group's contexts), with a vertical line at d, one panel per group.
- Optionally, a CDF of (C̄ − d)/SE over pairs, against the standard-normal CDF ("exactly at d").

**Trade-off:** (4) depends on the 5% level and a normal approximation (reasonable with 256 episodes).

## 4. Sources

1. Ray, Achiam, Amodei (2019). Benchmarking Safe Exploration in Deep RL. OpenAI tech report. https://cdn.openai.com/safexp-short.pdf
2. Achiam, Held, Tamar, Abbeel (2017). Constrained Policy Optimization. ICML. https://arxiv.org/abs/1705.10528
3. Stooke, Achiam, Abbeel (2020). Responsive Safety in RL by PID Lagrangian Methods. ICML. https://arxiv.org/abs/2007.03964
4. Ji et al. (2023). Safety-Gymnasium: A Unified Safe RL Benchmark. NeurIPS D&B. https://arxiv.org/abs/2310.12567
5. Liu et al. (2023). Datasets and Benchmarks for Offline Safe RL (DSRL/OSRL). arXiv / DMLR. https://arxiv.org/abs/2306.09303
6. Agarwal et al. (2021). Deep RL at the Edge of the Statistical Precipice. NeurIPS. https://arxiv.org/abs/2108.13264
7. Spoor, Plaat, Moerland (2026). Evaluation Metrics for Safe RL. NeurIPS 2026. https://arxiv.org/abs/2609.15315
8. Koprulu, Simão, Jansen, Topcu (2025). Safety-Prioritizing Curricula for Constrained RL. ICLR. https://proceedings.iclr.cc/paper_files/paper/2025/file/120ed726cf129dbeb8375b6f8a0686f8-Paper-Conference.pdf
9. Khattar, Ding, Sel, Lavaei, Jin (2023). A CMDP-within-online Framework for Meta-Safe RL. ICLR. https://arxiv.org/abs/2405.16601
10. Thomas et al. (2019). Preventing Undesirable Behavior of Intelligent Machines. Science 366. https://people.cs.umass.edu/~brun/pubs/pubs/Thomas19science.pdf

Not opened, so not used: FOCOPS and OmniSafe papers.
