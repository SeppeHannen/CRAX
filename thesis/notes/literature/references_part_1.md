# Notes on the sources, part 1 (the entries are now in references.bib)

67 entries: 18 keys kept from references.bib, 16 papers named in the author's notes, 27 new candidates, boyd2004, and 5 additions from the targeted searches.

How to read the blocks:
- "Verified" names the primary source against which title, authors, venue and year were checked. Crossref records were read with a DOI resolver; none of the 19 DOIs checked carries a retraction, correction or expression of concern. Proceedings pages were read through a fetch tool and cross-checked against the arXiv record where one exists.
- "Read" says how much of the paper was read in this pass. "Full text" means the page text of the PDF (arXiv version named). "Abstract" means the abstract only. "Summary" means a fetch tool's account of the page, not the raw text. "Not read" means only the bibliographic record was checked. Treat any sentence about a paper marked abstract, summary or not read as a pointer, and check it in the paper before it carries an argument in the thesis.
- "(my remark)" marks an inference of mine that is not a statement of the paper.

## A. Keys kept from references.bib

### altman1999
- Verified: Crossref record of DOI 10.1201/9781315140223 (title and author; Crossref dates the Routledge electronic reissue 2021); https://www.routledge.com/Constrained-Markov-Decision-Processes/Altman/p/book/9780849303821 (1st edition, Chapman & Hall, copyright 1999, Stochastic Modeling Series).
- Read: Chapters 1 and 3 in the author's online copy, https://www-sop.inria.fr/members/Eitan.Altman/TEMP/h.pdf.
- Note: The standard reference for constrained MDPs. For finite state and action spaces it shows that the discounted occupation measures form a polytope cut out by linear balance equations (Theorem 3.2), that the constrained problem is a linear program (Theorem 3.3), that the Lagrangian inf and sup can be interchanged (Theorem 3.6), and that an optimal stationary policy with at most K randomizations exists (Theorem 3.8). One MDP, the policy sees the state. Details in claim 2.

### hallak2015
- Verified: https://arxiv.org/abs/1502.02259 (v1, 8 Feb 2015; no journal reference, no published version found).
- Read: abstract.
- Note: Introduces the contextual MDP: dynamics and rewards depend on "a hidden static parameter referred to as the context", and the objective is the reward accumulated across all contexts. Studies the finite-horizon case with a small known number of contexts and gives algorithms that learn the models and the latent contexts. No constraints. In this original definition the context is hidden, so a policy that is given the context is a departure the thesis should state.

### bohez2019
- Verified: https://arxiv.org/abs/1902.04623 (v1, 12 Feb 2019, cs.RO; no published version found).
- Read: full text (Sections I-V, Appendix A).
- Note: Minimizes an auxiliary cost subject to a lower bound on reward value, with a state-dependent multiplier λ(s) produced by the critic network, and optionally a policy, critic and multiplier λ(s, z) conditioned on the target bound z. The closest precedent in this list for a multiplier network that takes a conditioning variable, although that variable is the constraint level and not the dynamics. Details in claim 11.

### ray2019
- Verified: https://openai.com/index/benchmarking-safe-exploration-in-deep-reinforcement-learning (title; authors Alex Ray, Joshua Achiam, Dario Amodei; 21 November 2019). The PDF is at https://cdn.openai.com/safexp-short.pdf (not opened here).
- Read: not read.
- Note: The Safety Gym report. Papers read here use it as the source of the Safety Gym tasks (CRAX, Tetteh and Fleming, Han and Feng) and of the PPO-Lagrangian and TRPO-Lagrangian baselines (CRAX, Lee et al.). It has no arXiv number; see Corrections for the wrong number that circulates.

### stooke2020
- Verified: https://proceedings.mlr.press/v119/stooke20a.html (ICML 2020, PMLR 119:9133-9143); arXiv:2007.03964.
- Read: abstract.
- Note: Reads the usual multiplier update as integral control and adds proportional and derivative terms on the constraint violation to damp the oscillation and overshoot of Lagrangian training. Reports state-of-the-art Safety Gym results and a method for invariance to the relative scale of reward and cost. Single CMDP, one scalar multiplier. PPO-PID in CRAX and the "Lagrangian (Stooke et al., 2020)" learner in Han and Feng are this method.

### russel2020
- Verified: https://arxiv.org/abs/2010.04870 (v1, 10 Oct 2020; no published version found; third author printed "Jeroen Van Baar").
- Read: abstract; the critique in Wang et al. (2022).
- Note: Merges constrained and robust MDPs into robust constrained MDPs, where one policy must perform well and satisfy the constraint for every transition model in an uncertainty set, and proposes a Lagrangian robust-constrained policy gradient, tested on inventory management. Wang et al. (2022) point out that its gradient ignores the dependence of the worst-case kernel on the policy, so convergence is not guaranteed.

### mankowitz2020
- Verified: https://arxiv.org/abs/2010.10644 (v4, 3 Mar 2021; no published version found).
- Read: abstract; the descriptions in Wang et al. (2022) and Sun et al. (2024).
- Note: Addresses "constrained model misspecification": perturbed dynamics at deployment degrade both the return and the extent to which constraints are satisfied. Presents an algorithm that mitigates it and evaluates on MuJoCo tasks of the Real-World RL suite. Wang et al. and Sun et al. class it as a heuristic of the form robust policy evaluation plus non-robust policy improvement, without convergence guarantee.

### ma2021fac
- Verified: https://arxiv.org/abs/2105.10682 (v3, 14 Jun 2021; no published version found; arXiv metadata misspells the third author as "Shegnbo").
- Read: abstract.
- Note: Argues that a constraint "defined only on expectation of initial states" allows individual states to be unsafe, and proposes Feasible Actor-Critic with one constraint for each feasible initial state. The state-wise Lagrangian uses "an additional neural network" for the state-wise multiplier. The same structural move as in the thesis, a family of constraints and a multiplier network in place of one averaged constraint and one scalar, with the state in the role of the context.

### wang2022
- Verified: https://arxiv.org/abs/2209.06866 (v1, 14 Sep 2022, headed "A PREPRINT").
- Read: full text (Sections 1-4, proof of Lemma 1).
- Note: Robust constrained RL with an (s,a)-rectangular uncertainty set: maximize the worst-case reward value subject to the worst-case utility value staying above a threshold, with one policy π(a|s) for all models. States that "strong duality for robust constrained RL may not hold" and proves that the set of robust visitation distributions can be non-convex (Lemma 1), so the CMDP duality proof does not carry over. Works on the dual problem with a robust primal-dual method that reaches a stationary point in O(ε^-4) iterations with a feasibility guarantee; instantiated for δ-contamination sets.

### yu2022
- Verified: https://proceedings.mlr.press/v162/yu22d.html (ICML 2022, PMLR 162:25636-25655; PMLR prints the third author as "Shengbo Li", arXiv:2205.07536 as "Shengbo Eben Li").
- Read: first half of the abstract.
- Note: Starts from the criticism that constraints on discounted cumulative cost "generally lack rigorous definition and guarantee of safety", whereas safe control defines safety as persistent satisfaction of state constraints, which is possible only on a feasible subset of states. Proposes reachability constrained RL on that feasible-set notion. The state-wise alternative to an expected-cost constraint.

### ji2023
- Verified: https://neurips.cc/virtual/2023/poster/73567 (NeurIPS 2023 poster; its paper link is in the Datasets and Benchmarks track); https://arxiv.org/abs/2310.12567 (v3, comment "Published at NeurIPS 2023").
- Read: abstract.
- Note: Safety-Gymnasium, a suite of safety-critical single-agent and multi-agent tasks with vector and vision input, plus the SafePO library of 16 safe RL algorithms. CRAX takes its Navigation and Velocity suites from it and measures its throughput at 3K-20K steps per second. Single-CMDP benchmark with a constraint on expected cost.

### yao2023
- Verified: https://proceedings.neurips.cc/paper_files/paper/2023/hash/29906cbd165b78991da2c4dbabc2a04b-Abstract.html (NeurIPS 2023, main track); arXiv:2310.03718v2.
- Read: full text (Sections 1-6).
- Note: CCPO: a policy conditioned on the cost threshold, trained at thresholds {20, 40, 60} and evaluated without retraining at {10, 15, ..., 70}. One environment; the conditioning variable is the constraint level, so every value of the variable has its own constraint by construction. Appending the threshold to the state of a Lagrangian learner was not enough in their baselines. Details in claim 5.

### sun2024
- Verified: https://proceedings.mlr.press/v235/sun24d.html (ICML 2024, PMLR 235:47017-47032); arXiv:2405.01327v2.
- Read: full text (Sections 1-4).
- Note: Robust constrained RL with an (s,a)-rectangular uncertainty set: maximize worst-case reward subject to worst-case utility above a threshold, one policy for all models. Proposes Robust Constrained Policy Optimization, a trust-region step followed by a projection, with bounds on worst-case reward change and constraint violation at every iteration, for continuous state spaces. Avoids primal-dual because "the strong duality may not hold when there is model mismatch", and stresses that the worst-case kernel differs for reward and utility and moves with the policy. Its acronym RCPO collides with that of Tessler et al.

### zeng2024
- Verified: https://arxiv.org/abs/2405.02456 (v1, 3 May 2024, math.OC; no published version found).
- Read: full text (Sections 1-4, 7).
- Note: N tasks that share state space and transition kernel and differ in reward; maximize the average value subject to a lower and an upper bound on each task's value, with a single state-feedback policy that has no task input. Strong duality is taken from Altman (Theorem 3.6), because with shared dynamics the problem is an ordinary CMDP; rates O(K^-1/2) with exact gradients and Õ(K^-1/6) from samples. The paper says that without shared dynamics gradient domination fails in general, which is the thesis's setting. Details in claim 4.

### koprulu2025
- Verified: https://proceedings.iclr.cc/paper_files/paper/2025/hash/120ed726cf129dbeb8375b6f8a0686f8-Abstract-Conference.html (ICLR 2025).
- Read: full text of the proceedings PDF (Sections 1-6, Appendix D).
- Note: Contextual constrained MDPs with a policy that observes the context and one constraint on the expected cost over the target context distribution, threshold D = 0 in all experiments. The contribution is the curriculum generator SCG, which first proposes contexts with low cost and later high-reward ones and thereby lowers the constraint-violation regret during training with PPO-Lagrangian. Details in claim 3.

### spoor2025
- Verified: https://arxiv.org/abs/2510.17564 (v1, 20 Oct 2025, titled "An Empirical Study of Lagrangian Methods in Safe Reinforcement Learning"; v2, 23 Mar 2026, titled "Towards a Practical Understanding of Lagrangian Methods in Safe Reinforcement Learning"); https://neurips.cc/virtual/2026/178322 (NeurIPS 2026 workshop poster with a third title).
- Read: abstracts of arXiv v2 and of the workshop page.
- Note: Empirical study of how the return-cost trade-off depends on the multiplier λ. Maps "λ-achievable frontiers" and compares automatic multiplier updates against them; concludes that "evaluation at a single cost limit risks biased conclusions" and recommends benchmarking over several cost limits. Single-task safe RL; relevant to the choice of budgets and to reading learned multipliers. If the thesis relies on a statement that is only in v1, cite v1 explicitly.

### tomilin2026crax
- Verified: https://arxiv.org/abs/2606.20376 (v1 18 Jun 2026, v4 29 Sep 2026; no published version found).
- Read: full text of v4 (Sections 1-7, Appendices F, G).
- Note: CRAX, a GPU-accelerated safe RL benchmark on MuJoCo MJX with eight task suites, eight agent morphologies, three difficulty levels and JAX implementations of seven safe RL algorithms. Reports up to 200x faster training than CPU benchmarks and 25-180 times the peak throughput of Safety-Gymnasium. The published benchmark has single tasks with one expected-cumulative-cost constraint; curriculum and safety transfer appear in an appendix. Details in claim 12.

### zhang2026alam
- Verified: https://arxiv.org/abs/2605.00667 (v1, 1 May 2026; no published version found).
- Read: abstract.
- Note: State-wise safety "requires a distinct multiplier for every state", hence a multiplier network; plain dual ascent on such a network oscillates because generalization spreads local overshoots and delayed updates to neighbouring states. ALaM adds a quadratic penalty (augmented Lagrangian) and trains the multiplier network by supervised regression toward a dual target; claims multiplier convergence and better safety and return with SAC. Directly relevant to training a per-context multiplier network stably.

## B. Papers named in the author's notes

### tessler2019
- Verified: https://iclr.cc/virtual/2019/poster/756 (ICLR 2019 poster); arXiv:1805.11074 (comment "Accepted as a poster to ICLR 2019").
- Read: abstract.
- Note: Reward Constrained Policy Optimization, "a novel multi-timescale approach for constrained policy optimization" in which a penalty signal guides the policy toward constraint satisfaction; convergence is proved. Bohez et al. rely on its assumptions for convergence to a saddle point. Single CMDP, constraint on an expectation.

### as2025
- Verified: https://proceedings.neurips.cc/paper_files/paper/2025/hash/82eb7f4f7377fc5dc81ca85fc90fa735-Abstract-Conference.html (NeurIPS 2025, main track); arXiv:2509.18648v4.
- Read: full text (Sections 1-5, Appendices A, G, N).
- Note: Writes domain randomization for CMDPs exactly as the thesis's context-blind baseline: maximize E_ξ J(π) over stationary policies π(a|s) subject to E_ξ C(π) ≤ d (their Eq. 2); a footnote says that only history-dependent policies are formally complete under domain randomization. Shows by a three-state example and on hardware that this can be unsafe in the real system: with plain domain randomization the real-world cost was 6.2 and 26.1 times that of SPiDR on the two robots (Figure 3; by my reading of the figure 6.2 for the race car and 26.1 for the Unitree Go1), while the constraint held in simulation. Lemma 4.1 bounds the real cost by the simulated cost plus a dynamics-mismatch term; SPiDR adds an ensemble-disagreement penalty to the cost, keeps the averaged constraint, and is safe in the real system by Theorem 4.2. Says of Lee et al. and Kim et al. that they use CMDPs with domain randomization mainly to shape gait style and assess constraints in simulation.

### calvofullana2024
- Verified: Crossref record of DOI 10.1109/TAC.2023.3319070 (IEEE TAC 69(7):4275-4290, 2024); arXiv:2102.11941v2.
- Read: full text of arXiv v2 (Sections I-IV, Appendix I).
- Note: Average-reward CMDPs. A three-state example shows that no fixed multiplier makes the weighted-reward optimum coincide with the constrained optimum, although strong duality holds. Remedy: make the multiplier an input of the policy and keep updating it by dual ascent during execution; the trajectories are then feasible almost surely and near-optimal. A policy conditioned on the multiplier is the mirror image of a multiplier conditioned on the context. Details in claim 10.

### chanesane2024
- Verified: Crossref record of DOI 10.1109/IROS58592.2024.10802334 (IROS 2024, pp. 13303-13310); arXiv:2403.18765v1.
- Read: full text.
- Note: Replaces Lagrangian constrained RL by stochastic terminations: a constraint violation scales down future rewards through a termination probability δ = max_i p_i^max clip(c_i^+ / c_i^max, 0, 1), a few lines on top of PPO. The constraint is a bound on the probability of violation under the discounted occupancy, an average over all parallel simulated robots. Solo-12 quadruped in Isaac Gym with 4096 environments; ground friction is randomized in U(0.5, 1.25) and is not an input of the policy. Torque limit violated 0.5% of the time against 8% for N-P3O in simulation.

### guan2024
- Verified: Crossref record of DOI 10.65109/brmm7038 (AAMAS 2024, pp. 743-751); https://www.ifaamas.org/Proceedings/aamas2024/pdfs/p743.pdf.
- Read: summary of the paper PDF.
- Note: COSTA, offline safe meta-RL. Tasks are CMDPs that share states, actions, transitions and rewards and differ in the cost function, so every task has its own constraint. A context encoder trained with a cost-aware contrastive loss infers a task embedding from transitions, and a CPQ-based policy is conditioned on it; online adaptation truncates exploration episodes whose cumulative cost exceeds the threshold.

### han2026
- Verified: https://icml.cc/virtual/2026/poster/60802 (ICML 2026 poster); arXiv:2605.27659v1 (journal reference "Proceedings of the 43rd International Conference on Machine Learning (ICML 2026), PMLR 306:39721-39745").
- Read: full text of the main paper and Appendix F.
- Note: A family of CMDPs indexed by an environment parameter ξ, sampled by domain randomization in simulation; the constraint is stated for the deployment environment, J_c(π|ξ*) ≤ d. A PEARL-style encoder infers a latent context z, the policy and the distributional critics are conditioned on it, and the risk level is relaxed as z is refined online. Proposition 4.5 formalizes the irreducible regret of a non-contextual policy under task aliasing. In PointGoal2 the context-blind domain-randomization baseline goes from cost 9.63 in training to 35.92 at deployment, their method stays at 8.86. Details in claim 8.

### khattar2023
- Verified: https://iclr.cc/virtual/2023/poster/11412 (ICLR 2023 poster, "top 25% paper"); arXiv:2405.16601 (posted 2024, journal reference "ICLR 2023").
- Read: abstract.
- Note: Meta-safe RL in a "CMDP-within-online" framework: each task is its own CMDP handled by a within-task safe RL algorithm, and a meta-learner supplies initialization and learning rate. Gives task-averaged regret bounds for the optimality gap and for constraint violations that improve with task similarity. Constraints are per task; task identity enters through adaptation, not as an observation.

### liu2023
- Verified: https://proceedings.mlr.press/v202/liu23m.html (ICML 2023, PMLR 202:21611-21630); arXiv:2302.07351.
- Read: abstract.
- Note: Offline safe RL viewed as multi-objective optimization. The Constrained Decision Transformer "can dynamically adjust the trade-offs during deployment" and keeps "the zero-shot adaptation capability to different constraint thresholds". As in CCPO the conditioning variable is the cost threshold, in one environment.

### moeini2026
- Verified: https://icml.cc/virtual/2026/poster/61906 (ICML 2026 poster; the page prints "Alper Bozkurt"); arXiv:2509.25582v4 (comment "ICML 2026").
- Read: abstract.
- Note: SCARED, safe in-context RL: after pretraining, the agent adapts to out-of-distribution test tasks without parameter updates, from its interaction history, while keeping the accumulated cost within a user-specified budget; its behaviour changes with the budget. Task information is inferred from history instead of being given as a context variable; each test task has its own CMDP constraint.

### narasimhan2020
- Verified: https://proceedings.neurips.cc/paper/2020/hash/62db9e3397c76207a687c360e0243317-Abstract.html (NeurIPS 2020).
- Read: summary of the abstract.
- Note: Supervised learning with very many constraints, for example ranking fairness with a varying number of constraints. In place of one multiplier per constraint, a "multiplier model" maps a feature vector of each constraint to its Lagrange multiplier. Not RL, but the direct precedent for a multiplier network λ(context) when there is one constraint per context.

### queeney2023
- Verified: https://papers.nips.cc/paper_files/paper/2023/hash/05b63fa06784b71aab3939004e0f0a0d-Abstract-Conference.html (NeurIPS 2023, main track); arXiv:2301.12593v2.
- Read: full text (Sections 1-8, Appendix C).
- Note: RAMU: a distribution over transition models and a coherent distortion risk measure applied at every transition in objective and constraint, trained from one nominal environment without minimax optimization, and shown equivalent to a class of distributionally robust safe RL problems. In perturbed test environments standard safe RL satisfies the constraint in 51% of cases, RAMU in 80%, in-distribution domain randomization in 76%. The policy sees the state only; domain randomization is a risk-neutral baseline. Details in claim 6.

### tetteh2026
- Verified: https://arxiv.org/abs/2610.09508 (v1, 7 Oct 2026, headed "Published as a preprint"; no published version found). Full title has the subtitle "When Is the Episodic-Cost Tail Controllable?".
- Read: full text (Sections 1-9, Appendices B, F).
- Note: Measures the tail of the episodic cost by CVaR_0.1, the mean cost of the worst 10% of evaluation episodes, for standard expected-cost algorithms: on three Safety-Gymnasium navigation tasks the worst-decile cost is 4.4-18.2 times the budget of 25. Tail control is found in locomotion tasks and in none of the navigation tasks. Single tasks, no context. The average-versus-tail argument is the within-task analogue of average-versus-per-context (my remark). Details in claim 7.

### usmanova2024
- Verified: https://jmlr.org/papers/v25/22-0878.html (JMLR 25(171):1-54, 2024); arXiv:2207.10415.
- Read: first half of the abstract.
- Note: LB-SGD: stochastic gradient descent on a logarithmic barrier with an adaptive step size, for black-box optimization in which every iterate, not only the final one, must be safe. Convergence analysis for non-convex, convex and strongly convex problems, and an application to policy search in safe RL. A barrier alternative to Lagrange multipliers, like the interior-point method in Kim et al. (2024).

### uslu2026
- Verified: Crossref record of DOI 10.1109/TSP.2026.3717245 (IEEE TSP vol. 74, pp. 3553-3568, 2026); arXiv:2506.18748v2 (comment "Accepted for publication in IEEE Transactions on Signal Processing").
- Read: abstract.
- Note: Wireless resource allocation with constraints on the ergodic average performance of users. A state-augmented graph neural network policy takes the dual variables as inputs, as in Calvo-Fullana et al., and a second network regresses near-optimal dual variables from the network configuration to initialize them ("dual variable regression"). A multiplier predicted from the problem instance is the same idea as a multiplier network over contexts.

### xu2022
- Verified: https://arxiv.org/abs/2209.08025 (v1, 16 Sep 2022; no published version found).
- Read: abstract.
- Note: Survey of trustworthy RL along three axes, robustness, safety and generalizability, with formulations, a taxonomy of methods and benchmarks for each. The reference that treats the three axes together; the thesis sits at their intersection.

### xu2025
- Verified: Crossref record of DOI 10.52202/085713-1053 (Advances in Neural Information Processing Systems 38, pp. 35430-35474); https://neurips.cc/virtual/2025/poster/117317.
- Read: summary of the abstract.
- Note: Safe meta-RL in which the adapted policy must satisfy the safety constraints at every step of adaptation ("anytime safety"). Adaptation is a one-step safe policy update with a closed-form solution, meta-training is Hessian-free, adapted policies improve monotonically and are provably near-optimal. Per-task constraints handled by adaptation.

## C. New candidates

### sutton2018
- Verified: https://search.worldcat.org/title/1043175824 ("Reinforcement learning : an introduction", Second edition, The MIT Press, Cambridge, Massachusetts, 2018); https://mitpressbookstore.mit.edu/book/9780262039246 (published 13 November 2018).
- Read: not read.
- Note: Standard RL textbook; cite for MDPs, value functions and policy-gradient basics. The entry carries an edition field, the only field outside the requested set, to separate it from the 1998 edition.

### puterman1994
- Verified: Crossref record of DOI 10.1002/9780470316887 (Wiley Series in Probability and Statistics, 1994).
- Read: not read.
- Note: Standard reference for MDP theory. CRAX cites it for the MDP definition, Altman for dynamic programming and linear programming in unconstrained MDPs.

### garcia2015
- Verified: https://jmlr.org/papers/v16/garcia15a.html (JMLR 16(42):1437-1480, 2015).
- Read: summary of the abstract.
- Note: Survey that defines safe RL as learning policies that maximize expected return while respecting safety during learning, deployment or both, and sorts methods into those that modify the optimality criterion and those that modify the exploration process.

### gu2024
- Verified: Crossref record of DOI 10.1109/TPAMI.2024.3457538 (IEEE TPAMI 46(12):11216-11235, 2024); arXiv:2205.10330v5.
- Read: abstract.
- Note: Review of safe RL from the perspectives of methods, theory and applications, organized around five questions ("2H3W"), with a discussion of sample complexity and of benchmarks.

### brunke2022
- Verified: Crossref record of DOI 10.1146/annurev-control-042920-020211 (Annual Review of Control, Robotics, and Autonomous Systems 5:411-444, 2022); arXiv:2108.06266.
- Read: abstract.
- Note: Review that brings the control and RL views of safe learning in robotics into one language: learning uncertain dynamics for safe control, RL that encourages safety or robustness, and methods that certify a learned policy. Calls for physics-based benchmarks.

### achiam2017
- Verified: https://proceedings.mlr.press/v70/achiam17a.html (ICML 2017, PMLR 70:22-31); arXiv:1705.10528.
- Read: first half of the abstract; the method summary in Sun et al. (2024), Appendix A.
- Note: Constrained Policy Optimization, "the first general-purpose policy search algorithm for constrained reinforcement learning with guarantees for near-constraint satisfaction at each iteration", a trust-region update with a surrogate cost constraint. Single CMDP, constraint on expected discounted cost.

### chow2018
- Verified: https://jmlr.org/papers/v18/15-636.html (JMLR 18(167):1-51, 2018); arXiv:1512.01629.
- Read: abstract.
- Note: Risk-constrained MDPs with a chance constraint or a CVaR constraint on the cumulative cost. Derives the gradient of the Lagrangian and gives policy-gradient and actor-critic algorithms with multiplier ascent that converge to locally optimal policies. A constraint on the bad episodes instead of the average episode.

### schulman2017
- Verified: https://arxiv.org/abs/1707.06347 (v2, 28 Aug 2017).
- Read: first half of the abstract.
- Note: PPO: alternates sampling with several epochs of minibatch ascent on a surrogate objective, simpler than TRPO with similar benefits. The base learner of PPO-Lagrangian in CRAX and in the thesis.

### schulman2016
- Verified: https://iclr.cc/archive/www/doku.php%3Fid=iclr2016:accepted-main.html (ICLR 2016, accepted conference-track papers, poster 45); arXiv:1506.02438. Fourth author printed "Michael Jordan" in both sources.
- Read: first half of the abstract.
- Note: Generalized advantage estimation: an exponentially weighted advantage estimator analogous to TD(λ) that lowers the variance of policy gradients at the cost of some bias. Used for reward and cost advantages in the PPO-based constrained methods.

### paternain2019
- Verified: https://proceedings.neurips.cc/paper/2019/hash/c1aeb6517a1c7f33514f7ff69047e74e-Abstract.html (NeurIPS 2019); arXiv:1910.13393v1.
- Read: full text.
- Note: Zero duality gap for discounted constrained RL over all stationary stochastic policies on compact state and action spaces, under bounded rewards and Slater's condition; for parameterized policies only a gap bound proportional to the approximation error ε/(1−γ). The proof rests on the convexity of the set of occupation measures, the property that a context-blind policy class over several dynamics does not keep (my remark). Details in claim 1.

### paternain2023
- Verified: Crossref record of DOI 10.1109/TAC.2022.3152724 (IEEE TAC 68(3):1321-1336, 2023); arXiv:1911.09101v2.
- Read: first half of the abstract.
- Note: Defines safety as remaining in a safe set with high probability, relaxes this probabilistic constraint to an ergodic one, and solves the resulting constrained MDP with primal-dual methods. Journal companion of the zero-duality-gap paper; Kitamura et al. and Wang et al. cite both for strong duality in CMDPs.

### ding2020
- Verified: https://papers.nips.cc/paper/2020/hash/5f7695debd8cde8db5abcb9f161b49ea-Abstract.html (NeurIPS 2020; author names as printed there, without diacritics).
- Read: summary of the abstract.
- Note: NPG-PD for discounted CMDPs: natural policy gradient ascent on the policy and projected subgradient descent on the multiplier. With softmax policies, sublinear global rates for both optimality gap and constraint violation, independent of the size of the state-action space; with general smooth parameterizations the same up to a function-approximation error. Zeng et al. (2024) obtain their exact-gradient rate as a corollary of its Theorem 1.

### borkar2005
- Verified: Crossref record of DOI 10.1016/j.sysconle.2004.08.007 (Systems & Control Letters 54(3):207-213, 2005; author printed "V.S. Borkar").
- Read: not read (the publisher page did not open).
- Note: Early actor-critic algorithm for constrained MDPs. Among the papers read here, Zeng et al. cite it for the use of an exploratory behaviour policy. Only the bibliographic record is verified; check the paper before attributing a specific result (timescales, cost criterion, convergence) to it.

### zhang2022
- Verified: https://proceedings.neurips.cc/paper_files/paper/2022/hash/6aef8bffb372096ee73d98da30119f89-Abstract.html (NeurIPS 2022; title printed "Semi-infinitely Constrained Markov Decision Processes"). arXiv:2305.00254 is a longer version with a longer title.
- Read: summary of the abstract.
- Note: Extends CMDPs to a continuum of constraints and proposes SI-CRL, which reformulates the problem as a linear semi-infinite program solved by a dual exchange method, with sample and iteration complexity bounds. One constraint per context over a continuous context set is also a continuum of constraints (my remark; whether the paper's setting covers varying dynamics was not checked).

### zhang2024
- Verified: https://rlj.org/volumes/1-5 (Reinforcement Learning Journal, vol. 4, pp. 1793-1821, 2024; the journal of RLC 2024); arXiv:2406.15788v1.
- Read: full text (Sections 1-8, Appendix A, C).
- Note: Distributionally robust constrained RL with (s,a)-rectangular sets. States that it is not known whether strong duality holds, obtains it by enlarging the policy class to episode-level mixtures of deterministic policies (Proposition 3.1), gives an efficient algorithm for R-contamination sets under a fail-state assumption, and proves that greedy, contraction-based best responses do not exist for general sets. Details in claim 9.

### kitamura2025
- Verified: https://proceedings.iclr.cc/paper_files/paper/2025/hash/8f6b47b542c9b00ed629250d070dd942-Abstract-Conference.html (ICLR 2025; no notice on the page on 18 Dec 2026); arXiv:2408.16286v5 (24 Apr 2026) with an erratum.
- Read: full text of v5 (Sections 1-5, Appendices A, B).
- Note: Robust constrained MDPs. Section 3 explains why CMDP duality proofs do not carry over and gives a gradient-conflict example in which policy gradient on the Lagrangian is trapped (Theorem 1). The paper's positive result, an epigraph-form algorithm with a near-optimality guarantee, is withdrawn by the authors' own erratum. Cite only for Section 3, and say that the main result was retracted by erratum. Details in claim 9.

### ji2024
- Verified: https://jmlr.org/papers/v25/23-0681.html (JMLR 25(285):1-6, 2024; author order differs from Safety-Gymnasium); arXiv:2305.09304.
- Read: first half of the abstract.
- Note: OmniSafe, a software infrastructure for safe RL research. Koprulu et al. take their PPO-Lagrangian from it, and CRAX uses "Safety-Gymnasium + OmniSafe" as its CPU reference.

### todorov2012
- Verified: Crossref record of DOI 10.1109/IROS.2012.6386109 (2012 IEEE/RSJ IROS, pp. 5026-5033).
- Read: not read (the publisher page did not open).
- Note: The MuJoCo physics engine. CRAX builds on MJX, "the JAX-based accelerated backend of MuJoCo (Todorov et al., 2012)".

### freeman2021
- Verified: https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/d1f491a404d6854880943e5c3cd9ca25-Abstract-round1.html (Proceedings of the NeurIPS Track on Datasets and Benchmarks 1, 2021; first author printed "Daniel Freeman" there, "C. Daniel Freeman" on arXiv:2106.13281).
- Read: abstract.
- Note: Brax, a rigid-body simulator written in JAX for accelerators, with JAX implementations of PPO, SAC and ES that compile together with the environments, so that training runs on one device in minutes. CRAX says its design is inspired by Brax; its physics backend is MJX.

### isom2008
- Verified: https://cdn.aaai.org/AAAI/2008/AAAI08-046.pdf (Proceedings of the Twenty-Third AAAI Conference on Artificial Intelligence, 2008, pp. 291-296).
- Read: summary of the PDF.
- Note: Exact dynamic programming update for constrained POMDPs: each vector of the piecewise-linear value function carries an objective valuation and a constraint valuation, and pruning requires a mixed-integer linear program instead of a linear program.

### kim2011
- Verified: https://ijcai.org/proceedings/2011/329 (IJCAI 2011, pp. 1968-1973).
- Read: summary of the abstract.
- Note: Exact and point-based approximate dynamic programming for constrained POMDPs that compute randomized policies; reports that randomized policies perform significantly better than deterministic ones and that the point-based method scales to large problems.

### jamgochian2023
- Verified: Crossref record of DOI 10.1609/icaps.v33i1.27195 (ICAPS 2023, vol. 33, pp. 198-202); arXiv:2212.12154.
- Read: abstract.
- Note: Online planning for constrained POMDPs with continuous states, actions and observations by combining dual ascent with progressive widening, compared against unconstrained solvers that scalarize cost into reward. The Lagrangian treatment of an expected-cost constraint under hidden state.

### ho2024
- Verified: https://proceedings.mlr.press/v244/ho24a.html (UAI 2024, PMLR 244:1658-1680; PMLR prints "Martin Feather" and "Zachary Sunberg"); arXiv:2310.09688v3.
- Read: first half of the abstract.
- Note: Shows that constrained POMDPs "violate the optimal substructure property over successive decision steps", which produces undesirable behaviour and inconsistent online re-planning, and introduces recursively-constrained POMDPs with additional history-dependent cost constraints. An expectation constraint over hidden states lets a policy trade cost between branches; an average constraint over contexts allows the same trade between contexts (my remark).

### gangapurwala2020
- Verified: Crossref record of DOI 10.1109/LRA.2020.2979656 (IEEE RA-L 5(2):3642-3649, 2020); arXiv:2002.09676.
- Read: first half of the abstract.
- Note: Guided constrained policy optimization: an RL framework built on constrained PPO for tracking base velocity commands on a quadruped while following defined safety constraints. Lee et al. credit it as the first use of constrained PPO for a quadrupedal locomotion controller. Its use of domain randomization and what the policy observes were not checked.

### kim2024
- Verified: Crossref record of DOI 10.1109/TRO.2024.3400935 (IEEE T-RO vol. 40, pp. 2984-3003, 2024; title printed with lower-case "but"); arXiv:2308.12517v4.
- Read: full text of arXiv v4 (Sections I-V).
- Note: Replaces most reward terms of legged-locomotion controllers by 11 constraints (6 probabilistic, 5 average), each an expectation E[C_k] ≤ D_k over the whole training distribution, solved with interior-point policy optimization (log barriers) instead of multipliers. Training uses domain randomization (motor friction, PD gains, ground friction, latency, observation noise) and a terrain curriculum. The constrained teacher policy observes privileged simulation quantities, among them the terrain friction coefficient, and the deployed student infers them from history. So the constraints are averages over randomized environments and the teacher is partly context-aware.

### he2024
- Verified: Crossref record of DOI 10.15607/RSS.2024.XX.059 (Robotics: Science and Systems XX, 2024); arXiv:2401.17583v3.
- Read: abstract.
- Note: Agile But Safe: an agile locomotion policy and a recovery policy, with the switch governed by a learned reach-avoid value network, for collision-free high-speed quadruped locomotion. Safety by switching and reachability, not by a CMDP constraint.

### lee2024
- Verified: Crossref record of DOI 10.1109/IROS58592.2024.10801341 (IROS 2024, pp. 11132-11138, same six authors); ETH Research Collection record https://www.research-collection.ethz.ch/entities/publication/58bb19f2-c3b3-42a0-a68d-39f2ee62fd24 (abstract sentences identical to those of arXiv:2309.15430v1).
- Read: full text of the arXiv preprint, which has the earlier title "Evaluation of Constrained Reinforcement Learning Algorithms for Legged Locomotion". The IROS text was not compared line by line.
- Note: Compares first-order constrained RL algorithms (P3O, PPO-Lagrangian, IPO, CRPO, FOCOPS and the advantage-normalized N-P3O and N-IPO) for legged locomotion and deploys N-P3O on a wheeled-legged robot. Constraints are discounted cost returns averaged over the batch of parallel environments, with limit ε_i = 0 for every constraint; domain randomization follows Rudin et al., and the policy observes proprioception and height scans, not the randomized parameters. Notes that a zero threshold makes the PPO-Lagrangian multiplier increase continuously.

## D. Added on request

### boyd2004
- Verified: Crossref record of DOI 10.1017/CBO9780511804441 ("Convex Optimization", Stephen Boyd and Lieven Vandenberghe, 2004; the DOI prefix is that of Cambridge University Press).
- Read: not read.
- Note: Reference for Lagrangian duality, Slater's condition and the epigraph form. Papers read here cite it for exactly these: Zhang et al. (2024) for Slater's condition and strong duality of the convexified problem, Kitamura et al. (2025) for the fact that swapping min and max is not an equivalence in general and for the epigraph form.

## E. Additions from the targeted searches

### ma2025 (search b)
- Verified: https://arxiv.org/abs/2508.17448 (v2, 19 Sep 2025; its first page reads "Published in Transactions on Machine Learning Research (08/2025)" and names OpenReview forum 7l63xwAgAW); Kitamura et al. (2026) list it as TMLR 2025. The OpenReview page itself could not be opened (browser check).
- Read: full text (Sections 1-3, Appendices A.2, B).
- Note: Proves that a robust constrained MDP can have a strictly positive duality gap (Theorem 3.1), with a two-state example in which the worst-case transition probability differs for objective and constraint, and proposes the primal-only algorithm RRPO. Explains that Zhang et al. (2024) obtain duality by changing the policy space. The numeric instance printed in the paper is infeasible (claim 9); cite the theorem, not the number.

### kitamura2026 (search b)
- Verified: https://arxiv.org/abs/2604.21177 (v2, 8 Oct 2026; no published version found).
- Read: full text (Sections 1-5, Appendix B).
- Note: Corrects earlier claims, including those of Kitamura et al. (2025), that robust MDP objectives are subgradient-dominant: with two transition kernels a strict suboptimal local minimum exists, finding an ε-optimal policy is NP-hard for finite transition sets, and deciding feasibility of a robust constrained MDP is NP-hard even with (s,a)-rectangular transitions. Gives two sufficient conditions under which projected subgradient descent does succeed. A constraint that must hold in every one of finitely many contexts for a policy that does not see the context is a robust constraint over a finite uncertainty set (my remark), so these results bound what a context-blind learner can be expected to achieve.

### khan2023 (search b)
- Verified: Crossref record of DOI 10.1109/CDC49753.2023.10383989 ("A Strong Duality Result for Cooperative Decentralized Constrained POMDPs", 2023 62nd IEEE Conference on Decision and Control); arXiv:2303.14932 (v2 has the title "A Strong Duality Result for Constrained POMDPs with Multiple Cooperative Agents").
- Read: abstract only.
- Note: Establishes strong duality for decentralized constrained POMDPs in a team setting, for infinite-horizon expected total discounted costs, with countable observation spaces, finite action spaces, bounded constraint costs and an objective cost bounded from below, using an extension of Sion's minimax theorem. The abstract does not name the policy class; read in the paper whether it is the class of history-dependent, mixed policies before setting this result against memoryless, context-blind policies.

### ni2026 (search a)
- Verified: https://icml.cc/virtual/2026/poster/66356 (ICML 2026 poster); arXiv:2601.21845v2.
- Read: abstract only.
- Note: Constrained meta-RL: policies learned on training tasks are refined on the test task with provable safety during testing and a sample-complexity bound for reaching a near-optimal policy, with a matching lower bound. A per-task constraint enforced at test time through adaptation.

### zaccaria2026 (search b)
- Verified: https://arxiv.org/abs/2610.21548 (v1, 15 Oct 2026; no published version found).
- Read: abstract only.
- Note: RL in constrained POMDPs. Represents finite windows of observation-action history as states of a constrained MDP, runs a primal-dual algorithm on that finite-memory model, and bounds average-reward suboptimality and constraint violation in the original problem under a filter-stability assumption, with errors that decay geometrically in the window length. States that the finite-window approximation "affects both reward values and the set of feasible policies", the same issue a context-blind policy raises.

### Search (c), no new entry
Domain randomization with a policy that does not observe the randomized parameters and one constraint on the cost averaged over the randomized environments is documented by entries already in the list: as2025 (states the problem in exactly this form and shows it can be unsafe), queeney2023 and han2026 (use it as a baseline; 76% and 55% safe test cases, and cost 35.92 against a budget of 10), chanesane2024 and lee2024 (averaged constraints, friction and other parameters randomized and unobserved), kim2024 (averaged constraints, teacher partly observes the randomized parameters).

## Claims check

Sources read for this section are the papers' own full text (arXiv versions named below, read through a PDF tool that returns the page text), unless a line says otherwise.

### 1. Paternain et al. (2019), zero duality gap: TRUE (with the exact conditions below)
- Source: arXiv:1910.13393v1 (the NeurIPS 2019 camera-ready), Sections 2-4.
- Setting (Sec. 2): "S ⊂ R^n and A ⊂ R^d be compact sets" (continuous, compact state and action spaces); discounted infinite horizon with γ ∈ (0,1); m constraints of the form V_i(π) ≥ c_i on discounted value functions; policies π ∈ P(S), "the space of probability measures on (A, B(A)) parametrized by elements of S", i.e. all stationary (state-feedback) stochastic policies.
- Theorem 1 (Sec. 3): "Suppose that r_i is bounded for all i = 0, ..., m and that Slater's condition holds for (PI). Then, strong duality holds for (PI), i.e., P* = D*."
- Proof idea: perturbation function is concave because the set of occupation measures is convex and compact, so a convex combination of two occupation measures is again induced by some policy in P(S).
- The result is for the policy class P(S), NOT for a parameterization. For a parameterized policy the paper states "there is a cost for introducing the aforementioned parametrization: the duality gap is no longer null" and proves only a bound (Theorem 2, Sec. 4): for an ε-universal parametrization (Definition 1: every π in P(S) is within ε in total variation, uniformly over states), P* ≥ D*_θ ≥ P* − (B_{r0} + ||λ*_ε||_1 B_r) ε/(1−γ).
- Discussion (Sec. 7) adds the caveat: "for the most part, the parametrizations considered in the literature are not necessarily universal approximators of distributions since in general the output of the neural network reduces to the mean - and in some cases the variance - of a distribution."

### 2. Altman (1999), occupancy polytope and at most K randomizations: TRUE
- Source: the author's own online copy of the book (www-sop.inria.fr/members/Eitan.Altman/TEMP/h.pdf), Part One "Finite MDPs", Chapter 3 "The discounted cost". Theorem numbers below are from that copy; Zeng et al. (2024) independently cite "Altman (1999)[Theorem 3.6]" for strong duality, which matches.
- Setting: finite state and action spaces, discounted cost normalised by (1−α), initial distribution β.
- Theorem 3.1 (Completeness of stationary policies): "The set of stationary policies is complete."
- Theorem 3.2 (Properties of occupation measures): "The set of stationary policies is complete. Moreover, L^α_{U_S}(β) is closed polytope, and satisfies L^α(β) = L^α_{U_S}(β) = co L^α_{U_D}(β) = Q^α(β)", where Q^α(β) is defined by the linear (flow) constraints (3.5): Σ_y Σ_a ρ(y,a)(δ_x(y) − α P_{yax}) = (1−α) β(x) for all x, ρ(y,a) ≥ 0. So the set of occupation measures of all policies equals that of stationary policies, equals the convex hull of those of stationary deterministic policies, and is the polytope cut out by the balance equations.
- Theorem 3.3: equivalence of the constrained problem (COP) and the linear program LP_1^α(β) over ρ ∈ Q^α(β).
- Theorem 3.6 (The Lagrangian): C_α(β) = inf_u sup_{λ≥0} J^λ_α(β,u), with interchange of inf and sup (the strong-duality / saddle-point statement used by later RL papers).
- Theorem 3.8 (Bound on the number of randomizations): "If COP is feasible then there exists an optimal stationary policy w such that the total number n(w) of randomizations that it uses is at most K (where K is the number of constraints)." Definition 3.3 counts m randomizations in a state when m+1 actions have positive probability, and the text adds: "if the total number of randomizations under w ∈ U_S is n(w), then there are no more than n(w) states in which randomization is used." So "randomizes in at most K states" is correct (it is a consequence; the theorem itself bounds the total number of randomizations by K).
- Same statements for the expected average cost under the unichain assumption: Theorems 4.2 and 4.4.

### 3. Koprulu et al. (2025): policy observes context = TRUE; constraint is an expectation over the target context distribution = TRUE; threshold zero = TRUE in all experiments
- Source: ICLR 2025 proceedings PDF (proceedings.iclr.cc, hash 120ed726cf129dbeb8375b6f8a0686f8).
- Sec. 3.1, Definition 3.1 and following: "A policy π : S × A × X → Δ(A) ... Note that the agent observes the context x."
- Eq. (1): π* = argmax_π E_φ[V_r^π(x)] s.t. E_φ[V_c^π(x)] ≤ D, with φ the target context distribution. One constraint on the context-averaged discounted cost, not one per context. The training regret, Eq. (2), is likewise defined on E_{ϱ_l}[V_c(x)] − D.
- Sec. 6: "We set the safety threshold D = 0 in our environments of interest, which necessitates safe paths to goals under φ. Nevertheless, SCG is not limited to such a constraint. The safety threshold in any other environment may be positive." Definition 3.1 allows D ∈ R≥0.
- My remark (not in the paper): with non-negative costs and D = 0, the averaged constraint E_φ[V_c(x)] ≤ 0 already forces V_c(x) = 0 for φ-almost every context, so in their experiments the average constraint and a per-context constraint coincide. The distinction the thesis studies only appears for D > 0.
- Other facts: context = goal position and tolerance (it changes reward, cost and initial state through the task layout); environments safety-maze, safety-goal, safety-push (plus safety-passage in the appendix); all methods use PPO-Lagrangian from OmniSafe; SCG reaches zero cost and the highest success with the lowest constraint-violation regret.

### 4. Zeng et al. (2024): shared transition kernel = TRUE; one (two-sided) constraint per task = TRUE; policy does not observe the task = TRUE; duality used (not newly proved) and convergence rates proved = TRUE
- Source: arXiv:2405.02456v1, Sections 1-4.
- Sec. 2: N discounted MDPs (S_i, A, P_i, γ, r_i); objective max_π V_0^π(ρ) = (1/N) Σ_i V_i^π(ρ) "subject to ℓ_i ≤ V_i^π(ρ) ≤ u_i ∀ i = 1, ..., N" (Eq. 3): a lower and an upper bound on the value of every task.
- "In this paper, we make the simplifying assumption that the local MDPs have the same state space and transition probability kernel and can only be different in the reward functions (i.e. S = S_1 = S_2 = ··· and P = P_1 = P_2 = ···), under which the gradient domination condition is recovered". Just before: "the multi-task policy optimization problem (even without constraints) does not observe the gradient domination condition in general, which makes it difficult for any gradient-based algorithm to find the globally optimal policy."
- The policy is a single tabular softmax policy π_θ(a|s), θ ∈ R^{|S||A|}; it takes the state only, there is no task input. With shared dynamics the problem "is a special case of the policy optimization problem for a constrained Markov decision process (CMDP)" with N reward functions.
- Duality: "Although the program in Eq. (3) is non-convex, it is known that strong duality holds under Slater's condition in Assumption 1 (see Altman (1999)[Theorem 3.6])". Strong duality is invoked from Altman and Paternain et al., not proved anew.
- Convergence: Corollary 1 (exact gradients, MT-PDNPG): averaged optimality gap and summed constraint violation ≤ O(K^{-1/2}). Corollary 2 (sample-based actor-critic, MT-PDNAC, single trajectory): ≤ O(N^{5/4} log K / K^{1/6}), i.e. Õ(δ^{-6}) samples. Decentralized versions match up to a graph-connectivity factor; a linear-function-approximation variant keeps the O(ε^{-6}) sample complexity.

### 5. Yao et al. (2023), CCPO: TRUE
- Source: arXiv:2310.03718v2 (NeurIPS 2023), Sections 1, 3.2, 5.
- Sec. 3.2: "we consider a set of thresholds ε ∈ E and a constraint-conditioned policy space: π(·|ε) : S × A × E → [0, 1]"; the action is "based on the state and threshold: a ∼ π(s|ε)".
- Contribution 1: "CCPO can generalize to diverse unseen constraint thresholds without retraining the policy." Contribution 2: "the first successful online safe RL approach capable of achieving zero-shot adaptation for unseen thresholds while preserving safety."
- Experiments: behaviour-policy thresholds {20, 40, 60}; evaluation thresholds {10, 15, ..., 70}, so the test set includes interpolation and extrapolation. One CMDP (same dynamics, reward and cost); only the threshold varies.
- Useful negative result for the thesis: simply appending the threshold to the state of SAC-Lag/DDPG-Lag (their V-SAC-Lag, V-DDPG-Lag baselines) gave much larger violations on unseen thresholds than CCPO (Table 1).

### 6. Queeney & Benosman (2023), 51%: TRUE
- Source: arXiv:2301.12593v2 (NeurIPS 2023 camera-ready), Sec. 7 and Table 1.
- Exact wording (Sec. 7): "the risk-averse implementation of our algorithm leads to safety constraint satisfaction in 80% of test environments, compared to only 51% with standard safe RL."
- Table 1, column "% Safe" (footnote: "Percentage of policies that satisfy the safety constraint across all tasks and test environments"): Safe RL 51%; RAMU (Wang 0.75) 80%; RAMU (Expectation) 74%; Domain Randomization 76%; Domain Randomization (OOD) 55%; Adversarial RL 82%. Normalized average cost: Safe RL 1.00, RAMU (Wang) 0.51, Domain Randomization 0.72, DR (OOD) 1.02.
- Protocol: 5 Real-World RL Suite tasks (Cartpole Swingup, Walker Walk, Walker Run, Quadruped Walk, Quadruped Run), horizon 1,000, binary cost, budget B = 100, 5 seeds, 10 rollouts per test environment. "Standard safe RL" is CRPO with MPO policy updates trained on one nominal environment; test environments perturb one simulator parameter (pole length, torso length, torso density) around the nominal value.
- So 51% is the share of (policy, test environment) pairs that satisfy the constraint, not a per-episode figure.
- Relevant to search (c): their Domain Randomization baseline trains the same safe RL update on a uniform distribution of the perturbed parameter (the middle 50% of the test range); the policy is a function of the state, as in all their methods (the paper does not mention feeding it the parameter); it satisfies the constraint in 76% of test cases when the randomized parameter matches the test perturbation and 55% when it does not.

### 7. Tetteh & Fleming (2026), 41 vs 397: TRUE (single seed; the authors warn against reading it as a systematic effect)
- Source: arXiv:2610.09508v1, Sec. 8 "Within-domain sensitivity" and Appendix F.3, Table 9.
- Text: "We vary the PointGoal1 hazard count with one seed while holding the OQ-SAC configuration, budget, and λ=0.06 fixed. At one, four, and eight hazards, return stays near 27 while CVaR_0.1 rises from 40.9 to 82.3 and 176.9. At sixteen hazards, return falls to 6.8 and CVaR reaches 397.2. The two-hazard result is non-monotonic, and no setting is safe. ... this single-seed comparison cannot establish a systematic effect."
- Table 9 (hazards: return, % safe episodes, CVaR_0.1, CVaR/d): 1: 27.9, 90, 40.9, 1.6; 2: −0.4, 94, 116.2, 4.6; 4: 27.3, 62, 82.3, 3.3; 8: 26.8, 34, 176.9, 7.1; 16: 6.8, 63, 397.2, 15.9.
- CVaR_0.1 is the mean undiscounted cost of the worst 10 of 100 deterministic evaluation episodes; budget d = 25; horizon 1,000; algorithm OQ-SAC (their quantile-critic SAC variant) with a fixed multiplier λ = 0.06, not an adapted one.
- If the thesis quotes the numbers it should say "one seed" and should not claim monotonic growth (the two-hazard run gives 116.2 with return −0.4).

### 8. Han & Feng (2026), budget 10 in training and about 36 at deployment: TRUE only for their domain-randomization baseline
- Source: arXiv:2605.27659v1 (ICML 2026), Sec. 6 and Table 1.
- Table 1, task PointGoal2, cost (train → deploy): Ours 9.46±0.51 → 8.86±0.85; Nominal 9.70±0.92 → 29.62±3.73; D.R. (domain randomization) 9.63±1.09 → 35.92±5.45; SPiDR 9.95±1.00 → 11.20±1.65; Robust 9.76±1.22 → 24.07±2.55.
- Text: "During training, all methods successfully learn to reach the goal without violating the cost constraints (i.e., 10 in POINTGOAL2 task and 20 in Autonomous Driving task)." and "All experiments are conducted using IQN (Dabney et al., 2018a) and Lagrangian (Stooke et al., 2020) methods to solve the CMDP problems".
- So the figure 35.92 belongs to the policy trained with domain randomization and a (PID-)Lagrangian IQN learner, which does not observe the context; the policy trained on the nominal environment only costs 29.62. Deployment is on 64 new out-of-distribution environments with 10 seeds each. A sentence in the thesis should name the baseline ("a domain-randomized Lagrangian policy that met a budget of 10 in training incurred about 36 on out-of-distribution deployment environments").
- Also relevant: Proposition 4.5 ("Irreducible regret under task aliasing without z"): if two environments need different actions in a shared state, any non-contextual policy π(a|s) suffers regret at least δ/2 in one of them, "this gap does not vanish with more data"; Remark 4.6 extends the argument informally to safety ("a non-contextual policy π(a|s) cannot simultaneously avoid unsafe actions in all tasks").

### 9. Kitamura et al. (2025) and Zhang et al. (2024) on strong duality for robust constrained MDPs
Neither paper says that strong duality fails. Both say it is not known / hard to prove, and each gives a different negative result about Lagrangian or greedy methods. The paper that proves a strictly positive duality gap is Ma et al. (TMLR 2025), see below. Wang et al. (2022) show the convexity argument breaks.

- Kitamura et al. (2025), arXiv:2408.16286v5, Sec. 3 "Challenges of Lagrangian formulation":
  - "In the CMDP setting, where U = {P}, strong duality has been proven to hold (Altman, 1999; Paternain et al., 2019; 2022). However, proving strong duality for RCMDPs is highly non-trivial compared to CMDPs." Reason given: with |U| ≠ 1 the Lagrangian is a sum of returns under different worst-case kernels P_0 ≠ ... ≠ P_N, so it "no longer takes the form of ⟨c′, d^π_P⟩ for a single environment P, making well-established duality proof techniques in CMDP literature inapplicable."
  - Sec. 1: "no existing studies offer rigorous and satisfactory guarantees that the max-min problem yields the same solution as the original RCMDP problem. As a result, existing Lagrangian-based algorithms lack theoretical performance guarantees."
  - Theorem 1 (gradient conflict): for any γ there is an RCMDP (already with |U| = 2), a multiplier and a policy that is a strict local minimum of the Lagrangian's inner problem yet suboptimal by at least 3γH/16; "the Lagrangian approach for RCMDPs may not reliably lead to a near-optimal policy."
  - WARNING, ERRATUM: the current arXiv version (v5, 24 April 2026) opens with an erratum: "a technical error in the proof of global optimality of stationary points ... in Theorem 4. Specifically, Equation (37) is false in general. ... Kitamura et al. (2026) further show that general RMDPs may admit multiple local minima. Moreover, even under (s, a)-rectangularity, finding an ε-optimal policy in RCMDPs is NP-hard. As a result, the main result of this paper, Corollary 1, is also incorrect." The arXiv comment field reads: "This manuscript contains a technical error; the main result does not hold (see also arXiv:2604.21177 for a formal invalidation)". The ICLR 2025 proceedings page carries no notice (checked 18 Dec 2026). The erratum withdraws the positive result (the epigraph-form algorithm with Õ(ε^-4) guarantee). It does not withdraw Section 3 or Theorem 1. The thesis may cite the paper for the statement that CMDP duality proofs do not carry over and for the gradient-conflict example, but must not cite it as "the first algorithm guaranteed to find a near-optimal policy".
  - Follow-up: Kitamura, Ghosh, Ayoub, Chu, Szepesvári (2026), arXiv:2604.21177v2: robust MDP objectives are not subgradient-dominant in general, even with two kernels (Example 3.4, a strict suboptimal local minimum); ε-optimal policy identification is NP-hard for finite transition sets (Prop. 3.6); "determining the feasibility of RCMDPs with sa-rectangular P is NP-hard" (Prop. 3.7).
  - The same paper (Appendix A.4) argues that policy-mixing arguments, including the one in Zhang et al. (2024), do not yield a near-optimal single stationary policy.

- Zhang et al. (2024), arXiv:2406.15788v1 (RLC 2024):
  - Sec. 1: "As it is unknown if the strong duality holds for the DRC-RL problems, most recent works either use different formulations ... or simply focus on one of the primal (Sun et al., 2024) and the dual problem (Wang et al., 2022; Bossens, 2023), such that an end-to-end guarantee is still absent."
  - Sec. 3.1: "Constrained RL can be viewed as a constrained optimization problem that has been proven to have strong duality generally by Paternain et al. (2019). However, it is currently not known whether DRC-RL maintains strong duality."
  - Proposition 3.1: "When substituting Π with its convex hull Conv(Π) in the DRC-RL problem (3), strong duality holds if Slater's condition holds." Conv(Π) is the set of mixtures over deterministic policies where one deterministic policy is drawn at the start of each episode, and the robust value of a mixture is defined as the mixture of the components' robust values. Strong duality therefore holds by construction for this enlarged, episode-level randomized class, not for stationary stochastic policies.
  - Efficient algorithm only for R-contamination sets with a fail-state assumption (Sec. 4). Negative result (Theorem 5.4, Corollary 5.5): "There is no consistency operator T^π that enables greedy policy while retaining as a γ-contraction", i.e. value/policy-iteration style best responses do not exist for general uncertainty sets.

- Wang, Miao & Zou (2022), arXiv:2209.06866v1, Sec. 3: "Unlike non-robust CMDP, strong duality for robust constrained RL may not hold." Lemma 1: "There exists a robust MDP, such that the set of robust visitation distributions is non-convex." They then work on the dual problem only and prove convergence to a stationary point.
- Sun et al. (2024), arXiv:2405.01327v2, Sec. 2: "However, the strong duality may not hold when there is model mismatch."
- Ma, Chen, Zhou & Huang (2025), TMLR, arXiv:2508.17448v2: Theorem 3.1: "There exists a constrained robust MDP such that its duality gap is strictly positive." Two states, two actions, one uncertain transition probability p ∈ [p_low, p_high], worst case p_low for the objective and p_high for the constraint. They state that Zhang et al. (2024) obtain duality only because they change the policy space.
  - Caution (my own numerical check, run in Python on the formulas of their Sec. 3.2): the numeric instance printed in the paper (p = γ = 0.5, p_high = 0.75, p_low = 0.25, ρ = 1, "D = 21/22") is infeasible, because the largest attainable robust constraint value is 2/9 < 1 (the optimal π_1 from their formula would be 8). With a feasible threshold the same construction does give a strictly positive gap: for ρ = 0.1, primal 1.727 versus dual 1.755 (gap 0.028); for ρ = 0.05, 0.15, 0.2 the gaps are 0.020, 0.024, 0.009; with p_low = p_high the gap is 0. So the qualitative theorem stands in my check, the printed number should not be quoted.

### 10. Calvo-Fullana et al., problems no fixed weighting can solve: TRUE, with a precise meaning
- Source: arXiv:2102.11941v2 (21 Sep 2023, the version accepted by IEEE TAC), Abstract, Sec. I and Sec. III.
- Abstract: "we show a simple example in which the desired optimal policy cannot be induced by any weighted linear combination of rewards. Hence, there exist constrained reinforcement learning problems for which neither regularized nor classical primal-dual methods yield optimal policies."
- Remark 1: "The constrained MDP in (P-CRL) and the regularized MDP in (R-CRL) are not equivalent representations of the same problem. There exist constrained MDPs for which there is no unconstrained MDP with regularizer λ, such that Π* ≡ Π(λ)."
- Example 1 (monitoring problem): three states R0, R1, R2, the agent must spend at least 1/3 of its time in R1 and in R2 and otherwise maximize time in R0. For λ_1 or λ_2 ≠ 1 the weighted-reward optimum violates a constraint; for λ_1 = λ_2 = 1 every policy is optimal for the weighted reward, so the weighting does not identify the constrained optimum.
- Precise meaning: there is no duality gap here (their Theorem 2 restates P* = D*); Proposition 1 gives Π* ⊆ Π(λ*). The failure is that the set of maximizers of the λ*-weighted reward also contains infeasible policies, so "recovery of optimal primal variables from optimal dual variables is not always possible despite absence of duality gap". The optimal policy is stochastic, while an unconstrained MDP always has a deterministic optimum.
- Setting: long-run average rewards (Eq. 1), compact state and action spaces. Their remedy: feed the multiplier to the policy (state augmentation) and keep running dual ascent at execution time; Theorem 1 gives almost-sure feasibility and near-optimality of the generated trajectories, not convergence to one optimal policy.

### 11. Bohez et al. (2019): TRUE on both points
- Source: arXiv:1902.04623v1, Sec. I and III.
- State-dependent multiplier learned by a network: "By making the cost multipliers state-dependent, and adapting them alongside the policy, we can not only impose constraints on expected reward or cost, but also on their instantaneous values." Contribution (i): "state-dependent Lagrangian multipliers for large and continuous state spaces can be implemented with a neural network that generalizes across states". Sec. III-C: "In practice, we train a single critic model that outputs λ(s) as well as Q_c(s, a) and Q_r(s, a)." So the multiplier is an extra output head of the critic network, not a separate network.
- Policy conditioned on a target (Sec. III-D, Eq. 6): "we can condition the policy, value function and Lagrangian multipliers on the desired target value and, effectively, learn a bound-conditioned policy ... Here z is a goal variable, the desired lower bound for the reward, that is observed by the policy and critic". The multiplier is λ(s, z), i.e. it also depends on the target. In the Minitaur experiment target speeds are sampled uniformly in [0, 0.5] m/s and "These agents are given the target speed as observations."
- Note the direction: they minimize a cost (power, control effort) subject to a lower bound on reward value, per state: "∀s ∼ π : E_{a∼π}[Q_r(s, a)] ≥ V̄_r" (Eq. 4). Algorithm: MPO with Retrace critics. The Minitaur task uses domain randomization and random pushes; the policy has an LSTM and does not observe the randomized parameters.
- Finding: with a single global λ the reward oscillates around the bound; λ(s) tracks the target velocity more closely with slightly lower penalty (Fig. 4). Outside the training range of targets "Performance degrades quite rapidly, with the constraint no longer satisfied".

### 12. Tomilin et al. (2026), CRAX
- Source: arXiv:2606.20376v4 (29 Sep 2026), Abstract, Sec. 1, 4, 5.3.
- What it is: "CRAX (Constrained RL Accelerated with JAX)", a hardware-accelerated safe RL benchmark with "eight tasks spanning three difficulty levels and multiple agent morphologies" (eight agent morphologies; vector, egocentric-pixel and allocentric-pixel observations), plus JAX re-implementations of seven safe RL algorithms (PPOCost, PPO-Lag, PPO-PID, PPO-Sauté, P3O, FOCOPS, CRPO; unconstrained PPO as reference; SAC and SAC-Lag in an appendix).
- Backend: "Built on top of the MuJoCo XLA (MJX) physics engine"; "the entire training loop runs on the GPU through JAX". Design "inspired by BRAX (Freeman et al., 2021) and Safety Gymnasium". It is MJX, not the Brax physics pipelines.
- Speed-up: abstract: "up to 200x faster training over comparable CPU-based safety benchmarks". Sec. 5.3 measurement: Safety-Gymnasium "saturates at 3K-20K SPS"; "CRAX keeps scaling to thousands of environments and peaks at roughly 340K SPS on Humanoid Velocity and around 1M SPS on the other two tasks, which is 25 to 180 times the peak of SG"; conclusion: "two orders of magnitude higher throughput than Safety-Gymnasium". Hardware: 72-core AMD EPYC 7F72 and one NVIDIA H100. "On a single H100 GPU, CRAX completes this in 2 weeks. The equivalent run on Safety-Gymnasium would take close to a year."
- So the thesis can say "up to 200x faster training" (abstract) or "25 to 180 times the peak throughput of Safety-Gymnasium" (measured). The two numbers are from the same paper and are not identical.
- Other: cost threshold d = 25, 500M steps, 10 seeds; no method dominates (P3O and FOCOPS strongest, PPO-Lag safest); learning from pixels is largely unsolved. Limitations: MJX lacks some MuJoCo collision types; only expected cumulative cost constraints.

### Summary of the claims check
| # | Claim | Verdict |
|---|---|---|
| 1 | Paternain 2019, zero duality gap over all stochastic policies under Slater | TRUE (compact continuous spaces, discounted, bounded rewards; for policies, not parameterizations) |
| 2 | Altman 1999, occupancy polytope and at most K randomizations | TRUE (Theorems 3.2 and 3.8, finite MDPs) |
| 3 | Koprulu 2025, context observed, averaged constraint, threshold zero | TRUE on all three |
| 4 | Zeng 2024, shared kernel, per-task constraint, task not observed, duality and rates | TRUE on all four (duality invoked from Altman, not proved) |
| 5 | Yao 2023, threshold-conditioned policy that generalizes to unseen thresholds | TRUE |
| 6 | Queeney and Benosman 2023, 51% | TRUE (share of policy and test-environment pairs that satisfy the constraint) |
| 7 | Tetteh and Fleming 2026, 41 versus 397 | TRUE (40.9 and 397.2; one seed; not monotone in the hazard count) |
| 8 | Han and Feng 2026, budget 10 and cost about 36 | TRUE only for the domain-randomization baseline (35.92); the nominal baseline costs 29.62 |
| 9 | Kitamura 2025 and Zhang 2024 on strong duality | Neither says duality fails; both say it is unknown or hard. Kitamura's main result is withdrawn by erratum. The failure is proved in ma2025 and argued in wang2022 |
| 10 | Calvo-Fullana, no fixed weighting solves some problems | TRUE in the sense that no multiplier induces the optimal policy; there is no duality gap |
| 11 | Bohez 2019, state-dependent multiplier network, target-conditioned policy | TRUE on both |
| 12 | CRAX, backend and speed-up | MJX (JAX); "up to 200x" in the abstract, 25-180 times peak throughput measured |

## UNVERIFIED - do not cite

No paper from the three lists failed verification; all 61 are in refs_B1.bib. The following specific items could not be confirmed and should not appear in the thesis in the form given:

1. arXiv:1910.01708 as an identifier of Ray, Achiam and Amodei (2019). That number is "Benchmarking Batch Deep Reinforcement Learning Algorithms" by Fujimoto, Conti, Ghavamzadeh and Pineau (arXiv record checked). The Safety Gym report has no arXiv number; cite it as an OpenAI technical report.
2. wang2022 as an ICLR 2023 paper. An ICLR 2023 submission with this title and these authors exists on OpenReview (forum KzfhxLoh6s0, seen through a secondary index), but the decision could not be read because OpenReview answered with a browser check. The authors' own ICML 2024 paper (sun2024) cites it as an arXiv preprint. Cite as arXiv.
3. The duality gap value "21/22" printed in ma2025. In my recomputation the stated instance (ρ = 1) is infeasible. The theorem holds in my check for feasible thresholds; the number should not be quoted.
4. The main result of kitamura2025 (Corollary 1, an algorithm guaranteed to find a near-optimal policy of a robust constrained MDP). Withdrawn by the authors' erratum in arXiv v5.
5. Content of borkar2005, todorov2012, ray2019, sutton2018, puterman1994 and boyd2004 beyond the bibliographic record: these were not read in this pass. Their entries are verified; statements attributed to them are not.
6. Whether zhang2022 (semi-infinite constraints) covers constraints indexed by varying dynamics, and the policy class in khan2023: not checked.
7. Leads that turned up in the searches and were neither verified nor read, so they are not in the bib. Titles marked with * are recalled from memory or copied from a search listing and may be inexact:
   - "Efficient Policy Optimization in Robust Constrained MDPs with Iteration Complexity Guarantees" (arXiv:2505.19238; a secondary index lists it as NeurIPS 2025). Note that kitamura2026 proves hardness results for this problem class, so its guarantees need a careful read.
   - "Primal-Only Actor Critic Algorithm for Robust Constrained Average Cost MDPs" (arXiv:2511.05758).
   - "On the Hardness of Constrained Cooperative Multi-Agent Reinforcement Learning" (a secondary index lists it as ICLR 2024; its abstract says strong duality has not been proved for that setting).
   - "Safe Meta-Reinforcement Learning via Information Space Reachability" (arXiv:2609.15915).
   - "Adaptive Shielding for Safe Reinforcement Learning under Hidden-Parameter Dynamics Shifts" (arXiv:2506.11033).
   - The three works that as2025 cites for the incompleteness of stationary policies under domain randomization: Dolgov and Durfee (2005), Kwon et al. (2021), Chen et al. (2022). Their titles were not looked up.
   - * Müller and Montúfar, "The Geometry of Memoryless Stochastic Policy Optimization in Infinite-Horizon POMDPs" (ICLR 2022), a possible source for the non-convexity of the occupancy set of memoryless policies. Not looked up.

## Corrections

Changes to entries of the existing references.bib (keys unchanged):
1. spoor2025: the title was changed on arXiv. The old entry had the v1 title "An Empirical Study of Lagrangian Methods in Safe Reinforcement Learning"; the current arXiv title (v2, 23 Mar 2026) is "Towards a Practical Understanding of Lagrangian Methods in Safe Reinforcement Learning". A NeurIPS 2026 workshop poster has a third title ("... On-Policy Lagrangian Safe Reinforcement Learning"); a workshop is not an archival venue, so the entry stays an arXiv preprint of 2025.
2. zhang2026alam: the author field held surnames only ("Zhang and Yang and Lyu and Li and Zhang"). Full names from arXiv: Jiaming Zhang, Yujie Yang, Yao Lyu, Shengbo Eben Li, Liping Zhang.
3. ma2021fac: "and others" replaced by the full list (Haitong Ma, Yang Guan, Shengbo Eben Li, Xiangteng Zhang, Sifa Zheng, Jianyu Chen).
4. ji2023: booktitle shortened to "NeurIPS Datasets and Benchmarks Track" (change to "NeurIPS" if the track should not show). The NeurIPS site prints the title without hyphen ("Safety Gymnasium: ...") and the ninth author as "Josef Dai"; the paper on arXiv prints "Safety-Gymnasium" and "Juntao Dai". The entry follows the paper.
5. stooke2020, yu2022, yao2023, sun2024, koprulu2025: booktitle shortened to the venue acronym; url fields removed. ray2019, tomilin2026crax: url removed. No change of content.
6. yu2022: PMLR prints the third author as "Shengbo Li"; the entry keeps "Shengbo Eben Li" as on the paper.
7. altman1999, hallak2015, bohez2019, russel2020, mankowitz2020, wang2022, zeng2024: confirmed as they were. No published version was found for the six arXiv entries.

Differences from the lists in the task:
8. "Lee et al. 2023, Evaluation of Constrained Reinforcement Learning Algorithms for Legged Locomotion": published at IROS 2024 under a new title, "Exploring Constrained Reinforcement Learning Algorithms for Quadrupedal Locomotion" (same six authors, same abstract). Key lee2024.
9. "Moeini et al. 2025": published at ICML 2026. Key moeini2026.
10. "Uslu et al. 2025": published in IEEE Transactions on Signal Processing, vol. 74, 2026. Key uslu2026.
11. "Han & Feng 2026 (arXiv 2605.27659?)": the arXiv number is right; the paper is in ICML 2026 (PMLR 306). Key han2026.
12. "Tetteh & Fleming 2026 (arXiv 2610.09508?)": the arXiv number is right; the full title is "Safe on Average, Unsafe in the Tail: When Is the Episodic-Cost Tail Controllable?"; preprint only.
13. "Gu et al., ... Methods, Theories and Applications (TPAMI 2024)": the TPAMI title is "A Review of Safe Reinforcement Learning: Methods, Theories, and Applications"; the arXiv title has "Theory" in the singular.
14. "Chow et al. (JMLR)": JMLR 18(167):1-51 is dated 2018, although the paper is often cited as 2017. Key chow2018.
15. "Calvo-Fullana et al.": IEEE TAC 69(7), 2024 (arXiv 2021). Key calvofullana2024. The IEEE title capitalizes "With".
16. "Paternain et al., Safe Policies ... (IEEE TAC)": IEEE TAC 68(3), 2023 (arXiv 2019). Key paternain2023.
17. "Zhang et al., Semi-Infinitely Constrained Markov Decision Processes (NeurIPS 2022)": the proceedings print "Semi-infinitely". The arXiv paper 2305.00254 with the longer title "... and Efficient Reinforcement Learning" is a different, longer version.
18. "Kim et al. 2024, Not Only Rewards But Also Constraints": IEEE T-RO prints "but" in lower case.
19. "Freeman et al. 2021, Brax": full title "Brax - A Differentiable Physics Engine for Large Scale Rigid Body Simulation"; NeurIPS Datasets and Benchmarks track 2021.
20. "Khattar et al. 2023": ICLR 2023 confirmed; the arXiv posting dates from May 2024.
21. "Schulman et al. 2016 (ICLR)": ICLR 2016 conference track confirmed; the arXiv preprint is from 2015.
22. "Kitamura et al. (ICLR 2025)": venue confirmed, but the authors have withdrawn the main result by erratum (claim 9).
23. "Zhang et al. 2024 (RLC/RLJ)": Reinforcement Learning Journal, vol. 4, 2024; entered as an article with journal "RLJ".
24. "Ji et al. 2024, OmniSafe (JMLR)": JMLR 25(285); the author order differs from the Safety-Gymnasium paper.
25. Confirmed as given: Tessler 2019 (ICLR), As 2025 (NeurIPS 2025), Chane-Sane 2024 (IROS), Guan 2024 (AAMAS), Liu 2023 (ICML), Narasimhan 2020 (NeurIPS), Queeney and Benosman 2023 (NeurIPS), Usmanova 2024 (JMLR), Xu 2022 (arXiv only), Xu and Zhu 2025 (NeurIPS 2025), Sutton and Barto 2018, Puterman 1994, García and Fernández 2015, Brunke 2022, Achiam 2017, Schulman 2017 (arXiv only), Paternain 2019, Ding 2020, Borkar 2005, Todorov 2012, Isom 2008, Kim 2011, Jamgochian 2023 (ICAPS), Ho 2024 (UAI), Gangapurwala 2020 (IEEE RA-L), He 2024 (RSS).

Points that are not errors but can cause one:
26. Two different algorithms are called RCPO: Reward Constrained Policy Optimization (tessler2019) and Robust Constrained Policy Optimization (sun2024).
27. ding2020 is entered with the author spellings of the NeurIPS page ("Basar", "Jovanovic"); schulman2016 with "Michael Jordan" as on arXiv and the ICLR list; borkar2005 with initials as in the journal record. Adjust by hand if the thesis style wants full names or diacritics.
28. Entries of references.bib that were not in the task lists (portelas2020, narvekar2020, jiang2021plr, salvato2021, romac2021, kirk2023survey, agarwal2021, patterson2024, eimer2023, andrychowicz2021) were not checked and are not in refs_B1.bib.
