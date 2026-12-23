# Notes on the sources, part 2 (the entries are now in references.bib)

63 entries: 57 from PART 1 (10 existing keys kept, 47 new) and 6 PART 2 additions.
Every entry was compared (title, authors, year, venue) with the source named under "Verified against".
For all DOI-registered entries Crossref lists no retraction, correction or expression-of-concern notice.

**Read** says how much of the paper was in front of me: *full text* (the pages named), *abstract*, or *record only* (bibliographic record; content not read). Statements in a block marked *abstract* or *record only* must not be sharpened into specific numbers or theorems without opening the paper.

Year convention: the year is that of the published volume. Two CoRL 2019 papers (`mehta2020`, `portelas2020teacher`) are in PMLR vol. 100, dated 2020.

---

## A. Entries that already existed in references.bib

### portelas2020
- Portelas, Colas, Weng, Hofmann, Oudeyer. *Automatic Curriculum Learning For Deep RL: A Short Survey.* IJCAI 2020.
- Verified against: https://doi.org/10.24963/ijcai.2020/671 ; https://arxiv.org/abs/2003.04664
- Read: abstract.
- Short survey of automatic curriculum learning (ACL): methods that shape the learning trajectory by presenting tasks adapted to the agent's current capacities. It lists what ACL has been used for (sample efficiency, asymptotic performance, exploration, generalization, sparse rewards). Use it as the general definition of an automatic curriculum and for the taxonomy in which level-replay and self-paced teachers sit.

### narvekar2020
- Narvekar, Peng, Leonetti, Sinapov, Taylor, Stone. *Curriculum Learning for Reinforcement Learning Domains: A Framework and Survey.* JMLR 21(181), 2020.
- Verified against: https://jmlr.org/papers/v21/20-212.html ; https://arxiv.org/abs/2003.04960
- Read: abstract.
- Gives a framework for curriculum learning in RL (sequencing tasks or samples so that a problem too hard to learn from scratch becomes learnable) and classifies existing methods by assumptions, capabilities and goals. It ties curricula to transfer between a source and a harder target task. Definitional reference for task sequencing.

### jiang2021plr
- Jiang, Grefenstette, Rocktäschel. *Prioritized Level Replay.* ICML 2021 (PMLR 139).
- Verified against: https://proceedings.mlr.press/v139/jiang21b.html ; https://arxiv.org/abs/2010.03934
- Read: full text (main text, App. A, Table 3).
- PLR draws the next training level from a replay distribution that mixes a score-based term (rank-prioritised, default score L1 value loss = GAE magnitude) with a staleness term. On Procgen (200 training levels, 25M steps, 10 runs per game) it improves test return and reduces the generalization gap relative to uniform sampling; the other scoring functions help inconsistently across games. The replay probability is not a fixed constant here: it is annealed with the fraction of training levels already seen (see Claims check 4).

### salvato2021
- Salvato, Fenu, Medvet, Pellegrino. *Crossing the Reality Gap: A Survey on Sim-to-Real Transferability of Robot Controllers in Reinforcement Learning.* IEEE Access 9, 2021.
- Verified against: https://doi.org/10.1109/ACCESS.2021.3126658
- Read: record only (the IEEE page did not return the abstract).
- Survey of sim-to-real transfer of RL robot controllers, as its title says. Cite only as a general pointer to that literature until someone has read it.

### romac2021
- Romac, Portelas, Hofmann, Oudeyer. *TeachMyAgent: a Benchmark for Automatic Curriculum Learning in Deep RL.* ICML 2021 (PMLR 139).
- Verified against: https://proceedings.mlr.press/v139/romac21a.html ; https://arxiv.org/abs/2103.09815
- Read: abstract.
- Benchmark for ACL teacher algorithms built on procedurally generated Box2D bipedal-walker variants (unit tests per challenge) and a Parkour environment. In its comparison some ACL methods that use no expert knowledge are competitive, and Parkour remains unsolved. Precedent for comparing curricula over continuous context parameters under one protocol.

### kirk2023survey
- Kirk, Zhang, Grefenstette, Rocktäschel. *A Survey of Zero-shot Generalisation in Deep Reinforcement Learning.* JAIR 76:201–264, 2023.
- Verified against: https://doi.org/10.1613/jair.1.14174 ; https://arxiv.org/abs/2111.09794 (v6 = JAIR version)
- Read: full text of pp. 201–203 and 216–225 (Sections 1, 4.1–4.3).
- Formalises zero-shot generalisation with contextual MDPs and defines an evaluation protocol as a pair of training and testing context sets. Section 4.2 defines interpolation, combinatorial interpolation and extrapolation through the convex training context set and its convex hull (Claims check 1). It argues that purely procedurally generated benchmarks only allow varying the number of training contexts, and it expects standard RL not to extrapolate without extra assumptions.

### agarwal2021
- Agarwal, Schwarzer, Castro, Courville, Bellemare. *Deep Reinforcement Learning at the Edge of the Statistical Precipice.* NeurIPS 2021.
- Verified against: https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html ; https://arxiv.org/abs/2108.13264
- Read: full text of pp. 1–8, App. A.3 and A.5.
- Shows on Atari 100k that point estimates from a handful of runs lead to wrong conclusions and recommends interval estimates with stratified bootstrap confidence intervals, performance profiles and the interquartile mean (plus optimality gap and probability of improvement). The IQM is the mean of the middle 50% of the pooled run-by-task scores (Claims check 2). Its coverage results concern aggregates over many tasks; for a single task the paper says bootstrap intervals need 20–30 runs.

### patterson2024
- Patterson, Neumann, White, White. *Empirical Design in Reinforcement Learning.* JMLR 25(318):1–63, 2024.
- Verified against: https://jmlr.org/papers/v25/23-0183.html ; https://arxiv.org/abs/2304.01315 (v2 = JMLR version)
- Read: full text of pp. 1–3, 17, 21–25, 33, 42–43, 50.
- A guide to running RL experiments: performance measures, variability across runs, hypothesis tests, hyperparameter handling (maximisation bias, two-stage tuning and a bootstrapped variant), fair comparison of algorithms and a list of common errors (3–5 runs, untuned baselines, discarding runs, HARKing). See Claims check 3 for the three practices the thesis may attribute to it.

### eimer2023
- Eimer, Lindauer, Raileanu. *Hyperparameters in Reinforcement Learning and How To Tune Them.* ICML 2023 (PMLR 202).
- Verified against: https://proceedings.mlr.press/v202/eimer23a.html ; https://arxiv.org/abs/2306.01324
- Read: abstract.
- Shows that hyperparameter choices strongly affect final performance and sample efficiency and that the hyperparameter landscape depends on the tuning seed, which can lead to overfitting to seeds. It proposes AutoML practices, naming "the separation of tuning and testing seeds" and principled hyperparameter optimisation over a broad search space, and reports that HPO tools often beat hand tuning at lower compute. This is the direct source for using different seeds for tuning and for evaluation.

### andrychowicz2021
- Andrychowicz, Raichuk, Stańczyk, Orsini, Girgin, Marinier, Hussenot, Geist, Pietquin, Michalski, Gelly, Bachem. *What Matters for On-Policy Deep Actor-Critic Methods? A Large-Scale Study.* ICLR 2021.
- Verified against: https://iclr.cc/virtual/2021/poster/2527 (links OpenReview forum nIAxjsniDzg) ; https://arxiv.org/abs/2006.05990
- Read: abstract (arXiv version).
- Implements more than 50 design choices of on-policy RL in one framework, trains over 250,000 agents on five continuous-control environments and gives practical recommendations. Use it to justify PPO implementation defaults. The arXiv version has another title ("What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study"); the ICLR site prints the seventh author as "Léonard Hussenot-Desenonges", the arXiv byline as "Léonard Hussenot".

---

## B. Sim-to-real and domain randomization

### tobin2017
- Tobin, Fong, Ray, Schneider, Zaremba, Abbeel. *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World.* IROS 2017.
- Verified against: https://doi.org/10.1109/IROS.2017.8202133 ; https://arxiv.org/abs/1703.06907
- Read: abstract.
- Introduces domain randomization for perception: rendering is randomised in simulation until the real world looks like one more variation. An object detector trained only on simulated images reaches 1.5 cm accuracy and is used for grasping in clutter. It randomises visual appearance, not dynamics.

### peng2018
- Peng, Andrychowicz, Zaremba, Abbeel. *Sim-to-Real Transfer of Robotic Control with Dynamics Randomization.* ICRA 2018.
- Verified against: https://doi.org/10.1109/ICRA.2018.8460528 ; https://arxiv.org/abs/1710.06537
- Read: abstract.
- Randomises the simulator's dynamics during training and obtains policies that adapt to dynamics that differ strongly from those seen in training; a pushing policy transfers to a real arm without real-world training and tolerates calibration error. The standard reference for a policy trained over randomised dynamics without being told the parameters.

### openai2020
- OpenAI: Andrychowicz, Baker, Chociej, Józefowicz, McGrew, Pachocki, Petron, Plappert, Powell, Ray, Schneider, Sidor, Tobin, Welinder, Weng, Zaremba. *Learning Dexterous In-Hand Manipulation.* IJRR 39(1), 2020.
- Verified against: https://doi.org/10.1177/0278364919887447 (online 2019, issue January 2020) ; https://arxiv.org/abs/1808.00177
- Read: abstract (arXiv version).
- Trains in-hand object reorientation for a Shadow Dexterous Hand entirely in simulation with many physical properties randomised (friction, object appearance) and transfers the policy to the physical hand. The arXiv record asks to be cited as "OpenAI et al."; the entry therefore has `{OpenAI}` as first author.

### openai2019
- OpenAI, Akkaya, Andrychowicz, Chociej, Litwin, McGrew, Petron, Paino, Plappert, Powell, Ribas, Schneider, Tezak, Tworek, Welinder, Weng, Yuan, Zaremba, Zhang. *Solving Rubik's Cube with a Robot Hand.* arXiv:1910.07113, 2019.
- Verified against: https://arxiv.org/abs/1910.07113 (no published version found)
- Read: abstract.
- Introduces automatic domain randomization (ADR), which generates a distribution over randomised environments of ever-increasing difficulty, i.e. a curriculum over the randomisation ranges. Memory-augmented policies trained with ADR show signs of meta-learning at test time.

### zhao2020
- Zhao, Peña Queralta, Westerlund. *Sim-to-Real Transfer in Deep Reinforcement Learning for Robotics: a Survey.* IEEE SSCI 2020.
- Verified against: https://doi.org/10.1109/SSCI47803.2020.9308468 ; https://arxiv.org/abs/2009.13303
- Read: abstract.
- Survey of sim-to-real methods for deep RL in robotics: domain randomization, domain adaptation, imitation learning, meta-learning and knowledge distillation, with application scenarios and open challenges. A conference paper (8 pages), not a journal survey.

### muratore2022
- Muratore, Ramos, Turk, Yu, Gienger, Peters. *Robot Learning From Randomized Simulations: A Review.* Frontiers in Robotics and AI 9, 2022.
- Verified against: https://doi.org/10.3389/frobt.2022.799893 ; https://arxiv.org/abs/2111.00956
- Read: abstract.
- Review of sim-to-real research that centres on domain randomization, i.e. learning from randomised simulations to overcome the reality gap. General reference for the DR literature.

### rajeswaran2017
- Rajeswaran, Ghotra, Ravindran, Levine. *EPOpt: Learning Robust Neural Network Policies Using Model Ensembles.* ICLR 2017.
- Verified against: https://arxiv.org/abs/1610.01283 (comment: accepted at ICLR 2017) ; OpenReview forum https://openreview.net/forum?id=SyWvgP5el (record read through an index; the OpenReview page itself showed a browser check)
- Read: abstract.
- Trains on an ensemble of simulated source domains with a form of adversarial training so that the policy is robust over a range of target domains, including unmodelled effects; the source distribution can be adapted with target data by approximate Bayesian methods. A robust, context-free alternative to conditioning on parameters.

### pinto2017
- Pinto, Davidson, Sukthankar, Gupta. *Robust Adversarial Reinforcement Learning.* ICML 2017 (PMLR 70).
- Verified against: https://proceedings.mlr.press/v70/pinto17a.html ; https://arxiv.org/abs/1703.02702
- Read: abstract.
- Treats modelling errors and train/test differences as disturbance forces and trains the agent against a jointly learned adversary in a zero-sum game. On MuJoCo tasks this improves training stability and robustness to changed test conditions such as friction or mass.

### mehta2020
- Mehta, Diaz, Golemo, Pal, Paull. *Active Domain Randomization.* CoRL 2019 (PMLR 100, dated 2020).
- Verified against: https://proceedings.mlr.press/v100/mehta20a.html ; https://arxiv.org/abs/1904.04762
- Read: abstract.
- Reports that uniform sampling of randomisation parameters can give suboptimal, high-variance policies and learns a sampling strategy that seeks the most informative environment variations. Training more often on those instances yields more robust and consistent policies in simulation and on real robots. Evidence that uniform sampling of contexts is not the best training distribution.

### hwangbo2019
- Hwangbo, Lee, Dosovitskiy, Bellicoso, Tsounis, Koltun, Hutter. *Learning agile and dynamic motor skills for legged robots.* Science Robotics 4(26), 2019.
- Verified against: https://doi.org/10.1126/scirobotics.aau5872 ; https://arxiv.org/abs/1901.08652
- Read: abstract.
- Trains a neural-network policy in simulation and transfers it to the ANYmal quadruped, which then follows velocity commands precisely and efficiently, runs faster than before and recovers from falls. Landmark sim-to-real result for legged robots.

---

## C. Policies that receive or infer environment parameters

### yu2017
- Yu, Tan, Liu, Turk. *Preparing for the Unknown: Learning a Universal Policy with Online System Identification.* RSS 2017.
- Verified against: https://doi.org/10.15607/RSS.2017.XIII.048 ; https://arxiv.org/abs/1702.02453
- Read: full text (pp. 1–9).
- The universal policy takes the explicit dynamics parameters μ as an extra input; an online system identification network predicts μ from a three-step history. The authors write that the policy "can only succeed at a task when given accurate model parameters", and that a naively trained identifier made the combined system much worse than the policy with true parameters, which they fix by training the identifier on mismatched roll-outs. With the friction input frozen at 0.9 while the true friction changes along the track (a within-episode change), performance drops; outside the training range the policy with estimated parameters beats the policy given the true ones. Closest prior set-up to the thesis' context-observing policy, wrong-context test and within-episode change (Claims check 7).

### kumar2021
- Kumar, Fu, Pathak, Malik. *RMA: Rapid Motor Adaptation for Legged Robots.* RSS 2021.
- Verified against: https://doi.org/10.15607/RSS.2021.XVII.011 ; https://arxiv.org/abs/2107.04034
- Read: full text of pp. 1–8.
- The base policy is conditioned on an 8-dimensional latent "extrinsics" vector that encodes 17 privileged environment parameters; an adaptation module estimates this latent from the last 50 states and actions. In simulation (Table II) success is 76.2% with the true latent, 73.5% with the estimated one, 62.4% for a domain-randomised policy without latent, 56.5% with explicit parameter estimation and 52.1% for the base policy without adaptation. Environment parameters are re-sampled within episodes (per-step probability 0.004 in training, 0.01 in testing). So a conditioned policy without a usable estimate falls below the unconditioned one (Claims check 7).

### lee2020
- Lee, Hwangbo, Wellhausen, Koltun, Hutter. *Learning quadrupedal locomotion over challenging terrain.* Science Robotics 5(47), 2020.
- Verified against: https://doi.org/10.1126/scirobotics.abc5986 ; https://arxiv.org/abs/2010.11251
- Read: abstract.
- A controller trained by RL in simulation acts on a stream of proprioceptive signals and generalises zero-shot to natural terrain never seen in training (mud, snow, rubble, vegetation). Example of inferring the environment implicitly from history instead of receiving it as context.

### chen2018
- Chen, Murali, Gupta. *Hardware Conditioned Policies for Multi-Robot Transfer Learning.* NeurIPS 2018.
- Verified against: https://papers.neurips.cc/paper_files/paper/2018/hash/b8cfbf77a3d250a4523ba67a65a7d031-Abstract.html ; https://arxiv.org/abs/1811.09864
- Read: abstract.
- Trains one policy conditioned on a vector that represents the robot hardware, either the kinematic structure given explicitly or a learned embedding for tasks where dynamics matter. It reports zero-shot transfer to unseen robots and cheaper fine-tuning than training from scratch. Reference for explicit versus learned context encodings.

### modi2018
- Modi, Jiang, Singh, Tewari. *Markov Decision Processes with Continuous Side Information.* ALT 2018 (PMLR 83).
- Verified against: https://proceedings.mlr.press/v83/modi18a.html ; https://arxiv.org/abs/1711.05726
- Read: abstract.
- Studies episodic contextual MDPs in which the agent observes side information at the start of each episode that determines the dynamics. It gives PAC bounds under a smoothness assumption (with an exponential dependence on the context dimension in the lower bound) and a KWIK-based algorithm for a linear setting. Theory for the observed-context setting.

### benjamins2023
- Benjamins, Eimer, Schubert, Mohan, Döhler, Biedenkapp, Rosenhahn, Hutter, Lindauer. *Contextualize Me – The Case for Context in Reinforcement Learning.* TMLR, 2023.
- Verified against: https://arxiv.org/abs/2202.04500 (v2 carries the header "Published in Transactions on Machine Learning Research (06/2023)") ; OpenReview forum https://openreview.net/forum?id=Y42xVBQusn (record read through an index)
- Read: full text of pp. 1, 7, 11–13, 22–29, 33.
- Introduces the CARL benchmark and proves that an optimal policy for a contextual MDP is only guaranteed to exist if it is conditioned on the context. The experiments compare hidden context with context concatenated to the observation: concatenation helps on most environments (Walker), makes no difference on Pendulum and is worse when pole length and gravity vary together; neither agent interpolates combinatorially or extrapolates reliably. Hyperparameter search was harder with visible context (App. F). See Claims check 8.

### beukman2023
- Beukman, Jarvis, Klein, James, Rosman. *Dynamics Generalisation in Reinforcement Learning via Adaptive Context-Aware Policies.* NeurIPS 2023.
- Verified against: https://proceedings.neurips.cc/paper_files/paper/2023/hash/7e7b768198d24d883d69704eee57efb0-Abstract.html ; https://arxiv.org/abs/2310.16686
- Read: full text of pp. 1, 7–10, 30–34.
- Compares ways of feeding context to a policy (concatenation, cGate, FLAP, and their hypernetwork "Decision Adapter") with a context-unaware policy. With irrelevant distractor dimensions whose values change between training and testing, concatenation and cGate lose much of their performance. With Gaussian noise added to the context at evaluation (App. G.1), both context-aware models tested there (concatenation and Adapter) generalise worse as the noise grows, concatenation more so, while the unaware model is unaffected; the Adapter stays ahead of the unaware model until about σ = 0.5 of the normalised context. This is the most direct published evidence for the thesis' wrong-context experiment.

### doshivelez2016
- Doshi-Velez, Konidaris. *Hidden Parameter Markov Decision Processes: A Semiparametric Regression Approach for Discovering Latent Task Parametrizations.* IJCAI 2016.
- Verified against: https://www.ijcai.org/Abstract/16/206 (pp. 1432–1439) ; https://arxiv.org/abs/1308.3513
- Read: abstract (arXiv version).
- Defines the HiP-MDP, a family of related dynamical systems parametrised by a low-dimensional set of latent factors, and learns its structure by semiparametric regression so that the dynamics of a new instance are identified quickly. Formal model for context that exists but is not observed.

---

## D. Generalization

### packer2018
- Packer, Gao, Kos, Krähenbühl, Koltun, Song. *Assessing Generalization in Deep Reinforcement Learning.* arXiv:1810.12282, 2018.
- Verified against: https://arxiv.org/abs/1810.12282 (no published version found)
- Read: abstract.
- Proposes a benchmark and protocol that cover in-distribution and out-of-distribution generalization and evaluates algorithms designed for generalization. Its key finding is that "vanilla" deep RL algorithms generalise better than the specialised schemes. Early protocol of the kind the thesis uses.

### cobbe2020
- Cobbe, Hesse, Hilton, Schulman. *Leveraging Procedural Generation to Benchmark Reinforcement Learning.* ICML 2020 (PMLR 119).
- Verified against: https://proceedings.mlr.press/v119/cobbe20a.html ; https://arxiv.org/abs/1912.01588
- Read: abstract.
- Introduces Procgen, 16 procedurally generated environments for measuring sample efficiency and generalization, and shows that diverse environment distributions are needed to train and evaluate agents. It is the benchmark on which the PLR defaults were tuned.

### zhang2018
- Zhang, Vinyals, Munos, Bengio. *A Study on Overfitting in Deep Reinforcement Learning.* arXiv:1804.06893, 2018.
- Verified against: https://arxiv.org/abs/1804.06893 (no published version found)
- Read: abstract.
- Shows that standard RL agents overfit in several ways and that techniques that add stochasticity do not reliably prevent or reveal it. Agents with the same optimal training reward can differ drastically in test performance. Motivation for held-out evaluation.

### ghosh2021
- Ghosh, Rahme, Kumar, Zhang, Adams, Levine. *Why Generalization in RL is Difficult: Epistemic POMDPs and Implicit Partial Observability.* NeurIPS 2021.
- Verified against: NeurIPS proceedings listing (title, authors, 2021) https://proceedings.neurips.cc/paper_files/paper/2021/hash/d5ff135377d39f1de7372c95c74dd962-Abstract.html ; https://arxiv.org/abs/2107.06277
- Read: full text of pp. 1–3, 5–7, 9, 17.
- Argues that learning from a limited set of training contexts leaves the agent uncertain about the test MDP, and that acting under this uncertainty is a POMDP (the "epistemic POMDP") even when every single MDP is fully observed. Bayes-optimal test behaviour is then in general non-Markovian, and stochastic among Markovian policies. Their ensemble method LEEP improves test returns on Procgen. See Claims check 9.

---

## E. Memoryless policies under partial observability

### singh1994
- Singh, Jaakkola, Jordan. *Learning Without State-Estimation in Partially Observable Markovian Decision Processes.* ICML 1994 (Machine Learning Proceedings 1994, pp. 284–292).
- Verified against: https://doi.org/10.1016/B978-1-55860-335-6.50042-8 ; author's copy https://web.eecs.umich.edu/~baveja/Papers/ML94.pdf
- Read: full text (author's copy).
- States and proves by small examples that in a POMDP the best memoryless stochastic policy can be arbitrarily better than the best memoryless deterministic one, and arbitrarily worse than the optimal policy of the underlying MDP (Claims check 6). It also shows that no memoryless policy need maximise the value of all observations at once, and argues for the average-reward criterion. Theoretical basis for comparing a context-hidden policy with a context-observing one.

### littman1994
- Littman. *Memoryless Policies: Theoretical Limitations and Practical Results.* From Animals to Animats 3 (SAB 1994), pp. 238–246.
- Verified against: https://doi.org/10.7551/mitpress/3117.003.0041
- Read: record only.
- Müller and Montúfar (2022) cite it among the works on theory and optimisation of memoryless policies. No specific result should be attributed to it before it has been read. `booktitle = {SAB}` follows the short-name rule; the proceedings title is "From Animals to Animats 3".

### muller2022
- Müller, Montúfar. *The Geometry of Memoryless Stochastic Policy Optimization in Infinite-Horizon POMDPs.* ICLR 2022.
- Verified against: https://iclr.cc/virtual/2022/poster/7080 ; https://arxiv.org/abs/2110.07409 (v3 = camera-ready)
- Read: full text of pp. 1–9, 15, 22 of v3 and the LaTeX source of an earlier version including the appendix.
- Shows that discounted state-action frequencies and the expected reward are rational functions of the memoryless policy, with degree set by the number of states compatible with an observation. It describes the feasible state-action frequencies as a basic semialgebraic set cut out of the MDP polytope by polynomial inequalities, and uses this to bound the number of critical points. See Claims check 5 for what it does and does not say about convexity.

### montufar2015
- Montúfar, Ghazi-Zahedi, Ay. *Geometry and Determinism of Optimal Stationary Control in Partially Observable Markov Decision Processes.* arXiv:1503.07206, 2015.
- Verified against: https://arxiv.org/abs/1503.07206 (no journal version found; also an MPI MIS preprint)
- Read: abstract.
- Formulates reward optimisation over memoryless stochastic policies as a constrained linear optimisation problem and shows that every POMDP has an optimal memoryless policy of limited stochasticity. Source for a bound on how much randomisation a context-hidden policy needs.

---

## F. Non-stationary dynamics and robust MDPs

### padakandla2020
- Padakandla, K. J., Bhatnagar. *Reinforcement learning algorithm for non-stationary environments.* Applied Intelligence 50(11), 2020.
- Verified against: https://doi.org/10.1007/s10489-020-01758-5 ; https://arxiv.org/abs/1905.03970
- Read: abstract (arXiv version, titled "Reinforcement Learning in Non-Stationary Environments").
- Detects changes in the environment's statistics with a change-point algorithm and couples the detector to an RL algorithm that maximises long-run reward when the model changes over time. Tested on random MDPs, sensor energy management and traffic signal control. Classical detect-and-switch approach to changing dynamics.

### khetarpal2022
- Khetarpal, Riemer, Rish, Precup. *Towards Continual Reinforcement Learning: A Review and Perspectives.* JAIR 75:1401–1476, 2022.
- Verified against: https://doi.org/10.1613/jair.1.13673 ; https://arxiv.org/abs/2012.13490
- Read: abstract.
- Review of continual (lifelong, non-stationary) RL with a taxonomy of formulations by the scope and the driver of non-stationarity, a taxonomy of approaches, and a discussion of evaluation. Vocabulary for separating changes within an episode from changes across episodes.

### xie2021
- Xie, Harrison, Finn. *Deep Reinforcement Learning amidst Continual Structured Non-Stationarity.* ICML 2021 (PMLR 139).
- Verified against: https://proceedings.mlr.press/v139/xie21c.html ; https://arxiv.org/abs/2006.10701
- Read: abstract (arXiv version, titled "... amidst Lifelong Non-Stationarity").
- Formalises decision processes that change persistently across episodes and derives an off-policy algorithm that learns a latent representation of the environment from current and past experience. It outperforms methods that do not reason about the shift. Non-stationarity handled by an inferred latent context.

### nilim2005
- Nilim, El Ghaoui. *Robust Control of Markov Decision Processes with Uncertain Transition Matrices.* Operations Research 53(5), 2005.
- Verified against: https://doi.org/10.1287/opre.1050.0216
- Read: abstract (Crossref record).
- Notes that optimal MDP policies can be very sensitive to errors in estimated transition probabilities and studies the robust problem for finite MDPs with possibly non-convex uncertainty sets. Perfect duality holds, so a modified dynamic programme solves it at nearly the classical cost. Foundation of the worst-case alternative to context conditioning.

### iyengar2005
- Iyengar. *Robust Dynamic Programming.* Mathematics of Operations Research 30(2), 2005.
- Verified against: https://doi.org/10.1287/moor.1040.0129
- Read: abstract (Crossref record).
- Proposes robust dynamic programming with an uncertainty set of conditional measures for each state-action pair. Under a rectangularity property the finite- and infinite-horizon results carry over, and robust DP is equivalent to a zero-sum stochastic game with perfect information.

---

## G. Curricula

### bengio2009
- Bengio, Louradour, Collobert, Weston. *Curriculum Learning.* ICML 2009.
- Verified against: https://doi.org/10.1145/1553374.1553380
- Read: record only.
- The usual origin citation for curriculum learning in machine learning. Not read here; cite it for the idea only.

### dennis2020
- Dennis, Jaques, Vinitsky, Bayen, Russell, Critch, Levine. *Emergent Complexity and Zero-shot Transfer via Unsupervised Environment Design.* NeurIPS 2020.
- Verified against: https://proceedings.neurips.cc/paper/2020/hash/985e9a46e10005356bbaf194249f6856-Abstract.html ; https://arxiv.org/abs/2012.02096
- Read: abstract.
- Defines unsupervised environment design and the PAIRED algorithm, in which an adversary generates environments that maximise regret between an antagonist and the protagonist. It argues that domain randomization cannot adapt difficulty and that minimax training produces unsolvable environments, and reports a curriculum of increasing complexity and better zero-shot transfer.

### jiang2021replay
- Jiang, Dennis, Parker-Holder, Foerster, Grefenstette, Rocktäschel. *Replay-Guided Adversarial Environment Design.* NeurIPS 2021.
- Verified against: NeurIPS proceedings listing https://proceedings.neurips.cc/paper_files/paper/2021/hash/0e915db6326b6fb6a3c56546980a8c93-Abstract.html ; https://arxiv.org/abs/2110.02439
- Read: full text of pp. 1–3, 5–6, 9, 18, 24–25.
- Casts PLR as environment design (Dual Curriculum Design) and proposes robust PLR, which takes gradient steps only on replayed levels and then has a minimax-regret guarantee at Nash equilibrium. It introduces the regret-based scores "positive value loss" and "MaxMC" and uses a fixed replay rate p (0.5 in Table 4, chosen from {0.5, 0.95}). Cite this paper, not `jiang2021plr`, for a fixed replay probability and for these two scores.

### parkerholder2022
- Parker-Holder, Jiang, Dennis, Samvelyan, Foerster, Grefenstette, Rocktäschel. *Evolving Curricula with Regret-Based Environment Design.* ICML 2022 (PMLR 162).
- Verified against: https://proceedings.mlr.press/v162/parker-holder22a.html ; https://arxiv.org/abs/2203.01302
- Read: abstract.
- ACCEL edits (evolves) levels inside a regret-based curriculum so that levels start simple and grow more complex at the frontier of the agent's ability. It keeps the theoretical guarantees of regret-based methods and reports empirical gains.

### klink2020
- Klink, D'Eramo, Peters, Pajarinen. *Self-Paced Deep Reinforcement Learning.* NeurIPS 2020.
- Verified against: NeurIPS proceedings listing https://proceedings.neurips.cc/paper_files/paper/2020/hash/68a9750337a418a86fe06c1991a1d64c-Abstract.html ; https://arxiv.org/abs/2004.11812
- Read: abstract.
- Interprets curriculum generation as inference: a distribution over tasks (contexts) is moved step by step towards the target distribution at a pace controlled by the agent. The curricula match or beat existing curriculum methods across several environments and algorithms. Parent of the self-paced family to which safety-aware context curricula belong.

### klink2022
- Klink, Yang, D'Eramo, Peters, Pajarinen. *Curriculum Reinforcement Learning via Constrained Optimal Transport.* ICML 2022 (PMLR 162).
- Verified against: https://proceedings.mlr.press/v162/klink22a.html
- Read: abstract.
- Frames curriculum generation as a constrained optimal transport problem between task distributions and reports improvements over existing curriculum methods on benchmarks. "Constrained" refers to the transport problem, not to safety constraints.

### koprulu2023
- Koprulu, Simão, Jansen, Topcu. *Risk-aware Curriculum Generation for Heavy-tailed Task Distributions.* UAI 2023 (PMLR 216).
- Verified against: https://proceedings.mlr.press/v216/koprulu23b.html
- Read: abstract.
- Builds two curricula: a primary one that maximises expected discounted return on the target tasks and an auxiliary one that finds and over-samples rare, risky tasks. It reports higher returns on both frequent and rare tasks than existing methods. The same UAI volume holds another Koprulu paper (koprulu23a, on reward machines); do not mix them up.

### turchetta2020
- Turchetta, Kolobov, Shah, Krause, Agarwal. *Safe Reinforcement Learning via Curriculum Induction.* NeurIPS 2020.
- Verified against: NeurIPS proceedings listing https://proceedings.neurips.cc/paper_files/paper/2020/hash/8df6a65941e4c9da40a4fb899de65c55-Abstract.html ; https://arxiv.org/abs/2006.12136
- Read: abstract.
- A teacher with a library of reset controllers intervenes when the student is about to violate constraints, and learns which intervention to use when so that the student's final reward is maximised. The curriculum is over interventions during training, not over contexts.

### portelas2020teacher
- Portelas, Colas, Hofmann, Oudeyer. *Teacher algorithms for curriculum learning of Deep RL in continuously parameterized environments.* CoRL 2019 (PMLR 100, dated 2020).
- Verified against: https://proceedings.mlr.press/v100/portelas20a.html ; https://arxiv.org/abs/1910.07224
- Read: abstract.
- The teacher samples parameters of procedurally generated environments to maximise the student's absolute learning progress, modelled with Gaussian mixtures (ALP-GMM). It is studied on parameterised BipedalWalker, including spaces with unlearnable regions. Learning-progress curriculum over a continuous context space.

### florensa2018
- Florensa, Held, Geng, Abbeel. *Automatic Goal Generation for Reinforcement Learning Agents.* ICML 2018 (PMLR 80).
- Verified against: https://proceedings.mlr.press/v80/florensa18a.html ; https://arxiv.org/abs/1705.06366
- Read: abstract.
- A generator network, trained adversarially, proposes goals at the appropriate level of difficulty and thereby produces a curriculum; this also solves sparse-reward tasks. Background for difficulty-matched task generation.

### matiisen2020
- Matiisen, Oliver, Cohen, Schulman. *Teacher–Student Curriculum Learning.* IEEE TNNLS 31(9), 2020.
- Verified against: https://doi.org/10.1109/TNNLS.2019.2934906 ; https://arxiv.org/abs/1707.00183
- Read: abstract (arXiv version).
- The teacher chooses subtasks on which the student's learning curve is steepest and also revisits tasks whose performance is falling, to counter forgetting. It matches or beats hand-made curricula on decimal addition and Minecraft navigation.

### rutherford2024
- Rutherford, Beukman, Willi, Lacerda, Hawes, Foerster. *No Regrets: Investigating and Improving Regret Approximations for Curriculum Discovery.* NeurIPS 2024.
- Verified against: NeurIPS proceedings listing https://proceedings.neurips.cc/paper_files/paper/2024/hash/1d0ed12c3fda52f2c241a0cebcf739a6-Abstract-Conference.html ; https://arxiv.org/abs/2408.15099
- Read: abstract.
- Finds that the regret approximations used by environment-design methods correlate with success rate rather than regret, so agents spend much experience on levels they have mastered. Sampling levels by "learnability" outperforms those methods in binary-outcome domains. It also introduces an adversarial, CVaR-like robustness evaluation. A caution for PLR-style score functions.

---

## H. Empirical methodology

### henderson2018
- Henderson, Islam, Bachman, Pineau, Precup, Meger. *Deep Reinforcement Learning That Matters.* AAAI 2018.
- Verified against: https://doi.org/10.1609/aaai.v32i1.11694 ; https://arxiv.org/abs/1709.06560
- Read: abstract.
- Investigates reproducibility in deep RL and shows how non-determinism and method variance make reported results hard to interpret. It gives guidelines for reporting.

### colas2018
- Colas, Sigaud, Oudeyer. *How Many Random Seeds? Statistical Power Analysis in Deep Reinforcement Learning Experiments.* arXiv:1806.08295, 2018.
- Verified against: https://arxiv.org/abs/1806.08295 (no published version found)
- Read: abstract.
- Tutorial that relates the number of random seeds to the probabilities of statistical errors for the t-test and the bootstrap confidence-interval test, with guidelines for choosing the number of seeds and a discussion of violated assumptions.

### jordan2020
- Jordan, Chandak, Cohen, Zhang, Thomas. *Evaluating the Performance of Reinforcement Learning Algorithms.* ICML 2020 (PMLR 119).
- Verified against: https://proceedings.mlr.press/v119/jordan20a.html ; https://arxiv.org/abs/2006.16958
- Read: abstract.
- Argues that inconsistent results stem from flawed evaluation metrics and proposes an evaluation methodology that gives reliable measurements on a single environment and in aggregate. Agarwal et al. (2021, App. A.3) describe it as evaluating complete algorithms including their tuning, with 1,000 to 10,000 runs per task.

### efron1993
- Efron, Tibshirani. *An Introduction to the Bootstrap.* Chapman & Hall, New York, 1993.
- Verified against: https://doi.org/10.1007/978-1-4899-4541-9 (Springer record of the same book, 1993, ISBN 978-0-412-04231-7) ; library record "New York : Chapman & Hall, 1993" https://libcat.library.tamu.edu/Record/in00001174715
- Read: record only.
- Standard textbook on the bootstrap. The CRC Press listing of the same ISBN gives 1994; the Springer record and the library catalogue give 1993.

---

## I. PART 2 additions (six)

### shperberg2024 — search (a)
- Shperberg, Liu, Stone. *Relaxed Exploration Constrained Reinforcement Learning.* AAMAS 2024, pp. 1727–1735.
- Verified against: the published paper with its proceedings footer, https://cs.utexas.edu/~pstone/Papers/bib2html-links/shahaf_shperberg_AAMAS_2024.pdf
- Read: full text (pp. 1–8).
- Defines a setting in which constraints may be relaxed during training but must hold at deployment, and proposes a cost-limit curriculum (CLiC) that lowers the cost limit from the relaxed to the deployment value, with fixed schedules (linear, exponential, cosine) or a teacher that reacts to the student's recent returns and costs. On Safety Gym level 2 with CPO and PPO-Lagrangian (10^7 steps, five seeds) all curricula end with higher return than the base algorithm at similar cost; the CPO variants exceed the limit as plain CPO does, and in a toy grid the fixed schedules can converge to a policy that violates the deployment limit. The authors state that it is, to their knowledge, the first curriculum over cost limits. Contrast for the thesis: the curriculum varies the constraint, not the context, and evaluation is on the training distribution.

### tzannetos2025 — search (a)
- Tzannetos, Kamalaruban, Singla. *Curriculum Design for Trajectory-Constrained Agent: Compressing Chain-of-Thought Tokens in LLMs.* NeurIPS 2025.
- Verified against: NeurIPS proceedings listing https://proceedings.neurips.cc/paper_files/paper/2025/hash/1ca2050ec92b6cb17621599e680e58cd-Abstract-Conference.html ; https://arxiv.org/abs/2511.02690
- Read: abstract.
- Proposes a curriculum, inspired by self-paced learning, that tightens trajectory constraints gradually during training. An analysis in a binary-tree MDP shows faster training than imposing the constraints from the start, and experiments cover RL agents (multi-task navigation) and LLM agents. A second, independent instance of a curriculum over the constraint.

### yu2019 — search (b)
- Yu, Liu, Turk. *Policy Transfer with Strategy Optimization.* ICLR 2019.
- Verified against: https://iclr.cc/virtual/2019/poster/918 ; https://arxiv.org/abs/1810.05751
- Read: full text (pp. 1–9, 14–15).
- Trains a family of policies conditioned on dynamics parameters and, in the target environment, searches the parameter input directly for task return instead of identifying it. The baselines are a robust policy trained with randomised dynamics and no parameter input, a history-input policy, and the universal policy with online system identification. Which baseline works depends on the task: the robust policy is comparable on Walker2d but over-conservative or failing elsewhere, and the identification-based policy works when the target is close to the training distribution and degrades as the gap grows, which the authors put down (as a hypothesis) to poor estimates from the identifier (Section 6). Direct comparison of a context-free and an estimated-context policy.

### chen2021 — searches (b) and (c)
- Chen, Liu, Zhu, Xu, Ding, Li, Zhao. *Context-Aware Safe Reinforcement Learning for Non-Stationary Environments.* ICRA 2021.
- Verified against: https://doi.org/10.1109/ICRA48506.2021.9561593 (seven authors) ; https://arxiv.org/abs/2101.00531 (v1 lists six authors, without Liang Li)
- Read: full text of the arXiv version (pp. 1–7).
- Model-based safe RL in which a latent-variable dynamics model infers the hidden disturbance from the transitions of the current episode and a constrained, risk-averse model-predictive controller plans with it. Hidden parameters are re-sampled at the start of each episode only (the paper assumes the environment is "episodically consistent"). Return and safety-violation rate are reported over the whole disturbance space for cart-pole and a healthcare robot, against PCPO, PETS and MAML. Safe RL with inferred context under dynamics shift, but without within-episode change.

### kwon2026 — search (c)
- Kwon, Lamp, Feng. *Safety Generalization Under Distribution Shift in Safe Reinforcement Learning: A Diabetes Testbed.* ICML 2026 (PMLR 306).
- Verified against: https://proceedings.mlr.press/v306/kwon26c.html ; https://arxiv.org/abs/2601.21094
- Read: abstract.
- Benchmarks eight safe RL algorithms on a clinical simulator and reports a "safety generalization gap": policies that satisfy the constraints in training frequently violate them on unseen patients. Test-time shielding with learned dynamics models restores safety. The closest published evidence that constraint satisfaction does not carry over to held-out contexts.

### queeney2023 — search (c)
- Queeney, Benosman. *Risk-Averse Model Uncertainty for Distributionally Robust Safe Reinforcement Learning.* NeurIPS 2023.
- Verified against: NeurIPS proceedings listing https://proceedings.neurips.cc/paper_files/paper/2023/hash/05b63fa06784b71aab3939004e0f0a0d-Abstract-Conference.html ; https://arxiv.org/abs/2301.12593
- Read: abstract.
- Applies coherent distortion risk measures to a distribution over transition models and shows the result is equivalent to a class of distributionally robust safe RL problems, without minimax optimisation and with data from a single training environment. Performance and safety are evaluated across a range of perturbed test environments. Example of the evaluation protocol the thesis uses (constraint satisfaction under dynamics shift) and of a robust, context-free method.

### Found in the targeted searches, not added (limit of six)
Each has an arXiv or DOI record that I saw; venues marked "not checked" were not compared with a proceedings page.
- Toonen, K. A. B. *Safe Step by Safe Step: Curriculum Learning in Constrained Reinforcement Learning.* Master's thesis, Eindhoven University of Technology, October 2024, supervisor T. D. Simão (title page read: https://pure.tue.nl/ws/portalfiles/portal/352478381/Toonen_K.pdf). Hand-made and adaptive curricula in constrained RL on Safety Gymnasium; same group as this thesis.
- Marzari, Corsi, Marchesini, Farinelli. *Curriculum learning for safe mapless navigation.* ACM SAC 2022, https://doi.org/10.1145/3477314.3507182 (DOI checked).
- Semage, Karimpanal, Rana, Venkatesh. *Uncertainty Aware System Identification with Universal Policies.* ICPR 2022, https://doi.org/10.1109/ICPR56361.2022.9956103 (DOI checked).
- As et al. *SPiDR: A Simple Approach for Zero-Shot Safety in Sim-to-Real Transfer.* arXiv:2509.18648 (an index lists NeurIPS 2025; not checked). Its abstract says domain randomization is "prone to unsafe behaviors".
- Kwon, Ingebrand, Topcu, Feng. *Adaptive Shielding for Safe Reinforcement Learning under Hidden-Parameter Dynamics Shifts.* arXiv:2506.11033 (preprint; v1 had another title).
- Zhang, Cheung, Finn, Levine, Jayaraman. *Cautious Adaptation For Reinforcement Learning in Safety-Critical Settings.* arXiv:2008.06622 (arXiv record says ICML 2020, PMLR 119; not checked).
- Tomilin, Fang, Pechenizkiy. *HASARD: A Benchmark for Vision-Based Safe Reinforcement Learning in Embodied Agents.* arXiv:2503.08241 (arXiv comment says ICLR 2025; not checked).
- Xie, Da, van de Panne, Babich, Garg. *Dynamics Randomization Revisited: A Case Study for Quadrupedal Locomotion.* arXiv:2011.02404 (venue not checked). Finds unnecessary dynamics randomization makes policies conservative.

---

# Claims check

Page numbers refer to the versions named in the blocks above.

**1. Kirk et al. (2023), interpolation / extrapolation / combinatorial — TRUE (definitions found; Section 4.2, pp. 221–222, and Fig. 3).**
- Interpolation and extrapolation: "For testing, each factor can then be either inside or outside this convex set (often respectively referred to as interpolation and extrapolation)."
- With a non-convex training set: "Each possible testing context can either be within the training context set (fully interpolation), within the set formed by taking the convex hull of the non-convex training context set (combinatorial interpolation), or fully outside the convex hull (extrapolation)."
- Fig. 3 caption: combinatorial interpolation is "where the factors take values seen during training independently, but in unseen combinations."
- Their term is "combinatorial interpolation". For unordered (cardinal) factors "the convex hull just includes those values sampled during training" (p. 222). They add that with extrapolation "zero-shot generalisation is unlikely to occur at all with standard RL methods" (p. 225).

**2. Agarwal et al. (2021), IQM with stratified bootstrap CIs — TRUE.**
- Recommendation (Table 1, p. 3): "Interval estimates via stratified bootstrap confidence intervals" and "Interquartile Mean (IQM) across all runs", described as "Performance on middle 50% of combined runs".
- Definition (Section 4.3, p. 7): "IQM discards the bottom and top 25% of the runs and calculates the mean score of the remaining 50% runs (= ⌊NM/2⌋ for N runs each on M tasks)." The runs of all tasks are pooled after normalising scores.
- Stratified bootstrap (Section 4.1, p. 6): "we re-sample runs with replacement independently for each task".
- Number of runs: the tools are presented as "easily applicable with 3-10 runs per task" (p. 2); "percentile CIs provide good interval estimates for as few as N = 10 runs for both median and IQM scores" (p. 6); "with 3 runs, bootstrap CIs underestimate the true 95% CIs" (Fig. 6); and for single-task means bootstrap intervals "require at least 20-30 runs per task ... as opposed to 5-10 runs for stratified bootstrap CIs for aggregate metrics" (App. A.3, p. 20).
- Caution: these statements are for aggregates over many tasks (Atari 100k). With one task, or few contexts treated as tasks, the 5–10-run figure does not apply.

**3. Patterson et al. (2024).**
- (a) Fix the design before running — TRUE. Section 7, p. 43: "HARK'ing (hypothesis after results known): it is best to specify the setup of your experiment ahead of time and make a hypothesis."
- (b) Tune baselines with the same effort — TRUE. Section 3.2, p. 23: "At a minimum, you should ensure all algorithms have the same number of hyperparameter settings that are tested." Also p. 25: "Default hyperparameter settings are not necessarily appropriate and certainly not always fair."
- (c) Separate seeds for tuning and evaluation — PARTLY TRUE. Section 3.2, p. 22 describes the two-stage approach: "In the second stage, the researcher then evaluates the best hyperparameter configuration with a new set of random seeds". They call it "a reasonable place to start" and "much better than one-stage tuning", but list its drawbacks, propose a bootstrapped variant, and advise (p. 25) that "it is better to avoid reporting performance for the best hyperparameters chosen in an environment." For the plain rule cite Eimer et al. (2023), whose abstract proposes "the separation of tuning and testing seeds".

**4. Jiang et al. (2021), PLR defaults for Procgen.**
- Temperature and staleness — TRUE: β = 0.1, ρ = 0.1 with rank prioritisation. Section 5.1: "PLR with rank prioritization (β = 0.1, ρ = 0.1)"; Table 3 (App. A) gives the same, and ρ = 0.3 for MiniGrid.
- Replay probability — NOT FOUND as a fixed default, and FALSE if the thesis states a constant. Section 3, p. 3: "we opt to naturally anneal P_D(d = 1) as |Λ_seen|/|Λ_train|, so replay occurs more often as more training levels are visited." A fixed replay rate (p = 0.5) is in Jiang et al. (2021), *Replay-Guided Adversarial Environment Design*, Table 4 (`jiang2021replay`).
- Score functions (Table 1): "Policy entropy", "Policy min-margin", "Policy least-confidence", "1-step TD error", "GAE", "GAE magnitude (L1 value loss)". Default: "PLR refers to the instantiation of our algorithm with L1 value loss as the scoring function" (Section 3.1). "Positive value loss" and "MaxMC" are from `jiang2021replay` (Section 4.2).

**5. Müller & Montúfar (2022).**
- Polynomial constraints — TRUE. Contribution 2, p. 3: "We describe the set of feasible state-action frequencies as a basic semialgebraic set, i.e., as the solution set to a system of polynomial equations and inequalities". Theorem 16, p. 7 gives the set as the MDP polytope intersected with a variety and a basic semialgebraic set defined by multi-homogeneous polynomials.
- "Bilinear/quadratic" — only in special cases. Remark 18, p. 8: the defining polynomials have monomials "of degree |S_o|", the number of states compatible with observation o. They are quadratic when two states share an observation (Example 15, blind controller with two actions: vanishing 2×2 minors). The paper sets itself apart from "the quadratic program obtained by Amato et al. (2006)" (Remark 19).
- "The set is in general not convex" — NOT FOUND as a statement about the feasible set. "Non-convex" is used for the optimisation problem and for the reward as a function of the policy (p. 2: "even in a tabular setting, the problem is non-convex and can exhibit suboptimal strict local optima"). About the set the paper says: polytope for MDPs; for POMDPs "cut out from this polytope by a finite set of polynomial inequalities" (App. C, p. 22), and for a blind controller with two actions "pieces of curves" (p. 6). Safe wording: a basic semialgebraic set that is in general not a polytope.

**6. Singh, Jaakkola, Jordan (1994) — TRUE for both facts (section "Stochastic policies", p. 3 of the paper = p. 286 of the proceedings).**
- "In a POMDP the best stationary stochastic policy can be arbitrarily better than the best stationary deterministic policy."
- "The best stationary stochastic policy in a POMDP can be arbitrarily worse than the optimal policy in the underlying MDP."
- These are the second and third "Fact" of that section (the fact numbers were lost in the text extraction I read). "Stationary" policies there map observations to action distributions, i.e. they are memoryless. The example has two states, one observation and two actions.

**7. Yu et al. (2017) and Kumar et al. (2021).**
- UP-OSI conditions on explicit parameters — TRUE. Section III: "UP takes as input both the state and the dynamic model parameters (i.e. μ)".
- RMA conditions on a learned latent — TRUE. Section III-B: "instead of predicting e_t, which is the case in typical system identification, we directly estimate the extrinsics z_t".
- Effect of an inaccurate estimate, UP-OSI — reported qualitatively, no sweep over the error size. Section III-B: "UP can only succeed at a task when given accurate model parameters"; a first identifier made the system "much worse than simply using UP given true model parameters". Section IV-E: with the friction input fixed at 0.9 while the true friction changes, "The worse performance shows that it is crucial to detect the varying friction coefficient". Section IV-F: outside the training range "UP-OSI significantly outperforms UP-true".
- Effect of an inaccurate estimate, RMA — no explicit study of estimation error; ablations only (Table II, simulation, success): Expert 76.2%, RMA 73.5%, Robust 62.4%, SysID 56.5%, RMA w/o Adapt 52.1%, AWR 41.7%. The text says the low SysID score "implies that explicitly estimating e_t is difficult and unnecessary". The paper does not state which latent the base policy receives in "RMA w/o Adapt".

**8. Benjamins et al. (2023), context improves generalization — PARTLY TRUE (mixed result).**
- For: Section 6.3, p. 11: "Most CARL environments show that additional context information is indeed beneficial for train and test performance as in Walker".
- Against: same page, "On Pendulum, however, this is not the case; we see no meaningful difference in mean performance of concat (non-static) and hidden"; Section 6.4, p. 13: with pole length and gravity varied "the hidden agent performs much better", and "providing context by concatenation can be helpful but not in every case".
- Limits: p. 13: "neither agent shows reliable combinatorial interpolation performance, let alone out-of-distribution generalization."
- Authors' summary (Conclusion): exposing the context "impacts the generalization behavior, in some cases improving training and test performance compared to non-context-aware agents."
- Theory (Theorem 1, p. 7): "An optimal policy π* for any given cMDP M is only guaranteed to exist if it is conditioned on the context".

**9. Ghosh et al. (2021), epistemic POMDP — TRUE.**
- Abstract: "generalization to unseen test conditions from a limited number of training conditions induces implicit partial observability, effectively turning even fully-observed MDPs into POMDPs."
- Remark 5.1 (Section 5.2, p. 6): "The Bayes-optimal policy for maximizing test-time performance is in general non-Markovian. When restricted to Markovian policies, the Bayes-optimal policy is in general stochastic."
- Proposition B.1 (p. 17): a deterministic Markov policy that is optimal with probability at least 1 − ε over the posterior can be "outperformed by a uniformly random policy in the epistemic POMDP".
- Caution: the partial observability is epistemic (uncertainty about the test MDP after seeing few training contexts) and arises "even when these new contexts are drawn from the same distribution as the training contexts" (p. 1). It is not the statement that the context variable is hidden from the policy.

---

# UNVERIFIED - do not cite

No candidate from the PART 1 list had to be dropped: all 57 were matched to a primary record.

Limits of what was checked:
- Content not read (record only): `salvato2021`, `littman1994`, `bengio2009`, `efron1993`. The entries are correct; do not attribute specific findings to them yet.
- OpenReview pages returned a browser check. `rajeswaran2017` (ICLR 2017) rests on the arXiv record's acceptance note and an index copy of the OpenReview record; `benjamins2023` (TMLR) on the journal header printed in the paper and the same kind of index record.
- For `ghosh2021`, `jiang2021replay`, `klink2020`, `turchetta2020`, `rutherford2024`, `queeney2023`, `tzannetos2025` the NeurIPS check is the proceedings site's own listing (title, authors, year), not the opened abstract page.
- The papers under "Found in the targeted searches, not added" are not in the .bib; four of their venues are unchecked.

---

# Corrections

## The ten existing entries of references.bib that were assigned
No wrong title, author, year or venue was found in any of them. Changes made are formal only (short venue names; pages, volume, number, series, url, doi and note fields removed).
- `jiang2021plr`, `romac2021`: the "VERIFY: added from memory" notes can go; both are ICML 2021 (PMLR 139).
- `portelas2020`: the published title has a capital "For".
- `andrychowicz2021`: title is right for the ICLR version; the arXiv version has another title (see its block).

## Other entries of references.bib (seen in one batched arXiv lookup; not part of the assignment)
- `spoor2025`: arXiv:2510.17564 is now titled "Towards a Practical Understanding of Lagrangian Methods in Safe Reinforcement Learning" (v2, 23 March 2026). The bib has "An Empirical Study of Lagrangian Methods in Safe Reinforcement Learning". Authors match.
- `zhang2026alam`: the author field has surnames only. arXiv:2605.00667 lists Jiaming Zhang, Yujie Yang, Yao Lyu, Shengbo Eben Li, Liping Zhang.
- `ma2021fac`: "and others" hides three authors. arXiv:2105.10682 lists Haitong Ma, Yang Guan, Shengbo Eben Li, Xiangteng Zhang, Sifa Zheng, Jianyu Chen (the arXiv record misspells "Shegnbo").
- Titles and authors of `hallak2015`, `bohez2019`, `russel2020`, `mankowitz2020`, `wang2022`, `zeng2024`, `sun2024`, `yao2023`, `stooke2020`, `tomilin2026crax` agree with their arXiv records. Their venues were not checked.

## The candidate lists
- Portelas et al. "2019", *Teacher algorithms ...*: the CoRL 2019 proceedings (PMLR 100) are dated 2020. Entry `portelas2020teacher`, year 2020. This also matches how the list dated Mehta et al. (same volume) as 2020. If the conference year is preferred, both entries must change to 2019 together.
- "Akkaya et al. 2019" and "OpenAI (Andrychowicz et al.) 2020": the first author on both records is "OpenAI"; keys `openai2019`, `openai2020`, rendered "OpenAI et al.". Deleting `{OpenAI} and` from the author field gives "Akkaya et al." / "Andrychowicz et al.".
- Matiisen et al. (no year in the list): published in IEEE TNNLS in 2020 (arXiv 2017). Key `matiisen2020`.
- Xie, Harrison, Finn 2021: the title in the list is the ICML title; arXiv:2006.10701 still carries the earlier title "Deep Reinforcement Learning amidst Lifelong Non-Stationarity".
- Padakandla et al. 2020: the title in the list is the journal title; the arXiv version is titled "Reinforcement Learning in Non-Stationary Environments".
- Zhao, Queralta, Westerlund 2020: a conference paper (IEEE SSCI), entered as @inproceedings; the second author's full name is Jorge Peña Queralta.
- Henderson et al. 2018: the AAAI title is "Deep Reinforcement Learning That Matters" (capital T).
- Muratore et al. 2022: the journal title is "Robot Learning From Randomized Simulations: A Review" (capital F).
- Rutherford et al. 2024: the proceedings print the first author as "Alex Rutherford", arXiv as "Alexander Rutherford"; the entry uses the latter. Likewise `cobbe2020` (PMLR: "Chris Hesse"; arXiv: "Christopher Hesse") and `jordan2020` (PMLR omits the middle initials of Jordan and Thomas).
- Klink et al. 2022 has five authors (Haoyi Yang is second).
- Chen et al. 2021 (PART 2): the ICRA version has seven authors; arXiv v1 has six.

## Statements the thesis should not make as they stand (from the claims check)
- A fixed replay probability attributed to the PLR paper (claim 4).
- "Müller and Montúfar state that the feasible set is not convex" and "bilinear constraints" in general (claim 5).
- "Benjamins et al. find that providing context improves generalization" without the qualification "in some cases" (claim 8).
- "Patterson et al. recommend separate tuning and evaluation seeds" without noting their reservations; Eimer et al. is the cleaner source (claim 3c).

Coverage: the papers marked *full text* were read as page text extracted from their PDFs, for the pages listed, so figures were not seen and a number read off a table should be checked in the paper before it is reused. Four entries were not read at all and most others only as abstracts, as marked. Preprints from the last few weeks may be missing from the targeted searches; I can search arXiv directly if you need them.
