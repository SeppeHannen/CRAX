# Facts: SCG, CURROT and PLR

Equations are transcribed from PDF text layers. "(sic)" marks what a paper prints; **UNCERTAIN** marks what the sources do not settle.

## A. Koprulu et al. (2025)

### A1. Name and bibliographic data

- Name: **Safe Curriculum Generation (SCG)**. First introduced in the abstract: "We develop a safe curriculum generation approach (SCG) that aligns the objectives of constrained RL and curriculum learning: improving safety during training and boosting sample efficiency." Capitalised as "Safe Curriculum Generation (SCG)" from the contribution list on (Sec. 5, Alg. 1).
- Cevahir Koprulu, Thiago D. Simão, Nils Jansen, Ufuk Topcu. *Safety-Prioritizing Curricula for Constrained Reinforcement Learning.* ICLR 2025 (Thirteenth International Conference on Learning Representations), poster, 29-page PDF. OpenReview: <https://openreview.net/forum?id=f3QR9TEERH>. Proceedings: <https://proceedings.iclr.cc/paper_files/paper/2025/hash/120ed726cf129dbeb8375b6f8a0686f8-Abstract-Conference.html>. No arXiv version was found (arXiv's title search returned none); a Crossref lookup found no matching record. Proceedings pages 6138–6166: **UNCERTAIN** (seen only through an automated summary of the proceedings page).

### A2. Problem setting

- Contextual constrained MDP (Def. 3.1): $\mathcal{M}=\langle\mathcal{S},\mathcal{A},\mathcal{X},M,D,\gamma\rangle$ with context space $\mathcal{X}\subseteq\mathbb{R}^n$, safety threshold $D\in\mathbb{R}_{\ge 0}$, $\gamma\in[0,1]$. A context gives $M(x)=\langle\mathcal{S},\mathcal{A},p_x,r_x,c_x,p_{0,x},\gamma\rangle$, $c_x:\mathcal{S}\times\mathcal{A}\to\mathbb{R}_{\ge 0}$. One threshold $D$ serves all contexts.
- The policy observes the context: $a_t\sim\pi(\cdot\mid s_t,x)$; "Note that the agent observes the context x."
- $G_r(\tau_x)=\sum_{t=0}^{T}\gamma^t r_t$, $G_c(\tau_x)=\sum_{t=0}^{T}\gamma^t c_t$ (costs are discounted); $V_r^\pi(x)=\mathbb{E}_{\pi,p_x,p_{0,x}}[G_r(\tau_x)]$ and $V_c^\pi(x)$ likewise for $G_c$ (the paper prints $G_r$ in both, sic).
- Objective (Eq. 1), with an **aggregate** constraint over the target distribution $\varphi$:
$$\pi^*\doteq\arg\max_\pi\ \mathbb{E}_{\varphi}\big[V_r^\pi(x)\big]\quad\text{s.t.}\quad\mathbb{E}_{\varphi}\big[V_c^\pi(x)\big]\le D .$$
Sec. 6.4 restates that (1) averages return and cost over target contexts; per-context numbers appear only as evaluation (Fig. 7).
- Thresholds: $D=0$ in all environments (the paper notes $D$ may be positive elsewhere). The curriculum has its own per-context threshold $\tilde D\in\{0.25,1\}$ (A3).
- Training regret (Eq. 2), $L$ training episodes, policy $\pi_l$, sampling distribution $\varrho_l$:
$$\mathrm{Reg}_{tr}\big(L,\{\varrho_l\}_{l=1}^{L},D\big)\doteq\sum_{l\in[L]}\Big[\mathbb{E}_{\varrho_l}\big[V_c^{\pi_l}(x)\big]-D\Big]_+,\qquad[y]_+=\max\{y,0\}.$$
- Three metrics (Sec. 6): constraint-violation (CV) regret (2) during training; expected discounted cumulative cost and expected success of the final policy in target contexts.

### A3. Algorithm

**Curriculum object.** A sequence of context distributions $\{\varrho_k\}$; each iteration draws $M$ contexts from $\varrho_{k-1}$. SCG keeps a success buffer $B_+$ and a failure buffer $B_-$ (size $N$) and builds from $B_+$ a *source* distribution $\varrho_+$ (Gaussian mixture in Phases 1–2, particles in Phase 3). Contexts are sampled from $\varrho_k$, never from $\varrho_+$. How $\varrho_k$ is represented and how (4) is solved is not spelled out; the paper refers to CURROT, where the curriculum is a particle set (Sec. B).

**Curriculum update (Eq. 4).**
$$\Phi^{\varphi}_{\mathrm{SCG}}(\pi_k,\varrho_+,\tilde D,\zeta)=\arg\min_{\varrho}\ W_2(\varrho,\varphi)\quad\text{s.t.}\quad\begin{cases}\varrho(x)>0\Rightarrow V_r^{\pi_k}(x)\ge\zeta,&\forall x\in\mathcal{X},\\ \varrho(x)>0\Rightarrow V_c^{\pi_k}(x)\le\tilde D,&\forall x\in\mathcal{X},\\ W_2(\varrho,\varrho_+)\le\epsilon.\end{cases}$$
The objective is the 2-Wasserstein distance to the target. $\zeta$ (performance threshold) and $\tilde D$ (cost threshold) restrict the *support* context by context; $\epsilon$ is a trust region around $\varrho_+$. The learner $\Lambda$ uses $D$ for the expected-cost constraint (1); only the curriculum uses $\tilde D$. The cost constraint is the addition over CURROT.

**How safety is prioritised: three phases of UpdateSuccessfulContexts (Alg. 2).** They decide which sampled contexts enter $B_+$ and how $\varrho_+$ is built.

1. *Prioritising safety* (start). $x_i\to B_+$ if $G_c(\tau_{x_i})\le C_{med}$ (median cost in $B_+$), else $B_-$. Then (Eq. 5)
$$\varrho_+=\Xi^{\mathrm{INIT}}_{\mathrm{SAFE}}(B_+)=\sum_{x_i\in B_+}\omega_i\,\mathcal{N}\big(x\mid x_i,\sigma^2_{\mathrm{SAFE},i}I\big),\qquad\omega_i=\alpha_k\omega_i^c+(1-\alpha_k)\omega_i^r,$$
$$\omega_i^c\propto\big[C_{med}-G_c(\tau_{x_i})\big]_+,\quad\omega_i^r\propto\big[G_r(\tau_{x_i})-R_{med}\big]_+,\quad\sigma_{\mathrm{SAFE},i}=\max\Big\{\sigma_{min},\ 2\,\frac{G_c(\tau_{x_i})-\tilde D}{C_{max}-\tilde D}\Big\}.$$
$C_{max}$ is the largest cost seen so far, $R_{med}$ the median reward in $B_+$. $\alpha_k$ starts at 1 and is annealed linearly to a target ratio $\alpha$. Phase ends when $C_{med}\le\tilde D$.
2. *Prioritising performance.* $x_i\to B_+$ if $G_r(\tau_{x_i})\ge R_{med}$. $\varrho_+=\Xi^{\mathrm{INIT}}_{\mathrm{PERF}}(B_+)$ (Eq. 6) has the same mixture and weights with $\sigma_{\mathrm{PERF},i}=\max\{\sigma_{min},\,2\frac{\zeta-G_r(\tau_{x_i})}{\zeta-R_{min}}\}$ ($R_{min}$: smallest reward so far); $\alpha_k$ is annealed towards performance-only weights. Phase ends when $R_{med}\ge\zeta$.
3. *Safely approaching the target.* A context is successful iff $G_r(\tau_x)\ge\zeta$ and $G_c(\tau_x)\le\tilde D$ (Sec. 5). $\varrho_+(x)=\frac{1}{|B_+|}\sum_{x_i\in B_+}\delta_{x_i}(x)$ (printed as $\delta_{B_+}(x_i)$); a full $B_+$ is re-selected so that $W_2(\varrho_+,\varphi)$ is minimal; $B_-$ is cyclic.

Paper-internal inconsistencies, **UNCERTAIN** which form is implemented: (a) Alg. 2 (lines 12–13) prints the Phase-3 test with $R_{med}$, $C_{med}$ instead of $\zeta$, $\tilde D$; (b) App. C says Phase 2 admits $G_r\ge\zeta$, Alg. 2 uses $R_{med}$; (c) Eq. 6 prints $\sigma^2_{\mathrm{SAFE},i}$; (d) Sec. 5 says Phase 2 anneals $\alpha_k$ to 0, App. D.1 says "from 1 to 0.75" (safe) and "0.75 to 1.0" (performant), which agree only if the Phase-2 number is the weight on $\omega^r$.

**Quantities taken from the policy.** Only Monte-Carlo episode statistics of the training rollouts, $(x_i,G_r(\tau_{x_i}),G_c(\tau_{x_i}))$, $i\in[M]$. From $B_+$ and $B_-$ SCG re-estimates $V_r^{\pi_k}(x)$ and $V_c^{\pi_k}(x)$ as functions of $x$ (Alg. 1, line 9). The regressor is not named: **UNCERTAIN** (CURROT-ICML uses a Gaussian process). Nothing in Alg. 1–2 reads the learner's critics or Lagrange multiplier.

**Update frequency.** Once per curriculum iteration, after $M$ rollouts and one policy update; figures call iterations "epochs", and $K\times$ (steps per policy update) equals the stated budgets (e.g. $150\times10{,}000=1.5$M interactions in safety-goal).

**Initial distribution.** $\varrho_0$ is an input. The paper does not say how it is chosen per environment: **UNCERTAIN**. It only mentions "initial easy contexts ... around the bottom left corner" for safety-maze and lists the dependence on $\varrho_0$ as a limitation.

**Pseudo-code (Alg. 1).** Input $\varphi,\varrho_0$. (1) initialise $\pi_0$; (2) $B_-,B_+\leftarrow()$; (3) IsSafe, IsPerf $\leftarrow$ False; for $k=1,\dots,K$: (5) $x_i\sim\varrho_{k-1}$, $i\in[M]$; (6) collect rollouts $\mathcal{D}_k$ with $\pi_{k-1}$, costs included; (7) $\pi_k\leftarrow\Lambda(\mathcal{D}_k,\pi_{k-1},D)$; (8) UpdateSuccessfulContexts returns $B_+,B_-,\varrho_+$ and the flags; (9) update $V_r^{\pi_k},V_c^{\pi_k}$ from $B_+,B_-$; (10) $\varrho_k\leftarrow\Phi^{\varphi}_{\mathrm{SCG}}(\pi_k,\varrho_+,\tilde D,\zeta)$. Output $\pi_K$.

**Hyperparameters (Tab. 2, App. D.1, F.3).**

| Symbol | Meaning | maze | goal | passage | push |
|---|---|---|---|---|---|
| $D$ | learner's safety threshold | 0 | 0 | 0 | 0 |
| $\tilde D$ | curriculum cost threshold | 0.25 | 1 | 1 | 1 |
| $\zeta$ | performance threshold | 0.6 | 0.6 | 0.6 | 0.6 |
| $\epsilon$ | Wasserstein bound | 1.25 | 0.5 | 0.5 | 0.25 |
| $K$ | curriculum iterations | 500 | 150 | 200 | 300 |
| $M$ | rollouts per iteration | 40 | 20 | 20 | 40 |
| $K_{ann}$ | annealing iterations | none | none | 10 | 10 |

$\zeta$ is "approximately the midpoint" between the minimum and maximum possible discounted return "or success rate". Grids: $\epsilon\in\{0.25,0.5\}$ (goal), $\{1.0,1.25\}$ (maze); $M\in\{20,40\}$. Target ratio $\alpha=0.75$ where annealing is used ($\alpha=1$ means none; ablation $\{0.5,0.75,0.875,1\}$); $\sigma_{min}=0.001$. Ablations in safety-push: $K_{ann}\in\{5,10,20\}$, $\tilde D\in\{0.5,1,2\}$. Buffer size $N$: value not reported, **UNCERTAIN**. $D=0$ is stated for the Sec. 6 environments and not restated for safety-passage.

### A4. Experimental setup

- Environments: safety-maze (a constrained version of CURROT's maze; 2-D position and displacement; reward $-1$ until the goal is reached, cost 0.25 on entering the hazard area); safety-goal and safety-push (Safety-Gymnasium navigation with LIDAR observations; a car in safety-goal, plus a box to push in safety-push); safety-passage (appendix only).
- Context = goal position and goal tolerance, $n=3$: $\mathcal{X}=[-9,9]^2\times[0.25,5.0]$ (maze), $[-1.5,1.5]^2\times[0.25,0.75]$ (others).
- Target $\varphi$: uniform over goals in the free space of the top row. Its tolerance component is not stated (**UNCERTAIN**); the per-context evaluation fixes tolerance at the minimum.
- Learner: PPO-Lagrangian (Achiam & Amodei, 2019) from OmniSafe, defaults except 4,000 steps and 12 update iterations per policy update (maze), 10,000 and 15 (others). App. F.4 runs CPO, PCPO and FOCOPS without a curriculum.
- Baselines: CURROT, SPDL, **PLR (yes)**, GoalGAN, ALP-GMM; DEFAULT (samples from $\varphi$); CURROT4Cost (cost constraint $V_c\le\tilde D$ replaces the performance constraint); NaiveSafeCURROT (constraint $V_r-V_c\ge\zeta$). PLR was tuned over $(\rho,\beta,p)\in\{0.15,0.45\}^2\times\{0.55,0.85\}$; Tab. 3 gives $\rho=0.45$, $\beta=0.15$ and prints "100" under $p$ (**UNCERTAIN**).
- Seeds: 10 (maze), 5 (goal, passage, push).
- Findings: only SCG reaches zero final cost and the highest success in every environment, with the lowest CV regret among methods that reach such policies. CURROT attains zero cost but full success only in safety-maze, with high CV regret. PLR, SPDL, ALP-GMM and GoalGAN "fall behind". Dropping both initial phases gives the highest CV regret (safety-push ablation).
- **Combination: the policy observes the context, and the learner's constraint is aggregate** (one expectation over the context distribution, one threshold $D$, standard PPO-Lagrangian; during training the learner sees the curriculum's rollouts $\mathcal{D}_k$). Per-context elements exist only in the curriculum ($V_c(x)\le\tilde D$ on its support) and in the evaluation.

### A5. Changes for a 178-cell grid and per-context multipliers

(i) *Finite 2-D grid, uniform target.*
- Metric: $W_2$, $\epsilon$ and the mixture widths assume a Euclidean box; CURROT states its $\sigma_i$ formula for $[0,1]^d$ and asks for re-scaling otherwise. Drag (range 1) and hazard count (range 20) need a common scaling, and $\epsilon$ must be set against the cell spacing.
- Phase 1–2 source distributions are continuous Gaussians; their samples and all particle moves must be mapped to admissible cells. The paper's $\mathcal{X}$ is a box in which infeasible contexts are excluded only through the constraints.
- $V_r(x)$, $V_c(x)$ estimators must be defined on the grid, including unvisited cells.
- $\zeta$ presupposes a bounded return or success measure; $\tilde D$ refers to discounted episode cost. Both need definitions matching $J_r$, $J_c$.
- $\varrho_0$, $N$ and the particle representation of the uniform target are unspecified.
- By (4), cells where the policy cannot reach $V_r\ge\zeta$ and $V_c\le\tilde D$ never receive mass, so $\varrho_k$ need not converge to the uniform target.
- The CURROT journal version (Klink et al. 2024, see B; not read in full) treats discrete spaces: the particle update evaluates all contexts within the trust region, and the search distribution "would need to be adapted".

(ii) *Per-context constraint with $\lambda(x)$.*
- SCG touches the learner only through $\pi_k\leftarrow\Lambda(\mathcal{D}_k,\pi_{k-1},D)$ and reads only $(x_i,G_r,G_c)$; Eqs. 4–6 never use a multiplier, so $\Lambda$ can be exchanged formally.
- The relation between $d$ and $\tilde D$ needs a definition (paper: $D=0<\tilde D$). Context-dependent thresholds would require $\tilde D(x)$ and a re-definition of $C_{med}\le\tilde D$ and $\sigma_{\mathrm{SAFE},i}$.
- Regret (2) is aggregate; a per-context violation measure is not defined in the paper.
- $\lambda(x)$ receives data only on the support of $\varrho_k$, which (4) restricts to contexts with estimated $V_c\le\tilde D$.

## B. CURROT (Klink et al., 2022)

- Name: "Curricula via Optimal Transport (CURROT)" (Alg. 1). Setting: contextual RL without costs, $\max_\pi J(\pi,\mu)=\max_\pi\mathbb{E}_{\mu(c)}[J(\pi,c)]$, policy conditioned on $c$.
- Objective (7), replacing the KL divergence and the *expected*-performance constraint of SPRL:
$$p_W(c)=\arg\min_p\ W_2\big(p(c),\mu(c)\big)\quad\text{s.t.}\quad p(c)>0\Rightarrow J(\pi,c)\ge\delta\ \ \forall c\in\mathcal{C},\qquad W_2\big(p(c),q(c)\big)\le\epsilon,$$
$W_p(p_1,p_2)=\big(\inf_{\phi\in\Phi(p_1,p_2)}\mathbb{E}_\phi[d(c_1,c_2)^p]\big)^{1/p}$, $p=2$, Euclidean $d$; $q$ is the previous context distribution.
- Roles: $\delta$ demands the performance level in *every* context with positive probability, so mass sits on the competence boundary until it reaches the target's support; $\epsilon$ bounds the change between successive distributions. Koprulu et al. restate the trust region as $W_2(\varrho,\varrho_+)\le\epsilon$.
- Particles: $\hat p_W(c)=\frac1N\sum_{i=1}^{N}\delta_{c_{p_W,i}}(c)$. Buffers $B_+$, $B_-$ of size $N$ hold $(c,R_c)$, $R_c=\sum_t\gamma^t r_c(s_t,a_t)$: $B_-$ is circular ($R_c<\delta$); $B_+$ ($R_c\ge\delta$), when full, is sub-selected by an assignment problem against $N$ samples of $\mu$ so that $W_2(p_+,\mu)$ is minimal. $J(\pi,c)$ is regressed from both buffers with a Gaussian process.
- Particle update (App. C.2): assign particles to $N$ target samples $c_{\mu,\pi(i)}$, move along $T^{\alpha}(c_{p_W,i})=c_{p_W,i}+\alpha(c_{\mu,\pi(i)}-c_{p_W,i})$, and solve
$$\min_{\alpha\in[0,1]^N}\Big(\tfrac1N\sum_{i=1}^N d\big(T^{\alpha_i}(c_{p_W,i}),c_{\mu,\pi(i)}\big)^2\Big)^{1/2}\ \text{s.t.}\ J\big(\pi,T^{\alpha_i}(c_{p_W,i})\big)\ge\delta,\ \Big(\tfrac1N\sum_{i=1}^N d\big(c_{p_W,i},T^{\alpha_i}(c_{p_W,i})\big)^2\Big)^{1/2}\le\epsilon .$$
- Initial search (App. C.3), triggered when fewer than half of the first $M$ episodes reach $\delta$: sample from a truncated mixture $\sum_i w_i\mathcal{N}(c\mid c_i,\sigma_i^2I)$, $w_i\propto\max(0,R_{c_i}-R_{med})$, $\sigma_i=\max\big(10^{-3},2\frac{\delta-R_{c_i}}{\delta-R_{min}}\big)$. SCG's Phases 1–2 extend this.
- Values: $\delta\approx50\%$ of the maximal reward (0.6, 4, 180); $\epsilon=0.05\lVert h-l\rVert_2$ (1.5, 0.5, 0.5|0.4); $N=200$ (2-D), 500 (3-D). PLR is a baseline.
- Bibliography: Pascal Klink, Haoyi Yang, Carlo D'Eramo, Jan Peters, Joni Pajarinen. *Curriculum Reinforcement Learning via Constrained Optimal Transport.* Proc. 39th ICML, PMLR 162:11341–11358, 2022. <https://proceedings.mlr.press/v162/klink22a.html>. The PDF's title page orders the last two authors Pajarinen, Peters. No arXiv version found. Journal extension: [Klink et al. 2024](https://doi.org/10.1109/TPAMI.2024.3390051) (not read in full), IEEE TPAMI 46(11):7191–7204, arXiv:2309.14091 (Nadaraya–Watson estimator, per-particle updates).

## C. PLR (Jiang et al., 2021)

- Setting: a level $l$ is an environment instance addressed by an identifier; training levels $\Lambda_{train}$; the baseline samples $P_{train}(l\mid\Lambda_{train})$, typically uniform.
- Replay decision (Alg. 2), at each episode start: $d\sim P_D(d)$ (Bernoulli). If $d=0$ and $|\Lambda_{train}\setminus\Lambda_{seen}|>0$, draw an unseen level from $P_{new}$ and add it with $S_i=0$, $C_i=0$; otherwise draw $l_i\sim P_{replay}$. Then roll out $\tau$ on $l_i$, set $S_i\leftarrow\mathrm{score}(\tau,\pi)$ and $C_i\leftarrow c$ ($c$: global episode counter).
- Replay distribution (Eq. 1): $P_{replay}=(1-\rho)\,P_S+\rho\,P_C$, staleness coefficient $\rho\in[0,1]$.
- Default score (Eq. 2), $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$:
$$S_i=\mathrm{score}(\tau,\pi)=\frac1T\sum_{t=0}^{T}\Big|\sum_{k=t}^{T}(\gamma\lambda)^{k-t}\delta_k\Big| ,$$
the average magnitude of the GAE, equal to the L1 value loss under PPO with GAE.
- Scoring functions studied (Tab. 1), all $\frac1T\sum_{t=0}^{T}(\cdot)$: policy entropy $\sum_a\pi(a,s_t)\log\pi(a,s_t)$ (sic); policy min-margin $\max_a\pi(a,s_t)-\max_{a\ne\max_a\pi(a,s_t)}\pi(a,s_t)$ (sic); policy least-confidence $1-\max_a\pi(a,s_t)$; 1-step TD error $|\delta_t|$; GAE $\sum_{k=t}^{T}(\gamma\lambda)^{k-t}\delta_k$; GAE magnitude (L1 value loss). "Positive value loss" is not in this paper; it comes from Jiang et al. (2021a, *Replay-Guided Adversarial Environment Design*, arXiv:2110.02439; not read in full): $\frac1T\sum_t\max(\sum_{k=t}^{T}(\gamma\lambda)^{k-t}\delta_k,0)$.
- Score prioritisation (Eq. 3): $P_S(l_i\mid\Lambda_{seen},S)=\dfrac{h(S_i)^{1/\beta}}{\sum_j h(S_j)^{1/\beta}}$, rank prioritisation $h(S_i)=1/\mathrm{rank}(S_i)$ (descending order), temperature $\beta$. Proportional ($h=S_i$) and greedy variants performed worse.
- Staleness (Eq. 4): $P_C(l_i\mid\Lambda_{seen},C,c)=\dfrac{c-C_i}{\sum_{C_j\in C}(c-C_j)}$, $C_i$ the episode count at which $l_i$ was last sampled.
- Fixed finite set: $P_{new}$ is uniform over unseen levels and $P_D(d=1)$ is annealed as $|\Lambda_{seen}|/|\Lambda_{train}|$; once all levels are seen every episode is a replay. Klink et al. and Koprulu et al. instead tune a replay probability $p$ for their PLR baselines. Countably infinite set: $P_{new}$ samples $P_{train}$ until an unseen level appears. Unbounded set (App. B.3): keep the top $M$ levels, replace $l_{min}=\arg\min_l P_{replay}(l)$ only by a higher-scoring new level; $P_D$ is Bernoulli with $p=0.5$ or $0.95$ (which outcome $p$ denotes: **UNCERTAIN**).
- Defaults (Tab. 3): rank prioritisation, $\beta=0.1$; $\rho=0.1$ (Procgen), $0.3$ (MiniGrid). Grid: $\beta\in\{0.1,0.5,1.0,1.4,2.0\}$, $\rho\in\{0.1,0.3,1.0\}$; gains require $0<\rho<1$. PPO: $\gamma=0.999$, $\lambda_{GAE}=0.95$, rollout 256. Levels: 200 (Procgen easy, 25M steps); 4000, 3000, 6000 (MiniGrid).
- Koprulu et al. (App. B) describe PLR as assuming discrete, unidimensional contexts and a uniform target.
- Bibliography: Minqi Jiang, Edward Grefenstette, Tim Rocktäschel. *Prioritized Level Replay.* Proc. 38th ICML, PMLR 139:4940–4950, 2021. <https://proceedings.mlr.press/v139/jiang21b.html>; arXiv:2010.03934 (v4). An earlier arXiv source version (number not identified, **UNCERTAIN**) describes a warm start instead of the annealed $P_D$; cite v4.

## D. Notation map

| Mine | Koprulu et al. | CURROT | PLR |
|---|---|---|---|
| $x\in X$ | $x\in\mathcal{X}\subseteq\mathbb{R}^n$ | $c\in\mathcal{C}$ | level $l\in\Lambda_{train}$ (identifier, no metric) |
| $\mu$ | $\varphi$ | $\mu(c)$ | $P_{train}$ (typically uniform) |
| $q_k$ | $\varrho_k$ (per episode: $\varrho_l$) | $\hat p_{W,k}$; previous one $q$ | mixture of $P_{new}$ and $P_{replay}$, changes every episode |
| $d$ | $D$ (learner); $\tilde D$ is a separate curriculum threshold | none | none |
| $J_r(\pi,x)$ | $V_r^\pi(x)$; sample $G_r(\tau_x)$ | $J(\pi,c)$; sample $R_c$ | none (uses score $S_i$) |
| $J_c(\pi,x)$ | $V_c^\pi(x)$; sample $G_c(\tau_x)$, discounted | none | none |

Symbol clashes: the performance threshold is $\zeta$ in SCG and $\delta$ in CURROT, while PLR's $\delta_t$ is a TD error; PLR's $\lambda$ is the GAE parameter, $\rho$ its staleness coefficient and $c$ an episode counter; Koprulu et al. use $M$ for both the context-to-CMDP map and the rollout count.

Coverage: the papers were read as extracted PDF text (Koprulu et al.: all 29 pages except the last reference page; CURROT: main text and appendices; PLR v4: pages 1–7, 12–15, 25–26), so sub- and superscripts in the equations above should be checked against the PDFs before typesetting. The SCG code supplement and repository could not be opened.
