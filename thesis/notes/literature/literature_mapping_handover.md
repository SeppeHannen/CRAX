# Literature mapping handover: formulations of multi-task constrained RL

Dec 25, 2026 · @Seppe Hannen

## Purpose of this handover

This document records how the literature mapping behind thesis Section 3.2 (“Formulations of the training problem”, Figure 3.1) was carried out, so that a writing agent can document it accurately in the thesis. It covers the research question, databases, query design, eligibility rules, coding scheme, AI-assisted procedure, quality control, results and limitations.

Instructions for the writing agent:

- Treat every number here as final unless the author says otherwise. The source of truth is the workbook `literature_mapping.xlsx` (Summary, Methods, Papers, Coder agreement, Verify (20%), First pass tabs) and `search_log.md`.
- Describe the study as a **systematic mapping of arXiv-available literature**, not a systematic literature review (see “Guidance for writing it up”).
- Screening and coding were done by AI models, not by the author. Wherever the workbook says “lead reviewer”, that was Claude (Opus) working in the author’s session; “helper” means Claude Sonnet sub-agents. The text must say so plainly.
- Items marked as open in “Open items the author must still do” must not be written up as done.

## Study design at a glance

The mapping asks which of four problem formulations existing constrained RL work uses, and whether robotics/3D work differs from the field as a whole. The motivating claim is that much robotics constrained RL is effectively multi-task (multi-context) without framing itself that way.

The four formulations cross two axes: what the deployed agent knows about the current task (context), and whether the safety constraint must hold on average over tasks or for each task separately.

|  | Constraint on average over tasks | Constraint for each task individually |
| --- | --- | --- |
| Agent knows which task it must solve | F1: conditioned, aggregate | F2: conditioned, per-context |
| Agent does not know which task it must solve | F0: blind, aggregate | F3: blind, per-context |

Two reviews were run with the same logic, differing in one search block and one criterion:

- **Review 1 (general):** constrained RL papers that frame themselves as multi-context (multi-task, meta, contextual, domain randomization, generalization, out-of-distribution, robust).
- **Review 2 (robotics / 3D):** constrained RL papers with robotics or 3D-simulation terms, with no multi-context wording required, because the hypothesis is that these papers rarely use it. Whether a paper trains on several contexts was decided from its full text.

The two sets overlap (papers can be in both). Final scope: all records with an arXiv version, 171 in Review 1 and 364 in Review 2 (479 unique), screened and coded in full. Published 2017 (CPO) to 23 November 2026.

## Databases searched and why

Three sources were searched: Scopus, IEEE Xplore and arXiv. The combination follows common practice for computer-science reviews (several established databases), adapted to where constrained RL is published.

| Source | Why it was included | How it was searched |
| --- | --- | --- |
| Scopus | Largest established bibliographic index; Scopus searches combined with snowballing are reported to balance precision and recall well in CS reviews | Run by the author (university access), Advanced search, CSV export with abstracts |
| IEEE Xplore | Main robotics venues (ICRA, IROS, RA-L, T-RO), needed for Review 2 | Run by the author, Command Search, CSV export |
| arXiv | Much constrained RL appears at ML venues (NeurIPS, ICML, ICLR, CoRL) or only as preprints; ICLR proceedings live on OpenReview and are poorly covered by traditional indexes | Run via the export.arxiv.org API, then filtered by script |

Sources considered and not used: OpenAlex (broad, but less established in review methodology), Google Scholar (searches cannot be reproduced exactly), Semantic Scholar and DBLP (no added coverage worth the extra deduplication).

Backward/forward snowballing was planned as a safety net but **was not carried out** (see Open items).

## How the queries were designed

The queries combine a constrained-RL block with either a multi-context block (Review 1) or a robotics/3D block (Review 2), plus an exclusion block, all on title and abstract. They were deliberately kept simple and broad, and tuned in three steps before any screening began.

| Block | Terms | Field |
| --- | --- | --- |
| A: constrained / safe RL | “constrained reinforcement learning”, “safe reinforcement learning”, “constrained RL”, “safe RL” | title or abstract |
|  | OR (constrained, safe, safety, constraint, constraints) AND (“reinforcement learning”, RL) | both in title |
| B: multi-context framing (Review 1) | multi-task, meta-reinforcement, contextual, domain randomization, generalization, meta, meta-learning, out-of-distribution, “multiple tasks” | title or abstract |
|  | OR robust | title |
| R: robotics / 3D (Review 2) | robot\*, locomotion, manipulation, quadruped, humanoid, drone, sim-to-real, Safety Gym, Safety-Gymnasium, MuJoCo, Isaac Gym, PyBullet, 3D | title or abstract |
| NOT: out of scope | language model\*, LLM, LLMs, RLHF, jailbreak\*, VLA, vision-language, multi-agent, multiagent | title or abstract |

Review 1 = A AND B AND NOT. Review 2 = A AND R AND NOT.

Design decisions:

- **Review 2 has no multi-context block on purpose.** Robotics papers usually describe terrains or domain randomization rather than “multi-task”; requiring that wording would filter out exactly the papers the thesis argues about.
- **Safety Gym / MuJoCo terms are in Block R** because the author decided that 3D benchmark environments count as “3D environments” (an earlier draft excluded generic benchmark agents such as Safety Gym’s Point and Car).
- **LLM work is excluded** by the author’s decision: the thesis is scoped to sequential decision-making and control, not LLM fine-tuning (Safe RLHF would otherwise count as F1). Multi-agent RL is excluded as out of scope.

Iteration history (all before screening):

1. **Recall fix.** The first Block A used only the four exact phrases. A recall check against 13 known relevant papers (table below) showed it missed most explicit multi-task / meta constrained RL papers, whose titles put a word in between (“Constrained *Multi-Task* Reinforcement Learning”, “Safe *In-Context* RL”). The title co-occurrence rule was added to Block A, and meta, robust, out-of-distribution and “multiple tasks” were added to Block B.
2. **Precision fixes.** Inspection of the arXiv results showed three sources of noise: (a) the arXiv API stems words (“generalization” matches “general”, “contextual” matches “context”), so 44% of Review 1 hits contained none of the actual terms; (b) “robust” anywhere added about 290 papers, mostly robust control, so it was restricted to the title; (c) an abstract co-occurrence rule for Block A (CMDP / “safety constraint” / “cost budget” with RL) was tried and dropped: low precision, and no known paper needed it.
3. **Scope fix.** LLM and multi-agent terms were added as a NOT block.

The arXiv results were filtered by script to exact term matches, so the logic is identical across all three databases.

Recall check with the final strings (arXiv):

| Known paper | arXiv ID | Review 1 | Review 2 | Note |
| --- | --- | --- | --- | --- |
| Zeng et al., Constrained Multi-Task RL | 2405.02456 | found | – | no robotics/3D terms in abstract |
| CDCP (multi-task offline safe RL) | 2607.03903 | found | – |  |
| C-MAML | 2406.14047 | found | found |  |
| Safe In-Context RL (SCARED) | 2509.25582 | found | – |  |
| Ni & Kamgarpour, Constrained Meta RL | 2601.21845 | found | found |  |
| Cho & Sun, Constrained Meta-RL | 2312.10230 | found | found |  |
| CMDP-within-online (Meta-SRL) | 2405.16601 | found | – |  |
| Mankowitz et al., R3C | 2010.10644 | found | found |  |
| Queeney & Benosman | 2301.12593 | found | – | uses MuJoCo, abstract does not say so |
| SPiDR | 2509.18648 | found | found |  |
| Lee et al. (ETH), CRL for legged locomotion | 2309.15430 | – | found | expected: no multi-context terms |
| CaT (Constraints as Terminations) | 2403.18765 | – | found | expected: no multi-context terms |
| Kim et al. (KAIST), rewards + constraints | 2308.12517 | – | – | abstract uses no constrained-RL terms |

Two known papers cannot be reached by an abstract-level search (Queeney & Benosman for Review 2; Kim et al. for both). Snowballing was meant to catch these; because it was not done, they are known misses.

## Final search strings, dates and hit counts

All searches were run on 23 November 2026, restricted to 2017–2026, English, journal articles and conference papers (arXiv: all preprints).

| Source | Run | Review 1 hits | Review 2 hits | Notes |
| --- | --- | --- | --- | --- |
| arXiv (API) | 2026-11-23, \~11:21 UTC, by Claude | 580 (171 after exact-term filter) | 421 (364 after filter) | filter removed 368 / 10 stemming-only matches and 41 / 47 LLM or multi-agent papers |
| Scopus | 2026-11-23, by the author (date to confirm) | 349 | 586 | first export had only 10 rows and no abstracts; re-exported in full with abstracts |
| IEEE Xplore | 2026-11-23, by the author (date to confirm) | 142 | 314 | year filter not applied in the UI; pre-2017 records removed in processing; 6 records failed the exact-term check |

IEEE and Scopus records were also passed through the same exact-term filter (title + abstract) and year window as arXiv.

Scopus, Review 1:

```
( TITLE-ABS("constrained reinforcement learning" OR "safe reinforcement learning" OR "constrained RL" OR "safe RL") OR ( TITLE(constrained OR safe OR safety OR constraint OR constraints) AND TITLE("reinforcement learning" OR RL) ) )
AND ( TITLE-ABS("multi-task" OR "meta-reinforcement" OR contextual OR "domain randomization" OR generalization OR meta OR "meta-learning" OR "out-of-distribution" OR "multiple tasks") OR TITLE(robust) )
AND NOT TITLE-ABS("language model*" OR LLM OR LLMs OR RLHF OR jailbreak* OR VLA OR "vision-language" OR "multi-agent" OR multiagent)
AND PUBYEAR > 2016 AND PUBYEAR < 2027 AND ( LIMIT-TO(DOCTYPE,"cp") OR LIMIT-TO(DOCTYPE,"ar") ) AND ( LIMIT-TO(LANGUAGE,"English") )
```

Scopus, Review 2:

```
( TITLE-ABS("constrained reinforcement learning" OR "safe reinforcement learning" OR "constrained RL" OR "safe RL") OR ( TITLE(constrained OR safe OR safety OR constraint OR constraints) AND TITLE("reinforcement learning" OR RL) ) )
AND TITLE-ABS(robot* OR locomotion OR manipulation OR quadruped OR humanoid OR drone OR "sim-to-real" OR "Safety Gym" OR "Safety-Gymnasium" OR MuJoCo OR "Isaac Gym" OR PyBullet OR 3D)
AND NOT TITLE-ABS("language model*" OR LLM OR LLMs OR RLHF OR jailbreak* OR VLA OR "vision-language" OR "multi-agent" OR multiagent)
AND PUBYEAR > 2016 AND PUBYEAR < 2027 AND ( LIMIT-TO(DOCTYPE,"cp") OR LIMIT-TO(DOCTYPE,"ar") ) AND ( LIMIT-TO(LANGUAGE,"English") )
```

IEEE Xplore (Command Search) uses the same logic with `"Document Title":` and `"Abstract":` field tags in place of TITLE / TITLE-ABS; filters: years 2017–2026, Conferences + Journals. The full IEEE strings are in `search_log.md` section 4.

arXiv API, Review 1 (run as a superset; NOT block and exact matching applied afterwards by script):

```
((ti:"constrained reinforcement learning" OR abs:"constrained reinforcement learning" OR ti:"safe reinforcement learning" OR abs:"safe reinforcement learning" OR ti:"constrained RL" OR abs:"constrained RL" OR ti:"safe RL" OR abs:"safe RL") OR ((ti:constrained OR ti:safe OR ti:safety OR ti:constraint OR ti:constraints) AND (ti:"reinforcement learning" OR ti:RL))) AND ((ti:"multi-task" OR abs:"multi-task" OR ti:"meta-reinforcement" OR abs:"meta-reinforcement" OR ti:contextual OR abs:contextual OR ti:"domain randomization" OR abs:"domain randomization" OR ti:generalization OR abs:generalization OR ti:meta OR abs:meta OR ti:"meta-learning" OR abs:"meta-learning" OR ti:"out-of-distribution" OR abs:"out-of-distribution" OR ti:"multiple tasks" OR abs:"multiple tasks") OR (ti:robust)) AND submittedDate:[201701010000 TO 202611232359]
```

The arXiv Review 2 query is identical except that the B block is replaced by the R terms (`ti:robot* OR abs:robot* OR … OR ti:3D OR abs:3D`); see `search_log.md` section 2.

## Deduplication, first-round sampling and the protocol amendment

The final analysis covers every arXiv-available record (171 in Review 1, 364 in Review 2), after a first round on a random sample from all databases showed that half the full texts could not be read.

**Deduplication.** Records from the three sources were merged per review and deduplicated by DOI, then by normalised title (lower-case, alphanumerics only). Where a paper existed both as a preprint and as a published version, the published metadata was kept and the arXiv ID retained. Pools after deduplication: **439 (Review 1)** and **756 (Review 2)**.

**First round (all sources, sampled).** To keep the work manageable, a random sample of 150 records per review was drawn from the deduplicated pools before any screening (Python `random.Random`, seed `20261123-review1` / `20261123-review2`, records sorted by title first). 7 papers fell in both samples. Title/abstract screening passed 61 (Review 1) and 38 (Review 2), 94 unique papers. Full texts: 42 from arXiv, the rest via open-access pages and the author’s university access in Chrome. 44 of the 94 could not be read automatically (paywalls, bot checks, PDF-only pages), and many browser-based codes were low confidence.

**Amendment: arXiv-only frame, no sampling.** Decided on 23 November 2026, after the first round and before coding any new paper:

- The sampling frame was restricted to records with an arXiv version: 171 of 439 (39%) in Review 1 and 364 of 756 (48%) in Review 2, 479 unique.
- All of them were screened and coded (a census within the frame), so no sampling remains.
- First-round screening decisions and full-text codes for papers inside the frame (123 records) were reused; everything else was new work.
- First-round results, including 23 closed-access papers that were read, are kept as a sensitivity check (workbook tab “First pass (all sources)”).

Rationale: every coded paper is openly available, so examiners can check any decision; arXiv full texts could be processed reliably; and the frame covers the methods community the claim is about. The cost is that non-arXiv work (mostly applied journal papers in energy and control, and IEEE robotics conference papers) is not represented; see Limitations.

## Eligibility criteria and decision rules

A paper is included if it trains a policy with a constrained RL algorithm (C1) on more than one context (C2) and, for Review 2, uses a robot or 3D physics simulation (C3). Screening on title/abstract was liberal (when in doubt, include); the full text made the final call.

**Title/abstract screening codes**

| Code | Meaning |
| --- | --- |
| INC | Plausibly a constrained RL algorithm with an explicit cost threshold, or the safety mechanism is unclear: go to full text |
| E1 | Clearly no learned cost constraint: shield, safety filter, CBF/QP projection, action masking, recovery or backup policy, human intervention, MPC planner, reward-only safety, or “constrained” in another sense (input saturation in ADP, offline-RL support constraints, memory/deadline/scheduling constraints, Lyapunov stability) |
| E2 | Not RL policy learning (metaheuristics, evolutionary or supervised methods, pure planning) |
| E3 | Multi-agent RL |
| E4 | Survey, review, benchmark/toolkit-only, position paper |
| E6 | LLM / foundation-model / RLHF work |

Single-context and non-robotics papers were not excluded at screening; those checks need the full text.

**Full-text criteria (in order; first failure decides)**

- **C1, constrained RL algorithm (else FT-E1).** Safety is an explicit constraint with a threshold or budget on a cost quantity (expected or average cumulative cost, probability of violation, CVaR of cost). Counts: Lagrangian / primal-dual (PPO-Lag, SAC-Lag, RCPO), CPO / PCPO / FOCOPS / CUP / CRPO, P3O or adaptive-multiplier penalties, log-barrier on a cost critic, IPO, Sauté, constraints-as-terminations, constrained meta-RL, offline safe RL with a cost limit, CMDP theory.
- **C2, multi-context training (else FT-E7).** At least two contexts. A context is an episode-level variable, sampled at reset and fixed during the episode, that changes the reward or goal, the cost or threshold, the dynamics (domain randomization), the geometry (terrain, hazard layout, map) or the scenario (load profile, patient, contingency). Initial-state variation or per-step noise alone does not count.
- **C3, robotics / 3D (Review 2 only; else FT-E5).** At least one experiment on a real robot or in a 3D physics simulation of an embodied agent (MuJoCo, Safety Gym / Safety-Gymnasium, Isaac Gym/Sim/Lab, PyBullet, Gazebo, Webots, CARLA, MetaDrive, AirSim, Brax/MJX).
- Other exclusions: FT-E3 multi-agent, FT-E4 survey/benchmark/evaluation-only, FT-E6 LLM, FT-NA full text not available.

**Decision rules for borderline cases** (fixed in the codebook before coding, or settled during adjudication and applied consistently):

1. **Hybrids count.** A constrained RL algorithm combined with a shield or filter is included (author’s decision).
2. **Safety Gym rule.** Safety Gym / Safety-Gymnasium navigation tasks (Goal, Button, Push, Circle) count as multi-context because layouts are randomized each episode, unless the paper states a fixed layout. Velocity tasks and other fixed MuJoCo tasks do not count unless something is randomized.
3. **Theory papers** count for C2 if the formulation has multiple tasks, MDPs or models.
4. **Non-stationarity** counts only if the change is sampled per episode or task.
5. **A separate policy per task** (no shared policy across tasks) is single-context per policy: FT-E7.
6. **One MDP with a continuum of constraints** (semi-infinite CMDP) is not multi-context: FT-E7.
7. **A custom 6-DOF model in MATLAB/Simulink** fails C3 (flagged uncertain).
8. **Review membership.** Papers coded for one review that also belonged to the other got the second decision by rule: C1/C2 failures carry over; a Review 2 include is a Review 1 include; a Review 1 include got a C3 check.

## Coding scheme

Each included paper was placed in one box by coding two axes for the policy that is deployed, judged by what the algorithm actually does rather than only the formula as written.

**Information axis: what the deployed policy receives as input**

| Code | Rule |
| --- | --- |
| C (conditioned) | The input explicitly identifies the context: task ID or one-hot, goal vector, task or dynamics parameters, the constraint threshold, a language instruction describing the task or constraint, or a full map of the context-defining variables |
| B-none (blind) | Nothing in the input reveals the context |
| B-partial (blind) | Onboard sensors partly reveal it (Safety Gym lidar, height scans, camera) |
| B-inferred (blind) | The policy infers it from history (RNN/GRU/LSTM, history encoder, meta-RL adaptation or fine-tuning on the test task, in-context learning) |

- **Mixed rule:** if some varying variables are given and others hidden (for example a velocity command in the observation but randomized terrain and dynamics hidden), the paper is coded B with the subcode for the hidden part.
- **Teacher-student:** the deployed student is coded, not the privileged teacher.

**Scope axis: how the constraint is defined and enforced across contexts**

| Code | Rule |
| --- | --- |
| A-explicit (aggregate) | One constraint on cost pooled across contexts, written as an expectation over contexts |
| A-implicit (aggregate) | Written as a single CMDP, but cost is estimated from a batch mixing contexts with one multiplier or one trust-region constraint |
| P-each (per-context) | Constraint required for each context: stated for all tasks, separate multipliers or thresholds per task, satisfied per task after adaptation, or a state-wise constraint enforced at every state (and so in every context) |
| P-worst (per-context) | Worst case over the context set |

Where formula and implementation disagree, the implementation was coded and a mismatch flag set.

**Box:** F0 = B + A, F1 = C + A, F2 = C + P, F3 = B + P.

**Secondary codes** (included papers): whether the paper frames itself as multi-context (and the term it uses); whether it reports constraint satisfaction per context rather than only averaged; whether it evaluates on out-of-distribution contexts; and the coder’s confidence (high / medium / low). Every code is stored with the evidence location (section, equation, table or page) in the Papers tab.

## Procedure, AI tooling and quality control

All screening and coding were done by AI models working from written rules; the author designed the questions, made the scope decisions, ran the Scopus and IEEE searches and is still to verify a 20% sample. Inter-coder agreement on full-text coding was 81% (Cohen’s κ = 0.69).

**Roles**

| Role | Who | What |
| --- | --- | --- |
| Author | the thesis author | research question, F0–F3 framework, scope decisions (3D counts, hybrids included, LLM excluded, arXiv-only amendment), Scopus and IEEE searches, final verification |
| Lead reviewer | Claude Opus 5.5, in the author’s chat session | protocol and query design, arXiv search, merging, sampling, round-1 screening, codebook, spot checks, consistency review, adjudication, workbook |
| Helper coders | Claude Sonnet 5.5 sub-agents | round-2 screening (2 agents), full-text coding (9 agents over two rounds, plus 1 browser agent), independent second coding (2 agents) |

**Steps**

1. **Round-1 screening.** The lead reviewer screened all 300 sampled titles/abstracts, recording a code and one-line reason for each.
2. **Round-1 full text.** Four helpers coded 68 accessible papers; one helper read 44 paywalled papers in the author’s Chrome with university access (23 read, 21 not; most codes low confidence). Results kept only as a sensitivity check.
3. **Round-2 screening.** Two helpers screened the 356 frame records not yet screened, using written rules plus calibration examples taken from the lead reviewer’s round-1 decisions. The lead reviewer spot-checked 40 random decisions (20 per helper): **39/40 agreement** (the one difference, a monograph let through, would be excluded at full text anyway).
4. **Round-2 full text.** Five helpers coded the 165 new papers that passed screening (one more had been withdrawn from arXiv: FT-NA). Each helper read an automatically extracted excerpt of the arXiv full text: the opening of the paper (about 3,000 characters) plus ±250-character windows around keywords for constraints (Lagrange, threshold, budget, CMDP), contexts (randomization, terrain, layout, context, per-task, worst-case), inputs (observation, privileged, history) and environments (simulator names, real robot), capped at about 2,500 words (3,500 in round 1). Helpers could search the full text for specific terms but never read it whole. Each paper produced one structured record with evidence locations.
5. **Consistency review.** The lead reviewer merged all records, corrected two information-axis codes (budget or constraint text given as input means conditioned), and added missing decisions for 10 papers belonging to both reviews (rule 8 in the decision rules).
6. **Independent second coding.** A second helper, blind to the first codes, re-coded all 41 low-confidence includes plus 20 randomly chosen other full-text decisions (seed 2026): 61 papers, 68 paper–review pairs.
7. **Adjudication.** The lead reviewer resolved all 13 disagreements (12 papers): the second coder was upheld for 5 papers, the first for 7. The reason for each is recorded in the workbook.
8. **Author verification (pending).** A random 20% of included papers (21 papers, seed 20261123) is listed in the “Verify (20%)” tab for the author to code independently.

**Agreement (first vs second coder)**

| Subset | Pairs | Same final label | Cohen’s κ (F0–F3 + excluded) |
| --- | --- | --- | --- |
| All checked | 68 | 81% (55) | 0.69 |
| Random sample only | 23 | 83% (19) | 0.76 |
| Include vs exclude only | 68 | 91% (62) | – |

Disagreements concentrated on three questions: whether a velocity command or goal in the observation makes a policy conditioned when terrain or dynamics stay hidden (resolved by the mixed rule: blind); whether threshold-conditioned offline methods pool the constraint (resolved by implementation: aggregate when one multiplier covers all thresholds); and whether Safety Gym layouts were randomized when a paper does not say (resolved by the Safety Gym rule).

**Tooling.** arXiv via the export.arxiv.org API; PDFs from arxiv.org converted with pdftotext; Python scripts for filtering, deduplication, sampling, excerpt extraction, merging and tallying; the workbook built with openpyxl and recalculated with LibreOffice. Percentages carry Wilson score 95% confidence intervals. The processing scripts ran in Claude’s workspace and are not among the delivered files.

## Results

Blind, aggregate formulations (F0) dominate: 87% of included robotics/3D papers and 54% of the general set. Conditioned per-context formulations (F2) are rare in both.

**Selection flow (arXiv frame)**

| Stage | Review 1 | Review 2 |
| --- | --- | --- |
| Records identified, all databases, after deduplication | 439 | 756 |
| Records with an arXiv version (frame) | 171 | 364 |
| Excluded at title/abstract screening | 100 | 202 |
|  E1 no learned cost constraint | 90 | 175 |
|  E2 not RL policy learning | 2 | 2 |
|  E3 multi-agent | 3 | 3 |
|  E4 survey/benchmark | 5 | 22 |
| Full texts assessed | 71 | 162 |
| Excluded at full text | 30 | 85 |
|  FT-E1 no constrained RL algorithm | 12 | 30 |
|  FT-E7 single context | 17 | 50 |
|  FT-E5 not robotics/3D | – | 3 |
|  FT-E4 evaluation-only | 0 | 1 |
|  FT-NA withdrawn from arXiv | 1 | 1 |
| **Included** | **41** | **77** |

The same withdrawn paper (arXiv 2505.08179) appears in both reviews. Most records drop out for lack of a learned cost constraint: “safe RL” and “constrained” are broad terms, and most hits enforce safety with shields, filters, barrier functions or reward penalties.

**Main result: formulation of included papers (Wilson 95% CI)**

| Box | Review 1 (general), n = 41 | Review 2 (robotics / 3D), n = 77 |
| --- | --- | --- |
| F0 blind, aggregate | 22 (54%, 39–68%) | 67 (87%, 78–93%) |
| F1 conditioned, aggregate | 1 (2%, 0–13%) | 2 (3%, 1–9%) |
| F2 conditioned, per-context | 4 (10%, 4–23%) | 2 (3%, 1–9%) |
| F3 blind, per-context | 14 (34%, 22–49%) | 6 (8%, 4–16%) |

In Review 1, F3 consists mainly of constrained meta-RL papers (task inferred at test time, constraint per task) and robust or worst-case constraint papers. Papers that explicitly frame themselves as multi-task almost always keep the task hidden from the policy, so the earlier expectation that multi-task constrained RL is mostly F2 is **not** supported.

**Secondary codes (included papers)**

| Code | Review 1 (n = 41) | Review 2 (n = 77) |
| --- | --- | --- |
| Frames itself as multi-context | 30 (73%) | 23 (30%) |
|  of which F0 papers | 11 of 22 (50%) | 15 of 67 (22%) |
| Reports constraint satisfaction per context | 18 (44%) | 15 (19%) |
| Evaluates out-of-distribution | 21 (51%) | 16 (21%) |

The Review 2 figures directly support the motivating claim: most robotics constrained RL trains over many contexts, but only 30% frame it as multi-context (22% of F0 papers) and only 19% check safety per context.

**Sensitivity analyses**

| Check | Review 1 | Review 2 |
| --- | --- | --- |
| Exclude papers multi-context only via Safety Gym layouts (3 / 16 papers) | n = 38: F0 50%, F1 3%, F2 11%, F3 37% | n = 61: F0 84%, F1 3%, F2 3%, F3 10% |
| Closed-access papers included in round 1 (not in the frame) | 8 included, all F0 | 2 included, both F0 |

Neither check changes the conclusion. The Safety Gym flag is keyword-based (included papers whose only recorded context variation is Safety Gym layout randomization). The closed-access papers suggest the arXiv-only frame, if anything, understates F0.

## Limitations and threats to validity

The main threats are the arXiv-only frame, AI-based coding from excerpts, and the post hoc protocol amendment; each has a mitigation or a reported sensitivity check, and the thesis should state them plainly.

| Threat | Effect | Mitigation / what to report |
| --- | --- | --- |
| arXiv-only frame (39% / 48% of the pools) | Under-represents applied journal work and IEEE robotics conference papers without preprints | State the frame upfront; report the round-1 closed-access check (all 10 included were F0, so F0 is likely understated) |
| Protocol amendment after the first round | Could look like tuning the sample to results | Report it as an amendment made for full-text access, decided before coding any new paper; keep round-1 results as a sensitivity check |
| AI screening and coding | Model errors, consistent misreadings | Written codebook; lead-reviewer spot check (39/40); blind second coding (81%, κ 0.69); adjudication with recorded reasons; author’s 20% verification (pending) |
| Coding from excerpts, not full reading | A key detail outside the excerpt can be missed | Targeted full-text searches allowed; low-confidence calls re-coded independently |
| Safety Gym rule | Layout randomization assumed unless a paper says otherwise | Rule stated; sensitivity analysis without these papers (conclusion unchanged) |
| Keyword-based Safety Gym flag | Approximate subset for the sensitivity check | Describe it as approximate |
| Search terms on title/abstract only | Papers that describe constraints or environments only in the body are missed (e.g. Kim et al., Queeney & Benosman) | Recall check reported; snowballing would reduce this but was not done |
| No snowballing | Known misses stay missed | Report as a limitation, or do it before submission |
| Broad terms, low precision | 302 of 535 frame records excluded at screening | Not a bias in itself; screening reasons reported |
| Moderate sample sizes (41 / 77) | Wide intervals, especially Review 1 | Report Wilson CIs; make only claims the intervals support |
| Single adjudicator (an AI model) | Adjudication itself unchecked | Reasons recorded per disagreement; author can review them in the Coder agreement tab |
| Search period ends 23 Nov 2026 | Later work not covered | State the date |

## Guidance for writing it up

This analysis supports a motivating claim in Section 3.2; it is background, not the thesis’s main contribution, so it should be described precisely and claimed modestly.

**Naming.** Call it a “systematic mapping of arXiv-available literature” or a “structured literature analysis”. Do not call it a systematic literature review, and do not imply PRISMA compliance beyond reporting a PRISMA-style selection flow.

**Claims the data support**

- Blind, aggregate formulations (F0) dominate constrained RL work, most strongly in robotics and 3D environments (87%, 95% CI 78–93%).
- Conditioned, per-context formulations (F2) are rare in both sets (10% and 3%).
- Most robotics constrained RL trains over many contexts (terrains, randomized dynamics, layouts) without framing itself as multi-context (30% do), and few papers check safety per context (19%).
- Explicitly multi-task / meta constrained RL mostly keeps the task hidden (F3 is the second-largest box in Review 1, 34%).

**Claims to avoid**

- A ranking of F1, F2 and F3 in Review 2 (small counts, overlapping intervals).
- Statements about the whole literature without the arXiv qualifier.
- That multi-task constrained RL is mostly F2 (the data show the opposite).
- That papers were screened or coded by the author.

**Required disclosures**

- AI assistance: screening, full-text coding, second coding and adjudication were performed by Claude models (Opus 5.5 as lead reviewer, Sonnet 5.5 as helper and second coder) using a written codebook; the author designed the study, made the scope decisions, ran two of the three database searches and verified a 20% random sample (once done). Check the university’s rules on declaring AI use.
- The protocol amendment and its reason.
- The Safety Gym rule and the sensitivity analysis.
- That snowballing was not performed (unless the author does it).

**Suggested structure for the methods paragraph(s):** research question and the 2×2 framework → two reviews and why Review 2 has no multi-context terms → sources and strings (strings in an appendix) → query development and recall check → deduplication and the arXiv-only frame (with the amendment) → criteria and decision rules → coding scheme → AI-assisted procedure and agreement → results table with CIs → sensitivity checks → limitations.

**Suggested appendix material:** full search strings (Scopus, IEEE, arXiv), the recall-check table, the codebook rules, the selection-flow table, and the Papers sheet (or a citation of it as supplementary data).

## Open items the author must still do

Four items are open; until they are done, the write-up must not describe them as completed.

- [ ] Code the 21 papers in the “Verify (20%)” tab independently and report the agreement rate (the tab computes it).
- [ ] Confirm the dates the Scopus and IEEE Xplore searches were run (recorded as 23 November 2026) and their hit counts (Scopus 349 / 586, IEEE 142 / 314).
- [ ] Decide on snowballing: either do one round of backward/forward snowballing on the included papers (it would recover at least Kim et al. 2023 and Queeney & Benosman 2023 for Review 2), or report its absence as a limitation.
- [ ] Show the supervisor the frame (arXiv-only mapping, amendment, sensitivity checks) and check the university’s AI-use disclosure rules.

## File inventory

The workbook is the record of every decision; the other files document the search.

| File | Contents |
| --- | --- |
| `literature_mapping.xlsx`, tab Summary | The 8 percentages with Wilson CIs, sensitivity table, secondary codes, selection flow and exclusion reasons (all formulas over the Papers tab) |
| `literature_mapping.xlsx`, tab Methods | Short methods text: databases, blocks, amendment, criteria, coding, procedure |
| `literature_mapping.xlsx`, tab Papers | All 479 frame papers: arXiv ID, title, venue, review membership, screening decision and reason, full-text decision per review, box, axis subcodes with evidence, C1/C2/C3 evidence, secondary codes, confidence, Safety Gym flag, second-coder label, adjudication notes |
| `literature_mapping.xlsx`, tab Coder agreement | First vs second coder per paper–review pair, final label and resolution reason; agreement and κ |
| `literature_mapping.xlsx`, tab Verify (20%) | 21 randomly drawn included papers with yellow columns for the author’s own codes |
| `literature_mapping.xlsx`, tab First pass (all sources) | Round-1 sample decisions (94 papers, incl. closed-access) and the closed-access sensitivity counts |
| `search_log.md` | Search logic, exact strings for arXiv, Scopus and IEEE Xplore, arXiv counts, string development, recall check |
| Scopus and IEEE CSV exports (author’s uploads) | Raw search results as exported on 23 November 2026 |
| `pdfs_needed.md`, `dois_needed.txt` | Round-1 working lists of inaccessible papers (superseded by the amendment) |
