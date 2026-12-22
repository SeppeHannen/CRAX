"""Step 2.2 of docs/PLAN.md: PLR and SCG on a GPU for the first time, 78 rounds under F2 and F3.

    .venv/bin/python -m training.experiments.snellius scripts/experiments/curricula_trial.py --account <account> --partition gpu_a100 --time 00:50:00

The question is whether both choose contexts as intended, so the settings are not tuned: the learner's
are those of the runs of 2026-12-21, the curricula's are candidates of Appendix C. SCG's return threshold
is half the return those runs levelled off at, so that a run of 78 rounds goes through all of SCG's phases.
No result of the thesis comes from these runs.
"""
from training.experiments import Arm, Experiment
from training.experiments.thesis import COMMON, LearnerSetting

PLR = ("--context_distribution", "plr", "--plr_replay_probability", "0.5")
SCG = ("--context_distribution", "scg", "--scg_distance_bound", "0.07", "--scg_return_threshold", "14")
F2 = ("--policy_context", "told")
F3 = ("--policy_context", "blind")

EXPERIMENT = Experiment(
    group="curricula_trial",
    # the flags of the thesis's runs; of a flag given twice the last one counts
    common=(*COMMON, *LearnerSetting(5e-4, 1.0).flags, "--num_timesteps", "51_118_080", "--num_evals", "3"),
    arms=(Arm("plr_f2", (*PLR, *F2)), Arm("plr_f3", (*PLR, *F3)), Arm("scg_f2", (*SCG, *F2)), Arm("scg_f3", (*SCG, *F3))),
)
