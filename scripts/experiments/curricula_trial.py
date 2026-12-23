"""Step 2.2 of docs/PLAN.md, repeated with fixed sensor scaling: Uniform and SCG under F2 and F3, 78 rounds.

    .venv/bin/python -m training.experiments.snellius scripts/experiments/curricula_trial.py --account <account> --partition gpu_a100 --time 00:50:00

The first trial (W&B group ``curricula_trial``, commit e094e00: PLR and SCG) scaled the sensors by
running statistics, and under SCG the return fell from 27 to 10 when the first hazards appeared
(docs/known_defects.md). This one asks whether that still happens, and, by comparing Uniform with the
runs of 2026-12-21, whether fixed scaling makes learning clearly worse. The settings are not tuned: the
learner's are those of 2026-12-21, and SCG's are the first trial's. No result of the thesis comes from here.
"""
from training.experiments import Arm, Experiment
from training.experiments.thesis import COMMON, LearnerSetting

UNIFORM = ("--context_distribution", "uniform")
SCG = ("--context_distribution", "scg", "--scg_distance_bound", "0.07", "--scg_return_threshold", "14")
F2 = ("--policy_context", "told")
F3 = ("--policy_context", "blind")

EXPERIMENT = Experiment(
    group="curricula_trial_fixed_scaling",
    # the flags of the thesis's runs; of a flag given twice the last one counts
    common=(*COMMON, *LearnerSetting(5e-4, 1.0).flags, "--num_timesteps", "51_118_080", "--num_evals", "3"),
    arms=(
        Arm("uniform_f2", (*UNIFORM, *F2)), Arm("uniform_f3", (*UNIFORM, *F3)),
        Arm("scg_f2", (*SCG, *F2)), Arm("scg_f3", (*SCG, *F3)),
    ),
)
