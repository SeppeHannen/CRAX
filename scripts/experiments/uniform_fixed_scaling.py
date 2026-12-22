"""Step 2.2 of docs/PLAN.md: does Uniform learn as well with fixed sensor limits as with running statistics?

    .venv/bin/python -m training.experiments.snellius scripts/experiments/uniform_fixed_scaling.py --account <account> --partition gpu_a100 --time 03:00:00

After 78 rounds, Uniform with fixed sensor limits (W&B group ``curricula_trial_fixed_scaling``) had a
lower return than with running statistics, most of all with more hazards than in training
(docs/README.md, *Open issues*). These two runs have the full 780 rounds, so that they can be compared
with the arms ``f2_torque`` and ``f3_torque`` of W&B group ``turn_actuator_500M``: the same seed and
learner settings, 128 episodes per test, and running statistics instead of fixed limits.
The settings are not tuned. No result of the thesis comes from here.
"""
from training.experiments import Arm, Experiment
from training.experiments.thesis import COMMON, LearnerSetting

EXPERIMENT = Experiment(
    group="uniform_fixed_scaling_500M",
    common=(*COMMON, *LearnerSetting(5e-4, 1.0).flags, "--context_distribution", "uniform"),
    arms=(
        Arm("uniform_f2", ("--policy_context", "told")),
        Arm("uniform_f3", ("--policy_context", "blind")),
    ),
)
