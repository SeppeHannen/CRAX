"""Twenty rounds of F2 under Uniform sampling and of F3 under SCG, with the flags of the thesis's runs, to
verify the pipeline end to end on Snellius: compiles, throughput, W&B reachability, checkpoints and the
training log arriving as run files, and two arms starting at once without racing for the view.

    .venv/bin/python -m training.experiments.snellius scripts/experiments/snellius_smoke.py --account <account> --partition gpu_a100 --time 00:40:00

Twenty rounds, because the first whole episodes end after round 13 and SCG makes its first update then.
The settings are not tuned.
"""
from training.experiments import Arm, Experiment
from training.experiments.thesis import COMMON, LearnerSetting

EXPERIMENT = Experiment(
    group="snellius_smoke_v4",
    # the flags of the thesis's runs; of a flag given twice the last one counts
    common=(*COMMON, *LearnerSetting(5e-4, 1.0).flags, "--num_timesteps", "13_107_200", "--num_evals", "2"),
    arms=(
        Arm("uniform_f2", ("--context_distribution", "uniform", "--policy_context", "told")),
        Arm("scg_f3", ("--context_distribution", "scg", "--scg_distance_bound", "0.07", "--scg_return_threshold", "14", "--policy_context", "blind")),
    ),
)
