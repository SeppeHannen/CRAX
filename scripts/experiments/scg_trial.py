"""Step 1.7 of docs/PLAN.md: SCG under F2 and F3 for 78 rounds, after the change of its estimates.

    .venv/bin/python -m training.experiments.local scripts/experiments/scg_trial.py

The return and cost of a cell are now estimated from the success and the failure buffer over the same
period (docs/scg_choices.md). That repair was chosen in a simulation whose policies had been trained
under Uniform sampling (docs/experiments/2026-12-23_scg_estimates.md); this trial asks whether SCG also
stays away from contexts with a high cost when the policy learns from what SCG samples. The settings are
those of the SCG arms of ``curricula_trial.py`` and are not tuned. No result of the thesis comes from here.
"""
from training.experiments import Arm, Experiment
from training.experiments.thesis import COMMON, LearnerSetting

EXPERIMENT = Experiment(
    group="scg_trial_two_buffers",
    # the flags of the thesis's runs; of a flag given twice the last one counts
    common=(
        *COMMON, *LearnerSetting(5e-4, 1.0).flags, "--num_timesteps", "51_118_080", "--num_evals", "3",
        "--context_distribution", "scg", "--scg_distance_bound", "0.07", "--scg_return_threshold", "14",
    ),
    arms=(Arm("scg_f2", ("--policy_context", "told")), Arm("scg_f3", ("--policy_context", "blind"))),
)
