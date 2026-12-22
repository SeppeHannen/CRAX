"""Stage 1 of the thesis's tuning (Appendix C): 36 runs of PPO-Lagrange under Uniform sampling.

    .venv/bin/python -m training.experiments.snellius scripts/experiments/thesis_tuning_learner.py --account <account> --partition gpu_a100 --time 03:30:00

When they have ended: ``python -m training.stored_policies --group tuning_learner --evaluations tuning``,
then ``python -m training.results.tuning --group tuning_learner`` names the chosen settings and SCG's
return threshold. The definitions of the next stages take them (``training/experiments/thesis.py``).
"""
from training.experiments.thesis import tuning_of_the_learner

EXPERIMENT = tuning_of_the_learner()
