"""The empirical analysis of the thesis (Chapter 5): from the evaluation data of a study to every table and figure.

A ``Study`` (``study.data``) holds the evaluations E1 to E4 and the multiplier variation of every run. The context
space, the four measures, the statistics over runs and every table and figure are computed from it by this package,
so the mock-ups from synthetic data (``study.synthetic``) and the results from real data come from the same code.

The package imports numpy and matplotlib only, never jax: it reads evaluation data and does not run a policy.
"""
