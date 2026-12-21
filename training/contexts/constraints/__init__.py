"""The per-context form of PPO-Lagrange's multiplier: λ as a function of the context.

The multiplier network λ_ψ(ω) = softplus(MLP(ω̃)) (``network.py``) is fitted each round to the
integrator's targets (``fitted.py``). ``--constraint network`` on the CLI names it
(``training/contexts/learner.py``).
"""
from training.contexts.constraints.network import MultiplierFunctionState, NetworkConstraint

__all__ = ["MultiplierFunctionState", "NetworkConstraint"]
