"""The integrator's targets of a per-context multiplier, and the metrics that say
how well a function followed them.

A per-context multiplier is a function λ(ω) = relu(g(ω)) moved by PPO-Lagrange's
integrator, projected onto a function class: after a round every transition names
the unclipped update its context's multiplier should take from the previous
projected value λ_old(ω_t) ≥ 0,

    z_t = λ_old(ω_t) + rate · (c_t − d),

and the unconstrained function g is fitted to those targets by squared error
(``network.py``). Because squared error averages within each context before the
positive-part projection is applied to g(ω), the population minimizer is
``relu(λ_old(ω) + rate · (E[c | ω] − d))`` with no Jensen floor on safe contexts.
"""
from __future__ import annotations

from typing import Dict

import jax
import jax.numpy as jnp


def integrator_targets(current: jax.Array, costs: jax.Array, budget_per_step: float, rate: float) -> jax.Array:
    """Where the integrator asks each transition's unprojected multiplier to move: ``λ + rate·(c − d)``."""
    return current + rate * (costs - budget_per_step)


def multiplier_metrics(per_transition: jax.Array, predicted: jax.Array, targets: jax.Array) -> Dict[str, jax.Array]:
    """The ``training/*`` metrics of a fitted multiplier, over the round's transitions under the
    *updated* function (so ``lambda_lagr`` is the λ the batch was weighted by on average,
    comparable to a scalar arm's).

    ``lambda_lagr`` mean and ``lambda_lagr/{std,min,max}``, the spread across contexts of the
    projected multiplier ``per_transition = relu(predicted)``; ``lambda_lagr/fit_error`` the root
    mean squared distance between the unconstrained network output ``predicted`` and ``targets``
    after the fit; and ``lambda_lagr/target_spread`` the targets' standard deviation over the batch.
    The targets vary for two reasons: between contexts, because their multipliers differ, and within
    a context, because a target is one transition's cost and costs scatter by ``rate · std(c)``
    around their mean. The fit resolves the first and lands on the mean of the second, so
    ``fit_error`` well below ``target_spread`` means the function holds the contexts' multipliers
    apart; ``fit_error`` near ``target_spread`` means it does not (one context, or a function class
    that cannot separate the contexts mixed).
    """
    return {
        "lambda_lagr": jnp.mean(per_transition),
        "lambda_lagr/std": jnp.std(per_transition),
        "lambda_lagr/min": jnp.min(per_transition),
        "lambda_lagr/max": jnp.max(per_transition),
        "lambda_lagr/fit_error": jnp.sqrt(jnp.mean(jnp.square(predicted - targets))),
        "lambda_lagr/target_spread": jnp.std(targets),
    }
