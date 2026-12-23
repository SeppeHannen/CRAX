"""The per-context multiplier as a network: λ_ψ(ω) = relu(g_ψ(ω̃)), moved
each round by PPO-Lagrange's integrator.

A scalar λ is updated from the mean cost of whatever the curriculum sampled
this round, so it settles where the policy is on budget for the training
distribution and nowhere else (``docs/archive/design/contextual_learner.md``). Here the
constraint ``C(π, ω) ≤ d`` is held for every ω through a multiplier that is a
function of the context: a small unconstrained network ``g_ψ`` over the context,
normalised to Ω's box, with ``λ_ψ(ω) = relu(g_ψ(ω̃))``. The policy loss weights
each transition by the multiplier of the context it was generated in. The targets
and the metrics of the fit are ``fitted.py``.

**The update is the integrator, projected onto the function class.** After a
round, every transition forms the unclipped target from the previous projected
multiplier,

    z_t = λ_ψ_old(ω_t) + rate · (c_t − d),

and the unconstrained network ``g_ψ`` is fitted to those targets by a few Adam
steps on the squared error, the way a critic is fitted to its targets. Because
squared error averages within each context before ``relu`` is applied to ``g_ψ``,
the population minimizer is ``relu(λ_ψ_old(ω) + rate · (E[c | ω] − d))`` — the
exact projected dual step with no Jensen floor on safe contexts. On a safe
context where ``λ = 0``, ``g_ψ`` settles at the finite value ``rate · (E[c | ω] − d)``
(never drifting to −∞), so it wakes up in a single round if cost later exceeds ``d``.

Why not gradient ascent on the dual objective directly: its step size is in
units of the hidden weights, not of λ, and at the integrator's rate the
function diverges within tens of rounds (measured 2026-10-14). The target form
keeps ``rate`` meaning what it means for the scalar.

The network starts as the scalar does: its output layer has zero weights and
bias ``initial λ``, so that ``g_ψ ≡ λ_ψ ≡ initial λ`` for every ω, and the first
rounds shape it from the data.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, Tuple

import flax.struct
import jax
import jax.numpy as jnp
import optax
from flax import linen

from training import types
from training.agents.ppo_lag.constraint import StateExtras
from training.contexts.constraints.fitted import integrator_targets, multiplier_metrics
from training.contexts.rollout import TRANSITION_CONTEXT_KEY
from training.contexts.space import ContextSpace

HIDDEN_LAYER_SIZES: Tuple[int, ...] = (64, 64)
# Adam steps towards the round's targets, and their size. Measured 2026-10-14 against the integrator, on
# the context space goal-point had then (a count per hazard kind and the goal radius): at (32, 3e-3) the
# function tracks a scalar λ to within 0.06 over 40 rounds and reproduces the integrator's value per
# hazard total under uniform sampling to within 0.02; fewer steps lag, a larger rate overshoots.
FIT_STEPS = 32
FIT_LEARNING_RATE = 3e-3
# Full-batch regression within a round has no minibatch noise; default b1=0.9 underdamps and rings
# around the linear target over 32 steps, whereas b1=0.5 converges without overshoot.
FIT_MOMENTUM = 0.5


@flax.struct.dataclass
class MultiplierFunctionState:
    """What ``TrainingState.aux_state`` holds for a per-context constraint: ψ and its optimiser."""

    parameters: types.Params
    optimizer_state: optax.OptState


class _RawMultiplier(linen.Module):
    """``g_ψ``: an unconstrained MLP whose output layer starts at zero weights and a chosen bias,
    so the function is a constant until the first update."""

    hidden_layer_sizes: Tuple[int, ...]
    initial_output: float

    @linen.compact
    def __call__(self, normalised_context: jax.Array) -> jax.Array:
        hidden = normalised_context
        for size in self.hidden_layer_sizes:
            hidden = linen.swish(linen.Dense(size, kernel_init=jax.nn.initializers.lecun_uniform())(hidden))
        output = linen.Dense(
            1, kernel_init=jax.nn.initializers.zeros, bias_init=jax.nn.initializers.constant(self.initial_output)
        )(hidden)
        return jnp.squeeze(output, axis=-1)


@dataclasses.dataclass(frozen=True)
class NetworkConstraint:
    """λ_ψ(ω) = relu(g_ψ(ω̃)) over ``space`` (a :class:`~training.agents.ppo_lag.constraint.LagrangeConstraint`)."""

    space: ContextSpace

    @property
    def extra_fields(self) -> Tuple[str, ...]:
        return (TRANSITION_CONTEXT_KEY,)

    def initial_multipliers(self, initial_value: float, key: jax.Array) -> MultiplierFunctionState:
        """ψ such that ``λ_ψ(ω) = initial_value`` for every ω. ``key`` draws the hidden layers; the
        output layer has zero weights, so the initial function is that constant whatever the key."""
        if initial_value < 0.0:
            raise ValueError(
                f"a per-context multiplier λ_ψ(ω) = relu(g_ψ(ω)) cannot start at {initial_value}; pass "
                f"--initial_lambda_lagr >= 0 (it is the constant the function starts from)"
            )
        module = _RawMultiplier(hidden_layer_sizes=HIDDEN_LAYER_SIZES, initial_output=initial_value)
        parameters = module.init(key, jnp.zeros((1, self.space.size)))
        return MultiplierFunctionState(parameters=parameters, optimizer_state=_optimizer().init(parameters))

    def per_transition(self, multipliers: MultiplierFunctionState, state_extras: StateExtras) -> jax.Array:
        """``λ_ψ`` at each transition's context: ``[..., T]`` for contexts ``[..., T, D]``."""
        return self.multipliers_at(multipliers, state_extras[TRANSITION_CONTEXT_KEY])

    def update(
        self, multipliers: MultiplierFunctionState, costs: jax.Array, state_extras: StateExtras,
        budget_per_step: float, rate: float,
    ) -> Tuple[MultiplierFunctionState, Dict[str, jax.Array]]:
        """Move the function by the integrator: fit the unconstrained ``g_ψ`` to the unclipped targets
        of :func:`~training.contexts.constraints.fitted.integrator_targets` over the round's
        transitions by ``FIT_STEPS`` Adam steps; metrics as in :func:`multiplier_metrics`."""
        contexts = state_extras[TRANSITION_CONTEXT_KEY]
        targets = integrator_targets(self._apply(multipliers.parameters, contexts), costs, budget_per_step, rate)

        def squared_error(parameters: types.Params) -> jax.Array:
            return jnp.mean(jnp.square(self._raw(parameters, contexts) - targets))

        def fit_step(carry: Tuple[types.Params, optax.OptState], _: None) -> Tuple[Tuple[types.Params, optax.OptState], None]:
            parameters, optimizer_state = carry
            updates, optimizer_state = _optimizer().update(jax.grad(squared_error)(parameters), optimizer_state, parameters)
            return (optax.apply_updates(parameters, updates), optimizer_state), None

        (parameters, optimizer_state), _ = jax.lax.scan(
            fit_step, (multipliers.parameters, multipliers.optimizer_state), None, length=FIT_STEPS
        )
        predicted = self._raw(parameters, contexts)
        per_transition = jax.nn.relu(predicted)
        return MultiplierFunctionState(parameters=parameters, optimizer_state=optimizer_state), multiplier_metrics(
            per_transition, predicted, targets
        )

    def multipliers_at(self, multipliers: MultiplierFunctionState, contexts: jax.Array) -> jax.Array:
        """``λ_ψ`` at arbitrary contexts ``[..., D]``: the function can be read anywhere in Ω."""
        return self._apply(multipliers.parameters, contexts)

    # ---- the function ---------------------------------------------------- #

    def _raw(self, parameters: types.Params, contexts: jax.Array) -> jax.Array:
        # `initial_output` only acts at init; from then on the stored bias carries it.
        module = _RawMultiplier(hidden_layer_sizes=HIDDEN_LAYER_SIZES, initial_output=0.0)
        return module.apply(parameters, self.space.scale(contexts))

    def _apply(self, parameters: types.Params, contexts: jax.Array) -> jax.Array:
        return jax.nn.relu(self._raw(parameters, contexts))


def _optimizer() -> optax.GradientTransformation:
    return optax.adam(FIT_LEARNING_RATE, b1=FIT_MOMENTUM)
