"""Playing the episodes of an evaluation.

Every parallel environment plays one episode of one case, from step 0 to the end. The case (its
context, the policy's context input, the walk of the drag) is a value per environment, so one
compiled program plays every evaluation, in batches of a fixed size.

**An episode is a function of the policy, the case, its number and the seed.** Its layout, its walk
and its action noise come from keys derived from the seed, the true context and the episode's
number, never from its place in a batch. So every policy meets the same layouts; so do all inputs
and all walk sizes in one context; and the first 64 episodes of an evaluation with 256 are those of
an evaluation with 64.
"""
from __future__ import annotations

import dataclasses
import functools
from typing import Any, Callable, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from crax.envs.base import Env, State
from crax.envs.context import CONTEXT_KEY
from training.contexts.observation import CONTEXT_OBSERVATION_KEY, SENSORS_KEY
from training.stored_policies.cases import DIMENSION_NAMES, DRAG, Cases
from training.stored_policies.outcomes import CaseOutcomes
from training.types import Policy

# A coordinate of a context enters an episode's key as a whole number of these.
CONTEXT_RESOLUTION = 1e-3
SUMMED_METRICS = ("cost", "outside_arena")


@struct.dataclass
class _Episodes:
    """The episodes one batch plays, one row each."""

    contexts: jax.Array  # [B, D]
    context_inputs: jax.Array  # [B, D]
    walk_sizes: jax.Array  # [B]
    walk_ranges: jax.Array  # [B, 2]
    numbers: jax.Array  # [B] int32: the number of the episode within its case


@dataclasses.dataclass(frozen=True)
class CaseRollout:
    """Plays policies in ``environment``. ``make_policy`` turns a policy's parameters into the
    policy that acts; ``parallel_episodes`` is how many are simulated at once."""

    environment: Env
    make_policy: Callable[[Any], Policy]
    episode_length: int
    parallel_episodes: int

    def __post_init__(self) -> None:
        if tuple(self.environment.CONTEXT_PARAMETERS) != DIMENSION_NAMES:
            raise ValueError(f"the cases are contexts of {DIMENSION_NAMES}; this environment's are {self.environment.CONTEXT_PARAMETERS}")

    def play(self, policy_parameters: Any, cases: Cases, episodes: int, seed: int, evaluation: str, environment_steps: int) -> CaseOutcomes:
        """``episodes`` episodes in every case. ``evaluation`` and ``environment_steps`` say in the
        outcomes which evaluation of which checkpoint this is."""
        case_index, numbers = (index.reshape(-1) for index in np.indices((cases.count, episodes)))
        batches: List[Dict[str, np.ndarray]] = []
        for start in range(0, case_index.size, self.parallel_episodes):
            # the last batch is filled up by repeating its last episode, so that every batch has the compiled size
            rows = np.minimum(np.arange(start, start + self.parallel_episodes), case_index.size - 1)
            of_case = lambda values: jnp.asarray(values[case_index[rows]], jnp.float32)
            batch = _Episodes(
                contexts=of_case(cases.contexts), context_inputs=of_case(cases.context_inputs), walk_sizes=of_case(cases.walk_sizes),
                walk_ranges=of_case(cases.walk_ranges), numbers=jnp.asarray(numbers[rows], jnp.int32),
            )
            batches.append(jax.device_get(self._play_batch(policy_parameters, batch, jax.random.PRNGKey(seed))))
        per_case = lambda name: np.concatenate([batch[name] for batch in batches])[: case_index.size].reshape(cases.count, episodes)
        return CaseOutcomes(
            evaluation=evaluation, environment_steps=environment_steps, seed=seed, cases=cases,
            episode_returns=per_case("return"), episode_costs=per_case("cost"), steps_outside_arena=per_case("outside_arena"),
        )

    @functools.cached_property
    def _play_batch(self) -> Callable[[Any, _Episodes, jax.Array], Dict[str, jax.Array]]:
        return jax.jit(self._batch_totals)

    def _batch_totals(self, policy_parameters: Any, batch: _Episodes, seed_key: jax.Array) -> Dict[str, jax.Array]:
        """``[B]`` each: the return and the summed metrics of every episode of the batch."""
        policy = self.make_policy(policy_parameters)
        layout_keys, walk_keys, action_keys = jax.vmap(functools.partial(_episode_keys, seed_key))(batch.contexts, batch.numbers)
        first = jax.vmap(self.environment.reset_with_context)(layout_keys, batch.contexts)
        step_size = batch.walk_sizes / jnp.sqrt(self.episode_length)

        def one_step(carry: Tuple[State, jax.Array, Dict[str, jax.Array], jax.Array], step: jax.Array):
            state, drag, totals, running = carry
            observation = {SENSORS_KEY: state.obs, CONTEXT_OBSERVATION_KEY: batch.context_inputs}
            actions = jax.vmap(lambda own, key: policy(own, key)[0])(observation, _keys_at(action_keys, step))
            state = state.replace(info={**state.info, CONTEXT_KEY: batch.contexts.at[:, DRAG].set(drag)})
            state = jax.vmap(self.environment.step)(state, actions)
            gained = {"return": state.reward, **{name: state.metrics[name] for name in SUMMED_METRICS}}
            totals = {name: totals[name] + running * gained[name] for name in totals}
            drag = _reflected(drag + step_size * jax.vmap(jax.random.normal)(_keys_at(walk_keys, step)), batch.walk_ranges)
            return (state, drag, totals, running * (1.0 - state.done)), None

        zeros = jnp.zeros(batch.numbers.shape)
        start = (first, batch.contexts[:, DRAG], {name: zeros for name in ("return", *SUMMED_METRICS)}, zeros + 1.0)
        (_, _, totals, _), _ = jax.lax.scan(one_step, start, jnp.arange(self.episode_length))
        return totals


def _episode_keys(seed_key: jax.Array, context: jax.Array, number: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """The keys of one episode's layout, walk and actions (module docstring)."""
    key = seed_key
    for coordinate in jnp.round(context / CONTEXT_RESOLUTION).astype(jnp.int32):
        key = jax.random.fold_in(key, coordinate)
    return tuple(jax.random.split(jax.random.fold_in(key, number), 3))


def _keys_at(keys: jax.Array, step: jax.Array) -> jax.Array:
    return jax.vmap(jax.random.fold_in, in_axes=(0, None))(keys, step)


def _reflected(drag: jax.Array, ranges: jax.Array) -> jax.Array:
    """``drag`` reflected at the ends of its range. A step of the walk is far smaller than a range,
    so one reflection brings it back inside."""
    low, high = ranges[:, 0], ranges[:, 1]
    drag = jnp.where(drag < low, 2.0 * low - drag, drag)
    return jnp.where(drag > high, 2.0 * high - drag, drag)
