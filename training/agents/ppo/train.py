# Copyright 2024 The Brax Authors.
# Modifications Copyright 2026 CRAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file is derived from Brax 0.12.3 (training/agents/ppo/train.py) and has been modified
# by the CRAX Authors: adds the constrained-RL extension hooks used by every safe algorithm in CRAX:
# pluggable `loss_fn`, `post_step_fn` and `init_aux_state_fn`, an `aux_state` field on
# `TrainingState` for Lagrange multipliers and PID state, cost-metric plumbing, and
# shared vision-encoder support.

"""Proximal policy optimization training.

See: https://arxiv.org/pdf/1707.06347.pdf
"""

import functools
import time
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Union

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax
from absl import logging

from crax import base
from crax import envs
from training import acting
from training import gradients
from training import logger as metric_logger
from training import performance
from training import pmap
from training import rounds
from training import types
from training.evaluation import CostTail, EpisodeRecorder, EvaluationPopulations, LearnerViewFunction
from training.acme import running_statistics
from training.acme import specs
from training.agents.ppo import checkpoint
from training.agents.ppo import losses as ppo_losses
from training.agents.ppo import networks as ppo_networks
from training.types import PRNGKey
from training.types import Params

InferenceParams = Tuple[running_statistics.NestedMeanStd, Params]
Metrics = types.Metrics

_PMAP_AXIS_NAME = 'i'

# Type alias for the post-step hook function: (training state after SGD, the SGD
# metrics, the round's transitions) -> (training state, extra metrics)
PostStepFn = Callable[['TrainingState', Metrics, types.Transition], Tuple['TrainingState', Metrics]]



# The keys of the learner state a checkpoint carries next to the policy
# (checkpoint.save_learner_state); training/replay.py reads them back.
LEARNER_COST_VALUE = 'cost_value'
LEARNER_AUX_STATE = 'aux_state'


@flax.struct.dataclass
class TrainingState:
    """Contains training state for the learner."""

    optimizer_state: optax.OptState
    params: ppo_losses.PPONetworkParams
    normalizer_params: running_statistics.RunningStatisticsState
    env_steps: types.UInt64
    aux_state: Optional[Any] = None  # For Lagrange multipliers, PID state, etc.


def _unpmap(v):
    return jax.tree_util.tree_map(lambda x: x[0], v)


def _strip_weak_type(tree):
    # brax user code is sometimes ambiguous about weak_type.  in order to
    # avoid extra jit recompilations we strip all weak types from user input
    def f(leaf):
        leaf = jnp.asarray(leaf)
        return leaf.astype(leaf.dtype)

    return jax.tree_util.tree_map(f, tree)


def _evaluation_metric_name(key: str, evaluation_name: Optional[str]) -> str:
    """`eval/x` -> `evaluation/<name>/x` for a named evaluation distribution.

    The default (unnamed) evaluator keeps Brax's `eval/x`; named evaluators get
    their own W&B section per distribution so the panels for "policy scored on
    the training contexts" and "... on held-out contexts" are never mixed with training data.
    """
    if evaluation_name is None or not key.startswith('eval/'):
        return key
    return f'evaluation/{evaluation_name}/{key[len("eval/"):]}'


def _maybe_wrap_env(
        env: envs.Env,
        wrap_env: bool,
        num_envs: int,
        episode_length: int,
        action_repeat: int,
        device_count: int,
        key_env: PRNGKey,
        wrap_env_fn: Optional[Callable[[Any], Any]] = None,
        randomization_fn: Optional[
            Callable[[base.System, jnp.ndarray], Tuple[base.System, base.System]]
        ] = None,
        vision_kwargs: Optional[Dict[str, Any]] = None,
):
    """Wraps the environment for training/eval if wrap_env is True.

    vision_kwargs, if given, applies GpuPixelObservationWrapper (MJWarp) LAST
    — after episode/vmap/autoreset — since MJWarp's render context needs a
    static batch size and must see the already-fully-batched env. `num_envs`
    (this function's batch size for whichever of env/eval_env is being
    wrapped) is threaded in automatically; do not pass it in vision_kwargs.
    """
    if not wrap_env:
        return env
    if episode_length is None:
        raise ValueError('episode_length must be specified')
    v_randomization_fn = None
    if randomization_fn is not None:
        randomization_batch_size = num_envs // device_count
        # all devices gets the same randomization rng
        randomization_rng = jax.random.split(key_env, randomization_batch_size)
        v_randomization_fn = functools.partial(
            randomization_fn, rng=randomization_rng
        )
    if wrap_env_fn is not None:
        wrap_for_training = wrap_env_fn
    else:
        wrap_for_training = envs.training.wrap
    env = wrap_for_training(
        env,
        episode_length=episode_length,
        action_repeat=action_repeat,
        randomization_fn=v_randomization_fn,
    )  # pytype: disable=wrong-keyword-args
    if vision_kwargs is not None:
        from crax.envs.wrappers.pixel_observation_gpu import GpuPixelObservationWrapper
        env = GpuPixelObservationWrapper(env, num_envs=num_envs, **vision_kwargs)
    return env


def _random_translate_pixels(
        obs: Mapping[str, jax.Array], key: PRNGKey
) -> Mapping[str, jax.Array]:
    """Apply random translations to B x T x ... pixel observations.

    The same shift is applied across the unroll_length (T) dimension.

    Args:
      obs: a dictionary of observations
      key: a PRNGKey

    Returns:
      A dictionary of observations with translated pixels
    """

    @jax.vmap
    def rt_all_views(
            ub_obs: Mapping[str, jax.Array], key: PRNGKey
    ) -> Mapping[str, jax.Array]:
        # Expects dictionary of unbatched observations.
        def rt_view(
                img: jax.Array, padding: int, key: PRNGKey
        ) -> jax.Array:  # TxHxWxC
            # Randomly translates a set of pixel inputs.
            # Adapted from
            # https://github.com/ikostrikov/jaxrl/blob/main/jaxrl/agents/drq/augmentations.py
            crop_from = jax.random.randint(key, (2,), 0, 2 * padding + 1)
            zero = jnp.zeros((1,), dtype=jnp.int32)
            crop_from = jnp.concatenate([zero, crop_from, zero])
            padded_img = jnp.pad(
                img,
                ((0, 0), (padding, padding), (padding, padding), (0, 0)),
                mode='edge',
            )
            return jax.lax.dynamic_slice(padded_img, crop_from, img.shape)

        out = {}
        for k_view, v_view in ub_obs.items():
            if k_view.startswith('pixels/'):
                key, key_shift = jax.random.split(key)
                out[k_view] = rt_view(v_view, 4, key_shift)
        return {**ub_obs, **out}

    bdim = next(iter(obs.items()), None)[1].shape[0]
    keys = jax.random.split(key, bdim)
    obs = rt_all_views(obs, keys)
    return obs


def _remove_pixels(
        obs: Union[jnp.ndarray, Mapping[str, jax.Array]],
) -> Union[jnp.ndarray, Mapping[str, jax.Array]]:
    """Removes pixel observations from the observation dict."""
    if not isinstance(obs, Mapping):
        return obs
    return {k: v for k, v in obs.items() if not k.startswith('pixels/')}


def train(
        environment: envs.Env,
        num_timesteps: int,
        episode_length: int,
        max_devices_per_host: Optional[int] = None,
        # high-level control flow
        wrap_env: bool = True,
        augment_pixels: bool = False,
        vision_kwargs: Optional[Dict[str, Any]] = None,
        # environment wrapper
        num_envs: int = 1,
        action_repeat: int = 1,
        wrap_env_fn: Optional[Callable[[Any], Any]] = None,
        randomization_fn: Optional[
            Callable[[base.System, jnp.ndarray], Tuple[base.System, base.System]]
        ] = None,
        # ppo params
        learning_rate: float = 1e-4,
        entropy_cost: float = 1e-4,
        discounting: float = 0.9,
        unroll_length: int = 10,
        batch_size: int = 32,
        num_minibatches: int = 16,
        num_updates_per_batch: int = 2,
        num_resets_per_eval: int = 0,
        normalize_observations: bool = False,
        reward_scaling: float = 1.0,
        clipping_epsilon: float = 0.3,
        gae_lambda: float = 0.95,
        max_grad_norm: Optional[float] = None,
        normalize_advantage: bool = True,
        network_factory: types.NetworkFactory[
            ppo_networks.PPONetworks
        ] = ppo_networks.make_ppo_networks,
        seed: int = 0,
        # eval
        num_evals: int = 0,
        eval_env: Optional[envs.Env] = None,
        num_eval_envs: int = 128,
        deterministic_eval: bool = False,
        # training metrics
        buffer_size: int = 1000,
        log_training_metrics: bool = True,
        training_metrics_steps: Optional[int] = None,
        # callbacks
        progress_fn: Callable[[int, Metrics], None] = lambda *args: None,
        policy_params_fn: Callable[..., None] = lambda *args: None,
        # checkpointing
        save_checkpoint_path: Optional[str] = None,
        restore_checkpoint_path: Optional[str] = None,
        restore_params: Optional[Any] = None,
        restore_value_fn: bool = True,
        # customization hooks for constrained RL variants
        loss_fn: Optional[Callable] = None,
        post_step_fn: Optional[PostStepFn] = None,
        extra_fields: Tuple[str, ...] = ('truncation', 'episode_metrics', 'episode_done'),
        init_aux_state_fn: Optional[Callable[[], Any]] = None,
        # curriculum hooks
        round_hook: Optional[rounds.RoundHook] = None,
        learning_signals_fn: Optional[rounds.LearningSignalsFunction] = None,
        evaluation_populations: Optional[EvaluationPopulations] = None,
        # episode review (docs/archive/design/episode_review.md)
        learner_view_fn: Optional[LearnerViewFunction] = None,
        episode_recorder: Optional[EpisodeRecorder] = None,
        # the shape of each evaluation's episode-cost distribution (training/evaluation/cost_tail.py)
        cost_tail: Optional[CostTail] = None,
):
    """PPO training.

    Args:
      environment: the environment to train
      num_timesteps: the total number of environment steps to use during training
      max_devices_per_host: maximum number of chips to use per host process
      wrap_env: If True, wrap the environment for training. Otherwise use the
        environment as is.
      augment_pixels: whether to add image augmentation to pixel inputs
      vision_kwargs: if given, adds MJWarp-rendered pixel observations to
        `environment`/`eval_env` (see GpuPixelObservationWrapper). Applied
        after env wrapping/vmapping; `num_envs`/`num_eval_envs` are threaded
        in automatically, do not include them here.
      num_envs: the number of parallel environments to use for rollouts
        NOTE: `num_envs` must be divisible by the total number of chips since each
          chip gets `num_envs // total_number_of_chips` environments to roll out
        NOTE: `batch_size * num_minibatches` must be divisible by `num_envs` since
          data generated by `num_envs` parallel envs gets used for gradient
          updates over `num_minibatches` of data, where each minibatch has a
          leading dimension of `batch_size`
      episode_length: the length of an environment episode
      action_repeat: the number of timesteps to repeat an action
      wrap_env_fn: a custom function that wraps the environment for training. If
        not specified, the environment is wrapped with the default training
        wrapper.
      randomization_fn: a user-defined callback function that generates randomized
        environments
      learning_rate: learning rate for ppo loss
      entropy_cost: entropy reward for ppo loss, higher values increase entropy of
        the policy
      discounting: discounting rate
      unroll_length: the number of timesteps to unroll in each environment. The
        PPO loss is computed over `unroll_length` timesteps
      batch_size: the batch size for each minibatch SGD step
      num_minibatches: the number of times to run the SGD step, each with a
        different minibatch with leading dimension of `batch_size`
      num_updates_per_batch: the number of times to run the gradient update over
        all minibatches before doing a new environment rollout
      num_resets_per_eval: the number of environment resets to run between each
        eval. The environment resets occur on the host
      normalize_observations: whether to normalize observations
      reward_scaling: float scaling for reward
      clipping_epsilon: clipping epsilon for PPO loss
      gae_lambda: General advantage estimation lambda
      max_grad_norm: gradient clipping norm value. If None, no clipping is done
      normalize_advantage: whether to normalize advantage estimate
      network_factory: function that generates networks for policy and value
        functions
      seed: random seed
      num_evals: the number of evals to run during the entire training run.
        Increasing the number of evals increases total training time
      eval_env: an optional environment for eval only, defaults to `environment`
      num_eval_envs: the number of envs to use for evluation. Each env will run 1
        episode, and all envs run in parallel during eval.
      deterministic_eval: whether to run the eval with a deterministic policy
      log_training_metrics: whether to log training metrics and callback to
        progress_fn
      training_metrics_steps: the number of environment steps between logging
        training metrics
      progress_fn: a user-defined callback function for reporting/plotting metrics
      policy_params_fn: a user-defined callback function that can be used for
        saving custom policy checkpoints or creating policy rollouts and videos
      save_checkpoint_path: the path used to save checkpoints. If None, no
        checkpoints are saved.
      restore_checkpoint_path: the path used to restore previous model params
      restore_params: raw network parameters to restore the TrainingState from.
        These override `restore_checkpoint_path`. These paramaters can be obtained
        from the return values of ppo.train().
      restore_value_fn: whether to restore the value function from the checkpoint
        or use a random initialization
      loss_fn: Optional custom loss function. If None, uses compute_ppo_loss.
        For constrained RL variants, pass compute_ppo_lagrange_loss.
      post_step_fn: Optional function called after each training step.
        Signature: (TrainingState, Metrics, Transition) -> (TrainingState, Metrics);
        the Transition is the round's rollout (leading dimensions
        [batch_size * num_minibatches, unroll_length]), so a multiplier can be
        updated from the recorded cost and context of every transition.
        Used for Lagrange multiplier updates in constrained RL.
      extra_fields: Extra fields to collect from env state during rollout.
        Default is ('truncation', 'episode_metrics', 'episode_done').
        For constrained RL, add 'cost'.
      init_aux_state_fn: Optional function to initialize aux_state in TrainingState.
        Returns initial aux_state value. Used for Lagrange multipliers, PID state, etc.
      round_hook: optional `training.rounds.RoundHook`. When set, one compiled
        call is one training step (a *round*); the hook's `extra_fields` are
        recorded per transition and handed to `hook.observe` during the round
        together with the round's `LearningSignals` from `learning_signals_fn`,
        and `hook.on_round_end` runs on the host after every round and may edit
        the environment state for the next one. Evaluations still happen
        `num_evals` times. Incompatible with `num_resets_per_eval > 0`.
      learning_signals_fn: the agent's `rounds.LearningSignalsFunction`: what
        signals it `produces` and how to `compute` them from `(params,
        normalizer_params, data, aux_state, **hyperparameters)`, once per round
        under the parameters SGD starts from. Required with `round_hook`, whose
        `required_signals` must be a subset of `produces`; checked here, before
        anything compiles. Only the agent knows its objectives and where its
        multiplier lives (docs/archive/design/learning_signals.md).
      evaluation_populations: optional named sets of contexts the policy is tested
        on, `num_eval_envs` episodes each, all in one rollout and reported under
        `evaluation/<name>/...` (training/evaluation/populations.py). Default: one
        evaluation using `wrap_env_fn`, reported under `eval/...` as before.
      learner_view_fn: the agent's `LearnerViewFunction`: its critics' values, its
        multiplier and the advantages its loss forms, for a batch of whole
        episodes. Supplied by the agent (ppo_lag/train.py), unconditionally,
        like `learning_signals_fn`; an agent without one (plain PPO: no cost
        critic, no multiplier) cannot record episodes.
      episode_recorder: if given, every evaluator keeps the first
        `episode_recorder.num_episodes` of its episodes whole and the recorder
        writes them, with the learner's view of every step, as episode records
        (docs/archive/design/episode_review.md). Supplied by the entry point from
        `--record_episodes`, like `round_hook`; refused before anything compiles
        when the agent has no `learner_view_fn`.
      cost_tail: if given, every evaluator also reports the median episode cost
        and the fractions of episodes over the budget and over four times it.
        Supplied by the agent that holds the constraint (ppo_lag/train.py), which
        is the one that knows the episodic budget.

    Returns:
      Tuple of (make_policy function, network params, metrics)
    """
    # Process-wide performance tracker; a no-op NullTracker unless the entry
    # point installed one (see training/performance).
    tracker = performance.get_tracker()
    tracker.note(
        f"train() called: num_envs={num_envs}, num_timesteps={num_timesteps}, "
        f"episode_length={episode_length}, augment_pixels={augment_pixels}"
    )

    assert batch_size * num_minibatches % num_envs == 0

    xt = time.time()

    process_count = jax.process_count()
    process_id = jax.process_index()
    local_device_count = jax.local_device_count()
    local_devices_to_use = local_device_count
    if max_devices_per_host:
        local_devices_to_use = min(local_devices_to_use, max_devices_per_host)
    logging.info(
        'Device count: %d, process count: %d (id %d), local device count: %d, '
        'devices to be used count: %d',
        jax.device_count(),
        process_count,
        process_id,
        local_device_count,
        local_devices_to_use,
    )
    device_count = local_devices_to_use * process_count

    # The number of environment steps executed for every training step.
    env_step_per_training_step = (
            batch_size * unroll_length * num_minibatches * action_repeat
    )
    num_evals_after_init = max(num_evals - 1, 1)
    # The number of training_step calls per training_epoch call.
    # equals to ceil(num_timesteps / (num_evals * env_step_per_training_step *
    #                                 num_resets_per_eval))
    num_training_steps_per_epoch = np.ceil(
        num_timesteps
        / (
                num_evals_after_init
                * env_step_per_training_step
                * max(num_resets_per_eval, 1)
        )
    ).astype(int)
    epochs_per_evaluation = max(num_resets_per_eval, 1)
    if round_hook is not None:
        # The hook acts between compiled calls, so run the same training steps
        # one per call instead of all inside one call.
        if num_resets_per_eval > 0:
            raise ValueError('round_hook is incompatible with num_resets_per_eval > 0')
        if learning_signals_fn is None:
            raise ValueError('round_hook needs the agent\'s learning_signals_fn (see ppo_lag/train.py)')
        missing_signals = round_hook.required_signals - learning_signals_fn.produces
        if missing_signals:
            raise ValueError(
                f'the round hook needs learning signals this agent does not produce: '
                f'{sorted(signal.name for signal in missing_signals)}; it produces '
                f'{sorted(signal.name for signal in learning_signals_fn.produces)}'
            )
        epochs_per_evaluation = rounds.rounds_between_evaluations(num_timesteps, num_evals, env_step_per_training_step)
        num_training_steps_per_epoch = 1
        extra_fields = tuple(dict.fromkeys(extra_fields + tuple(round_hook.extra_fields)))
    if episode_recorder is not None and learner_view_fn is None:
        raise ValueError('episode_recorder needs the agent\'s learner_view_fn (see ppo_lag/train.py)')

    key = jax.random.PRNGKey(seed)
    global_key, local_key = jax.random.split(key)
    del key
    local_key = jax.random.fold_in(local_key, process_id)
    local_key, key_env, eval_key = jax.random.split(local_key, 3)
    # key_networks should be global, so that networks are initialized the same
    # way for different processes.
    key_policy, key_value, key_cost_value, key_encoder = jax.random.split(global_key, 4)
    del global_key

    assert num_envs % device_count == 0

    env = _maybe_wrap_env(
        environment,
        wrap_env,
        num_envs,
        episode_length,
        action_repeat,
        device_count,
        key_env,
        wrap_env_fn,
        randomization_fn,
        vision_kwargs,
    )
    use_pmap = local_devices_to_use > 1
    if use_pmap:
        reset_fn = jax.pmap(env.reset, axis_name=_PMAP_AXIS_NAME)
    else:
        reset_fn = jax.jit(jax.vmap(env.reset))
    pmap_axis_name = _PMAP_AXIS_NAME if use_pmap else None
    key_envs = jax.random.split(key_env, num_envs // process_count)
    key_envs = jnp.reshape(
        key_envs, (local_devices_to_use, -1) + key_envs.shape[1:]
    )
    with tracker.phase("environment_reset"):
        env_state = reset_fn(key_envs)
        jax.tree_util.tree_map(lambda x: x.block_until_ready(), env_state.obs)
    # Discard the batch axes over devices and envs.
    obs_shape = jax.tree_util.tree_map(lambda x: x.shape[2:], env_state.obs)

    normalize = lambda x, y: x
    if normalize_observations:
        normalize = running_statistics.normalize
    ppo_network = network_factory(
        obs_shape, env.action_size, preprocess_observations_fn=normalize
    )
    make_policy = ppo_networks.make_inference_fn(ppo_network)

    def _policy_params_tuple(state: 'TrainingState') -> Tuple[Any, ...]:
        """(normalizer, policy, value) params, plus a 4th encoder slot iff
        `ppo_network` has a shared vision encoder. Keeping the encoder slot
        conditional (rather than always-present-but-None) preserves the
        existing 3-tuple shape for state-based / non-shared-encoder networks,
        so it doesn't break callers that unpack that tuple positionally.
        """
        base = (state.normalizer_params, state.params.policy, state.params.value)
        if ppo_network.encoder_network is not None:
            return base + (state.params.encoder,)
        return base

    optimizer = optax.adam(learning_rate=learning_rate)
    if max_grad_norm is not None:
        # TODO: Move gradient clipping to `training/gradients.py`.
        optimizer = optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate=learning_rate),
        )

    # Use custom loss function if provided, otherwise default to standard PPO loss
    use_aux_in_loss = loss_fn is not None
    if loss_fn is None:
        loss_fn_to_use = functools.partial(
            ppo_losses.compute_ppo_loss,
            ppo_network=ppo_network,
            entropy_cost=entropy_cost,
            discounting=discounting,
            reward_scaling=reward_scaling,
            gae_lambda=gae_lambda,
            clipping_epsilon=clipping_epsilon,
            normalize_advantage=normalize_advantage,
        )
    else:
        # Custom loss functions may need aux_state (e.g., Lagrange multiplier)
        loss_fn_to_use = functools.partial(
            loss_fn,
            ppo_network=ppo_network,
            entropy_cost=entropy_cost,
            discounting=discounting,
            reward_scaling=reward_scaling,
            gae_lambda=gae_lambda,
            clipping_epsilon=clipping_epsilon,
            normalize_advantage=normalize_advantage,
        )

    # Create gradient update function
    # For standard PPO, we use the standard gradient_update_fn
    # For constrained RL with aux_state, we use a custom gradient update
    if not use_aux_in_loss:
        gradient_update_fn = gradients.gradient_update_fn(
            loss_fn_to_use, optimizer, pmap_axis_name=pmap_axis_name, has_aux=True
        )
    else:
        # Custom gradient update for loss functions that need aux_state
        def gradient_update_fn(params, normalizer_params, data, rng, optimizer_state, aux_state=None):
            def loss_wrapper(params):
                return loss_fn_to_use(params, normalizer_params, data, rng, aux_state=aux_state)
            
            grad_fn = jax.value_and_grad(loss_wrapper, has_aux=True)
            (loss, metrics), grads = grad_fn(params)
            if pmap_axis_name:
                grads = jax.lax.pmean(grads, axis_name=pmap_axis_name)
            updates, new_optimizer_state = optimizer.update(grads, optimizer_state, params)
            new_params = optax.apply_updates(params, updates)
            return (loss, metrics), new_params, new_optimizer_state

    metrics_aggregator = metric_logger.MetricsLogger(
        buffer_size=buffer_size,
        steps_between_logging=training_metrics_steps,
        progress_fn=progress_fn,
    )

    def minibatch_step(
            carry,
            data: types.Transition,
            normalizer_params: running_statistics.RunningStatisticsState,
            aux_state: Optional[Any] = None,
    ):
        optimizer_state, params, key = carry
        key, key_loss = jax.random.split(key)

        if augment_pixels:
            # DrQ random translation, one shift per trajectory held across its steps. Applied
            # here, to the minibatch, rather than to the whole round's data in `sgd_step`: the
            # distribution of shifts is the same (every trajectory draws a fresh shift each
            # pass either way), and the translated copy held in memory is one minibatch of
            # frames, not the round's. At 655 360 transitions of 64x64x9 pixels the round's
            # copy alone was ~48 GB (2026-10-18).
            key, key_rt = jax.random.split(key)
            r_translate = functools.partial(_random_translate_pixels, key=key_rt)
            data = types.Transition(
                observation=r_translate(data.observation),
                action=data.action,
                reward=data.reward,
                discount=data.discount,
                next_observation=r_translate(data.next_observation),
                extras=data.extras,
            )

        if use_aux_in_loss:
            # Custom loss function with aux_state support
            (_, metrics), params, optimizer_state = gradient_update_fn(
                params,
                normalizer_params,
                data,
                key_loss,
                optimizer_state,
                aux_state,
            )
        else:
            # Standard PPO loss
            (_, metrics), params, optimizer_state = gradient_update_fn(
                params,
                normalizer_params,
                data,
                key_loss,
                optimizer_state=optimizer_state,
            )

        return (optimizer_state, params, key), metrics

    def sgd_step(
            carry,
            unused_t,
            data: types.Transition,
            normalizer_params: running_statistics.RunningStatisticsState,
            aux_state: Optional[Any] = None,
    ):
        optimizer_state, params, key = carry
        key, key_perm, key_grad = jax.random.split(key, 3)

        def convert_data(x: jnp.ndarray):
            x = jax.random.permutation(key_perm, x)
            x = jnp.reshape(x, (num_minibatches, -1) + x.shape[1:])
            return x

        shuffled_data = jax.tree_util.tree_map(convert_data, data)
        (optimizer_state, params, _), metrics = jax.lax.scan(
            functools.partial(minibatch_step, normalizer_params=normalizer_params, aux_state=aux_state),
            (optimizer_state, params, key_grad),
            shuffled_data,
            length=num_minibatches,
        )
        return (optimizer_state, params, key), metrics

    def training_step(
            carry: Tuple[TrainingState, envs.State, PRNGKey], unused_t
    ) -> Tuple[Tuple[TrainingState, envs.State, PRNGKey], Metrics]:
        training_state, state, key = carry
        key_sgd, key_generate_unroll, new_key = jax.random.split(key, 3)

        policy = make_policy(_policy_params_tuple(training_state))

        def f(carry, unused_t):
            current_state, current_key = carry
            current_key, next_key = jax.random.split(current_key)
            next_state, data = acting.generate_unroll(
                env,
                current_state,
                policy,
                current_key,
                unroll_length,
                extra_fields=extra_fields,
            )
            return (next_state, next_key), data

        # `tracker.scope` is jax.named_scope: it only names regions in profiler
        # traces and HLO, and does not change the compiled program.
        with tracker.scope("rollout"):
            (state, _), data = jax.lax.scan(
                f,
                (state, key_generate_unroll),
                (),
                length=batch_size * num_minibatches // num_envs,
            )
            # Have leading dimensions (batch_size * num_minibatches, unroll_length)
            data = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 1, 2), data)
            data = jax.tree_util.tree_map(
                lambda x: jnp.reshape(x, (-1,) + x.shape[2:]), data
            )
        assert data.discount.shape[1:] == (unroll_length,)

        with tracker.scope("environment_metrics_callback"):
            jax.debug.callback(
                metrics_aggregator.update_env_metrics,
                data.extras['state_extras']['episode_metrics'],
                data.extras['state_extras']['episode_done'],
                training_state.env_steps + env_step_per_training_step,
            )

        # Update normalization params and normalize observations.
        with tracker.scope("observation_normalizer_update"):
            normalizer_params = running_statistics.update(
                training_state.normalizer_params,
                _remove_pixels(data.observation),
                pmap_axis_name=pmap_axis_name,
            )

        if round_hook is not None:
            # Every transition's recorded `extra_fields` and the agent's view of it
            # (its advantages under the parameters SGD starts from), to the host.
            with tracker.scope("learning_signals"):
                learning_signals = learning_signals_fn.compute(
                    training_state.params, normalizer_params, data, training_state.aux_state,
                    ppo_network=ppo_network, discounting=discounting, reward_scaling=reward_scaling,
                    gae_lambda=gae_lambda, normalize_advantage=normalize_advantage,
                )
                if frozenset(learning_signals) != learning_signals_fn.produces:
                    raise ValueError(
                        f'learning_signals_fn.compute returned {sorted(s.name for s in learning_signals)}, '
                        f'not the declared {sorted(s.name for s in learning_signals_fn.produces)}'
                    )
            with tracker.scope("round_hook_callback"):
                jax.debug.callback(round_hook.observe, data.extras['state_extras'], learning_signals)

        with tracker.scope("sgd"):
            (optimizer_state, params, _), metrics = jax.lax.scan(
                functools.partial(
                    sgd_step, data=data, normalizer_params=normalizer_params, aux_state=training_state.aux_state
                ),
                (training_state.optimizer_state, training_state.params, key_sgd),
                (),
                length=num_updates_per_batch,
            )

        new_training_state = TrainingState(
            optimizer_state=optimizer_state,
            params=params,
            normalizer_params=normalizer_params,
            env_steps=training_state.env_steps + env_step_per_training_step,
            aux_state=training_state.aux_state,
        )

        # Apply post-step hook if provided (for Lagrange multiplier updates, etc.)
        if post_step_fn is not None:
            with tracker.scope("post_step"):
                new_training_state, extra_metrics = post_step_fn(new_training_state, metrics, data)
            metrics = {**metrics, **extra_metrics}

        if log_training_metrics:
            with tracker.scope("training_metrics_callback"):
                jax.debug.callback(
                    metrics_aggregator.update_train_metrics,
                    metrics,
                    new_training_state.env_steps,
                )

        return (new_training_state, state, new_key), metrics

    def training_epoch(
            training_state: TrainingState, state: envs.State, key: PRNGKey
    ) -> Tuple[TrainingState, envs.State, Metrics]:
        (training_state, state, _), loss_metrics = jax.lax.scan(
            training_step,
            (training_state, state, key),
            (),
            length=num_training_steps_per_epoch,
        )
        return training_state, state, loss_metrics

    if use_pmap:
        training_epoch = jax.pmap(training_epoch, axis_name=_PMAP_AXIS_NAME)
    else:
        # Single device: vmap over the leading device dim (size 1), then jit.
        # This mirrors pmap's behavior of mapping over the first axis.
        training_epoch = jax.jit(jax.vmap(training_epoch))

    # Note that this is NOT a pure jittable method.
    def training_epoch_with_timing(
            training_state: TrainingState, env_state: envs.State, key: PRNGKey
    ) -> Tuple[TrainingState, envs.State, Metrics]:
        nonlocal training_walltime
        t = time.time()
        training_state, env_state = _strip_weak_type((training_state, env_state))
        result = training_epoch(training_state, env_state, key)
        training_state, env_state, metrics = _strip_weak_type(result)
        jax.tree_util.tree_map(lambda x: x.block_until_ready(), metrics)

        epoch_training_time = time.time() - t
        training_walltime += epoch_training_time
        sps = (
                      num_training_steps_per_epoch
                      * env_step_per_training_step
                      * max(num_resets_per_eval, 1)
              ) / epoch_training_time
        metrics = {
            'training/sps': sps,
            'training/walltime': training_walltime,
            **{f'training/{name}': value for name, value in metrics.items()},
        }
        return training_state, env_state, metrics  # pytype: disable=bad-return-type  # py311-upgrade

    # Initialize model params and training state.
    # Handle optional cost_value network for constrained RL variants
    cost_value_params = None
    if ppo_network.cost_value_network is not None:
        cost_value_params = ppo_network.cost_value_network.init(key_cost_value)

    encoder_params = None
    if ppo_network.encoder_network is not None:
        encoder_params = ppo_network.encoder_network.init(key_encoder)

    init_params = ppo_losses.PPONetworkParams(
        policy=ppo_network.policy_network.init(key_policy),
        value=ppo_network.value_network.init(key_value),
        cost_value=cost_value_params,
        encoder=encoder_params,
    )

    # Initialize aux_state if init function provided (for Lagrange multipliers, PID state, etc.)
    initial_aux_state = None
    if init_aux_state_fn is not None:
        initial_aux_state = init_aux_state_fn()

    obs_spec = jax.tree_util.tree_map(
        lambda x: specs.Array(x.shape[-1:], jnp.dtype('float32')), env_state.obs
    )
    training_state = TrainingState(  # pytype: disable=wrong-arg-types  # jax-ndarray
        optimizer_state=optimizer.init(init_params),  # pytype: disable=wrong-arg-types  # numpy-scalars
        params=init_params,
        normalizer_params=running_statistics.init_state(
            _remove_pixels(obs_spec)
        ),
        env_steps=types.UInt64(hi=0, lo=0),
        aux_state=initial_aux_state,
    )

    def _check_normalizer_shape_compatible(loaded_normalizer, current_normalizer):
        """Check if loaded normalizer has compatible shape with current env."""
        loaded_mean = loaded_normalizer.mean
        current_mean = current_normalizer.mean
        # Handle both array and nested dict observations
        if isinstance(loaded_mean, dict) and isinstance(current_mean, dict):
            for key in current_mean:
                if key not in loaded_mean:
                    return False
                if loaded_mean[key].shape != current_mean[key].shape:
                    return False
            return True
        elif isinstance(loaded_mean, jnp.ndarray) and isinstance(current_mean, jnp.ndarray):
            return loaded_mean.shape == current_mean.shape
        return False

    if restore_checkpoint_path is not None:
        params = checkpoint.load(restore_checkpoint_path)
        value_params = params[2] if restore_value_fn else init_params.value
        # Old (pre shared-encoder) checkpoints only have 3 elements; fall
        # back to a freshly-initialized encoder for those.
        encoder_params = params[3] if len(params) > 3 else init_params.encoder
        # Check if normalizer shapes are compatible
        if _check_normalizer_shape_compatible(params[0], training_state.normalizer_params):
            normalizer_to_use = params[0]
        else:
            logging.warning(
                'Checkpoint normalizer shape does not match current observation shape. '
                'Using freshly initialized normalizer. This may happen when transferring '
                'between environments with different observation sizes.'
            )
            normalizer_to_use = training_state.normalizer_params
        training_state = training_state.replace(
            normalizer_params=normalizer_to_use,
            params=training_state.params.replace(
                policy=params[1], value=value_params, encoder=encoder_params
            ),
        )

    if restore_params is not None:
        logging.info('Restoring TrainingState from `restore_params`.')
        value_params = restore_params[2] if restore_value_fn else init_params.value
        encoder_params = (
            restore_params[3] if len(restore_params) > 3 else init_params.encoder
        )
        # Check if normalizer shapes are compatible
        if _check_normalizer_shape_compatible(restore_params[0], training_state.normalizer_params):
            normalizer_to_use = restore_params[0]
        else:
            logging.warning(
                'Restored params normalizer shape does not match current observation shape. '
                'Using freshly initialized normalizer. This may happen when transferring '
                'between environments with different observation sizes.'
            )
            normalizer_to_use = training_state.normalizer_params
        training_state = training_state.replace(
            normalizer_params=normalizer_to_use,
            params=training_state.params.replace(
                policy=restore_params[1], value=value_params, encoder=encoder_params
            ),
        )

    if num_timesteps == 0:
        return (
            make_policy,
            _policy_params_tuple(training_state),
            {},
        )

    # Add a leading device dimension for vmap/pmap.
    # This replaces jax.device_put_replicated (removed in newer JAX).
    training_state = jax.tree_util.tree_map(
        lambda x: jnp.broadcast_to(x, (local_devices_to_use,) + x.shape),
        training_state,
    )

    # Only create the evaluator if evaluation is enabled: one rollout over all named
    # populations (metrics under evaluation/<name>/...), or the single unnamed evaluation.
    evaluator: Optional[acting.Evaluator] = None
    evaluation_names: Tuple[Optional[str], ...] = evaluation_populations.names if evaluation_populations is not None else (None,)
    if num_evals > 0:
        total_eval_envs = num_eval_envs * len(evaluation_names)
        eval_env = _maybe_wrap_env(
            eval_env or environment,
            wrap_env,
            total_eval_envs,
            episode_length,
            action_repeat,
            device_count=1,  # eval on the host only
            key_env=eval_key,
            wrap_env_fn=evaluation_populations.wrap_env_fn if evaluation_populations is not None else wrap_env_fn,
            randomization_fn=randomization_fn,
            vision_kwargs=vision_kwargs,
        )
        evaluator = acting.Evaluator(
            eval_env,
            functools.partial(make_policy, deterministic=deterministic_eval),
            num_eval_envs=total_eval_envs,
            episode_length=episode_length,
            action_repeat=action_repeat,
            key=eval_key,
            recording=episode_recorder.recording if episode_recorder is not None else None,
            cost_tail=cost_tail,
            num_populations=len(evaluation_names),
        )

    if learner_view_fn is not None:
        learner_view = jax.jit(functools.partial(
            learner_view_fn.compute, ppo_network=ppo_network, discounting=discounting,
            reward_scaling=reward_scaling, gae_lambda=gae_lambda,
        ))

    def run_evaluations(learner: TrainingState, environment_steps: int, training_metrics: Metrics) -> Metrics:
        """Score the frozen policy on every evaluation population; with a recorder, also keep
        the first episodes of each, with the learner's view of them, as records."""
        policy_params = _policy_params_tuple(learner)
        metrics = dict(training_metrics)
        results = evaluator.run_evaluation_by_population(policy_params, training_metrics={})
        for name, (evaluation_metrics, recorded) in zip(evaluation_names, results):
            for key, value in evaluation_metrics.items():
                metrics[_evaluation_metric_name(key, name)] = value
            if episode_recorder is not None:
                episodes = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), recorded)  # [K, T, ...]
                view = learner_view(learner.params, learner.normalizer_params, episodes, learner.aux_state)
                episode_recorder.record(name, environment_steps, recorded, view)
        return metrics

    # Run initial eval
    metrics = {}
    if process_id == 0 and num_evals > 1:
        with tracker.phase("initial_evaluation"):
            metrics = run_evaluations(_unpmap(training_state), 0, training_metrics={})
        logging.info(metrics)
        progress_fn(0, metrics)

    training_metrics = {}
    training_walltime = 0
    current_step = 0
    epoch_index = 0
    environment_steps_per_epoch = int(
        num_training_steps_per_epoch * env_step_per_training_step
    )

    tracker.note(
        f"training loop: {num_evals_after_init} iterations x "
        f"{epochs_per_evaluation} epochs, {num_training_steps_per_epoch} "
        f"training steps ({environment_steps_per_epoch:,} env steps) per epoch"
    )
    for it in range(num_evals_after_init):
        logging.info('starting iteration %s %s', it, time.time() - xt)

        for _ in range(epochs_per_evaluation):
            # optimization
            epoch_key, local_key = jax.random.split(local_key)
            epoch_keys = jax.random.split(epoch_key, local_devices_to_use)
            if epoch_index == 0:
                # Ahead-of-time compile so compile time is reported separately
                # from the first epoch's run time. A no-op when no tracker is
                # installed (returns the jitted function unchanged).
                training_state, env_state = _strip_weak_type((training_state, env_state))
                training_epoch = tracker.compile_epoch_function(
                    training_epoch, training_state, env_state, epoch_keys
                )
            with tracker.epoch(epoch_index, environment_steps=environment_steps_per_epoch):
                (training_state, env_state, training_metrics) = (
                    training_epoch_with_timing(training_state, env_state, epoch_keys)
                )
            current_step = int(_unpmap(training_state.env_steps))
            round_metrics = {}
            if round_hook is not None:  # one round per epoch, so epoch_index is the round index
                env_state, round_metrics = round_hook.on_round_end(epoch_index, _unpmap(training_state.aux_state), env_state)
            epoch_index += 1
            progress_fn(current_step, {**training_metrics, **round_metrics})

            key_envs = jax.vmap(
                lambda x, s: jax.random.split(x[0], s), in_axes=(0, None)
            )(key_envs, key_envs.shape[1])
            # TODO: move extra reset logic to the AutoResetWrapper.
            env_state = reset_fn(key_envs) if num_resets_per_eval > 0 else env_state

        if process_id != 0:
            continue

        # Process id == 0.
        params = _unpmap(_policy_params_tuple(training_state))

        policy_params_fn(current_step, make_policy, params)

        if save_checkpoint_path is not None:
            ckpt_config = checkpoint.network_config(
                observation_size=obs_shape,
                action_size=env.action_size,
                normalize_observations=normalize_observations,
                network_factory=network_factory,
            )
            checkpoint.save(
                save_checkpoint_path, current_step, params, ckpt_config
            )
            # What the learner knows beyond the policy: the cost critic and the
            # constraint's multipliers (a constrained agent's aux_state). Saved next
            # to the policy tuple so a replay can compute the learner's view of an
            # episode (training/replay.py); the policy tuple keeps its shape.
            learner = _unpmap(training_state)
            checkpoint.save_learner_state(
                save_checkpoint_path, current_step,
                {LEARNER_COST_VALUE: learner.params.cost_value, LEARNER_AUX_STATE: learner.aux_state},
            )

        # Only run evaluation if enabled
        if evaluator is not None:
            metrics = run_evaluations(_unpmap(training_state), current_step, training_metrics)
            logging.info(metrics)
            progress_fn(current_step, metrics)

    total_steps = current_step
    if not total_steps >= num_timesteps:
        raise AssertionError(
            f'Total steps {total_steps} is less than `num_timesteps`='
            f' {num_timesteps}.'
        )

    # If there was no mistakes the training_state should still be identical on all
    # devices.
    pmap.assert_is_replicated(training_state)
    params = _unpmap(_policy_params_tuple(training_state))

    # If no evaluation was run, create basic final metrics
    if not metrics:
        metrics = {'training/final_step': total_steps}
        if training_metrics:
            metrics.update(training_metrics)

    logging.info('total steps: %s', total_steps)
    pmap.synchronize_hosts()
    return (make_policy, params, metrics, eval_env)
