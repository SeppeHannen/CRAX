# Copyright 2024 The Brax Authors.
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

"""Brax training acting functions."""

import time
from typing import Callable, List, Optional, Sequence, Tuple

from crax import envs
from training.evaluation.cost_tail import CostTail
from training.evaluation.recorder import EvaluationRecording
from training.evaluation.scene import SceneWrapper
from training.types import Metrics
from training.types import Policy
from training.types import PolicyParams
from training.types import PRNGKey
from training.types import Transition
import jax
import numpy as np

State = envs.State
Env = envs.Env


def actor_step(
    env: Env,
    env_state: State,
    policy: Policy,
    key: PRNGKey,
    extra_fields: Sequence[str] = (),
) -> Tuple[State, Transition]:
  """Collect data."""
  # named_scope only labels ops in profiler traces; it does not change the program.
  with jax.named_scope('policy_forward'):
    actions, policy_extras = policy(env_state.obs, key)
  with jax.named_scope('environment_step'):
    nstate = env.step(env_state, actions)
  state_extras = {x: nstate.info[x] for x in extra_fields}
  return nstate, Transition(  # pytype: disable=wrong-arg-types  # jax-ndarray
      observation=env_state.obs,
      action=actions,
      reward=nstate.reward,
      discount=1 - nstate.done,
      next_observation=nstate.obs,
      extras={'policy_extras': policy_extras, 'state_extras': state_extras},
  )


def generate_unroll(
    env: Env,
    env_state: State,
    policy: Policy,
    key: PRNGKey,
    unroll_length: int,
    extra_fields: Sequence[str] = (),
    kept: Callable[[Transition], Transition] = lambda transition: transition,
) -> Tuple[State, Transition]:
  """Collect trajectories of given unroll_length. `kept` selects what of every step's transition
  is stacked over the unroll, so that a long unroll of many environments holds in memory only
  what is read afterwards."""

  @jax.jit
  def f(carry, unused_t):
    state, current_key = carry
    current_key, next_key = jax.random.split(current_key)
    nstate, transition = actor_step(
        env, state, policy, current_key, extra_fields=extra_fields
    )
    return (nstate, next_key), kept(transition)

  (final_state, _), data = jax.lax.scan(
      f, (env_state, key), (), length=unroll_length
  )
  return final_state, data


# TODO: Consider moving this to its own file.
class Evaluator:
  """Class to run evaluations."""

  def __init__(
      self,
      eval_env: envs.Env,
      eval_policy_fn: Callable[[PolicyParams], Policy],
      num_eval_envs: int,
      episode_length: int,
      action_repeat: int,
      key: PRNGKey,
      recording: Optional[EvaluationRecording] = None,
      cost_tail: Optional[CostTail] = None,
      num_populations: int = 1,
  ):
    """Init.

    Args:
      eval_env: Batched environment to run evals on.
      eval_policy_fn: Function returning the policy from the policy parameters.
      num_eval_envs: Each env will run 1 episode in parallel for each eval.
      episode_length: Maximum length of an episode.
      action_repeat: Number of physics steps per env step.
      key: RNG key.
      recording: if given, the unroll of the first `recording.num_episodes`
        environments of every population is kept whole, with the `state.info` fields it names
        recorded per step, and returned by `run_recorded_evaluation`
        (docs/archive/design/episode_review.md). The scene the renderer needs is
        written into the state by `SceneWrapper`, so it can be one of them.
      cost_tail: if given, each evaluation also reports the shape of its
        episode-cost distribution (`eval/episode_cost_median`,
        `eval/episode_cost_over_budget`, `eval/episode_cost_over_4x_budget`;
        training/evaluation/cost_tail.py). Needs the environment to report a
        `cost` episode metric.
      num_populations: the environments are this many equal blocks, one after
        another, and every block is reported by itself: the policy's test on one
        set of contexts (training/evaluation/populations.py).
    """
    self._key = key
    self._cost_tail = cost_tail
    self._eval_walltime = 0.0
    self._envs_per_population, left_over = divmod(num_eval_envs, num_populations)
    if left_over:
      raise ValueError(f'{num_eval_envs} evaluation environments cannot be divided equally over {num_populations} populations')
    num_recorded = recording.num_episodes if recording is not None else 0
    if num_recorded > self._envs_per_population:
      raise ValueError(f'cannot record {num_recorded} episodes from {self._envs_per_population} evaluation environments')
    self._num_populations = num_populations
    self._num_recorded = num_recorded
    # The environments whose transitions are kept: the first `num_recorded` of every population.
    recorded_envs = (np.arange(num_populations)[:, None] * self._envs_per_population + np.arange(num_recorded)).reshape(-1)
    extra_fields = recording.extra_fields if recording is not None else ()

    eval_env = envs.training.EvalWrapper(eval_env)
    if recording is not None:
      # Writes the scene into the state for the record; only an MJX suite has one.
      eval_env = SceneWrapper(eval_env)

    def generate_eval_unroll(
        policy_params: PolicyParams, key: PRNGKey
    ) -> Tuple[State, Transition]:
      reset_keys = jax.random.split(key, num_eval_envs)
      eval_first_state = eval_env.reset(reset_keys)
      return generate_unroll(
          eval_env,
          eval_first_state,
          eval_policy_fn(policy_params),
          key,
          unroll_length=episode_length // action_repeat,
          extra_fields=extra_fields,
          kept=lambda transition: jax.tree_util.tree_map(lambda x: x[recorded_envs], transition),
      )

    self._generate_eval_unroll = jax.jit(generate_eval_unroll)
    self._steps_per_unroll = episode_length * num_eval_envs

  def run_evaluation(
      self,
      policy_params: PolicyParams,
      training_metrics: Metrics,
      aggregate_episodes: bool = True,
  ) -> Metrics:
    """Run one epoch of evaluation."""
    return self.run_recorded_evaluation(policy_params, training_metrics, aggregate_episodes)[0]

  def run_recorded_evaluation(
      self,
      policy_params: PolicyParams,
      training_metrics: Metrics,
      aggregate_episodes: bool = True,
  ) -> Tuple[Metrics, Transition]:
    """Run one epoch of evaluation; also return the recorded environments' unroll
    (`[T, K, ...]`, `K` = `recording.num_episodes`, 0 without a recording)."""
    (result,) = self.run_evaluation_by_population(policy_params, training_metrics, aggregate_episodes)
    return result

  def run_evaluation_by_population(
      self,
      policy_params: PolicyParams,
      training_metrics: Metrics,
      aggregate_episodes: bool = True,
  ) -> List[Tuple[Metrics, Transition]]:
    """Run one epoch of evaluation, all populations in the same rollout; for each
    population its metrics and its recorded environments' unroll, as
    `run_recorded_evaluation` returns them. The times are those of the rollout."""
    self._key, unroll_key = jax.random.split(self._key)

    t = time.time()
    eval_state, recorded = self._generate_eval_unroll(policy_params, unroll_key)
    eval_metrics = eval_state.info['eval_metrics']
    eval_metrics.active_episodes.block_until_ready()
    epoch_eval_time = time.time() - t
    self._eval_walltime = self._eval_walltime + epoch_eval_time
    times = {
        'eval/epoch_eval_time': epoch_eval_time,
        'eval/sps': self._steps_per_unroll / epoch_eval_time,
    }

    results = []
    for population in range(self._num_populations):
      first_env, first_recorded = population * self._envs_per_population, population * self._num_recorded
      own_metrics = jax.tree_util.tree_map(lambda x: x[first_env:first_env + self._envs_per_population], eval_metrics)
      own_recorded = jax.tree_util.tree_map(lambda x: x[:, first_recorded:first_recorded + self._num_recorded], recorded)
      metrics = {
          'eval/walltime': self._eval_walltime,
          **training_metrics,
          **self._episode_metrics(own_metrics, aggregate_episodes),
          **times,
      }
      results.append((metrics, own_recorded))
    return results  # pytype: disable=bad-return-type  # jax-ndarray

  def _episode_metrics(self, eval_metrics: envs.training.EvalMetrics, aggregate_episodes: bool) -> Metrics:
    """The `eval/*` metrics of one population's episodes."""
    metrics = {}
    for fn in [np.mean, np.std]:
      suffix = '_std' if fn == np.std else ''
      metrics.update({
          f'eval/episode_{name}{suffix}': (
              fn(value) if aggregate_episodes else value
          )
          for name, value in eval_metrics.episode_metrics.items()
      })
    if self._cost_tail is not None:
      if 'cost' not in eval_metrics.episode_metrics:
        raise KeyError("a cost tail needs the environment's `cost` episode metric; this environment reports none")
      metrics.update({
          f'eval/{name}': value
          for name, value in self._cost_tail.metrics(np.asarray(eval_metrics.episode_metrics['cost'])).items()
      })
    metrics['eval/avg_episode_length'] = np.mean(eval_metrics.episode_steps)
    metrics['eval/std_episode_length'] = np.std(eval_metrics.episode_steps)
    return metrics
