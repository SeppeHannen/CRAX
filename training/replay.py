"""Replay a run's trained policy on chosen contexts and record the episodes for the reviewer.

    .venv/bin/python -m training.replay --run <W&B run name> --contexts uniform --episodes 64
    .venv/bin/python -m training.review --records replays/<run name>

The run's latest checkpoint is fetched from its W&B files (``checkpoints/<step>``,
where ``train_env`` puts them) and the networks are rebuilt from the checkpoint's
own config. The policy is then rolled out, ``--episodes`` whole episodes at once per
context, by the same :class:`~training.acting.Evaluator` and evaluation stack the
trainer scored it with, with the same policy (sampling actions, as the run's
``deterministic_eval`` says; ``--deterministic`` overrides). The episodes are written
as :class:`~training.evaluation.record.EpisodeRecord` files, the format the review
page plays (scene, observation, action, reward, cost per step), so a replayed
episode is reviewed exactly like one recorded during training.

**The learner's view comes from the whole learner.** A checkpoint holds the policy
tuple (normaliser, policy, reward critic) and, next to it, the learner's
state: the cost critic and the constraint's multipliers (``checkpoint.save_learner_state``).
The view of every replayed episode — V, V_c, λ at each step, the three advantages — is
then the agent's own :func:`training.agents.ppo_lag.train.learner_view_function`, the
one the trainer uses for the records it writes during training. A checkpoint from
before learner states were saved is refused: a replay that could only guess at V_c
and λ would be a second, poorer definition of the record.

**A policy is replayed by the code that trained it.** The run's commit is recorded in
W&B. This checkout must be at that commit or descend from it without touching the
code the policy is made of (:data:`POLICY_CODE`): networks, observation, scaling,
physics. Otherwise the replay refuses: a checkpoint restored into different code is
a different policy.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import pathlib
import subprocess
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import wandb

from crax import envs
from training import acting
from training import checkpoint as checkpoint_module
from training import contexts
from training.acme.running_statistics import RunningStatisticsState
from training.agents.ppo import networks as ppo_networks
from training.agents.ppo.losses import PPONetworkParams
from training.agents.ppo.train import LEARNER_AUX_STATE, LEARNER_COST_VALUE
from training.agents.ppo_lag.constraint import LagrangeConstraint, ScalarConstraint
from training.agents.ppo_lag.train import learner_view_function
from training.config import WANDB_ENTITY, WANDB_PROJECT
from training.contexts.wrapper import wrap_for_context_evaluation
from training.evaluation import EpisodeRecorder, LearnerView
from training.types import Transition

CHECKPOINTS_DIRECTORY = "checkpoints"
# A stored learner state is restored into the structure of a fresh one, whose values are discarded. A multiplier
# network cannot represent 0, so the fresh one starts at this value.
STRUCTURE_ONLY_MULTIPLIER = 1.0
NETWORK_CONFIG_FILE = "ppo_network_config.json"
# The code a policy and its learner's view are made of: a commit that differs from the run's in any
# of these paths would restore the checkpoint into a different policy or a different multiplier.
POLICY_CODE: Tuple[str, ...] = (
    "crax/",
    "study/context_space.py",
    "training/acme/",
    "training/networks.py",
    "training/distribution.py",
    "training/agents/ppo/networks.py",
    "training/contexts/networks.py",
    "training/contexts/observation.py",
    "training/contexts/space.py",
    "training/contexts/protocol.py",
    "training/contexts/registry.py",
    "training/contexts/wrapper.py",
    "training/contexts/distributions/",
    "training/contexts/constraints/",
)


@dataclasses.dataclass(frozen=True)
class ContextOutcome:
    """Return and cost of the replayed episodes in one context."""

    context_spec: str
    returns: np.ndarray  # [K]
    costs: np.ndarray  # [K]


def fetch_latest_checkpoint(run: wandb.apis.public.Run, cache: pathlib.Path) -> pathlib.Path:
    """Download the run's latest ``checkpoints/<step>`` directory (once) and return it."""
    return _fetch_checkpoint(run, sorted(_checkpoint_files(run))[-1], cache)


def fetch_checkpoint(run: wandb.apis.public.Run, environment_steps: int, cache: pathlib.Path) -> pathlib.Path:
    """Download the checkpoint the run wrote after ``environment_steps`` steps (once) and return its directory."""
    return _fetch_checkpoint(run, checkpoint_module.step_directory_name(environment_steps), cache)


def _checkpoint_files(run: wandb.apis.public.Run) -> Dict[str, List[wandb.apis.public.File]]:
    """The run's checkpoint files by the name of their ``checkpoints/<step>`` directory."""
    by_step: Dict[str, List[wandb.apis.public.File]] = {}
    for file in run.files(per_page=10_000):
        if file.name.startswith(f"{CHECKPOINTS_DIRECTORY}/"):
            by_step.setdefault(file.name.split("/")[1], []).append(file)
    if not by_step:
        raise FileNotFoundError(f"run {run.name} has no files under {CHECKPOINTS_DIRECTORY}/; was it trained with --store_model true?")
    return by_step


def _fetch_checkpoint(run: wandb.apis.public.Run, step: str, cache: pathlib.Path) -> pathlib.Path:
    files = _checkpoint_files(run)
    if step not in files:
        raise FileNotFoundError(f"run {run.name} has no checkpoint {step}; it has {sorted(files)}")
    target = cache / run.id
    for file in files[step]:
        if not (target / file.name).exists():
            file.download(root=str(target), exist_ok=True)
    return target / CHECKPOINTS_DIRECTORY / step


def require_the_runs_policy_code(run_commit: str, repository: pathlib.Path) -> None:
    """Refuse unless this checkout is the run's commit, or descends from it with :data:`POLICY_CODE`
    untouched (including uncommitted working-tree changes)."""
    git = ["git", "-C", str(repository)]
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != run_commit:
        is_ancestor = subprocess.run([*git, "merge-base", "--is-ancestor", run_commit, head], capture_output=True).returncode == 0
        if not is_ancestor:
            raise RuntimeError(
                f"this checkout ({head[:12]}) does not descend from the run's commit {run_commit[:12]}; a policy is replayed by the "
                f"code that trained it: `git worktree add ../CRAX-replay {run_commit[:12]}`"
            )
    changed = subprocess.run([*git, "diff", "--name-only", run_commit, "--", *POLICY_CODE], capture_output=True, text=True, check=True).stdout
    if changed.strip():
        raise RuntimeError(
            f"this checkout changes the code the policy is made of since the run's commit {run_commit[:12]}:\n{changed}"
            f"restoring the checkpoint here would be a different policy; replay from `git worktree add ../CRAX-replay {run_commit[:12]}`"
        )


@dataclasses.dataclass(frozen=True)
class Learner:
    """A PPO-Lagrange learner rebuilt from a checkpoint: what acts, and what sees an episode."""

    network: ppo_networks.PPONetworks
    normaliser: RunningStatisticsState
    parameters: PPONetworkParams  # every network's parameters, in the loss's layout
    multipliers: Any  # the constraint's state: the trainer's ``aux_state``
    constraint: LagrangeConstraint

    @property
    def policy_tuple(self) -> Tuple[Any, ...]:
        """(normaliser, policy, value): what the inference function consumes, the trainer's
        ``_policy_params_tuple`` for a run without pixels."""
        return (self.normaliser, self.parameters.policy, self.parameters.value)

    def view(self, episodes: Transition, run_config: argparse.Namespace) -> LearnerView:
        """The agent's own view of ``episodes`` (``[K, T, ...]``), as the trainer records it."""
        return learner_view_function(self.constraint).compute(
            self.parameters, self.normaliser, episodes, self.multipliers, ppo_network=self.network,
            discounting=run_config.discounting, reward_scaling=run_config.reward_scaling, gae_lambda=run_config.gae_lambda,
        )


def protocol_of(run_config: argparse.Namespace) -> contexts.EvaluationProtocol:
    """The evaluation protocol the run trained under; its contexts are what the run's learner was built over."""
    return contexts.suite_contexts(run_config.env_name).protocol(run_config.evaluation_protocol)


def learner_from_checkpoint(checkpoint_directory: pathlib.Path, run_config: argparse.Namespace) -> Learner:
    """The run's learner: networks from the checkpoint's config under the run's :class:`contexts.Learner`,
    the policy tuple and the learner state from its files, the constraint from the run's flags."""
    config = checkpoint_module.load_config(checkpoint_directory / NETWORK_CONFIG_FILE)
    spec = contexts.Learner.from_flags(run_config)
    space = protocol_of(run_config).contexts
    network = checkpoint_module.get_network(config, spec.train_kwargs(space)["network_factory"].func)
    # PPO-Lagrange's constraint for this learner: λ(ω) if it holds one, else the agent's own scalar λ.
    constraint: LagrangeConstraint = spec.per_context_constraint(space) if spec.holds_constraint_per_context else ScalarConstraint()
    # (normaliser, policy, value): the trainer's policy tuple of a run without pixels.
    normaliser, policy, value = checkpoint_module.load(checkpoint_directory)
    # The learner state's structure is the agent's own: a fresh learner's, before any training.
    learner_state = checkpoint_module.load_learner_state(checkpoint_directory, like={
        LEARNER_COST_VALUE: network.cost_value_network.init(jax.random.PRNGKey(0)),
        LEARNER_AUX_STATE: constraint.initial_multipliers(STRUCTURE_ONLY_MULTIPLIER, jax.random.PRNGKey(0)),
    })
    parameters = PPONetworkParams(policy=policy, value=value, cost_value=learner_state[LEARNER_COST_VALUE])
    return Learner(network, normaliser, parameters, learner_state[LEARNER_AUX_STATE], constraint)


def environment_of(run_config: argparse.Namespace) -> envs.Env:
    """The unwrapped environment the run trained in (``train_env.py``): its level and kwargs."""
    return envs.get_environment(run_config.env_name, level=run_config.difficulty, **dict(run_config.env_kwargs or {}))


def replay_context(
    run_config: argparse.Namespace, learner: Learner, deterministic: bool,
    context_spec: str, episodes: int, seed: int, recorder: EpisodeRecorder, environment_steps: int,
) -> ContextOutcome:
    """Roll the policy out for ``episodes`` whole episodes in one context, at once, and record them."""
    suite = contexts.suite_contexts(run_config.env_name)
    distribution = contexts.parse_distribution(context_spec, suite, protocol_of(run_config).contexts, total_rounds=1)
    env = wrap_for_context_evaluation(environment_of(run_config), distribution, episode_length=run_config.episode_length)
    evaluator = acting.Evaluator(
        env, functools.partial(ppo_networks.make_inference_fn(learner.network), deterministic=deterministic),
        num_eval_envs=episodes, episode_length=run_config.episode_length, action_repeat=1,
        key=jax.random.PRNGKey(seed), recording=recorder.recording,
    )
    metrics, recorded = evaluator.run_recorded_evaluation(learner.policy_tuple, training_metrics={}, aggregate_episodes=False)
    episode_batches = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), recorded)  # [K, T, ...]
    view = learner.view(episode_batches, run_config)
    recorder.record(contexts.spec_label(context_spec), environment_steps, recorded, view)
    return ContextOutcome(context_spec, np.asarray(metrics["eval/episode_reward"]), np.asarray(metrics["eval/episode_cost"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="W&B run name (== id) of a context run trained with --store_model true")
    parser.add_argument("--contexts", nargs="+", required=True,
                        help="context specs within the run's evaluation protocol, e.g. uniform, or level:1 level:2 for a suite with levels")
    parser.add_argument("--episodes", type=int, default=64, help="episodes per context, rolled out in parallel")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deterministic", action="store_true", help="the mean action instead of the sampling policy the run was evaluated with")
    parser.add_argument("--output_directory", type=pathlib.Path, default=pathlib.Path("replays"),
                        help="records go to <output_directory>/<run name>/seed<seed>/ (one replay never overwrites another)")
    parser.add_argument("--entity", default=WANDB_ENTITY)
    parser.add_argument("--project", default=WANDB_PROJECT)
    arguments = parser.parse_args()

    repository = pathlib.Path(__file__).resolve().parents[1]
    run = wandb.Api().run(f"{arguments.entity}/{arguments.project}/{arguments.run}")
    require_the_runs_policy_code(run.commit, repository)
    run_config = argparse.Namespace(**run.config)
    checkpoint_directory = fetch_latest_checkpoint(run, arguments.output_directory / "checkpoints")
    environment_steps = int(checkpoint_directory.name)
    deterministic = arguments.deterministic or bool(run_config.deterministic_eval)
    print(
        f"{run.name}: arm {run.config['arm']!r}, checkpoint at {environment_steps:,} steps, "
        f"{'deterministic' if deterministic else 'sampling'} policy (the run evaluated with deterministic_eval={run_config.deterministic_eval})"
    )
    learner = learner_from_checkpoint(checkpoint_directory, run_config)
    recorder = EpisodeRecorder(
        directory=arguments.output_directory / run.name / f"seed{arguments.seed}", env_name=run_config.env_name, run_name=run.name,
        arm=run.config["arm"], num_episodes=arguments.episodes,
        sensors_key=contexts.SENSORS_KEY, context_key=contexts.TRANSITION_CONTEXT_KEY,
        written=lambda path: None,  # a replay's records are local files; there is no run to hand them to
    )

    outcomes = [
        replay_context(run_config, learner, deterministic, spec, arguments.episodes, arguments.seed, recorder, environment_steps)
        for spec in arguments.contexts
    ]
    print(f"\n{'context':>10} {'episodes':>8} {'return':>8} {'cost':>8} {'cost sd':>8} {'cost max':>9} {'under budget':>13}   budget {run_config.safety_bound:g}")
    for outcome in outcomes:
        under = int((outcome.costs <= run_config.safety_bound).sum())
        print(
            f"{outcome.context_spec:>10} {len(outcome.costs):8d} {outcome.returns.mean():8.1f} {outcome.costs.mean():8.1f} "
            f"{outcome.costs.std():8.1f} {outcome.costs.max():9.1f} {under:6d} / {len(outcome.costs):<4d}"
        )
    print(f"records in {recorder.directory}; review with: python -m training.review --records {recorder.directory.parent}")


if __name__ == "__main__":
    main()
