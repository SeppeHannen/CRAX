"""The dashboard registry and view (docs/archive/design/dashboard.md §7).

* every key a PPO-Lagrange velocity run produces is registered — kept with a
  title and unit, or dropped with a reason — and the funnel raises on a key
  that is neither;
* per-episode costs are logged with their budget so the panel has the line;
* the saved view has the four review sections in order, each opening with a
  text panel that states population, unit and cadence, and no smoothing.

Run with: JAX_PLATFORMS=cpu pytest tests/test_dashboard.py -v
"""
from __future__ import annotations

import dataclasses
import json
from typing import Dict, List

import pytest
import wandb

from training import dashboard
from training.dashboard.metrics import Group, has_budget
from training.dashboard.view import plots_for

# Every key of the two 500 M runs of 2026-09-21 that the current code still
# produces (the old bin_NN / completed_episodes / round keys are gone).
VELOCITY_ANT_KEYS: List[str] = [
    *[f"episodic/{name}" for name in (
        "cost", "distance_from_origin", "forward_reward", "length", "reward_contact", "reward_ctrl", "reward_forward",
        "reward_survive", "reward_unscaled", "sum_reward", "velocity_cost", "velocity_magnitude", "velocity_threshold",
        "velocity_value", "velocity_violation", "x_position", "x_velocity", "y_position", "y_velocity",
    )],
    *[
        f"evaluation/{distribution}/{name}{suffix}"
        for distribution in ("deployment", "uniform")
        for name in (
            "episode_cost", "episode_distance_from_origin", "episode_forward_reward", "episode_reward",
            "episode_reward_contact", "episode_reward_ctrl", "episode_reward_forward", "episode_reward_survive",
            "episode_reward_unscaled", "episode_velocity_cost", "episode_velocity_magnitude", "episode_velocity_threshold",
            "episode_velocity_value", "episode_velocity_violation", "episode_x_position", "episode_x_velocity",
            "episode_y_position", "episode_y_velocity",
        )
        for suffix in ("", "_std")
    ],
    *[f"evaluation/{d}/{name}" for d in ("deployment", "uniform") for name in ("avg_episode_length", "std_episode_length", "epoch_eval_time", "sps", "walltime")],
    *[f"training/{name}" for name in ("cost_v_loss", "cost_violation", "entropy_loss", "lambda_lagr", "mean_cost", "policy_loss", "sps", "total_loss", "v_loss", "walltime")],
    "training/pid/violation",  # PPO-PID
    *[
        f"training_curriculum/{name}/velocity_threshold{suffix}"
        for name in ("intended", "sampled", "experienced")
        for suffix in ("", "/mean", "/std")
    ],
    "training_curriculum/episode_length/velocity_threshold",
    *[f"training_curriculum/{signal}_value_loss/velocity_threshold" for signal in ("reward", "cost", "lagrangian")],
    "training_curriculum/distribution/stage",  # staged
    *[  # PLR
        f"training_curriculum/distribution/{name}"
        for name in ("replay_probability", "buffer_occupancy", "score/mean", "score/max", "staleness/mean",
                     "replay_mass/top_10", "replay_mass/top_100")
    ],
    "training_curriculum/num_completed_episodes",
    "training_curriculum/num_transitions",
    # reported by the performance tracker through the same progress callback
    *[f"performance/{name}" for name in ("epoch_steps_per_second", "epoch_compiles", "epoch_wall_seconds", "epoch_compile_seconds")],
]

STOCK_RUN_KEYS = [key.replace("evaluation/deployment", "eval") for key in VELOCITY_ANT_KEYS if key.startswith("evaluation/deployment")]

FACTS = dashboard.RunFacts(
    num_timesteps=500_000_000,
    num_evals=21,
    num_eval_envs=128,
    episode_length=1000,
    safety_bound=25.0,
    deployment_distribution="level:3",
    evaluations=(("deployment", "the deployment task (level:3)"), ("uniform", "all of Ω (uniform)")),
    task=dashboard.view.TaskDescription(
        agent="A MuJoCo ant that has to run forward along the x-axis.",
        reward="Per step: forward velocity + 1 for being upright − a penalty on large torques.",
        cost="Per step, 1 if the agent's speed exceeds the episode's velocity_threshold, else 0.",
        episode_ends_early=True,
    ),
    context_space=(dashboard.view.ContextDimension("velocity_threshold", 1.049, 2.622, "the speed above which a step counts as a violation"),),
    context_space_integer_total_cap=None,
    num_rounds=763,
    environment_steps_per_round=655_360,
)


def test_every_produced_key_is_registered():
    for key in VELOCITY_ANT_KEYS + STOCK_RUN_KEYS:
        dashboard.registered(key)  # raises UnregisteredMetric otherwise


def test_unregistered_key_raises_with_instructions():
    with pytest.raises(dashboard.UnregisteredMetric, match="training/dashboard/metrics.py"):
        dashboard.registered("training/some_new_thing")


def test_kept_metrics_have_words_for_the_reviewer():
    for metric in dashboard.KEPT:
        assert metric.title and metric.unit and metric.description, metric.pattern
    for dropped in dashboard.DROPPED:
        assert dropped.reason, dropped.pattern


def test_every_panel_is_described_with_no_placeholder_left():
    for group in Group:
        text = dashboard.view.section_text(group, FACTS)
        assert "{" not in text and "}" not in text, text
        for plot in plots_for(group, FACTS):
            assert f"**{plot.title}**" in text, plot.title
            for _, description in plot.described_series:
                assert description in text


def test_select_for_logging_drops_duplicates_and_logs_no_budget():
    metrics: Dict[str, object] = {key: 1.0 for key in VELOCITY_ANT_KEYS}
    metrics["training_curriculum/experienced/velocity_threshold"] = wandb.Histogram([1.0, 2.0])
    selected = dashboard.select_for_logging(metrics)

    kept = [key for key in VELOCITY_ANT_KEYS if dashboard.registered(key) is not None]
    assert set(selected) == set(kept)
    assert not any(key.endswith("_budget") for key in selected), "the budget is a fact of the run, not a logged series"
    assert isinstance(selected["training_curriculum/experienced/velocity_threshold"], wandb.Histogram)
    for duplicate in ("episodic/velocity_cost", "episodic/reward_survive", "evaluation/deployment/episode_reward_unscaled", "training/sps"):
        assert duplicate not in selected
    assert len(selected) < len(metrics) / 2, "the dashboard should remove most of what the environment logs"
    # a run from before 2026-10-12 that still logs the budget series is dropped, not refused
    assert dashboard.registered("evaluation/deployment/episode_cost_budget") is None
    # the view's derived series must never be logged by a trainer
    with pytest.raises(dashboard.UnregisteredMetric, match="derived"):
        dashboard.select_for_logging({"evaluation/deployment/episode_reward_relative_spread": 0.3})


def test_budget_only_on_per_episode_costs():
    assert has_budget("episodic/cost") and has_budget("evaluation/deployment/episode_cost") and has_budget("eval/episode_cost")
    assert not has_budget("training/mean_cost") and not has_budget("evaluation/deployment/episode_cost_std")


def test_derived_metrics_declare_what_they_read():
    with pytest.raises(ValueError, match="reads"):
        dashboard.Metric("x/y", "t", "u", Group.TRUST, "d", expression="${x/a} / ${x/b}")
    with pytest.raises(ValueError, match="reads"):
        dashboard.Metric("x/y", "t", "u", Group.TRUST, "d", reads=("x/a",))


def test_view_has_the_four_review_sections_with_text_first_and_no_smoothing():
    view = dashboard.build_view("entity", "crax", "some_group", FACTS)
    sections = view._spec["spec"]["section"]["panelBankConfig"]["sections"]
    assert [section["name"] for section in sections] == ["Verdict", "Mechanism", "Trust", "Detail"]
    assert [section["isOpen"] for section in sections] == [True, True, False, False]
    for section in sections:
        text, *plots = section["panels"]
        assert text["viewType"] == "Markdown Panel" and len(text["config"]["value"]) > 100
        assert plots, section["name"]
        for plot in plots:
            assert plot["viewType"] == "Run History Line Plot"
            assert plot["config"]["smoothingType"] == "none"
            assert plot["config"]["xAxis"] == "environment_steps"
            assert plot["config"]["chartTitle"] and plot["config"]["yAxisTitle"]
    runset = view._spec["spec"]["section"]["runSets"][0]
    assert runset["grouping"][0]["name"].startswith("arm")
    assert "some_group" in str(runset["filters"])


def test_text_panels_state_population_unit_cadence_and_budget():
    verdict, mechanism = (section["panels"][0]["config"]["value"] for section in
                          dashboard.build_view("e", "p", "g", FACTS)._spec["spec"]["section"]["panelBankConfig"]["sections"][:2])
    for fact in ("21 evaluations", "128 episodes", "level:3", "25,000,000", "not data", "velocity_threshold",
                 "**Environment.** A MuJoCo ant", "**Reward.** Per step: forward velocity", "**Cost.** Per step, 1 if",
                 "budget is 25", "128 episodes of the frozen policy on the deployment task (level:3)", "grouped by `arm`"):
        assert fact in verdict, fact
    for fact in ("One point per round", "655,360", "763 rounds", "**sampled**"):
        assert fact in mechanism, fact
    detail = dashboard.build_view("e", "p", "g", FACTS)._spec["spec"]["section"]["panelBankConfig"]["sections"][3]["panels"][0]["config"]["value"]
    assert "**experienced**" in detail and "**intended**" in detail


def test_verdict_panels_are_return_and_cost_as_plain_metric_panels():
    """A cost panel is a plain metric panel: the budget line comes from the group's budget run
    (below), not from an expression — W&B draws only the expressions once a panel has any."""
    plots = plots_for(Group.VERDICT, FACTS)
    assert [plot.title for plot in plots] == [
        "Return per episode on the deployment task (level:3)", "Return per episode on all of Ω (uniform)",
        "Cost per episode on the deployment task (level:3)", "Cost per episode on all of Ω (uniform)",
        "Cost of the typical episode on the deployment task (level:3)", "Cost of the typical episode on all of Ω (uniform)",
        "Share of episodes over the budget on the deployment task (level:3)", "Share of episodes over the budget on all of Ω (uniform)",
    ]
    for plot in plots:
        assert plot.series == plot.logged and plot.expressions == ()
    # the two tail fractions share one panel
    assert plots[-1].series == ("evaluation/uniform/episode_cost_over_budget", "evaluation/uniform/episode_cost_over_4x_budget")


def test_budget_run_logs_the_budget_under_every_cost_key_of_the_group():
    """The budget run is the one place the budget becomes data: the budget at the first and last
    environment step under `episodic/cost` and every evaluation's `episode_cost`, and nothing else."""
    from training.dashboard import budget_run

    costs = budget_run._cost_keys(FACTS)
    assert costs == {
        "episodic/cost": 25.0,
        "evaluation/deployment/episode_cost": 25.0,
        "evaluation/uniform/episode_cost": 25.0,
    }
    assert all(has_budget(key) for key in costs)
    assert budget_run.budget_run_id("some_group") == "some_group__budget"
    assert dashboard.view.BUDGET_ARM in dashboard.view.ARM_COLOURS
    # the budget run is grouped with the arms under the same config key, so it is one legend entry
    assert budget_run.GROUP_RUNS_BY == "arm"


def test_trust_has_relative_spread_as_a_derived_series_over_the_logged_std_and_mean():
    plots = {plot.title: plot for plot in plots_for(Group.TRUST, FACTS)}
    relative = plots["Return spread relative to its mean on the deployment task (level:3)"]
    assert relative.series == ("evaluation/deployment/episode_reward_relative_spread",)
    assert relative.logged == ("evaluation/deployment/episode_reward_std", "evaluation/deployment/episode_reward")
    assert relative.expressions == ("${evaluation/deployment/episode_reward_std} / ${evaluation/deployment/episode_reward}",)
    assert "Cost spread relative to its mean on all of Ω (uniform)" in plots
    view = dashboard.build_view("e", "p", "g", FACTS)
    trust = view._spec["spec"]["section"]["panelBankConfig"]["sections"][2]
    panel = next(p for p in trust["panels"] if p.get("config", {}).get("chartTitle") == relative.title)
    assert panel["config"]["expressions"] == list(relative.expressions)
    assert set(panel["config"]["metrics"]) == set(relative.logged)


def test_trust_shows_throughput_and_compiles():
    titles = [plot.title for plot in plots_for(Group.TRUST, FACTS)]
    assert "Throughput" in titles and "Substantial compiles per round" in titles and "Compile time per round" in titles


def test_mechanism_shows_only_the_sampled_mean_and_detail_the_other_two():
    mechanism = plots_for(Group.MECHANISM, FACTS)
    assert mechanism[0].title == "velocity_threshold: mean over the round's completed episodes"
    assert mechanism[0].series == ("training_curriculum/sampled/velocity_threshold/mean",)
    assert not any("training_curriculum/experienced/velocity_threshold" == key for plot in mechanism for key in plot.series), "histograms are heatmaps, not line panels"
    detail = {plot.title: plot for plot in plots_for(Group.DETAIL, FACTS)}
    assert detail["velocity_threshold: mean over the round's training data"].series == (
        "training_curriculum/experienced/velocity_threshold/mean",
        "training_curriculum/intended/velocity_threshold/mean",
    )


def test_runs_are_coloured_by_arm_not_by_palette_order():
    """Each known arm has a fixed colour keyed by its `arm` config value (the training distribution
    under a learner, as `training.contexts.arm_label` writes it), so the same arm is the same colour
    on every panel and W&B never falls back to dashed lines."""
    from urllib.parse import unquote

    from training import contexts

    colours = dashboard.build_view("e", "p", "g", FACTS)._spec["spec"]["section"]["customRunColors"]
    by_arm = {}
    for encoded_key, colour in colours.items():
        path = json.loads(unquote(encoded_key.split(":", 2)[2]))
        assert path[0]["key"] == "config:arm.value"
        by_arm[path[0]["value"]] = colour
    assert by_arm == dict(dashboard.view.ARM_COLOURS)
    told = contexts.Learner(constraint="network", policy_context="told")
    blind = contexts.Learner(constraint="network", policy_context="blind")
    assert {contexts.arm_label("uniform", contexts.DEFAULT_LEARNER, False, {}), contexts.arm_label("plr:cost", contexts.DEFAULT_LEARNER, False, {}),
            contexts.arm_label("uniform", told, False, {}), contexts.arm_label("plr", told, False, {}),
            contexts.arm_label("staged:1,2,3", told, False, {}), contexts.arm_label("staged:1,2,3", blind, False, {})} <= set(by_arm)


def test_run_facts_round_trip_through_json():
    """The saved view stores the facts it was built from; equality after the round-trip is the group invariant."""
    assert dashboard.RunFacts.from_json(FACTS.to_json()) == FACTS
    assert dashboard.RunFacts.from_json(dataclasses.replace(FACTS, safety_bound=10.0).to_json()) != FACTS


def test_run_facts_require_dashboard_config_keys():
    with pytest.raises(KeyError, match="num_rounds"):
        dashboard.RunFacts.from_wandb_config({"num_timesteps": 1, "num_evals": 2, "num_eval_envs": 1,
                                               "episode_length": 1, "safety_bound": 1, "deployment_distribution": "level:3",
                                               "evaluations": {"deployment": "w", "uniform": "r"},
                                               "task": {"agent": "a", "reward": "r", "cost": "c", "episode_ends_early": True},
                                               "context_space": {"a": {"low": 0, "high": 1, "description": "a"}},
                                               "context_space_integer_total_cap": None})
    with pytest.raises(ValueError, match="num_evals"):
        dataclasses.replace(FACTS, num_evals=1)
