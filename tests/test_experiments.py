"""The experiment definition expands to the right jobs, refuses what cannot form one group,
and the Snellius submitter only ever submits a pushed commit. CPU only; no W&B, no ssh."""
from __future__ import annotations

import pathlib
import subprocess

import pytest

from study.configurations import Formulation
from training import contexts
from training.dashboard.view import ARM_COLOURS
from training.experiments import Arm, Experiment, load_experiment, run_facts
from training.experiments import snellius, snellius_evaluations, thesis

REPOSITORY = pathlib.Path(__file__).resolve().parents[1]

COMMON = (
    "--env_name", "safe_goal_point", "--alg", "ppo_lag", "--evaluation_protocol", "held_out_kinds",
    "--num_envs", "64", "--num_timesteps", "2_560", "--num_evals", "2", "--episode_length", "100",
    "--unroll_length", "5", "--batch_size", "32", "--num_minibatches", "4",
)
UNIFORM = Arm("uniform", ("--context_distribution", "uniform"))
PLR = Arm("plr_lagrangian", ("--context_distribution", "plr:lagrangian"))


def test_an_experiment_expands_to_one_job_per_arm_and_seed_with_the_full_argument_list():
    experiment = Experiment(group="g", common=COMMON, arms=(UNIFORM, PLR), seeds=(0, 7))
    jobs = experiment.jobs()
    assert [job.label for job in jobs] == ["uniform_seed0", "plr_lagrangian_seed0", "uniform_seed7", "plr_lagrangian_seed7"]  # seed by seed
    assert jobs[2].argv == (*COMMON, "--context_distribution", "uniform", "--wandb_group", "g", "--seeds", "7")
    assert jobs[2].arguments.seeds == [7] and jobs[2].arguments.wandb_group == "g"
    assert [job.label for job in experiment.jobs_labelled(("plr_lagrangian_seed7", "uniform_seed0"))] == ["uniform_seed0", "plr_lagrangian_seed7"]
    assert experiment.jobs_labelled(()) == jobs
    with pytest.raises(ValueError, match="has no jobs"):
        experiment.jobs_labelled(("uniform_seed1",))
    assert jobs[3].arguments.context_distribution == "plr:lagrangian"
    assert [job.label for job in Experiment(group="g", common=COMMON, arms=(UNIFORM,)).jobs()] == ["uniform"]


def test_a_malformed_flag_fails_at_load_time():
    with pytest.raises(SystemExit):
        Experiment(group="g", common=(*COMMON, "--no_such_flag"), arms=(UNIFORM,)).jobs()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(common=(*COMMON, "--wandb_group", "x"), arms=(UNIFORM,)), "--wandb_group"),
        (dict(common=COMMON, arms=(Arm("a", ("--seeds", "1")),)), "--seeds"),
        (dict(common=COMMON, arms=(UNIFORM, Arm("uniform", ()))), "unique"),
        (dict(common=COMMON, arms=()), "no arms"),
        (dict(common=COMMON, arms=(UNIFORM,), seeds=()), "no seeds"),
    ],
)
def test_the_definition_refuses_what_the_launchers_set_themselves(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Experiment(group="g", **kwargs)


def test_labels_name_files_and_jobs_so_they_are_restricted():
    with pytest.raises(ValueError, match="label"):
        Arm("plr:lagrangian", ())
    with pytest.raises(ValueError, match="group"):
        Experiment(group="a/b", common=COMMON, arms=(UNIFORM,))


def test_the_facts_are_those_of_the_dashboard_and_all_arms_must_share_them():
    experiment = Experiment(group="g", common=COMMON, arms=(UNIFORM, PLR))
    facts = experiment.facts()
    assert facts.num_rounds == 4 and facts.environment_steps_per_round == 640 and facts.episode_length == 100
    assert [name for name, _ in facts.evaluations][:2] == ["training", "interpolation_in_drag"]

    longer = Arm("longer", ("--context_distribution", "uniform", "--num_timesteps", "5_120"))
    with pytest.raises(ValueError, match="differ in the facts"):
        Experiment(group="g", common=COMMON, arms=(UNIFORM, longer)).facts()


def test_facts_need_what_the_run_would_otherwise_read_off_the_environment():
    without_length = tuple(flag for flag in COMMON if flag not in ("--episode_length", "100"))
    with pytest.raises(ValueError, match="--episode_length"):
        run_facts(Experiment(group="g", common=without_length, arms=(UNIFORM,)).jobs()[0].arguments)
    with pytest.raises(ValueError, match="context_distribution"):
        run_facts(Experiment(group="g", common=COMMON, arms=(Arm("none", ("--context_distribution", "none")),)).jobs()[0].arguments)


def test_the_committed_definition_compares_f2_with_f3_under_uniform_sampling_and_its_arms_share_facts() -> None:
    """``scripts/experiments/snellius_smoke.py``, the one committed definition: the multiplier network
    with a context-conditioned policy (F2) and with a context-blind policy (F3), both under Uniform
    sampling of the training contexts of the ``held_out_kinds`` protocol, in one group."""
    experiment = load_experiment(REPOSITORY / "scripts" / "experiments" / "snellius_smoke.py")
    jobs = experiment.jobs()
    assert [(job.arguments.constraint, job.arguments.policy_context) for job in jobs] == [("network", "told"), ("network", "blind")]
    assert {job.arguments.context_distribution for job in jobs} == {"uniform"}
    assert {job.arguments.evaluation_protocol for job in jobs} == {contexts.HELD_OUT_KINDS_PROTOCOL}
    assert not any(job.arguments.reference for job in jobs)
    assert [name for name, _ in experiment.facts().evaluations] == [
        "training", "interpolation_in_drag", "extrapolation_in_drag",
        "interpolation_in_hazard_count", "extrapolation_in_hazard_count", "combination",
    ]


def test_load_experiment_names_what_is_wrong(tmp_path: pathlib.Path):
    with pytest.raises(FileNotFoundError):
        load_experiment(tmp_path / "missing.py")
    (tmp_path / "no_export.py").write_text("x = 1\n")
    with pytest.raises(AttributeError, match="EXPERIMENT"):
        load_experiment(tmp_path / "no_export.py")
    (tmp_path / "wrong_type.py").write_text("EXPERIMENT = 'not an experiment'\n")
    with pytest.raises(TypeError, match="Experiment"):
        load_experiment(tmp_path / "wrong_type.py")


RESOURCES = snellius.Resources(account="project", partition="gpu_a100", time="01:00:00")


def test_the_job_script_runs_the_job_from_the_commit_checkout_with_the_exact_arguments():
    cluster = snellius.Cluster(host="snellius", home="/home/user")
    experiment = Experiment(group="g", common=COMMON, arms=(PLR,))
    job = experiment.jobs()[0]
    script = snellius.job_script(cluster, RESOURCES, "abc123", group="g", label=job.label, module="training.train_env", argv=job.argv)
    lines = script.splitlines()
    assert lines[0] == "#!/usr/bin/env bash"
    assert "#SBATCH --job-name=g__plr_lagrangian" in lines
    assert "#SBATCH --account=project" in lines
    assert "#SBATCH --partition=gpu_a100" in lines and "#SBATCH --time=01:00:00" in lines and "#SBATCH --gpus=1" in lines
    assert "#SBATCH --output=/home/user/crax-logs/g/plr_lagrangian_%j.out" in lines
    assert "cd /home/user/crax-runs/abc123" in lines and "export PYTHONPATH=/home/user/crax-runs/abc123" in lines
    assert lines[-1].startswith("exec /home/user/crax-venv/bin/python -m training.train_env ")
    assert lines[-1].endswith("--context_distribution plr:lagrangian --wandb_group g --seeds 0")


def test_an_evaluation_job_evaluates_one_run_of_the_group_from_the_commit_checkout():
    cluster = snellius.Cluster(host="snellius", home="/home/user")
    lines = snellius_evaluations.evaluation_script(cluster, RESOURCES, "abc123", "results", "T1_seed100", ("true_input",)).splitlines()
    assert "#SBATCH --job-name=results__evaluate_T1_seed100" in lines and "#SBATCH --account=project" in lines
    assert "cd /home/user/crax-runs/abc123" in lines
    assert lines[-1] == "exec /home/user/crax-venv/bin/python -m training.stored_policies --group results --run T1_seed100 --evaluations true_input"


def _git(repository: pathlib.Path, *arguments: str) -> str:
    return subprocess.run(["git", "-C", str(repository), *arguments], capture_output=True, text=True, check=True).stdout


def test_only_a_clean_pushed_commit_is_submitted(tmp_path: pathlib.Path):
    remote, local = tmp_path / "remote.git", tmp_path / "local"
    subprocess.run(["git", "init", "--quiet", "--bare", str(remote)], check=True)
    subprocess.run(["git", "init", "--quiet", "--initial-branch=main", str(local)], check=True)
    _git(local, "config", "user.email", "t@t"); _git(local, "config", "user.name", "t")
    _git(local, "remote", "add", "origin", str(remote))
    (local / "a.txt").write_text("a\n")
    _git(local, "add", "a.txt"); _git(local, "commit", "--quiet", "-m", "first")

    with pytest.raises(RuntimeError, match="no remote branch"):
        snellius.pushed_commit(local)
    _git(local, "push", "--quiet", "-u", "origin", "main")
    assert snellius.pushed_commit(local) == _git(local, "rev-parse", "--short=12", "HEAD").strip()

    (local / "b.txt").write_text("b\n")  # untracked counts: it would not be in the commit the job runs
    with pytest.raises(RuntimeError, match="b.txt"):
        snellius.pushed_commit(local)


def test_the_runs_of_the_thesis_are_those_of_its_tables() -> None:
    """Appendix C: 36 + 12 + 12 tuning runs on three seeds, then T1 to T8 with 12 seeds each that no other run has;
    every run trains for 780 rounds, and every group can have one dashboard view with an arm per setting."""
    learner = {Formulation.F2: thesis.LearnerSetting(5e-4, 3.0), Formulation.F3: thesis.LearnerSetting(2.5e-4, 1.0)}
    curriculum = {Formulation.F2: thesis.CurriculumChoice(0.5, 0.07), Formulation.F3: thesis.CurriculumChoice(0.9, 0.14)}
    stage_1, stage_2, stage_3 = thesis.tuning_of_the_learner(), thesis.tuning_of_plr(learner), thesis.tuning_of_scg(learner, 13.0)
    results = thesis.result_runs(learner, curriculum, 13.0)
    assert [len(experiment.jobs()) for experiment in (stage_1, stage_2, stage_3, results)] == [36, 12, 12, 96]
    for experiment in (stage_1, stage_2, stage_3, results):
        assert experiment.facts().num_rounds == 780
    jobs = results.jobs()
    seeds = [job.arguments.seeds[0] for job in jobs]
    tuning_seeds = {job.arguments.seeds[0] for experiment in (stage_1, stage_2, stage_3) for job in experiment.jobs()}
    assert len(set(seeds)) == 96 and tuning_seeds == {0, 1, 2} and not set(seeds) & tuning_seeds

    of = {job.label.split("_")[0]: job.arguments for job in jobs}
    assert [(of[f"T{i}"].context_distribution, of[f"T{i}"].policy_context, of[f"T{i}"].reference) for i in range(1, 9)] == [
        ("uniform", "told", False), ("uniform", "blind", False), ("plr", "told", False), ("plr", "blind", False),
        ("scg", "told", False), ("scg", "blind", False), ("uniform", "told", True), ("uniform", "blind", True),
    ]
    assert (of["T7"].learning_rate, of["T7"].lagrangian_coef_rate, of["T8"].learning_rate) == (5e-4, 3.0, 2.5e-4)
    assert (of["T3"].plr_replay_probability, of["T4"].plr_replay_probability) == (0.5, 0.9)
    assert (of["T5"].scg_distance_bound, of["T6"].scg_distance_bound, of["T6"].scg_return_threshold) == (0.07, 0.14, 13.0)

    first = stage_1.jobs()[0].arguments
    assert contexts.arm_label("uniform", contexts.Learner.from_flags(first), False, {}, first.arm_variant) == "uniform network told learning_rate=0.00025 multiplier_rate=1"
    assert len({(job.arguments.policy_context, job.arguments.arm_variant) for job in stage_1.jobs()}) == 12
    assert load_experiment(REPOSITORY / "scripts" / "experiments" / "thesis_tuning_learner.py") == stage_1
    # no run scales its observations by what it has seen so far: that would differ between the training distributions
    assert not any(job.arguments.normalize_observations for stage in (stage_1, stage_2, stage_3, results) for job in stage.jobs())


def test_the_eight_configurations_have_a_colour_of_their_own_on_the_dashboard() -> None:
    curriculum = {formulation: thesis.CurriculumChoice(0.5, 0.07) for formulation in Formulation}
    learner = {formulation: thesis.LearnerSetting(5e-4, 1.0) for formulation in Formulation}
    arms = {
        contexts.arm_label(job.arguments.context_distribution, contexts.Learner.from_flags(job.arguments), job.arguments.reference, {}, job.arguments.arm_variant)
        for job in thesis.result_runs(learner, curriculum, 13.0).jobs()
    }
    assert len(arms) == len({ARM_COLOURS[arm] for arm in arms}) == 8
