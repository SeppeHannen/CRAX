"""Submit the evaluations of a group's trained policies to Snellius: one SLURM job per run.

    .venv/bin/python -m training.experiments.snellius_evaluations --group <wandb_group> \\
        --account <account> --partition gpu_a100 --time 04:00:00 [--evaluations tuning] [--dry-run]

Each job runs ``training.stored_policies`` for one finished run. A job that was interrupted is
submitted again: the outcomes that the run already has are not made again.
"""
from __future__ import annotations

import argparse
import pathlib
from typing import Sequence

from training.config import WANDB_ENTITY, WANDB_PROJECT
from training.experiments.snellius import Cluster, Resources, job_script, pushed_commit, submit
from training.stored_policies.evaluations import EVALUATIONS, RESULT_EVALUATIONS
from training.stored_policies.group import finished_runs


def evaluation_script(cluster: Cluster, resources: Resources, commit: str, group: str, run_name: str, evaluations: Sequence[str]) -> str:
    """The job that evaluates one run of a group."""
    return job_script(
        cluster, resources, commit, group=group, label=f"evaluate_{run_name}", module="training.stored_policies",
        argv=("--group", group, "--run", run_name, "--evaluations", *evaluations),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", required=True, help="W&B group whose finished runs are evaluated")
    parser.add_argument("--evaluations", nargs="+", choices=tuple(EVALUATIONS), default=RESULT_EVALUATIONS)
    Resources.add_flags(parser)
    parser.add_argument("--host", default="snellius", help="ssh host alias of the cluster")
    parser.add_argument("--dry-run", action="store_true", help="print the job scripts; submit nothing")
    arguments = parser.parse_args()

    commit = pushed_commit(pathlib.Path(__file__).resolve().parents[2])
    names = [run.name for run in finished_runs(WANDB_ENTITY, WANDB_PROJECT, arguments.group)]
    cluster = Cluster.connect(arguments.host)
    resources = Resources.from_arguments(arguments)
    scripts = {name: evaluation_script(cluster, resources, commit, arguments.group, name, arguments.evaluations) for name in names}
    if arguments.dry_run:
        print("\n".join(scripts.values()))
        return
    submit(cluster, commit, arguments.group, scripts)


if __name__ == "__main__":
    main()
