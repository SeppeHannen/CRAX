"""The training runs of a W&B group whose policies are evaluated and reported."""
from __future__ import annotations

from typing import List

import wandb

from training.contexts.training_log import TRAINING_LOG_FILE
from training.dashboard.budget_run import budget_run_id

FINISHED = "finished"
INTERRUPTED = ("crashed", "failed", "killed")


def finished_runs(entity: str, project: str, group: str) -> List[wandb.apis.public.Run]:
    """The finished runs of a group, by name. An interrupted run is left out and named: it is
    executed again with the same seed (Appendix C), and whoever reads the runs checks that every
    seed is there. Any other state, such as a run that still trains, raises.

    W&B also calls a run finished whose process was killed by a signal (docs/known_defects.md), so
    the training log decides: a run writes it as its last file, after training."""
    runs = [run for run in wandb.Api().runs(f"{entity}/{project}", filters={"group": group}) if run.id != budget_run_id(group)]
    finished = [run for run in runs if run.state == FINISHED and _has_training_log(run)]
    interrupted = [run.name for run in runs if run.state in INTERRUPTED or (run.state == FINISHED and run not in finished)]
    others = {run.name: run.state for run in runs if run.state not in (FINISHED, *INTERRUPTED)}
    if not finished or others:
        raise ValueError(f"group {group!r} has {len(finished)} finished runs; not ended yet: {others}")
    if interrupted:
        print(f"left out, interrupted: {interrupted}")
    return sorted(finished, key=lambda run: run.name)


def _has_training_log(run: wandb.apis.public.Run) -> bool:
    # from the full list: asked for one file by its name, W&B answers with an empty entry if there is none
    return any(file.name == TRAINING_LOG_FILE for file in run.files(per_page=10_000))
