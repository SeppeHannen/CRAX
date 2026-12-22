"""Several evaluations in one compiled rollout.

A context is a value on the environment axis, so the policy can be tested on several sets of
contexts at the same time: every set gets an equal block of the parallel environments, one after
another in the order of the names. One rollout is one compiled program and takes about as long as
a rollout on one of the sets.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Callable, Tuple


@dataclasses.dataclass(frozen=True)
class EvaluationPopulations:
    """The named blocks of an evaluation's environments, and the wrapper that gives every block its contexts."""

    names: Tuple[str, ...]  # block i holds the evaluation names[i], reported under evaluation/<names[i]>/
    wrap_env_fn: Callable[..., Any]  # as the trainer's own wrap_env_fn, for the environments of all blocks

    def __post_init__(self) -> None:
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError(f"evaluation populations need distinct names, at least one; got {self.names}")
