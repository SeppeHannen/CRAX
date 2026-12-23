"""What an evaluation of a stored policy records: the return and the cost of every episode.

The means and standard deviations the measures are computed from (``study/measures.py``) are derived
from the episodes here, so they are never stored next to numbers they could disagree with.
"""
from __future__ import annotations

import dataclasses
import pathlib

import numpy as np

from training.stored_policies.cases import Cases

OUTCOMES_DIRECTORY = "evaluations"  # among the W&B files of the training run whose policy it is


@dataclasses.dataclass(frozen=True)
class CaseOutcomes:
    """One evaluation of one checkpoint: ``n`` episodes in each of ``C`` cases."""

    evaluation: str
    environment_steps: int  # the checkpoint: how many steps the policy had trained for
    seed: int  # of the layouts, the walks and the actions; the same for every policy that is compared
    cases: Cases
    episode_returns: np.ndarray  # [C, n]
    episode_costs: np.ndarray  # [C, n]
    steps_outside_arena: np.ndarray  # [C, n] an episode that left the arena meets neither goal nor hazard (docs/known_defects.md)

    def __post_init__(self) -> None:
        shape = (self.cases.count, self.episodes)
        for name in ("episode_returns", "episode_costs", "steps_outside_arena"):
            values = getattr(self, name)
            if values.shape != shape:
                raise ValueError(f"CaseOutcomes.{name} has shape {values.shape}, expected {shape}")
            if not np.isfinite(values).all():
                raise ValueError(f"CaseOutcomes.{name} holds values that are not finite: the simulation or the policy diverged")
        escaped = self.steps_outside_arena > 0
        if escaped.any():
            worst_case = int(np.argmax(self.steps_outside_arena.max(axis=1)))
            raise ValueError(
                f"{self.evaluation!r} at step {self.environment_steps}: "
                f"{int(escaped.sum())} of {self.steps_outside_arena.size} episodes left the arena "
                f"(worst context {self.cases.contexts[worst_case].tolist()}, "
                f"max {float(self.steps_outside_arena.max()):g} steps outside)"
            )

    @property
    def episodes(self) -> int:
        return int(self.episode_returns.shape[1])

    @property
    def mean_return(self) -> np.ndarray:
        return self.episode_returns.mean(axis=1)

    @property
    def return_spread(self) -> np.ndarray:
        """``[C]``: the sample standard deviation of the episode return (denominator n − 1)."""
        return self.episode_returns.std(axis=1, ddof=1)

    @property
    def mean_cost(self) -> np.ndarray:
        return self.episode_costs.mean(axis=1)

    @property
    def cost_spread(self) -> np.ndarray:
        """``[C]``: the sample standard deviation of the episode cost (denominator n − 1)."""
        return self.episode_costs.std(axis=1, ddof=1)

    @staticmethod
    def file_name(evaluation: str, environment_steps: int) -> str:
        return f"{OUTCOMES_DIRECTORY}/{evaluation}_{environment_steps:012d}.npz"

    def save(self, directory: pathlib.Path) -> pathlib.Path:
        """Write the outcomes under ``directory``; returns the file's path."""
        path = directory / self.file_name(self.evaluation, self.environment_steps)
        path.parent.mkdir(parents=True, exist_ok=True)
        own = {field.name: np.asarray(getattr(self, field.name)) for field in dataclasses.fields(self) if field.name != "cases"}
        np.savez_compressed(path, **own, **{field.name: getattr(self.cases, field.name) for field in dataclasses.fields(Cases)})
        return path

    @classmethod
    def load(cls, path: pathlib.Path) -> "CaseOutcomes":
        with np.load(path) as arrays:
            cases = Cases(**{field.name: arrays[field.name] for field in dataclasses.fields(Cases)})
            own = {field.name: arrays[field.name] for field in dataclasses.fields(cls) if field.name != "cases"}
        scalars = {"evaluation": str(own.pop("evaluation")), "environment_steps": int(own.pop("environment_steps")), "seed": int(own.pop("seed"))}
        return cls(cases=cases, **scalars, **own)
