"""The cases of an evaluation: an evaluation context with an evaluation condition.

Built from ``study/``, the one place that defines the evaluation contexts, the wrong inputs and the
walks of the drag, so that the analysis finds what it expects.
"""
from __future__ import annotations

import dataclasses
from typing import Sequence, Tuple

import numpy as np

from study.changing_drag import CHANGING_DRAG_CONTEXTS, RANDOM_WALK_SIZES
from study.context_space import EVALUATION_DRAG, EVALUATION_HAZARD_COUNT
from study.wrong_inputs import TRUE_INPUT, WRONG_INPUTS

# A context as the arrays below hold it. The order is that of Safe Goal Point's context; the rollout checks it.
DIMENSION_NAMES: Tuple[str, ...] = ("hazard_count", "drag")
DRAG = DIMENSION_NAMES.index("drag")


@dataclasses.dataclass(frozen=True)
class Cases:
    """``C`` cases, one per row. ``conditions`` names each row's condition: the context input for
    a constant drag (``true input`` or a key of ``WRONG_INPUTS``)."""

    conditions: np.ndarray  # [C] str
    contexts: np.ndarray  # [C, D] the true context; its drag is the drag of the first time step
    context_inputs: np.ndarray  # [C, D] the context a context-conditioned policy receives, for the whole episode
    walk_sizes: np.ndarray  # [C] σ: the standard deviation the walk of the drag has at the end of an episode; 0 is a constant drag
    walk_ranges: np.ndarray  # [C, 2] the drags at which the walk is reflected; not read where σ = 0

    def __post_init__(self) -> None:
        count = self.conditions.shape[0]
        expected = {"contexts": (count, len(DIMENSION_NAMES)), "context_inputs": (count, len(DIMENSION_NAMES)), "walk_sizes": (count,), "walk_ranges": (count, 2)}
        for name, shape in expected.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"Cases.{name} has shape {getattr(self, name).shape}, expected {shape}")

    @property
    def count(self) -> int:
        return int(self.conditions.shape[0])


def true_input_cases(cells: np.ndarray) -> Cases:
    """The evaluation contexts of the selected cells (``[band, count]`` of bool), the policy's input the true context."""
    contexts = _contexts(EVALUATION_HAZARD_COUNT[cells], EVALUATION_DRAG[cells])
    return _constant_drag(TRUE_INPUT, contexts, contexts)


def wrong_input_cases(cells: np.ndarray) -> Cases:
    """The evaluation contexts of the selected cells, once for every wrong input."""
    contexts = _contexts(EVALUATION_HAZARD_COUNT[cells], EVALUATION_DRAG[cells])
    return _joined([
        _constant_drag(name, contexts, _contexts(wrong.input_count[cells], wrong.input_drag[cells])) for name, wrong in WRONG_INPUTS.items()
    ])


def changing_drag_cases() -> Cases:
    """The 25 contexts of the evaluation with changing drag, once for every size of the walk. The
    policy's input is the context at the start of the episode."""
    contexts = _contexts(np.asarray([c.hazard_count for c in CHANGING_DRAG_CONTEXTS]), np.asarray([c.starting_drag for c in CHANGING_DRAG_CONTEXTS]))
    ranges = np.asarray([c.drag_range for c in CHANGING_DRAG_CONTEXTS])
    constant = _constant_drag(TRUE_INPUT, contexts, contexts)
    return _joined([
        dataclasses.replace(constant, walk_sizes=np.full(constant.count, size), walk_ranges=ranges) for size in RANDOM_WALK_SIZES
    ])


def _contexts(hazard_count: np.ndarray, drag: np.ndarray) -> np.ndarray:
    values = {"hazard_count": hazard_count, "drag": drag}
    return np.stack([np.asarray(values[name], dtype=np.float64) for name in DIMENSION_NAMES], axis=-1)


def _constant_drag(condition: str, contexts: np.ndarray, context_inputs: np.ndarray) -> Cases:
    count = contexts.shape[0]
    return Cases(
        conditions=np.full(count, condition), contexts=contexts, context_inputs=context_inputs,
        walk_sizes=np.zeros(count), walk_ranges=np.repeat(contexts[:, DRAG, None], 2, axis=1),
    )


def _joined(parts: Sequence[Cases]) -> Cases:
    return Cases(**{field.name: np.concatenate([getattr(part, field.name) for part in parts]) for field in dataclasses.fields(Cases)})
