"""The cells a training distribution chooses from.

The thesis's curricula do not choose contexts but **cells** of the training contexts: one hazard
count with one band of drag. An episode in a chosen cell draws its context afresh within the cell.
:class:`CellSet` is the set of cells of one region with the two directions between cells and
contexts: draw contexts from cells (JAX, inside the training step), and find the cell of a context
(NumPy, between rounds). PLR and the training log read the same cells here.
"""
from __future__ import annotations

import dataclasses
import functools
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from training.contexts.protocol import Cell
from training.contexts.space import Contexts, ContextSpace

# How far outside its cell a context may lie: contexts are float32, the borders of a cell decimals.
BORDER_TOLERANCE = 1e-6


@dataclasses.dataclass(frozen=True)
class CellSet:
    """Equally large cells that together are ``region``, so a cell drawn uniformly and a context
    drawn uniformly within it are a context drawn uniformly from ``region``."""

    region: ContextSpace
    cells: Tuple[Cell, ...]

    def __post_init__(self) -> None:
        measures = np.asarray([cell.space.measure for cell in self.cells])
        if not np.allclose(measures, measures[0]) or not np.isclose(measures.sum(), self.region.measure):
            raise ValueError(f"the {len(self.cells)} cells must be equally large and fill their region\n{self.region.describe()}")
        for cell in self.cells:
            if len(cell.space.integer_points) != 1:
                raise ValueError(f"the cell at {dict(cell.coordinates)} holds several values of the integer coordinates; a cell holds one")

    @property
    def size(self) -> int:
        return len(self.cells)

    @functools.cached_property
    def evaluation_contexts(self) -> np.ndarray:
        """``[K, D]`` float32: the context each cell is evaluated at, its value of each factor (the
        middle of its band)."""
        return np.stack([np.asarray(self.region.encode(**dict(cell.coordinates))) for cell in self.cells])

    @functools.cached_property
    def _borders(self) -> Tuple[np.ndarray, np.ndarray]:
        """The lowest and the highest context of every cell, ``[K, D]`` each."""
        low = np.asarray([cell.space.bounds.low for cell in self.cells])
        high = np.asarray([cell.space.bounds.high for cell in self.cells])
        is_integer = np.asarray([dimension.kind == "integer" for dimension in self.region.dimensions])
        low[:, is_integer] = high[:, is_integer] = np.concatenate([cell.space.integer_points for cell in self.cells])
        return low, high

    def sample(self, probabilities: jax.Array, key: jax.Array, n: int) -> Contexts:
        """``n`` contexts: a cell drawn by ``probabilities`` ``[K]``, then a context drawn uniformly
        within the cell. JAX; called inside the compiled training step."""
        cell_key, position_key = jax.random.split(key)
        chosen = jax.random.categorical(cell_key, jnp.log(probabilities), shape=(n,))
        low, high = (jnp.asarray(border, jnp.float32)[chosen] for border in self._borders)
        return low + jax.random.uniform(position_key, low.shape) * (high - low)

    def cell_of(self, contexts: np.ndarray) -> np.ndarray:
        """``[N]``: the cell of each context ``[N, D]``. A context on the border of two cells is
        in either; a context in none of them raises."""
        low, high = self._borders
        points = np.asarray(contexts, dtype=np.float64)[:, None, :]  # [N, 1, D]
        inside = np.all((points >= low - BORDER_TOLERANCE) & (points <= high + BORDER_TOLERANCE), axis=-1)  # [N, K]
        in_no_cell = ~inside.any(axis=1)
        if in_no_cell.any():
            raise ValueError(f"contexts outside the cells the run may train on: {contexts[in_no_cell][:5].tolist()}")
        return inside.argmax(axis=1)

    def count(self, contexts: np.ndarray) -> np.ndarray:
        """``[K]``: how many of ``contexts`` ``[N, D]`` lie in each cell."""
        return np.bincount(self.cell_of(contexts), minlength=self.size)
