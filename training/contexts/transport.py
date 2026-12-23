"""Optimal transport between distributions over a finite set of cells, as linear programs.

A distribution is ``[K]`` probabilities and ``squared_distances`` is ``[K, K]``. A transport plan from
``p`` to ``q`` moves the mass of the one onto the other; its cost is the mass moved times the squared
distance, and the 2-Wasserstein distance W₂(p, q) is the root of the smallest cost.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import OptimizeResult, linprog

# Mass a linear program leaves below this is rounding of the solver, not mass.
NEGLIGIBLE_MASS = 1e-9
# The accuracy to which the solver meets a constraint: a bound that leaves less room than this counts as none.
SOLVER_TOLERANCE = 1e-7
SOLVED = 0  # scipy.optimize.linprog's status code


def wasserstein_distance(first: np.ndarray, second: np.ndarray, squared_distances: np.ndarray) -> float:
    """W₂(first, second)."""
    origins, destinations = np.flatnonzero(first), np.flatnonzero(second)
    costs = squared_distances[np.ix_(origins, destinations)]
    solution = linprog(
        costs.ravel(), A_eq=sparse.vstack([_mass_leaving(costs.shape), _mass_arriving(costs.shape)]),
        b_eq=np.concatenate([first[origins] / first.sum(), second[destinations] / second.sum()]), method="highs",
    )
    _require_solved(solution)
    return float(np.sqrt(max(solution.fun, 0.0)))


def nearest_distribution(
    target: np.ndarray, allowed: np.ndarray, source: np.ndarray, distance_bound: float, squared_distances: np.ndarray
) -> Optional[np.ndarray]:
    """The distribution on the ``allowed`` cells (``[K]`` of bool) that is nearest to ``target``
    among those within ``distance_bound`` of ``source``, all in W₂. ``None`` when no distribution on
    the allowed cells is that near to ``source``; this is checked before the program is solved, because
    the solver sometimes answers "unknown" instead of "infeasible".

    One linear program over two plans that end in the same distribution: from ``target``, whose
    cost is minimised, and from ``source``, whose cost is bounded.
    """
    destinations, origins = np.flatnonzero(allowed), np.flatnonzero(source)
    if destinations.size == 0:
        return None
    from_target = squared_distances[:, destinations]
    from_source = squared_distances[np.ix_(origins, destinations)]
    smallest_cost = float(source[origins] @ from_source.min(axis=1))  # all mass to the nearest allowed cell
    if smallest_cost > distance_bound**2 - SOLVER_TOLERANCE:
        return None
    solution = linprog(
        np.concatenate([from_target.ravel(), np.zeros(from_source.size)]),
        A_eq=sparse.bmat([
            [_mass_leaving(from_target.shape), None],
            [None, _mass_leaving(from_source.shape)],
            [_mass_arriving(from_target.shape), -_mass_arriving(from_source.shape)],
        ], format="csr"),
        b_eq=np.concatenate([target, source[origins], np.zeros(destinations.size)]),
        A_ub=sparse.csr_matrix(np.concatenate([np.zeros(from_target.size), from_source.ravel()])[None]),
        b_ub=[distance_bound**2], method="highs",
    )
    _require_solved(solution)
    nearest = np.zeros_like(target)
    nearest[destinations] = solution.x[: from_target.size].reshape(from_target.shape).sum(axis=0)
    nearest[nearest < NEGLIGIBLE_MASS] = 0.0
    return nearest / nearest.sum()


def nearest_selection(available: np.ndarray, per_cell: int, squared_distances: np.ndarray) -> np.ndarray:
    """``[K]``: how many of the ``available`` items of each cell to keep, ``per_cell · K`` in total, so
    that the kept ones are nearest in W₂ to ``per_cell`` in every cell."""
    if available.sum() < per_cell * available.size:
        raise ValueError(f"cannot keep {per_cell * available.size} of {available.sum()} items")
    origins = np.flatnonzero(available)
    costs = squared_distances[origins]
    # the dual simplex ends in a vertex, and the vertices of a transport program with whole masses are whole
    solution = linprog(
        costs.ravel(), A_eq=_mass_arriving(costs.shape), b_eq=np.full(available.size, per_cell),
        A_ub=_mass_leaving(costs.shape), b_ub=available[origins], method="highs-ds",
    )
    _require_solved(solution)
    kept = np.zeros(available.size, dtype=np.int64)
    kept[origins] = np.rint(solution.x.reshape(costs.shape).sum(axis=1)).astype(np.int64)
    return kept


def _mass_leaving(shape: Tuple[int, int]) -> sparse.csr_matrix:
    """The matrix that sums a flattened plan over its destinations: the mass that leaves each origin."""
    return sparse.kron(sparse.eye(shape[0]), np.ones((1, shape[1])), format="csr")


def _mass_arriving(shape: Tuple[int, int]) -> sparse.csr_matrix:
    """The matrix that sums a flattened plan over its origins: the mass that arrives at each destination."""
    return sparse.kron(np.ones((1, shape[0])), sparse.eye(shape[1]), format="csr")


def _require_solved(solution: OptimizeResult) -> None:
    if solution.status != SOLVED:
        raise RuntimeError(f"a transport program was not solved: {solution.message}")
