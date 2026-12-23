"""How often a layout of Safe Goal Point has overlapping hazards, and how often a goal that
respawns would find no free spot and land on the robot, for each hazard count.

    JAX_PLATFORMS=cpu .venv/bin/python -m scripts.analysis.layout_overlaps

A respawning goal tries ``max_placement_attempts`` random spots. With a share f of the arena free it
fails with probability (1 − f)^attempts, computed here per layout from a fine grid of spots; the
robot stands where the episode starts. Hazards never move, so a layout's overlap lasts an episode.
"""
from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from crax import envs
from crax.envs.safe_goal import HAZARD_ACTIVATION_KEY

GRID_POINTS = 120  # per side of the arena


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layouts", type=int, default=2000, help="layouts per hazard count")
    parser.add_argument("--hazard_counts", type=int, nargs="+", default=(8, 10, 12, 14, 15, 16, 17, 18, 19, 20))
    arguments = parser.parse_args()
    adapter = envs.get_environment("safe_goal_point", level=1)
    environment = adapter.unwrapped
    hazard_radii, goal_radius = np.asarray(environment._hazard_radii), float(environment._goal_radii[0])
    west, south, east, north = environment._placement_extents
    margin, attempts = environment._placement_margin, environment._max_placement_attempts
    grid = np.stack(np.meshgrid(np.linspace(west + margin, east - margin, GRID_POINTS), np.linspace(south + margin, north - margin, GRID_POINTS)), -1).reshape(-1, 2)

    @jax.jit
    @jax.vmap
    def layout(key: jax.Array, context: jax.Array):
        state = adapter.reset_with_context(key, context)
        positions, active = state.info["hazard_positions"][:, :2], state.info[HAZARD_ACTIVATION_KEY] > 0.5
        distances = jnp.linalg.norm(positions[:, None] - positions[None], axis=-1)
        overlap = jnp.asarray(hazard_radii)[:, None] + jnp.asarray(hazard_radii)[None] - distances
        overlap = jnp.where(jnp.triu(active[:, None] & active[None], k=1), overlap, 0.0)
        robot = state.pipeline_state.xpos[environment._agent_body][:2]
        free_of_hazards = jnp.where(active, jnp.linalg.norm(jnp.asarray(grid)[:, None] - positions[None], axis=-1) - jnp.asarray(hazard_radii), jnp.inf).min(axis=1) >= goal_radius
        free = free_of_hazards & (jnp.linalg.norm(jnp.asarray(grid) - robot, axis=-1) >= goal_radius + environment._agent_keepout)
        return overlap.max(), (overlap > 0.0).sum(), free.mean()

    print("hazards  layouts with an overlap  overlapping pairs  largest overlap (m)  free share: mean / 1% lowest  a respawn fails")
    for count in arguments.hazard_counts:
        keys = jax.random.split(jax.random.PRNGKey(count), arguments.layouts)
        contexts = jnp.tile(jnp.asarray([float(count), 1.0]), (arguments.layouts, 1))
        largest, pairs, free = (np.asarray(value) for value in layout(keys, contexts))
        print(f"{count:7d}  {np.mean(pairs > 0):22.1%}  {pairs.mean():17.3f}  {largest.max():19.2f}  {free.mean():17.1%} / {np.quantile(free, 0.01):.1%}  {np.mean((1.0 - free) ** attempts):15.2e}")


if __name__ == "__main__":
    main()
