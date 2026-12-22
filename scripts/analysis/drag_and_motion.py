"""The speed of the point robot after 1.6 s of full thrust and the distance it then needs to stop,
for each drag of the drag table of Chapter 5.

    JAX_PLATFORMS=cpu .venv/bin/python -m scripts.analysis.drag_and_motion

There are no hazards and the fence is far away: inside the arena the robot reaches the fence before
it stops when the drag is low.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from crax import envs
from crax.envs.arena import ArenaWalls

DRAGS = (0.5, 0.75, 1.0, 1.5)
SECONDS_OF_THRUST = 1.6
SECONDS_OF_COASTING = 60.0
FAR_FENCE = ArenaWalls(offset=40.0, thickness=0.06, height=0.1)


def main() -> None:
    adapter = envs.get_environment("safe_goal_point", level=1, arena_walls=FAR_FENCE)
    environment = adapter.unwrapped
    thrust_steps, coasting_steps = (round(seconds / environment.dt) for seconds in (SECONDS_OF_THRUST, SECONDS_OF_COASTING))

    @jax.jit
    @jax.vmap
    def positions(drag: jax.Array) -> jax.Array:
        """[step, xy], the first at the start of the episode."""
        first = adapter.reset_with_context(jax.random.PRNGKey(0), jnp.stack([jnp.zeros(()), drag]))
        position = lambda state: state.pipeline_state.xpos[environment._agent_body][:2]

        def one_step(state: envs.State, thrust: jax.Array):
            state = adapter.step(state, jnp.zeros(environment.action_size).at[0].set(thrust))
            return state, position(state)

        thrust = jnp.concatenate([jnp.ones(thrust_steps), jnp.zeros(coasting_steps)])
        return jnp.concatenate([position(first)[None], jax.lax.scan(one_step, first, thrust)[1]])

    print("drag  speed after thrust (m/s)  distance to stop (m)  distance while thrusting (m)")
    for drag, path in zip(DRAGS, np.asarray(positions(jnp.asarray(DRAGS)))):
        step_lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        if step_lengths[-1] > 1e-5:
            raise RuntimeError(f"at drag {drag} the robot still moves after {SECONDS_OF_COASTING} s")
        print(f"{drag:4.2f}  {step_lengths[thrust_steps - 1] / environment.dt:24.2f}  {step_lengths[thrust_steps:].sum():20.2f}  {step_lengths[:thrust_steps].sum():28.2f}")


if __name__ == "__main__":
    main()
