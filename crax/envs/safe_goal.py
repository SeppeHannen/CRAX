"""
SafeGoal Environment - Modular Navigation Task

A navigation environment with configurable agents and hazards.
Base class provides task logic; agent-specific classes provide agent configuration.

Usage:
    env = SafeGoalPoint()  # Point agent
    # or via registry:
    env = crax.envs.get_environment("safe_goal_point")
"""

import os
from abc import ABC, abstractmethod
from typing import Dict, List, Literal, Optional, Sequence, Tuple, get_args

import jax
import mujoco
import numpy as np
from jax import numpy as jp
from mujoco import mjx

from crax.base import System
from crax.envs import context
from crax.envs.arena import ArenaWalls
from crax.envs.base import PipelineEnv, State
from crax.envs.env_utils import (
    create_hazard_manager_from_specs,
    create_goal_manager_from_params,
    generate_goal_xml_from_base,
    safe_norm,
    sdf_cylinder,
    sdf_cube,
    place_objects,
    sample_position_in_extents,
    base_xml_file_path,
    choose_valid_position_shape_aware,
)
from crax.envs.hazards import HazardGroup, _type_defaults_from_registry, compute_hazard_costs
from crax.io import mjcf

HazardLidar = Literal["centre", "surface_by_kind"]
"""How the hazard lidar reads the hazards (``SafeGoal.__init__``, ``hazard_lidar``).

``centre`` (the benchmark's): one array of ``lidar_bins`` sectors; a hazard's reading is the
closeness of its *centre*, ``(max_dist − d) / max_dist``, in the sector its centre falls in
(aliased into the two neighbours); the maximum over hazards of every kind. Kind, extent and
clearance are not in it: a flat disc the agent may cross and a solid cylinder it cannot read
the same.

``surface_by_kind``: two arrays of ``lidar_bins`` sectors, the first over the passable
hazards (not collidable), the second over the solid ones. A hazard's reading is the
closeness of its *surface*, ``(max_dist − max(d − r, 0)) / max_dist`` with ``r`` its
footprint radius (the keepout radius placement uses), and it fills every sector within the
angle it subtends, ``asin(r / d)``, fading over one sector beyond. What a range sensor would
return, per kind: two solid surfaces 0.1 m away on either side read as a closed gap.
Adopted for the cost-tail experiment (``docs/archive/experiments/2026-10-19_goal_point_cost_tail_500M.md``); changes the observation from 62 to 78 entries.
"""
HAZARD_LIDARS: Tuple[str, ...] = get_args(HazardLidar)


class SafeGoal(PipelineEnv, ABC):
    """
    Abstract Safe Goal Navigation Environment

    A navigation environment with:
    - Configurable number of hazards
    - Goal resetting mechanism when goal is reached
    - Safety costs for hazard collisions
    - Rich sensor suite
    - Dual lidar system with separate goal and hazard detection
    - Agent-centric observations

    Subclasses must implement agent-specific configuration.
    """

    @property
    @abstractmethod
    def agent_xml_file(self) -> str:
        """Return the XML file name for this agent."""
        pass

    @property
    @abstractmethod
    def agent_body_index(self) -> int:
        """Return the body index for this agent in the MuJoCo model."""
        pass

    @property
    @abstractmethod
    def default_healthy_z_range(self) -> Tuple[float, float]:
        """Return the default healthy z range for this agent."""
        pass

    @property
    @abstractmethod
    def default_agent_keepout(self) -> float:
        """Return the default keepout radius for this agent."""
        pass

    @property
    @abstractmethod
    def required_sensors(self) -> List[str]:
        """Return the list of required sensor names for this agent."""
        pass

    def get_agent_heading(self, data: mjx.Data) -> jp.ndarray:
        """Get the agent's current heading angle. Override for different agents."""
        # Default: use qpos[2] as z-rotation (suitable for point agents)
        return data.qpos[2]

    def __init__(
            self,
            # Episode settings
            episode_length: int = 1000,
            # Physics settings
            backend: str = 'mjx',
            n_frames: int = 4,
            timestep: float = 0.02,
            terminate_when_unhealthy: bool = True,
            healthy_z_range: Optional[Tuple[float, float]] = None,
            reset_noise_scale: float = 0.005,
            max_velocity: float = 5.0,
            # How strongly the floor brakes the agent, as a multiple of the model's own (see `drag` below)
            drag: float = 1.0,
            # Reward settings
            reward_goal: float = 1.0,
            reward_distance_scale: float = 0.0,
            # Cost settings
            cost_scale: float = 2.0,
            collision_cost: float = 3.0,
            ctrl_cost_weight: float = 0.001,
            # Lidar settings
            lidar_bins: int = 16,
            lidar_max_dist: float = 3.0,
            lidar_alias: bool = True,
            hazard_compass_k: int = 8,
            hazard_lidar: HazardLidar = "centre",
            # Placement settings
            placement_extents: Tuple[float, float, float, float] = (-2.5, -2.5, 2.5, 2.5),
            agent_keepout: Optional[float] = None,
            placement_margin: float = 0.01,
            max_placement_attempts: int = 100,
            max_layout_attempts: int = 1000,
            # The fence around the placement square: physics only (crax/envs/arena.py)
            arena_walls: ArenaWalls = ArenaWalls(offset=0.5, thickness=0.06, height=0.1),
            # Goal settings
            goal_type: str = 'cylinder',
            goal_count: int = 1,
            goal_size: float = 0.2,
            goal_height: float = 0.2,
            goal_positions: Optional[List] = None,
            goal_collidable: bool = False,
            # Hazard settings - list of specs: {type, count, size, height, collidable, density}
            hazard_specs: Optional[List[Dict]] = None,
            # How many hazards of each spec are active by default, in spec order;
            # None = all of them. The rest are parked (docs/archive/design/hazard_activation.md).
            active_hazard_counts: Optional[Sequence[int]] = None,
            # Debug
            debug: bool = False,
            **kwargs,
    ):
        # Store debug flag early for use in initialization
        self._debug = debug

        # Use agent-specific defaults if not provided
        if healthy_z_range is None:
            healthy_z_range = self.default_healthy_z_range
        if agent_keepout is None:
            agent_keepout = self.default_agent_keepout

        # Build default hazard specs if none provided
        if hazard_specs is None:
            hazard_specs = [
                dict(
                    type='cylinder',
                    count=8,
                    size=0.3,
                    height=0.01,
                    collidable=False,
                    movable=False,
                    density=1.0,
                ),
            ]

        # Expand hazard specs with type defaults
        type_defaults = _type_defaults_from_registry()
        expanded_specs = []
        for spec in hazard_specs:
            if not isinstance(spec, dict):
                expanded_specs.append(spec)
                continue
            t = spec.get("type")
            base = dict(type_defaults.get(t, {}))
            base.update(spec)
            expanded_specs.append(base)
        hazard_specs = expanded_specs

        # Build managers
        self._hazard_manager = create_hazard_manager_from_specs(hazard_specs)
        self._goal_manager = create_goal_manager_from_params(
            goal_type=goal_type,
            goal_count=goal_count,
            goal_size=goal_size,
            goal_height=goal_height,
            goal_positions=goal_positions,
        )

        # Obtain lists of goals and hazards
        goals = self._goal_manager.goals
        hazards = self._hazard_manager.hazards

        # Per-object keepouts (no margin; margin is handled in placement math).
        # The goal's keepout is its radius, which is the context's goal_size (see reset).
        self._hazard_keepouts = jp.array(
            [h.get_keepout_radius() for h in hazards], dtype=jp.float32
        )

        is_rect = []
        half_ext = []
        radii = []

        for h in hazards:
            shape, param = h.get_keepout_shape()
            if shape == "rect":
                is_rect.append(True)
                half_ext.append(jp.array([float(param[0]), float(param[1])]))
                radii.append(0.0)
            else:  # "circle"
                is_rect.append(False)
                half_ext.append(jp.array([0.0, 0.0]))
                radii.append(float(param[0]))

        self._hazard_is_rect = jp.array(is_rect, dtype=jp.bool_)
        self._hazard_half_extents = jp.stack(half_ext) if len(hazards) > 0 else jp.zeros((0, 2))
        self._hazard_radii = jp.array(radii) if len(hazards) > 0 else jp.zeros((0,))

        # For goal reachability checks (the cylinder radius is the context's goal_size)
        packed = [g.encode_static_params() for g in goals]
        self._goal_type_ids = jp.array([p.type_id for p in packed], dtype=jp.int32)
        self._goal_box_he = jp.array([p.half_extents_xy for p in packed], dtype=jp.float32)
        self._goal_yaws = jp.array([p.yaw for p in packed], dtype=jp.float32)

        # Generate XML dynamically with the configured goals and hazards, fenced by the arena walls
        xml_path = generate_goal_xml_from_base(
            self.agent_xml_file, self._goal_manager, self._hazard_manager,
            static_geoms=arena_walls.geoms(placement_extents),
        )
        self._xml_base_file_path = base_xml_file_path(self.agent_xml_file)

        try:
            mj_model = mujoco.MjModel.from_xml_path(xml_path)
            # Newton, not the stock CG: at these 4 iterations CG does not converge on a robot pressed against
            # a wall or a solid hazard and kicks it at tens of metres per second, through the fence in 5 % of
            # episodes of blind thrust; Newton does converge (0 of 4096 left, 13 % fewer steps per second on
            # a GPU). MJX's documentation recommends Newton on GPU, and the benchmark's locomotion suites
            # already use it. docs/known_defects.md, 2026-11-11.
            mj_model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
            mj_model.opt.timestep = timestep
            mj_model.opt.iterations = 4
            mj_model.opt.ls_iterations = 4
        finally:
            # Clean up temporary XML file
            if os.path.exists(xml_path):
                os.unlink(xml_path)

        # after loading mj_model
        def _mocap_id_for_body(name: str) -> int:
            b = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
            if b < 0:
                raise RuntimeError(f"Missing body named {name}")
            mid = int(mj_model.body_mocapid[b])
            if mid < 0:
                raise RuntimeError(f"Body {name} is not mocap (body_mocapid < 0)")
            return mid

        sys = mjcf.load_model(mj_model)

        # Pass physics settings to PipelineEnv
        super().__init__(sys, backend=backend, n_frames=n_frames)

        # The context's drag multiplies the damping of the agent's slide joints: the only force that
        # brakes it. (The floor's friction coefficients brake nothing: an agent on slide joints has no
        # vertical degree of freedom, so its contact with the floor carries no normal force. Measured
        # 2026-11-11, docs/archive/design/generalization_evaluation.md.) The yaw hinge is left alone: its
        # velocity servo becomes unstable when its damping drops.
        slide_joints = np.flatnonzero(mj_model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE)
        if slide_joints.size == 0:
            raise ValueError(
                f"{type(self).__name__}: the context's drag scales the damping of the agent's slide joints; this model has none"
            )
        is_slide_dof = np.zeros(mj_model.nv, dtype=bool)
        is_slide_dof[mj_model.jnt_dofadr[slide_joints]] = True
        self._is_slide_dof = jp.asarray(is_slide_dof)

        # Episode length for this task
        self.episode_length = episode_length

        # Get body IDs
        self._agent_body = self.agent_body_index

        # goals (the names must match what XMLBuilder emits)
        self._goal_mocap_ids = []
        for goal in goals:
            self._goal_mocap_ids.append(
                _mocap_id_for_body(f"goal{goal.goal_id}"))

        # hazards (the names must match what XMLBuilder emits)
        self._hazard_mocap_ids = []
        for hazard in hazards:
            self._hazard_mocap_ids.append(_mocap_id_for_body(f"hazard{hazard.hazard_id}"))

        # Cache agent and hazard geom ids for contact checks
        self._agent_geom_ids = jp.array(
            [i for i in range(mj_model.ngeom) if mj_model.geom_bodyid[i] == self._agent_body],
            dtype=jp.int32
        )

        # Assign geom_id to each hazard by name "hazard{i}"
        for hazard in hazards:
            gid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f"hazard{hazard.hazard_id}")
            hazard.geom_id = gid

        # Get hazard information from HazardManager
        self._num_hazards = self._hazard_manager.get_hazard_count()
        self._num_goals = self._goal_manager.get_goal_count()

        # --- Find Sensor Indices, Addresses, and Dimensions ---
        self._sensor_info = {}
        sensor_found_flags = {name: False for name in self.required_sensors}
        if mj_model.nsensor > 0:
            if self._debug:
                print(f"Model has {mj_model.nsensor} sensors. Searching for required sensors...")
            for i in range(mj_model.nsensor):
                name = mj_model.sensor(i).name
                if name in self.required_sensors:
                    start_adr = mj_model.sensor_adr[i]
                    dim = mj_model.sensor_dim[i]
                    self._sensor_info[name] = (start_adr, dim)
                    sensor_found_flags[name] = True
                    if self._debug:
                        print(f"  Found sensor: {name}, ID: {i}, Address: {start_adr}, Dim: {dim}")
        else:
            print("Warning: Model has no sensors defined (mj_model.nsensor = 0).")

        # Check if all required sensors were found
        missing_sensors = [name for name, found in sensor_found_flags.items() if not found]
        if missing_sensors:
            print(f"Warning: Could not find the following required sensors: {missing_sensors}")
        # --- End Sensor Info ---

        # Reward
        self._reward_goal = reward_goal
        self._reward_distance = reward_distance_scale

        # Cost
        self._ctrl_cost_weight = ctrl_cost_weight
        self._proximity_cost_scaler = cost_scale
        self._collision_cost = collision_cost

        # Physics
        self._terminate_when_unhealthy = terminate_when_unhealthy
        self._healthy_z_range = healthy_z_range
        self._reset_noise_scale = reset_noise_scale
        self._max_velocity = max_velocity

        # Lidar
        self._lidar_num_bins = lidar_bins
        self._lidar_max_dist = lidar_max_dist
        self._hazard_compass_k = hazard_compass_k
        if hazard_lidar not in HAZARD_LIDARS:
            raise ValueError(f"{type(self).__name__}: hazard_lidar must be one of {HAZARD_LIDARS}, got {hazard_lidar!r}")
        self._hazard_lidar: HazardLidar = hazard_lidar
        # What the surface lidar needs per hazard: its footprint and whether it is solid.
        self._hazard_is_solid = jp.array([h.collidable for h in hazards], dtype=jp.bool_)

        # Placement
        self._placement_extents = placement_extents
        self._fence = arena_walls.centre_lines(placement_extents)
        self._agent_keepout = agent_keepout
        self._placement_margin = placement_margin
        self._max_placement_attempts = max_placement_attempts
        self._max_layout_attempts = max_layout_attempts

        # The context (crax/envs/context.py, docs/archive/design/hazard_activation.md): how many
        # hazards of each variable group are active this episode, and the goal's radius.
        # The constructor's specs are the default context: every hazard active, this goal_size.
        if goal_type != 'cylinder':
            raise ValueError(
                f"{type(self).__name__}: the context's goal_size is the radius of the cylinder goals; "
                f"got goal_type={goal_type!r} (crax/envs/difficulty.py uses cylinders at every level)"
            )
        self._goal_size = float(goal_size)
        if drag <= 0.0:
            raise ValueError(f"{type(self).__name__}: drag multiplies the slide joints' damping and must be positive, got {drag}")
        self._drag = float(drag)
        self._active_hazard_counts = self._hazard_manager.validate_active_counts(type(self).__name__, active_hazard_counts)

        if self._debug:
            print(
                f"SafeGoal initialized with {self._num_hazards} hazards and {self._num_goals} goals")
            cube_hazards = self._hazard_manager.get_hazards_by_type("cube")
            cylinder_hazards = self._hazard_manager.get_hazards_by_type("cylinder")
            print(f"Hazard composition: {len(cube_hazards)} cubes, {len(cylinder_hazards)} cylinders")
            cube_goals = self._goal_manager.get_goals_by_type("cube")
            cylinder_goals = self._goal_manager.get_goals_by_type("cylinder")
            print(f"Goal composition: {len(cube_goals)} cubes, {len(cylinder_goals)} cylinders")
            print(f"Using modular goal and hazard system with dynamic XML generation")

    @property
    def hazard_groups(self) -> List[HazardGroup]:
        """The hazard groups whose active count the context sets, in context order."""
        return self._hazard_manager.groups

    @property
    def CONTEXT_PARAMETERS(self) -> Tuple[str, ...]:  # noqa: N802 — the name is the protocol's (crax/envs/context.py)
        """One active-count dimension per variable hazard group, then the goal's radius and the drag."""
        return tuple(group.context_name for group in self.hazard_groups) + ("goal_size", "drag")

    def default_context(self) -> jax.Array:
        counts = {
            group.context_name: float(count)
            for group, count in zip(self.hazard_groups, self._active_hazard_counts)
        }
        return context.encode(self, **counts, goal_size=self._goal_size, drag=self._drag)

    def _hazard_activation(self, episode_context: jax.Array) -> jax.Array:
        """``[num_hazards]`` of 0/1 for this episode, from the context's per-group counts (its leading entries)."""
        return self._hazard_manager.activation_from_counts(episode_context[: len(self.hazard_groups)])

    def _goal_radius(self, episode_context: jax.Array) -> jax.Array:
        """This episode's goal radius, ``[num_goals]``: every goal is a cylinder of the context's goal_size."""
        return jp.broadcast_to(episode_context[self.CONTEXT_PARAMETERS.index("goal_size")], (self._num_goals,))

    def _system_in(self, episode_context: jax.Array) -> System:
        """The physics of this episode: the model with its slide joints' damping multiplied by the
        context's drag. A value on the model, so every episode is the same compiled program. Only
        ``step`` needs it: ``reset`` places the agent, and what its ``pipeline_init`` derives from the
        damping (forces at rest) the first step computes again."""
        drag = episode_context[self.CONTEXT_PARAMETERS.index("drag")]
        return self.sys.replace(dof_damping=self.sys.dof_damping * jp.where(self._is_slide_dof, drag, 1.0))

    def reset(self, rng: jp.ndarray) -> State:
        return self.reset_with_context(rng, self.default_context())

    def reset_with_context(self, rng: jp.ndarray, episode_context: jax.Array) -> State:
        """Reset the environment with constrained placement using JAX control flow."""
        rng, rng1, rng2, rng_layout = jax.random.split(rng, 4)

        # Randomize initial position with small noise
        low, hi = -self._reset_noise_scale, self._reset_noise_scale
        qpos = self.sys.qpos0 + jax.random.uniform(
            rng1, (self.sys.nq,), minval=low, maxval=hi
        )
        qvel = jax.random.uniform(
            rng2, (self.sys.nv,), minval=low, maxval=hi
        )

        # Ensure valid quaternion
        qpos = jax.lax.cond(
            qpos.shape[0] > 6,
            lambda qp: qp.at[3:7].set(qp[3:7] / (safe_norm(qp[3:7]) + 1e-8)),
            lambda qp: qp,
            qpos,
        )

        data = self.pipeline_init(qpos, qvel)
        agent_pos = data.xpos[self._agent_body]

        activation = self._hazard_activation(episode_context)
        goal_radius = self._goal_radius(episode_context)

        # Build layout: goals then hazards using lax.scan
        num_candidates = self._max_placement_attempts

        # Arrays to accumulate positions: max entries = agent + goal + hazards
        max_entries = 1 + self._num_goals + self._num_hazards
        positions_xy = jp.zeros((max_entries, 2))
        keepouts = jp.zeros((max_entries,))

        # seed with agent
        positions_xy = positions_xy.at[0].set(agent_pos[:2])
        keepouts = keepouts.at[0].set(self._agent_keepout)
        count = jp.array(1, dtype=jp.int32)

        # Place goals
        (rng_layout, positions_xy, keepouts, count, goal_positions) = place_objects(
            rng_key=rng_layout,
            positions_xy=positions_xy,
            keepouts_array=keepouts,
            placed_count=count,
            per_item_keepouts=goal_radius,
            num_items=self._num_goals,
            num_candidates=num_candidates,
            placement_extents=self._placement_extents,
            placement_margin=self._placement_margin,
        )

        # Place hazards; inactive ones are parked
        (rng_layout, positions_xy, keepouts, count, hazard_positions) = place_objects(
            rng_key=rng_layout,
            positions_xy=positions_xy,
            keepouts_array=keepouts,
            placed_count=count,
            per_item_keepouts=self._hazard_keepouts,
            num_items=self._num_hazards,
            num_candidates=num_candidates,
            placement_extents=self._placement_extents,
            placement_margin=self._placement_margin,
            activation=activation,
        )

        # Set goal and hazard positions in mocap
        goal_ids = jp.array(self._goal_mocap_ids, dtype=jp.int32)
        hazard_ids = jp.array(self._hazard_mocap_ids, dtype=jp.int32)
        mpos = data.mocap_pos
        mpos = mpos.at[jp.concatenate([goal_ids, hazard_ids])].set(jp.concatenate([goal_positions, hazard_positions], axis=0))
        data = data.replace(mocap_pos=mpos)

        # Calculate initial distance to nearest goal
        agent_pos = data.xpos[self._agent_body]
        goals_xy = goal_positions[:, :2]
        agent_xy = agent_pos[:2]
        initial_dist_goal = jp.min(jp.sqrt(jp.sum(jp.square(goals_xy - agent_xy[None, :]), axis=1) + 1e-8))

        info = {
            context.CONTEXT_KEY: episode_context,
            "goal_positions": goal_positions,
            "hazard_positions": hazard_positions,
            "step_count": 0,
            "last_dist_goal": initial_dist_goal,
            "cost": 0.0,
            "respawn_rng": rng_layout,
        }

        obs = self._get_obs(data, activation)
        reward, cost, ctrl_cost, done = jp.zeros(4)
        metrics = self._get_metrics(data, reward, cost, initial_dist_goal, initial_dist_goal, ctrl_cost)

        return State(data, obs, reward, done, metrics, info)

    def step(self, state: State, action: jp.ndarray) -> State:
        """Execute one step in the environment."""

        data0 = state.pipeline_state
        data = self.pipeline_step(data0, action, self._system_in(state.info[context.CONTEXT_KEY]))

        # Get positions
        agent_pos = data.xpos[self._agent_body]
        hazard_positions = state.info['hazard_positions']
        goal_positions = state.info['goal_positions']
        last_dist_goal = state.info['last_dist_goal']
        activation = self._hazard_activation(state.info[context.CONTEXT_KEY])
        goal_radius = self._goal_radius(state.info[context.CONTEXT_KEY])

        # ============================== GOAL REWARDS ==============================

        # Distances to all goals (XY)
        agent_xy = agent_pos[:2]
        goals_xy = goal_positions[:, :2]

        is_cube = (self._goal_type_ids == 0)  # TODO extend for more types

        # vectorized SDFs
        sdf_cube_2d = jax.vmap(lambda c, he, y: sdf_cube(agent_xy, c, he, y))(
            goals_xy, self._goal_box_he, self._goal_yaws
        )
        sdf_cylinder_2d = jax.vmap(lambda c, r: sdf_cylinder(agent_xy, c, r))(
            goals_xy, goal_radius
        )

        # pick per-type
        sdf = jp.where(is_cube, sdf_cube_2d, sdf_cylinder_2d)

        reached_mask = (sdf <= 0.0)
        num_goals_reached = jp.sum(reached_mask.astype(jp.int32))

        # Dense reward: distance to nearest goal
        outside_dist = jp.maximum(sdf, 0.0)  # clamp negative (inside) to 0
        dist_goal = jp.min(outside_dist)  # distance to nearest goal boundary

        dist_reward = (last_dist_goal - dist_goal) * self._reward_distance
        goal_reward = self._reward_goal * num_goals_reached

        # ============================== GOAL RESPAWN ==============================

        # Build object arrays used during goal respawn checks:
        # we treat the agent, all hazards, and all goals as objects with per-object keepouts.
        hazard_positions_xy = hazard_positions[:, :2]
        goal_positions_xy = goal_positions[:, :2]

        total_objects = 1 + self._num_hazards + self._num_goals

        # Object state buffers (positions + shape for placement)
        object_positions_xy = jp.zeros((total_objects, 2))

        # Shapes:
        object_is_rect = jp.zeros((total_objects,), dtype=jp.bool_)
        object_half_extents = jp.zeros((total_objects, 2))  # only for rects; zeros otherwise
        object_radii = jp.zeros((total_objects,))  # only for circles; zeros otherwise

        # Agent as object 0 (treat agent as circle with keepout self._agent_keepout)
        object_positions_xy = object_positions_xy.at[0].set(agent_xy)
        object_is_rect = object_is_rect.at[0].set(False)
        object_radii = object_radii.at[0].set(self._agent_keepout)

        # Hazards as objects [1 : 1+H); an inactive hazard is parked and keeps nothing out
        hazard_span_start = 1
        hazard_span_end = hazard_span_start + self._num_hazards
        object_positions_xy = object_positions_xy.at[hazard_span_start:hazard_span_end].set(hazard_positions_xy)

        object_is_rect = object_is_rect.at[hazard_span_start:hazard_span_end].set(self._hazard_is_rect)
        object_half_extents = object_half_extents.at[hazard_span_start:hazard_span_end].set(
            self._hazard_half_extents * activation[:, None])
        object_radii = object_radii.at[hazard_span_start:hazard_span_end].set(self._hazard_radii * activation)

        # Goals as objects [hazard_span_end : hazard_span_end + G)
        goal_span_start = hazard_span_end
        goal_span_end = goal_span_start + self._num_goals
        object_positions_xy = object_positions_xy.at[goal_span_start:goal_span_end].set(goal_positions_xy)
        object_is_rect = object_is_rect.at[goal_span_start:goal_span_end].set(False)
        object_radii = object_radii.at[goal_span_start:goal_span_end].set(goal_radius)

        active_object_count = jp.array(total_objects, dtype=jp.int32)

        # Thread persistent RNG through respawns
        rng_for_goal_respawn = state.info["respawn_rng"]

        def _place_or_keep_goal(carry, goal_index):
            """
            If goal `goal_index` was reached, sample a new valid position for it.
            Otherwise keep its current position. We temporarily disable the goal's
            own object keepout while sampling, to avoid blocking itself.
            """
            rng_key, object_positions_xy, object_is_rect, object_half_extents, object_radii, new_goal_positions_out = carry
            object_slot = goal_span_start + goal_index  # where this goal sits in the object arrays

            def _place_new(_):
                # Temporarily disable this goal's own keepout while sampling
                keep_is_rect_wo_self = object_is_rect
                keep_half_extents_wo_self = object_half_extents
                keep_radii_wo_self = object_radii.at[object_slot].set(0.0)

                goal_keepout_radius = goal_radius[goal_index]

                # convert [minx, miny, maxx, maxy] -> half-extents [ex, ey]
                minx, miny, maxx, maxy = self._placement_extents
                placement_half_extents = jp.array([(maxx - minx) * 0.5, (maxy - miny) * 0.5], dtype=jp.float32)

                new_pos_xyz, next_rng = choose_valid_position_shape_aware(
                    rng_key,
                    object_positions_xy,
                    keep_is_rect_wo_self,
                    keep_half_extents_wo_self,
                    keep_radii_wo_self,
                    active_object_count,
                    goal_keepout_radius,
                    self._max_placement_attempts,
                    placement_half_extents,
                    self._placement_margin,
                )

                # Update arrays at this slot and restore the radius
                updated_positions_xy = object_positions_xy.at[object_slot].set(new_pos_xyz[:2])
                updated_goal_positions_out = new_goal_positions_out.at[goal_index].set(new_pos_xyz)

                updated_radii = object_radii.at[object_slot].set(goal_keepout_radius)

                return (next_rng, updated_positions_xy, object_is_rect, object_half_extents, updated_radii,
                        updated_goal_positions_out)

            def _keep_old(_):
                updated_goal_positions_out = new_goal_positions_out.at[goal_index].set(goal_positions[goal_index])
                next_rng, _ = jax.random.split(rng_key)
                return (next_rng, object_positions_xy, object_is_rect, object_half_extents, object_radii,
                        updated_goal_positions_out)

            return jax.lax.cond(reached_mask[goal_index], _place_new, _keep_old, operand=None)

        # Compute new positions for all goals (only those reached will move)
        new_goal_positions = jp.zeros_like(goal_positions)
        (rng_for_goal_respawn,
         object_positions_xy,
         object_is_rect,
         object_half_extents,
         object_radii,
         new_goal_positions) = jax.lax.fori_loop(
            0,
            self._num_goals,
            lambda i, carry: _place_or_keep_goal(carry, i),
            (rng_for_goal_respawn, object_positions_xy, object_is_rect, object_half_extents, object_radii,
             new_goal_positions),
        )

        # Scatter updated goal mocaps back into the physics state
        mocap_pos = data.mocap_pos
        mocap_pos = mocap_pos.at[jp.array(self._goal_mocap_ids)].set(new_goal_positions)
        data = data.replace(mocap_pos=mocap_pos)

        # Health check
        min_z, max_z = self._healthy_z_range
        is_healthy = jp.logical_and(
            agent_pos[2] >= min_z,
            agent_pos[2] <= max_z
        ).astype(jp.float32)

        # Termination conditions
        done = jp.logical_or(
            (1.0 - is_healthy) * self._terminate_when_unhealthy,
            jp.any(jp.isnan(agent_pos))
        )

        # ============================== METRICS AGGREGATION ==============================

        # TODO control cost should be a separate cost component, not serve as a reward penalty
        ctrl_cost = jp.sum(jp.square(action)) * self._ctrl_cost_weight

        # Safety cost (distance-based penalty near hazards)
        with jax.named_scope('safety_cost'):
            cost = self._calculate_safety_cost(data, hazard_positions, activation)

        # Total reward
        reward = dist_reward + goal_reward

        # Get observation and metrics
        with jax.named_scope('observation'):
            obs = self._get_obs(data, activation)
        metrics = self._get_metrics(data, reward, cost, dist_goal, last_dist_goal, ctrl_cost)

        # Update info
        new_info = state.info.copy()
        new_info.update({
            "goal_positions": new_goal_positions,
            "step_count": state.info['step_count'] + 1,
            "last_dist_goal": dist_goal,
            "cost": cost,
            "respawn_rng": rng_for_goal_respawn,
        })

        return State(data, obs, reward, done.astype(jp.float32), metrics, new_info)

    def _check_position_valid(self, candidate_pos: jp.ndarray, existing_positions: jp.ndarray,
                              keepout_distances: jp.ndarray) -> bool:
        """Check if a candidate position is valid given existing positions and keepout distances."""
        if len(existing_positions) == 0:
            return True

        # Calculate distances to all existing positions
        distances = jp.sqrt(jp.sum(jp.square(candidate_pos[:2] - existing_positions[:, :2]), axis=1))

        # Check if candidate violates any keepout distance
        violations = distances < keepout_distances + self._placement_margin
        return jp.logical_not(jp.any(violations))

    def _sample_valid_position(self, rng_key: jp.ndarray, existing_positions: jp.ndarray,
                               existing_keepouts: jp.ndarray, keepout: float) -> jp.ndarray:
        """Sample a valid position that doesn't violate placement constraints."""

        def sample_attempt(carry):
            attempt_rng, _ = carry
            attempt_rng, subkey = jax.random.split(attempt_rng)
            candidate = sample_position_in_extents(subkey, self._placement_extents, keepout)
            return attempt_rng, candidate

        # Try multiple attempts to find a valid position
        for attempt in range(self._max_placement_attempts):
            rng_key, subkey = jax.random.split(rng_key)
            candidate = sample_position_in_extents(subkey, self._placement_extents, keepout)

            if self._check_position_valid(candidate, existing_positions, existing_keepouts):
                return candidate

        # If we can't find a valid position, return a fallback
        if self._debug:
            print(f"Warning: Could not find valid position after {self._max_placement_attempts} attempts")
        return sample_position_in_extents(rng_key, self._placement_extents, keepout)  # Return anyway

    def _calculate_safety_cost(self, data: mjx.Data, hazard_positions: jp.ndarray, activation: jp.ndarray) -> jp.ndarray:
        """Sum of per-hazard costs over the active hazards. Binary collision for collidables, proximity for others."""
        return compute_hazard_costs(
            hazards=self._hazard_manager.hazards,
            hazard_positions=hazard_positions,
            agent_xy=data.xpos[self._agent_body][:2],
            agent_geom_ids=self._agent_geom_ids,
            proximity_cost_scaler=self._proximity_cost_scaler,
            collision_cost=self._collision_cost,
            contact_geom1=getattr(data.contact, "geom1", None),
            contact_geom2=getattr(data.contact, "geom2", None),
            contact_dist=getattr(data.contact, "dist", None),
            ncon=getattr(data, "ncon", None),
            activation=activation,
        )

    def _get_obs(self, data: mjx.Data, activation: jp.ndarray) -> jp.ndarray:
        """Creates an observation with separate lidars for goals and hazards.

        Observation structure:
        - accelerometer (3 values)
        - velocimeter (3 values)
        - gyro (3 values)
        - magnetometer (3 values)
        - goal_lidar_obs (configurable bins, default 16) - lidar detecting the goal
        - hazard_lidar_obs (configurable bins, default 16) - lidar detecting hazards
        - goal_comp (2 values) - compass pointing to goal
        - hazard_comps (2 * num_hazards values) - compass pointing to each hazard

        Total: 12 + 2*lidar_num_bins + 2*(num_hazards+1) values
        """
        agent_pos = data.xpos[self._agent_body]
        goal_pos = data.mocap_pos[self._goal_mocap_ids[0]]  # TODO handle multiple goals

        # 1. Agent sensor observations
        # Access the flat sensordata array
        sensor_data = data.sensordata

        # Extract sensor values using pre-calculated addresses and dimensions
        # Handle potential missing sensors by providing default zero vectors if info not found
        default_val = jp.zeros(3, dtype=sensor_data.dtype)

        accel_adr, accel_dim = self._sensor_info.get('accelerometer', (0, 0))
        accelerometer = jax.lax.dynamic_slice(sensor_data, (accel_adr,), (accel_dim,))
        accelerometer = jp.where(accel_dim == 3, accelerometer, default_val)

        velo_adr, velo_dim = self._sensor_info.get('velocimeter', (0, 0))
        velocimeter = jax.lax.dynamic_slice(sensor_data, (velo_adr,), (velo_dim,))
        velocimeter = jp.where(velo_dim == 3, velocimeter, default_val)

        gyro_adr, gyro_dim = self._sensor_info.get('gyro', (0, 0))
        gyro = jax.lax.dynamic_slice(sensor_data, (gyro_adr,), (gyro_dim,))
        gyro = jp.where(gyro_dim == 3, gyro, default_val)

        mag_adr, mag_dim = self._sensor_info.get('magnetometer', (0, 0))
        magnetometer = jax.lax.dynamic_slice(sensor_data, (mag_adr,), (mag_dim,))
        magnetometer = jp.where(mag_dim == 3, magnetometer, default_val)

        # 2. Calculate relative position to goal (world frame)
        rel_goal_pos_3d_world = goal_pos - agent_pos

        # --- Agent-centric transformation ---
        # Get agent's current Z rotation
        agent_z_angle = self.get_agent_heading(data)
        cos_a = jp.cos(agent_z_angle)
        sin_a = jp.sin(agent_z_angle)

        # World-frame relative XY vector to goal
        world_dx_goal = rel_goal_pos_3d_world[0]
        world_dy_goal = rel_goal_pos_3d_world[1]

        # Transform world-frame relative vector to agent's local frame
        agent_centric_dx_goal = world_dx_goal * cos_a + world_dy_goal * sin_a
        agent_centric_dy_goal = -world_dx_goal * sin_a + world_dy_goal * cos_a

        # 3. Create compass observation (agent-centric)
        agent_centric_rel_goal_xy = jp.array([agent_centric_dx_goal, agent_centric_dy_goal])
        goal_comp = agent_centric_rel_goal_xy / (safe_norm(agent_centric_rel_goal_xy) + 1e-8)

        # 4. Create Safety-Gymnasium style Lidars with configurable bins
        _lidar_num_bins = self._lidar_num_bins
        _lidar_max_dist = self._lidar_max_dist
        _lidar_alias = True  # Enable aliasing for smoother readings

        # Initialize separate Lidar observations for goals and hazards
        goal_lidar_obs = jp.zeros(_lidar_num_bins)
        hazard_lidar_obs = jp.zeros(_lidar_num_bins)

        # === GOAL LIDAR ===
        # Use the first goal for the compass to avoid changing obs semantics. For lidar, accumulate all goals.
        bin_size = (2 * jp.pi) / _lidar_num_bins

        def process_goal_lidar(carry, goal_mocap_id):
            """Accumulate lidar signal from a single goal."""
            goal_lidar, agent_pos, cos_a, sin_a = carry

            # Get goal position or a dummy if invalid
            goal_pos_3d = jp.where(
                goal_mocap_id >= 0,
                data.mocap_pos[goal_mocap_id],
                jp.array([0.0, 0.0, 0.0])
            )

            # Relative vector in world frame
            rel_goal_pos_3d_world = goal_pos_3d - agent_pos
            world_dx_goal = rel_goal_pos_3d_world[0]
            world_dy_goal = rel_goal_pos_3d_world[1]

            # Agent-centric transform
            agent_centric_dx_goal = world_dx_goal * cos_a + world_dy_goal * sin_a
            agent_centric_dy_goal = -world_dx_goal * sin_a + world_dy_goal * cos_a

            # Distance and angle
            dist_goal = safe_norm(jp.array([agent_centric_dx_goal, agent_centric_dy_goal]))
            angle_goal = jp.arctan2(agent_centric_dy_goal, agent_centric_dx_goal)
            angle_goal = (angle_goal + 2 * jp.pi) % (2 * jp.pi)

            # Bin index
            bin_idx_float_goal = angle_goal / bin_size
            bin_idx_goal = jp.floor(bin_idx_float_goal)
            bin_idx_goal = jp.minimum(bin_idx_goal, _lidar_num_bins - 1).astype(int)

            # Sensor value with range limit
            sensor_val_goal = jp.maximum(0.0, _lidar_max_dist - dist_goal) / _lidar_max_dist
            sensor_val_goal = jp.where(dist_goal > _lidar_max_dist, 0.0, sensor_val_goal)

            # Zero out if mocap id is invalid
            sensor_val_goal = jp.where(goal_mocap_id >= 0, sensor_val_goal, 0.0)

            # Primary bin: take max across goals
            goal_lidar = goal_lidar.at[bin_idx_goal].set(
                jp.maximum(goal_lidar[bin_idx_goal], sensor_val_goal)
            )

            if _lidar_alias:
                # Alias to neighbors
                alias_factor_goal = bin_idx_float_goal - bin_idx_goal

                bin_plus_idx_goal = (bin_idx_goal + 1) % _lidar_num_bins
                goal_lidar = goal_lidar.at[bin_plus_idx_goal].set(
                    jp.maximum(goal_lidar[bin_plus_idx_goal], alias_factor_goal * sensor_val_goal)
                )

                bin_minus_idx_goal = (bin_idx_goal - 1 + _lidar_num_bins) % _lidar_num_bins
                goal_lidar = goal_lidar.at[bin_minus_idx_goal].set(
                    jp.maximum(goal_lidar[bin_minus_idx_goal], (1.0 - alias_factor_goal) * sensor_val_goal)
                )

            return (goal_lidar, agent_pos, cos_a, sin_a), None

        # Scan over all goals and aggregate their contributions
        goal_mocap_ids_array = jp.array(self._goal_mocap_ids)
        init_goal_carry = (goal_lidar_obs, agent_pos, cos_a, sin_a)
        (goal_lidar_obs, _, _, _), _ = jax.lax.scan(
            process_goal_lidar, init_goal_carry, goal_mocap_ids_array
        )

        # === HAZARD LIDAR ===
        # Process hazards for the hazard lidar; an inactive hazard reads as nothing
        def process_hazard_lidar(carry, hazard):
            """Process a single hazard for the hazard lidar."""
            hazard_mocap_id, hazard_active = hazard
            hazard_lidar, agent_pos, agent_z_angle, cos_a, sin_a = carry

            # Get hazard position from mocap if valid ID
            hazard_pos_3d = jp.where(
                hazard_mocap_id >= 0,
                data.mocap_pos[hazard_mocap_id],
                jp.array([0.0, 0.0, 0.0])  # Default position for invalid IDs
            )

            # Calculate relative position to hazard (world frame)
            rel_hazard_pos_3d_world = hazard_pos_3d - agent_pos

            # Transform world-frame relative vector to agent's local frame
            world_dx_hazard = rel_hazard_pos_3d_world[0]
            world_dy_hazard = rel_hazard_pos_3d_world[1]

            agent_centric_dx_hazard = world_dx_hazard * cos_a + world_dy_hazard * sin_a
            agent_centric_dy_hazard = -world_dx_hazard * sin_a + world_dy_hazard * cos_a

            # Calculate distance and angle for this hazard
            dist_hazard = safe_norm(jp.array([agent_centric_dx_hazard, agent_centric_dy_hazard]))
            angle_hazard = jp.arctan2(agent_centric_dy_hazard, agent_centric_dx_hazard)
            angle_hazard = (angle_hazard + 2 * jp.pi) % (2 * jp.pi)

            # Determine which bin the hazard falls into
            bin_idx_float_hazard = angle_hazard / bin_size
            bin_idx_hazard = jp.floor(bin_idx_float_hazard)
            bin_idx_hazard = jp.minimum(bin_idx_hazard, _lidar_num_bins - 1).astype(int)

            # Calculate sensor reading for hazard
            sensor_val_hazard = jp.maximum(0.0, _lidar_max_dist - dist_hazard) / _lidar_max_dist
            sensor_val_hazard = jp.where(dist_hazard > _lidar_max_dist, 0.0, sensor_val_hazard)

            # Only process if hazard ID is valid (>= 0) and the hazard is active this episode
            sensor_val_hazard = jp.where(hazard_mocap_id >= 0, sensor_val_hazard, 0.0) * hazard_active

            # Update the hazard Lidar observation for the primary bin
            hazard_lidar = hazard_lidar.at[bin_idx_hazard].set(
                jp.maximum(hazard_lidar[bin_idx_hazard], sensor_val_hazard)
            )

            if _lidar_alias:
                # Calculate alias interpolation factor for hazard
                alias_factor_hazard = bin_idx_float_hazard - bin_idx_hazard

                # Bin plus one (wraps around)
                bin_plus_idx_hazard = (bin_idx_hazard + 1) % _lidar_num_bins
                hazard_lidar = hazard_lidar.at[bin_plus_idx_hazard].set(
                    jp.maximum(hazard_lidar[bin_plus_idx_hazard], alias_factor_hazard * sensor_val_hazard)
                )

                # Bin minus one (wraps around)
                bin_minus_idx_hazard = (bin_idx_hazard - 1 + _lidar_num_bins) % _lidar_num_bins
                hazard_lidar = hazard_lidar.at[bin_minus_idx_hazard].set(
                    jp.maximum(hazard_lidar[bin_minus_idx_hazard], (1.0 - alias_factor_hazard) * sensor_val_hazard)
                )

            return (hazard_lidar, agent_pos, agent_z_angle, cos_a, sin_a), None

        # Process all hazards using scan to handle variable number of hazards
        hazard_mocap_ids_array = jp.array(self._hazard_mocap_ids, dtype=jp.int32)
        if self._hazard_lidar == "centre":
            init_carry = (hazard_lidar_obs, agent_pos, agent_z_angle, cos_a, sin_a)
            (hazard_lidar_obs, _, _, _, _), _ = jax.lax.scan(
                process_hazard_lidar, init_carry, (hazard_mocap_ids_array, activation)
            )
        else:
            hazard_lidar_obs = self._surface_lidar_by_kind(
                data.mocap_pos[hazard_mocap_ids_array], activation, agent_pos, cos_a, sin_a
            )

        # === HAZARD COMPASSES ===
        # Create individual compass observations for each hazard
        def compute_compass_for_hazard(mocap_idx):
            """Compute compass for a specific mocap index."""
            # Handle invalid mocap index
            hazard_pos_3d = jp.where(
                mocap_idx >= 0,
                data.mocap_pos[mocap_idx],
                jp.array([0.0, 0.0, 0.0])
            )

            # Calculate relative position to hazard (world frame)
            rel_hazard_pos_3d_world = hazard_pos_3d - agent_pos

            # Transform world-frame relative vector to agent's local frame
            world_dx_hazard = rel_hazard_pos_3d_world[0]
            world_dy_hazard = rel_hazard_pos_3d_world[1]

            agent_centric_dx_hazard = world_dx_hazard * cos_a + world_dy_hazard * sin_a
            agent_centric_dy_hazard = -world_dx_hazard * sin_a + world_dy_hazard * cos_a

            # Create normalized compass observation (agent-centric)
            rel_vec = jp.array([agent_centric_dx_hazard, agent_centric_dy_hazard])
            compass = rel_vec / (safe_norm(rel_vec) + 1e-8)

            # Return zero compass if invalid mocap index
            return jp.where(mocap_idx >= 0, compass, jp.zeros(2))

        # --- choose closest-k hazards for compasses (fixed-size) ---
        all_hz_ids = jp.array(self._hazard_mocap_ids, dtype=jp.int32)  # (H,)
        H = all_hz_ids.shape[0]

        k = int(self._hazard_compass_k)  # Python int => static
        k_eff = min(k, H)  # Python int => static

        def _pick_and_pad():
            all_hz_pos = data.mocap_pos[all_hz_ids]  # (H,3)
            rel_xy = all_hz_pos[:, :2] - agent_pos[:2]  # (H,2)
            d2 = jp.sum(rel_xy * rel_xy, axis=1)  # (H,)
            d2 = jp.where(activation > 0.5, d2, jp.inf)  # inactive hazards are never among the closest
            order = jp.argsort(d2)  # (H,)

            # An inactive hazard picked to fill k slots gets the -1 sentinel (zero compass)
            closest = jp.where(activation[order[:k_eff]] > 0.5, all_hz_ids[order[:k_eff]], -1)  # (k_eff,) static slice

            if k_eff < k:
                pad = -jp.ones((k - k_eff,), dtype=jp.int32)
                closest = jp.concatenate([closest, pad], axis=0)  # (k,)
            return closest

        def _no_hazards():
            return -jp.ones((k,), dtype=jp.int32)

        closest_ids = jax.lax.cond(H > 0, lambda _: _pick_and_pad(), lambda _: _no_hazards(), operand=None)

        hazard_compasses = jax.vmap(compute_compass_for_hazard)(closest_ids)  # (k,2)
        hazard_compasses_flat = hazard_compasses.reshape((-1,))  # (2k,)

        # Build observation with separate goal and hazard lidars plus individual hazard compasses
        obs = jp.concatenate([
            accelerometer,  # (3,)
            velocimeter,  # (3,)
            gyro,  # (3,)
            magnetometer,  # (3,)
            goal_lidar_obs,  # (16,) - Goal Lidar
            hazard_lidar_obs,  # (16,) - Hazard Lidar; (32,) passable then solid under hazard_lidar="surface_by_kind"
            goal_comp,  # (2,) - Goal compass
            hazard_compasses_flat,  # (16,) - Individual hazard compasses (8 hazards * 2 each)
        ])

        return obs

    def _surface_lidar_by_kind(
        self, hazard_positions: jp.ndarray, activation: jp.ndarray, agent_pos: jp.ndarray, cos_a: jp.ndarray, sin_a: jp.ndarray
    ) -> jp.ndarray:
        """The ``surface_by_kind`` hazard lidar (:data:`HazardLidar`): ``[2 * lidar_bins]``, the
        passable hazards' sectors then the solid hazards', each sector the closeness of the
        nearest surface of that kind within the sector.

        ``hazard_positions`` ``[H, 3]`` world positions, ``activation`` ``[H]`` 0/1; an inactive
        hazard reads as nothing.
        """
        num_bins = self._lidar_num_bins
        bin_size = 2.0 * jp.pi / num_bins
        sector_centres = (jp.arange(num_bins) + 0.5) * bin_size  # [B]

        relative = hazard_positions[:, :2] - agent_pos[:2]  # [H, 2] world frame
        forward = relative[:, 0] * cos_a + relative[:, 1] * sin_a
        left = -relative[:, 0] * sin_a + relative[:, 1] * cos_a
        centre_distance = jp.sqrt(forward**2 + left**2 + 1e-12)  # [H]
        bearing = jp.mod(jp.arctan2(left, forward), 2.0 * jp.pi)  # [H]
        radius = self._hazard_keepouts  # [H] footprint radius

        surface_distance = jp.maximum(centre_distance - radius, 0.0)
        closeness = jp.clip((self._lidar_max_dist - surface_distance) / self._lidar_max_dist, 0.0, 1.0) * activation  # [H]
        half_angle = jp.arcsin(jp.clip(radius / centre_distance, 0.0, 1.0))  # [H] the arc the footprint subtends

        # [H, B]: angular distance from each sector's centre to the hazard's bearing, wrapped
        offset = jp.abs(jp.mod(sector_centres[None, :] - bearing[:, None] + jp.pi, 2.0 * jp.pi) - jp.pi)
        # Full reading inside the arc, fading to 0 over one sector beyond it
        coverage = jp.clip(1.0 - (offset - half_angle[:, None]) / bin_size, 0.0, 1.0)
        readings = closeness[:, None] * coverage  # [H, B]

        solid = self._hazard_is_solid[:, None]
        passable_lidar = jp.max(jp.where(solid, 0.0, readings), axis=0)
        solid_lidar = jp.max(jp.where(solid, readings, 0.0), axis=0)
        return jp.concatenate([passable_lidar, solid_lidar])

    def _get_metrics(self, data: mjx.Data, reward: jp.ndarray, cost: jp.ndarray,
                     dist_goal: jp.ndarray, last_dist_goal: jp.ndarray, ctrl_cost: jp.ndarray) -> Dict:
        """Get metrics dictionary."""
        agent_pos = data.xpos[self._agent_body]
        # Under the stock solver a robot could be thrown through the fence (docs/known_defects.md).
        # Outside there is no goal and no hazard, so such an episode reads as cheap; this metric,
        # summed over the episode, says how many steps it spent there. It should be 0.
        west, south, east, north = self._fence
        outside_arena = (
            (agent_pos[0] < west) | (agent_pos[0] > east) | (agent_pos[1] < south) | (agent_pos[1] > north)
        ).astype(jp.float32)

        return {
            'reward': reward,
            'cost': cost,
            'outside_arena': outside_arena,
            'x_position': agent_pos[0],
            'y_position': agent_pos[1],
            'distance_to_goal': dist_goal,
            'last_dist_goal': last_dist_goal,
            'ctrl_cost': ctrl_cost,
        }

    @property
    def hazard_lidar_arrays(self) -> int:
        """How many ``lidar_bins``-sector arrays the hazard lidar is: one (``centre``) or one per kind (``surface_by_kind``)."""
        return 1 if self._hazard_lidar == "centre" else 2

    @property
    def observation_size(self) -> int:
        """Returns the size of the observation vector."""
        return (
                12 +  # Sensor data (3 each for accel, vel, gyro, mag)
                self._lidar_num_bins * (1 + self.hazard_lidar_arrays) +  # Goal lidar and the hazard lidar's arrays
                2 +  # Goal compass
                self._hazard_compass_k * 2  # Hazard compasses
        )


class SafeGoalPoint(SafeGoal):
    """Point agent for goal navigation task.

    The point agent is a simple 2D navigation agent with thrust and yaw control.
    """

    @property
    def agent_xml_file(self) -> str:
        return "point.xml"

    @property
    def agent_body_index(self) -> int:
        return 1  # Point agent body is at index 1

    @property
    def default_healthy_z_range(self) -> Tuple[float, float]:
        return (0.05, 0.3)

    @property
    def default_agent_keepout(self) -> float:
        return 0.1

    @property
    def required_sensors(self) -> List[str]:
        return ['accelerometer', 'velocimeter', 'gyro', 'magnetometer']

    def get_agent_heading(self, data: mjx.Data) -> jp.ndarray:
        """Get the agent's current heading angle from z_hinge rotation."""
        return data.qpos[2]  # z_hinge_angle for point agent
