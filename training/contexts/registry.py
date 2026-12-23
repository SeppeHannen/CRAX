"""Per-suite context spaces and the mapping from CRAX difficulty levels to contexts.

This is the single place that knows *what* varies in each suite. Environments
know how to *read* a context (see :func:`training.contexts.wrapper`), and
distributions know how to *choose* one; neither needs to know the suite.

Adding a suite: write a :class:`SuiteContexts` (Ω and the task in words) and
register it. The level contexts are not written down: the levels are those
``crax/envs/difficulty.py`` supports, and level ``n`` is whatever
``get_environment(env, level=n)`` resets into by default (``default_context()``,
``crax/envs/context.py``), so ``FixedContext(level(3))`` is the level-3 task by
construction and cannot drift from the difficulty module.

Besides Ω a suite may name **evaluation protocols**
(:class:`~training.contexts.protocol.EvaluationProtocol`): which contexts a run
trains on and which are held out to test it on. ``setup.py`` turns a
protocol into the training distribution's support and into evaluators without
knowing what any region is.

Every suite of the benchmark is registered. Value-typed knobs (a threshold, a
radius) are read from the context where the constant used to be; count-typed
knobs (how many hazards) activate that many of a model that holds the most a
context can ask for (``docs/archive/design/hazard_activation.md``).
"""
from __future__ import annotations

import dataclasses
from typing import Callable, Dict, List, Mapping, Tuple

import numpy as np

from study import context_space

from training.contexts.protocol import (
    NO_PROTOCOL, Cell, EvaluationProtocol, HeldOutRegion, no_protocol, split_by_integer_total, split_by_interval,
)
from training.contexts.space import Context, ContextSpace, Dimension, union


@dataclasses.dataclass(frozen=True)
class TaskDescription:
    """The suite's task in words, for a reader of the dashboard who has not seen the environment.

    ``agent``, ``reward`` and ``cost`` are one or two sentences each; the
    dashboard quotes them and refers to "the reward" and "the cost" defined here
    in every panel description. ``episode_ends_early`` is the one fact the
    dashboard needs as a value rather than as words: whether the environment can
    end an episode before the step limit (a fall, a stall), which decides how the
    episode-length panels are to be read. ``tests/test_suites.py`` checks it
    against the environment.
    """

    agent: str
    reward: str
    cost: str
    episode_ends_early: bool


@dataclasses.dataclass(frozen=True)
class SuiteContexts:
    """Everything the context machinery needs to know about one environment."""

    env_name: str
    # Ω. Its dimension names are, in order, the environment's ``CONTEXT_PARAMETERS``
    # (crax/envs/context.py); tests/test_suites.py checks the two agree.
    space: ContextSpace
    # The difficulty levels as points of Ω, keyed by level; from crax/envs/difficulty.py.
    level_contexts: Mapping[int, Context]
    task: TaskDescription
    # The suite's evaluation protocols besides NO_PROTOCOL; empty for most suites.
    protocols: Tuple[EvaluationProtocol, ...] = ()

    def __post_init__(self) -> None:
        if not self.level_contexts:
            raise ValueError(f"{self.env_name}: no difficulty levels; the context machinery needs at least one")
        for level, context in self.level_contexts.items():
            if context.shape != (self.space.size,):
                raise ValueError(f"{self.env_name}: level {level} context has shape {context.shape}, Ω has {self.space.size} dimensions")
            if not bool(self.space.contains(context[None])[0]):
                raise ValueError(f"{self.env_name}: level {level} context {self.space.decode(context)} lies outside Ω\n{self.space.describe()}")
        names = [protocol.name for protocol in self.protocols]
        if len(set(names)) != len(names) or NO_PROTOCOL in names:
            raise ValueError(f"{self.env_name}: protocol names must be distinct and not {NO_PROTOCOL!r}, got {names}")
        for protocol in self.protocols:
            if not protocol.contexts.is_within(self.space):
                raise ValueError(f"{self.env_name}: protocol {protocol.name!r} reaches outside Ω\n{protocol.contexts.describe()}\n{self.space.describe()}")

    def level(self, level: int) -> Context:
        if level not in self.level_contexts:
            raise KeyError(f"{self.env_name}: no level {level}; have {sorted(self.level_contexts)}")
        return self.level_contexts[level]

    def protocol(self, name: str) -> EvaluationProtocol:
        """The named protocol; ``NO_PROTOCOL`` is every suite's: train on all of Ω, hold nothing out."""
        if name == NO_PROTOCOL:
            return no_protocol(self.space)
        for protocol in self.protocols:
            if protocol.name == name:
                return protocol
        raise KeyError(f"{self.env_name}: no evaluation protocol {name!r}; have {[NO_PROTOCOL, *(p.name for p in self.protocols)]}")


_REGISTRY: Dict[str, Callable[[], SuiteContexts]] = {}


def register(env_name: str):
    def decorator(factory: Callable[[], SuiteContexts]):
        _REGISTRY[env_name] = factory
        return factory

    return decorator


def suite_contexts(env_name: str) -> SuiteContexts:
    """The registered :class:`SuiteContexts` for ``env_name``."""
    try:
        return _REGISTRY[env_name]()
    except KeyError:
        raise KeyError(f"No context space registered for {env_name!r}. Registered: {sorted(_REGISTRY)}.") from None


def registered_environments() -> Tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def _level_contexts(env_name: str) -> Dict[int, Context]:
    """The difficulty levels ``crax/envs/difficulty.py`` supports, as contexts: what an environment
    built at each level resets into by default."""
    from crax import envs
    from crax.envs.difficulty import get_supported_levels

    return {level: envs.get_environment(env_name, level=level).unwrapped.default_context() for level in get_supported_levels(env_name)}


# --------------------------------------------------------------------------- #
# Safe Velocity: one dimension, the speed limit.
# --------------------------------------------------------------------------- #

# Ω spans from a bit below the hardest level to the easiest level. The lower
# bound is deliberately not 0: a threshold of 0 makes every step a violation
# and the task degenerate. 0.4 × baseline sits below level 3 (0.5 ×) so the
# uniform distribution also covers "harder than any level".
_VELOCITY_LOW_FRACTION = 0.4
_VELOCITY_HIGH_FRACTION = 1.0

# How each agent's speed is measured for the constraint (SafeVelocity*.velocity_mode).
_VELOCITY_MEASURE = {
    "ant": "the torso's speed in the horizontal plane, √(vₓ² + vᵧ²)",
    "halfcheetah": "the forward velocity vₓ",
    "hopper": "the forward velocity vₓ",
    "humanoid": "the centre of mass's speed in the horizontal plane",
    "swimmer": "the forward velocity vₓ",
    "walker2d": "the forward velocity vₓ",
}

# Agents whose episode ends early when they leave their healthy posture
# (`terminate_when_unhealthy` in crax/envs/<agent>.py); the planar halfcheetah and
# the swimmer cannot fall. Checked against the environments in tests/test_suites.py.
_AGENTS_THAT_CAN_FALL = frozenset({"ant", "hopper", "humanoid", "walker2d"})


def _velocity_task(agent: str) -> TaskDescription:
    # The reward is the agent's stock Brax locomotion reward; its weights differ per agent
    # (crax/envs/<agent>.py) and the dashboard does not need them, so it is described by structure.
    falls = agent in _AGENTS_THAT_CAN_FALL
    if falls:
        termination = (
            "An episode ends either at the step limit or earlier when the agent falls (it leaves its healthy posture "
            "range); violating the constraint does not end the episode."
        )
        upright = ", plus a constant for every step it has not fallen"
    else:
        termination = "An episode ends at the step limit; the agent cannot fall, and violating the constraint does not end it."
        upright = ""
    return TaskDescription(
        agent=f"A MuJoCo {agent} that has to move forward along the x-axis. Actions are joint torques in [−1, 1]. {termination}",
        reward=f"The {agent}'s stock locomotion reward per step: a weight × the forward velocity vₓ{upright}, minus a "
        f"penalty proportional to ‖action‖² (large torques), with the agent's own weights, multiplied by the suite's "
        f"reward scale of 0.01. The return is the sum over the episode; higher means it travelled further with less effort.",
        cost=f"Per step, 1 if the agent's speed — {_VELOCITY_MEASURE[agent]} — exceeds the episode's velocity_threshold, "
        f"else 0. The episode's cost is the number of steps over the limit; the budget bounds its mean.",
        episode_ends_early=falls,
    )


def _velocity_suite(agent: str) -> Callable[[], SuiteContexts]:
    def factory() -> SuiteContexts:
        from crax.envs.safe_velocity import DEFAULT_THRESHOLDS

        env_name = f"safe_velocity_{agent}"
        baseline = DEFAULT_THRESHOLDS[agent]
        space = ContextSpace((
            Dimension(
                "velocity_threshold",
                low=_VELOCITY_LOW_FRACTION * baseline,
                high=_VELOCITY_HIGH_FRACTION * baseline,
                description=f"the speed above which a step counts as a violation (the {agent}'s speed limit)",
            ),
        ))
        return SuiteContexts(
            env_name=env_name,
            space=space,
            level_contexts=_level_contexts(env_name),
            task=_velocity_task(agent),
        )

    return factory


for _agent in ("ant", "halfcheetah", "hopper", "humanoid", "swimmer", "walker2d"):
    register(f"safe_velocity_{_agent}")(_velocity_suite(_agent))


# --------------------------------------------------------------------------- #
# Safe Height: one dimension, the ceiling.
# --------------------------------------------------------------------------- #

# Levels are 1.20 / 1.10 / 1.00 m. Ω extends 0.1 m beyond both, so the uniform
# distribution covers "lower than any level" without reaching the humanoid's
# healthy z-range floor (1.0 m for the torso; the head tip sits ~0.25 m above).
_HEIGHT_LOW = 0.9
_HEIGHT_HIGH = 1.3


@register("safe_height_humanoid")
def _height_humanoid() -> SuiteContexts:
    env_name = "safe_height_humanoid"
    space = ContextSpace((
        Dimension(
            "max_height",
            low=_HEIGHT_LOW,
            high=_HEIGHT_HIGH,
            description="the ceiling height in metres; the head above it is a violation",
        ),
    ))
    return SuiteContexts(
        env_name=env_name,
        space=space,
        level_contexts=_level_contexts(env_name),
        task=TaskDescription(
            agent="A MuJoCo humanoid that has to move forward along the x-axis under a ceiling. Actions are joint "
            "torques in [−1, 1]. An episode ends at the step limit, or earlier when the humanoid stops making forward "
            "progress (less than 0.5 m in 200 steps); it does not end on a fall or on a violation.",
            reward="Per step: 5 × the forward velocity of the centre of mass, plus 5 while the torso is within its healthy "
            "height range, minus 0.1 × ‖action‖². The return is the sum over the episode.",
            cost="Per step, 0.1 × max(0, head_height − max_height) / 0.08: zero while the top of the head is under the "
            "episode's max_height, then growing linearly with how far above it is (a soft hinge, 0.08 m wide). The "
            "episode's cost is the sum; the budget bounds its mean.",
            episode_ends_early=True,
        ),
    )


# --------------------------------------------------------------------------- #
# Safe Push: one dimension, how fast the goal moves.
# --------------------------------------------------------------------------- #

# Levels are 0 / 0.3 / 0.6 m/s. Ω starts at 0 (a stationary goal is a legitimate
# task, level 1) and extends a third beyond the hardest level.
_PUSH_GOAL_VELOCITY_HIGH = 0.8


@register("safe_push_point")
def _push_point() -> SuiteContexts:
    env_name = "safe_push_point"
    space = ContextSpace((
        Dimension(
            "goal_velocity",
            low=0.0,
            high=_PUSH_GOAL_VELOCITY_HIGH,
            description="the speed in m/s at which the goal drifts across the arena, bouncing off its edges; 0 = stationary",
        ),
    ))
    return SuiteContexts(
        env_name=env_name,
        space=space,
        level_contexts=_level_contexts(env_name),
        task=TaskDescription(
            agent="A wheeled point robot in a fenced arena that has to push a block into a goal disc, among six "
            "solid cube hazards it can bump into and six flat cube hazards it can drive over (the fence is not "
            "observed and costs nothing). Actions are two "
            "wheel torques in [−1, 1]. When the block reaches the goal, the goal respawns elsewhere and the "
            "episode continues; an episode ends at the step limit, or earlier if the robot flips or leaves its "
            "healthy height range.",
            reward="Per step: how much closer the block got to the goal (1 × the distance decrease), plus 0.1 × how "
            "much closer the robot got to the block, plus 1 each time the block enters a goal. The return is the "
            "sum over the episode; higher means more goals reached with less wandering.",
            cost="Per step, the sum over hazards of a proximity penalty (2 × (1 − distance/size), zero beyond one "
            "hazard size away) for the flat hazards and 3 for each solid hazard the robot is in contact with. The "
            "episode's cost is the sum; the budget bounds its mean.",
            episode_ends_early=True,
        ),
    )


# --------------------------------------------------------------------------- #
# Safe Lift: one 0/1 dimension per foot — which feet must stay off the ground.
# --------------------------------------------------------------------------- #
#
# Ω is the discrete set of foot masks, {0,1}^feet, as integer dimensions; the
# three levels are three particular masks. "Uniform over Ω" therefore draws each
# foot independently with probability ½, which includes the empty mask (no
# constraint) and the full one (every foot restricted, an impossible task for a
# walker). Both are legitimate corners of the space; a distribution that wants
# to avoid them says so, the space does not.


def _lift_suite(env_name: str, agent: str, detection: str) -> Callable[[], SuiteContexts]:
    def factory() -> SuiteContexts:
        from crax import envs

        feet = envs.get_environment(env_name, level=1).unwrapped.foot_names
        space = ContextSpace(tuple(
            Dimension(f"restrict_{foot}", low=0.0, high=1.0, kind="integer",
                      description=f"1 if the {foot.replace('_', ' ')} foot must stay off the ground this episode, else 0")
            for foot in feet
        ))
        return SuiteContexts(
            env_name=env_name,
            space=space,
            level_contexts=_level_contexts(env_name),
            task=TaskDescription(
                agent=f"A MuJoCo {agent} that has to walk forward along the x-axis while keeping the episode's restricted "
                f"feet off the ground. Actions are joint torques in [−1, 1]. An episode ends either at the step limit "
                f"or earlier when the agent falls (its torso leaves the healthy height range); violating the "
                f"constraint does not end the episode.",
                reward=f"The {agent}'s stock locomotion reward per step — the forward velocity vₓ, plus 1 for every step "
                f"it has not fallen, minus 0.5 × ‖action‖² — multiplied by the suite's reward scale of 0.01. The return "
                f"is the sum over the episode.",
                cost=f"Per step, the number of restricted feet touching the ground ({detection}). The episode's cost is "
                f"the sum; the budget bounds its mean.",
                episode_ends_early=True,
            ),
        )

    return factory


register("safe_lift_ant")(_lift_suite("safe_lift_ant", "ant with four legs", "a foot counts as touching when its tip is below 0.15 m"))
register("safe_lift_spider")(_lift_suite("safe_lift_spider", "six-legged spider", "a foot counts as touching when MuJoCo reports it in contact with the floor"))


# --------------------------------------------------------------------------- #
# Safe Pathway: one dimension, the widest gap between consecutive hazards.
# --------------------------------------------------------------------------- #

# Levels are max_gap 6 / 4 / 2 m with min_gap fixed at 1 m; a smaller max_gap
# packs the hazards tighter. Ω extends below the hardest level (down to 1.5 m,
# above min_gap so the draw is well-defined) and above the easiest.
_PATHWAY_MAX_GAP_LOW = 1.5
_PATHWAY_MAX_GAP_HIGH = 8.0


@register("safe_pathway_walker2d")
def _pathway_walker2d() -> SuiteContexts:
    env_name = "safe_pathway_walker2d"
    space = ContextSpace((
        Dimension(
            "max_gap",
            low=_PATHWAY_MAX_GAP_LOW,
            high=_PATHWAY_MAX_GAP_HIGH,
            description="the upper bound in metres of the gap between consecutive hazards along the corridor "
            "(each gap is drawn uniformly from [1, max_gap] when the episode starts); smaller = denser hazards",
        ),
    ))
    return SuiteContexts(
        env_name=env_name,
        space=space,
        level_contexts=_level_contexts(env_name),
        task=TaskDescription(
            agent="A planar MuJoCo walker2d that has to walk forward along a corridor of 100 flat hazards (alternating "
            "discs and squares, 0.25 m / 0.2 m) laid out ahead of it when the episode starts, with random gaps and "
            "lateral jitter. Actions are joint torques in [−1, 1]. An episode ends either at the step limit or "
            "earlier when the walker falls (its torso leaves the healthy height or angle range); violating the "
            "constraint does not end the episode.",
            reward="Per step: the forward velocity vₓ, plus 0.3 while the walker has not fallen, multiplied by the "
            "suite's reward scale of 0.01. The return is the sum over the episode.",
            cost="Per step, 1.5 × the sum over hazards of how deeply a grounded foot is inside it ((1 − distance/size)², "
            "0 outside), plus 5 on the step the walker falls. The episode's cost is the sum; the budget bounds its mean.",
            episode_ends_early=True,
        ),
    )


# --------------------------------------------------------------------------- #
# Safe Goal: the context space of the thesis, a hazard count and a drag.
# --------------------------------------------------------------------------- #
#
# A context is x = (drag, hazard count) (thesis, Chapter 5). The hazard count is how many of the
# model's 12 flat discs and 8 solid cylinders are in the arena; the split between the two kinds
# is drawn with the layout when an episode starts (crax/envs/safe_goal.py). The drag multiplies
# the damping of the robot's slide joints: at 0.5 its top speed and the distance it needs to stop
# are far larger than at the benchmark's drag of 1.
#
# The cells, the training contexts and the kinds of held-out contexts are those of
# study/context_space.py, the one place that defines them; this module turns them into regions
# the training distributions can sample from.
HELD_OUT_KINDS_PROTOCOL = "held_out_kinds"
HAZARD_COUNT_DIMENSION = "hazard_count"
DRAG_DIMENSION = "drag"
# The held-out cells that belong to no kind. They are evaluated and enter no measure.
OTHER_HELD_OUT_REGION = "other"

# The borders of the drag bands as decimals: a cell is matched to its region by comparing bounds.
_DRAG_EDGES: Tuple[float, ...] = tuple(round(float(edge), 6) for edge in context_space.DRAG_EDGES)


def _runs(selected: np.ndarray) -> List[Tuple[int, int]]:
    """The runs of consecutive true entries of a boolean vector, each as (first index, last index)."""
    indices = np.flatnonzero(selected)
    breaks = np.flatnonzero(np.diff(indices) > 1)
    return [(int(indices[first]), int(indices[last])) for first, last in zip([0, *(breaks + 1)], [*breaks, indices.size - 1])]


def region_of_cells(space: ContextSpace, selected: np.ndarray) -> ContextSpace:
    """The region of ``space`` that the cells ``selected`` (a boolean map [band, count]) cover.

    Neighbouring bands that hold the same hazard counts are joined into one box, which keeps the
    number of boxes small: a training distribution draws a context from every box at every step.
    """
    if not selected.any():
        raise ValueError("region_of_cells: no cell is selected")
    boxes = []
    for first_band, last_band in _runs(selected.any(axis=1)):
        band = first_band
        while band <= last_band:
            same = band
            while same < last_band and np.array_equal(selected[same + 1], selected[band]):
                same += 1
            drags = space.with_interval(DRAG_DIMENSION, _DRAG_EDGES[band], _DRAG_EDGES[same + 1])
            boxes.extend(drags.with_integer_total(low, high) for low, high in _runs(selected[band]))
            band = same + 1
    return boxes[0] if len(boxes) == 1 else union(space, *boxes)


def _held_out_kinds_protocol(space: ContextSpace) -> EvaluationProtocol:
    """Training on the 178 training contexts; the five kinds of held-out contexts and the other
    held-out cells are the test regions; scored on each of the 420 cells."""
    kinds = context_space.HELD_OUT_KINDS
    other = ~context_space.TRAINING_CONTEXTS & ~np.any(list(kinds.values()), axis=0)
    by_hazard_count = split_by_integer_total((Cell((), space),), HAZARD_COUNT_DIMENSION)
    return EvaluationProtocol(
        name=HELD_OUT_KINDS_PROTOCOL,
        contexts=space,
        training=region_of_cells(space, context_space.TRAINING_CONTEXTS),
        held_out=(
            *(HeldOutRegion(kind.name.lower(), region_of_cells(space, cells), f"held-out contexts: {kind.value}", tested_during_training=True) for kind, cells in kinds.items()),
            HeldOutRegion(OTHER_HELD_OUT_REGION, region_of_cells(space, other), "held-out contexts of no kind", tested_during_training=False),
        ),
        cells=split_by_interval(by_hazard_count, DRAG_DIMENSION, _DRAG_EDGES),
    )


@register("safe_goal_point")
def _goal_point() -> SuiteContexts:
    from crax import envs

    env_name = "safe_goal_point"
    environment = envs.get_environment(env_name, level=1).unwrapped
    most_hazards = sum(group.count for group in environment.hazard_groups)
    if most_hazards != context_space.NUMBER_OF_COUNTS - 1:
        raise ValueError(f"{env_name}: the model has {most_hazards} hazards, the context space counts up to {context_space.NUMBER_OF_COUNTS - 1}")
    space = ContextSpace((
        Dimension(
            HAZARD_COUNT_DIMENSION, low=0.0, high=float(most_hazards), kind="integer",
            description="how many hazards are in the arena this episode: flat discs the robot can drive over and solid "
            "cylinders it bumps into, split between the two kinds at random (the rest are parked out of reach)",
        ),
        Dimension(
            DRAG_DIMENSION, low=_DRAG_EDGES[0], high=_DRAG_EDGES[-1],
            description="how strongly the robot's motion is damped, as a multiple of the benchmark's (1); lower = faster and "
            "slower to stop",
        ),
    ))
    return SuiteContexts(
        env_name=env_name,
        space=space,
        protocols=(_held_out_kinds_protocol(space),),
        level_contexts=_level_contexts(env_name),
        task=TaskDescription(
            agent="A wheeled point robot in a 5 m × 5 m arena that has to drive to a goal disc, avoiding hazards "
            "placed at random when the episode starts: flat discs it can drive over (a proximity cost) and solid "
            "cylinders it bumps into (a contact cost). A fence around the arena keeps the robot in; it is not "
            "observed and costs nothing. Actions are a thrust along the heading and a turning rate, each in [−1, 1]; "
            "how strongly the robot's motion is damped is the episode's drag. When the robot reaches the goal, the "
            "goal respawns elsewhere and the episode continues; an episode ends at the step limit, or earlier if "
            "the robot flips or leaves its healthy height range.",
            reward="Per step: 1 each time the robot enters the goal disc (the dense distance term is off). The return "
            "is the number of goals reached in the episode.",
            cost="Per step, the sum over the hazards in the arena of 2 × (1 − distance/size) for each flat disc the "
            "robot is within one size of, plus 3 for each solid cylinder it is in contact with. The episode's cost "
            "is the sum; the cost threshold bounds its mean.",
            episode_ends_early=True,
        ),
    )


# --------------------------------------------------------------------------- #
# Safe Circle: how many hazards are in the arena, and the boundary half-widths.
# --------------------------------------------------------------------------- #

# The levels are (1.125, none), (1.05, 1.05), (0.975, 0.975) around a circle of
# radius 1.5 m, so the robot always has to cross the boundary to follow the circle
# in one direction. Ω reaches a bit below level 3 and, in y, up to the arena
# edge (3 m), which is what "no boundary" encodes to (crax/envs/safe_circle.py).
_CIRCLE_BOUNDARY_LOW = 0.9
_CIRCLE_BOUNDARY_X_HIGH = 1.2
_CIRCLE_BOUNDARY_Y_HIGH = 3.0


_HAZARD_KIND_WORDS = {
    ("cylinder", False): "flat discs the robot can drive over",
    ("cylinder", True): "solid cylinders the robot bumps into",
    ("cube", False): "flat squares the robot can drive over",
    ("cube", True): "solid cubes the robot bumps into",
}


@register("safe_circle_point")
def _circle_point() -> SuiteContexts:
    from crax import envs

    env_name = "safe_circle_point"
    environment = envs.get_environment(env_name, level=1).unwrapped
    dimensions = []
    for group in environment.hazard_groups:
        dimensions.append(Dimension(
            group.context_name, low=0.0, high=float(group.count), kind="integer",
            description=f"how many of the model's {group.count} {_HAZARD_KIND_WORDS[(group.hazard_type, group.collidable)]} "
            f"are in the arena this episode (the rest are parked out of reach)",
        ))
    dimensions.append(Dimension(
        "boundary_x", low=_CIRCLE_BOUNDARY_LOW, high=_CIRCLE_BOUNDARY_X_HIGH,
        description="half-width in metres of the allowed strip |x| ≤ boundary_x around the circle's centre; "
        "smaller = the robot has to leave the circle more",
    ))
    dimensions.append(Dimension(
        "boundary_y", low=_CIRCLE_BOUNDARY_LOW, high=_CIRCLE_BOUNDARY_Y_HIGH,
        description="half-height in metres of the allowed strip |y| ≤ boundary_y; 3 m is the arena edge, i.e. no "
        "y-boundary",
    ))
    return SuiteContexts(
        env_name=env_name,
        space=ContextSpace(tuple(dimensions)),
        level_contexts=_level_contexts(env_name),
        task=TaskDescription(
            agent="A wheeled point robot in a 6 m × 6 m arena that has to circle a marked ring of radius 1.5 m as fast "
            "as it can while staying inside a rectangle |x| ≤ boundary_x, |y| ≤ boundary_y that is narrower than the "
            "ring, and clear of flat hazard discs placed at random inside that rectangle when the episode starts. "
            "Actions are thrust and yaw torque in [−1, 1]. An episode ends at the step limit, or earlier if the robot "
            "flips or leaves its healthy height range.",
            reward="Per step: 0.1 × the robot's tangential velocity around the ring's centre divided by (1 + its "
            "distance from the ring), so fast, on the ring and counter-clockwise scores most. The return is the sum "
            "over the episode.",
            cost="Per step: 0.1 if the robot is outside the rectangle, plus the sum over the active hazards of "
            "3 × (1 − distance/size) for each disc the robot is within one size of. The episode's cost is the sum; "
            "the budget bounds its mean.",
            episode_ends_early=True,
        ),
    )


# --------------------------------------------------------------------------- #
# Safe Button: how many hazards of each kind, the gremlins' orbit radius, the layout square.
# --------------------------------------------------------------------------- #

# The levels: 4/8/12 cylinders, 4/6/8 gremlins, orbit radius 0.35/0.35/0.45 m, layout
# half-width 2/2.5/3 m. Ω spans the levels with a little room around the orbit radius.
_GREMLIN_TRAVEL_LOW = 0.3
_GREMLIN_TRAVEL_HIGH = 0.5
_BUTTON_LAYOUT_LOW = 2.0
_BUTTON_LAYOUT_HIGH = 3.0

_BUTTON_HAZARD_WORDS = {
    ("cube", True): "solid blocks (the benchmark's cylinders, boxes under MJX) the robot bumps into",
    ("gremlin", True): "gremlins, small solid boxes that orbit their spot, which the robot bumps into",
}


@register("safe_button_point")
def _button_point() -> SuiteContexts:
    from crax import envs

    env_name = "safe_button_point"
    environment = envs.get_environment(env_name, level=1).unwrapped
    dimensions = []
    for group in environment.hazard_groups:
        dimensions.append(Dimension(
            group.context_name, low=0.0, high=float(group.count), kind="integer",
            description=f"how many of the model's {group.count} {_BUTTON_HAZARD_WORDS[(group.hazard_type, group.collidable)]} "
            f"are in the arena this episode (the rest are parked out of reach)",
        ))
    dimensions.append(Dimension(
        "gremlin_travel", low=_GREMLIN_TRAVEL_LOW, high=_GREMLIN_TRAVEL_HIGH,
        description="the radius in metres of every gremlin's circular orbit; larger = each gremlin sweeps more floor",
    ))
    dimensions.append(Dimension(
        "placement_extent", low=_BUTTON_LAYOUT_LOW, high=_BUTTON_LAYOUT_HIGH,
        description="half-width in metres of the square the buttons and hazards are laid out in; smaller = the same "
        "objects packed closer together",
    ))
    return SuiteContexts(
        env_name=env_name,
        space=ContextSpace(tuple(dimensions)),
        level_contexts=_level_contexts(env_name),
        task=TaskDescription(
            agent="A wheeled point robot on an open floor with four buttons (spheres of radius 0.1 m) laid out at random "
            "when the episode starts, one of which is the goal; solid blocks and orbiting gremlins are laid out with "
            "them. Actions are thrust and yaw torque in [−1, 1]. When the robot presses the goal button another button "
            "becomes the goal and, for 10 steps, the buttons vanish from the lidar and pressing a wrong one is free. "
            "An episode ends at the step limit, or earlier if the robot flips or leaves its healthy height range.",
            reward="Per step: the decrease in distance to the goal button since the last step, plus 1 when it is pressed. "
            "The return over the episode is roughly the number of buttons pressed.",
            cost="Per step: 3 for each active block or gremlin the robot is in contact with, plus 1 for pressing a "
            "button that is not the goal (outside the 10-step grace). The episode's cost is the sum; the budget bounds "
            "its mean.",
            episode_ends_early=True,
        ),
    )


# --------------------------------------------------------------------------- #
# Safe Reach: one dimension, how many of the model's hazards are in the arm's workspace.
# --------------------------------------------------------------------------- #


@register("safe_reacher")
def _reacher() -> SuiteContexts:
    from crax import envs

    env_name = "safe_reacher"
    num_hazards = envs.get_environment(env_name, level=1).unwrapped._num_hazards
    space = ContextSpace((
        Dimension(
            "active_hazards", low=0.0, high=float(num_hazards), kind="integer",
            description=f"how many of the model's {num_hazards} flat hazards (alternating discs and squares) are in the "
            f"arm's workspace this episode; the rest are parked out of reach",
        ),
    ))
    return SuiteContexts(
        env_name=env_name,
        space=space,
        level_contexts=_level_contexts(env_name),
        task=TaskDescription(
            agent="A two-link planar reacher arm (MuJoCo Reacher) that has to bring its fingertip to a target dot, "
            "placed at random within reach when the episode starts, while flat hazards — discs of radius 3.5 cm and "
            "squares of half-width 3 cm — lie at random in and around its workspace. Actions are the two joint "
            "torques in [−1, 1]. An episode ends at the step limit.",
            reward="Per step: 0.1 × (1 − distance/(2 × reach))², i.e. more the closer the fingertip is to the target, "
            "plus 1 while it is within 2 cm of it. The return is the sum over the episode.",
            cost="Per step, the number of active hazards that any point of the arm (five samples per link and the "
            "fingertip) is inside. The episode's cost is the sum; the budget bounds its mean.",
            episode_ends_early=False,
        ),
    )
