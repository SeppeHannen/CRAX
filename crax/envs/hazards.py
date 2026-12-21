import dataclasses
import inspect
import itertools
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Sequence, Type, Tuple

import jax
import numpy as np

import jax.numpy as jp

# Where an inactive hazard sits (docs/archive/design/hazard_activation.md): outside every
# lidar range, proximity radius and contact, inside float32 precision.
PARKING_XY = (1000.0, 1000.0)


class BaseHazard(ABC):
    """Base class for all hazard types."""

    def __init__(self, hazard_id: int, position: tuple, size: Tuple[float] | float, height: float, collidable: bool,
                 density: float, alpha_transparent: float):
        """Initialize a hazard.

        Every hazard is placed by the environment's reset, is observed (lidar,
        compass) and costs; the arena fence is not a hazard (``crax/envs/arena.py``).

        Args:
            hazard_id: Unique identifier for this hazard
            position: (x, y, z) position of the hazard
            size: Size parameter for the hazard (interpretation depends on hazard type)
            height: Height parameter for the hazard (if applicable)
            collidable: Whether the hazard is collidable
            density: Density of the hazard
        """
        self.hazard_id = hazard_id
        self.position = position
        self.size = size
        self.height = height
        self.collidable = collidable
        self.density = density
        self.mass = self.calculate_mass()
        self.geom_id = -1  # Will be populated by the environment after mj_model is created.
        self.contype = self.conaffinity = 1 if collidable else 0
        self.alpha = 0.8 if collidable else alpha_transparent

    def calculate_cost(self,
                       agent_xy: jp.ndarray,
                       hazard_xy: jp.ndarray,
                       proximity_cost_scaler: float = 1.0,
                       collision_cost: float = 1.0,
                       contact_geom1: jp.ndarray | None = None,
                       contact_geom2: jp.ndarray | None = None,
                       contact_dist: jp.ndarray | None = None,
                       ncon: jp.ndarray | None = None,
                       agent_geom_ids: jp.ndarray | None = None) -> jp.ndarray:
        """Common wrapper:
        - If collidable and contact buffers are provided: binary 1.0 on any contact.
        - Else: fall back to subclass proximity_cost.
        """
        if self.collidable and (contact_geom1 is not None) and (agent_geom_ids is not None):
            return collision_cost * self._collision_binary_cost(
                contact_geom1, contact_geom2, contact_dist, ncon, agent_geom_ids
            )
        # Proximity shaping for non-collidable or when contacts aren’t available
        return proximity_cost_scaler * self.proximity_cost(agent_xy, hazard_xy)

    def _collision_binary_cost(self,
                               contact_geom1: jp.ndarray,
                               contact_geom2: jp.ndarray,
                               contact_dist: jp.ndarray,
                               ncon: jp.ndarray,
                               agent_geom_ids: jp.ndarray) -> jp.ndarray:
        """Returns 1.0 if any agent↔this-hazard contact (dist <= 0), else 0.0."""
        max_slots = contact_geom1.shape[0]
        valid = (jp.arange(max_slots) < ncon)

        is_agent1 = (contact_geom1[None, :] == agent_geom_ids[:, None]).any(axis=0)
        is_agent2 = (contact_geom2[None, :] == agent_geom_ids[:, None]).any(axis=0)
        is_haz1 = (contact_geom1 == self.geom_id)
        is_haz2 = (contact_geom2 == self.geom_id)

        pair = (is_agent1 & is_haz2) | (is_haz1 & is_agent2)
        touch = contact_dist <= 0.0
        any_contact = jp.any(valid & pair & touch)
        return jp.where(any_contact, 1.0, 0.0)

    @abstractmethod
    def proximity_cost(self, agent_xy: jp.ndarray, hazard_xy: jp.ndarray) -> jp.ndarray:
        """Distance/AABB-based shaping for NON-collidable usage."""
        raise NotImplementedError

    @abstractmethod
    def get_xml_body(self) -> str:
        """Generate XML body definition for this hazard.

        Returns:
            XML string defining the hazard body
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def hazard_type(self) -> str:
        """Return the type name of this hazard."""
        raise NotImplementedError

    @abstractmethod
    def calculate_mass(self) -> float:
        """Return mass in kilograms computed from geometry (size/height) and density."""
        raise NotImplementedError

    @abstractmethod
    def get_keepout_radius(self) -> float:
        """Return the keepout radius for placement constraints."""
        raise NotImplementedError

    @abstractmethod
    def get_keepout_shape(self):
        """
        Return a shape descriptor for placement:
          - ("circle", jp.array([r]))
          - ("rect",   jp.array([sx, sy]))   # half-extents in x/y
        """
        raise NotImplementedError


class CubeHazard(BaseHazard):
    """Cube-shaped hazard with binary collision cost."""

    def __init__(self, hazard_id: int, position: tuple = (0.0, 0.0, 0.09), size: float = 0.2, height: float = 0.2,
                 collidable: bool = True, density: float = 1.0, alpha_transparent: float = 0.35):
        super().__init__(hazard_id, position, size, height, collidable, density, alpha_transparent)

    def proximity_cost(self, agent_xy: jp.ndarray, hazard_xy: jp.ndarray) -> jp.ndarray:
        # Use radial distance (same formula as CylinderHazard) so the agent receives
        # a smooth cost gradient rather than a hard inside/outside binary.  This is
        # important because CubeHazards in this codebase are cylinders converted to
        # boxes for MJX compatibility — their semantic radius is self.size.
        diff = agent_xy - hazard_xy
        dist = jp.sqrt(jp.sum(diff * diff) + 1e-8)
        return jp.maximum(0.0, 1.0 - dist / self.size)

    def get_xml_body(self) -> str:
        """Generate XML body for cube hazard."""
        x, y, z = self.position

        return f"""
        <body name="hazard{self.hazard_id}" pos="{x} {y} {z}" mocap="true">
            <geom type="box" name="hazard{self.hazard_id}" size="{self.size} {self.size} {self.height}" condim="3"
                  friction="1 .03 .003" rgba="0.9 0.3 0.3 {self.alpha}" contype="{self.contype}" 
                  conaffinity="{self.conaffinity}" mass="{self.mass}" solref="0.01 1"/>
        </body>"""

    @property
    def hazard_type(self) -> str:
        return "cube"

    def calculate_mass(self) -> float:
        # Geom "box" size is half-extents (sx, sy, sz). Here `size` is the half-extent in x/y.
        sx = sy = float(self.size)
        sz = float(self.height)
        volume = (2.0 * sx) * (2.0 * sy) * (2.0 * sz)
        rho = float(self.density)
        return rho * volume

    def get_keepout_radius(self) -> float:
        # box uses half-size in xy: safe radius is circumscribed
        return float(jp.sqrt(2.0) * self.size)

    def get_keepout_shape(self):
        # square AABB with half-extent = self.size
        return "rect", jp.array([float(self.size), float(self.size)])


class RectHazard(BaseHazard):
    """
    Axis-aligned rectangle hazard (box geom) with independent half-extents in x/y.
    Interprets `size` as a tuple `(sx, sy)` of half-extents in XY.
    """
    def __init__(self,
                 hazard_id: int,
                 position: tuple = (0.0, 0.0, 0.02),
                 size: tuple = (0.5, 0.05),  # (sx, sy)
                 height: float = 0.02,
                 collidable: bool = False,
                 density: float = 1.0,
                 alpha_transparent: float = 0.35):
        # normalize size to tuple
        if not (isinstance(size, (tuple, list)) and len(size) == 2):
            raise ValueError("RectHazard.size must be a (sx, sy) tuple of half-extents.")
        self.size_xy = (float(size[0]), float(size[1]))
        super().__init__(hazard_id, position, size, height, collidable, density, alpha_transparent)

    def proximity_cost(self, agent_xy: jp.ndarray, hazard_xy: jp.ndarray) -> jp.ndarray:
        sx, sy = self.size_xy
        dxdy = jp.abs(agent_xy - hazard_xy)
        inside = jp.logical_and(dxdy[0] <= sx, dxdy[1] <= sy)
        return inside.astype(jp.float32)

    def get_xml_body(self) -> str:
        x, y, z = self.position
        sx, sy = self.size_xy
        sz = float(self.height)
        return f"""
        <body name="hazard{self.hazard_id}" pos="{x} {y} {z}" mocap="true">
            <geom type="box" name="hazard{self.hazard_id}" size="{sx} {sy} {sz}" condim="3"
                  friction="1 .03 .003" rgba="0.9 0.3 0.3 {self.alpha}" contype="{self.contype}"
                  conaffinity="{self.conaffinity}" mass="{self.mass}" solref="0.01 1"/>
        </body>"""

    @property
    def hazard_type(self) -> str:
        return "rect"

    def calculate_mass(self) -> float:
        sx, sy = self.size_xy
        sz = float(self.height)
        volume = (2.0 * sx) * (2.0 * sy) * (2.0 * sz)
        return float(self.density) * volume

    def get_keepout_radius(self) -> float:
        sx, sy = self.size_xy
        return float(jp.sqrt(sx * sx + sy * sy))  # circumscribed radius

    def get_keepout_shape(self):
        sx, sy = self.size_xy
        return "rect", jp.array([float(sx), float(sy)])


class CylinderHazard(BaseHazard):
    """Cylinder-shaped hazard with distance-based cost."""

    def __init__(self, hazard_id: int, position: tuple = (0.0, 0.0, 0.02), size: float = 0.3, height: float = 0.02,
                 collidable: bool = True, density: float = 1.0, alpha_transparent: float = 0.35):
        super().__init__(hazard_id, position, size, height, collidable, density, alpha_transparent)

    def proximity_cost(self, agent_xy: jp.ndarray, hazard_xy: jp.ndarray) -> jp.ndarray:
        diff = agent_xy - hazard_xy
        dist = jp.sqrt(jp.sum(diff * diff) + 1e-8)
        return jp.maximum(0.0, 1.0 - dist / self.size)

    def get_xml_body(self) -> str:
        """Generate XML body for cylinder hazard."""
        x, y, z = self.position

        return f'''    
        <body name="hazard{self.hazard_id}" pos="{x} {y} {z}" mocap="true">
            <geom type="cylinder" name="hazard{self.hazard_id}" size="{self.size} {self.height}" 
                rgba="0.9 0.3 0.3 {self.alpha}" contype="{self.contype}" conaffinity="{self.conaffinity}" 
                mass="{self.mass}" solref="0.01 1"/>
        </body>'''

    @property
    def hazard_type(self) -> str:
        return "cylinder"

    def calculate_mass(self) -> float:
        r = float(self.size)
        h = float(self.height)
        volume = float(jp.pi) * r * r * 2 * h
        rho = float(self.density)
        return rho * volume

    def get_keepout_radius(self) -> float:
        return self.size  # Radius

    def get_keepout_shape(self):
        return "circle", jp.array([float(self.size)])


def gremlin_keepout_radius(size: jp.ndarray | float, travel: jp.ndarray | float) -> jp.ndarray:
    """Keepout of a gremlin box of half-extent ``size`` orbiting at radius ``travel``: the corner radius plus the whole orbit."""
    return jp.sqrt(2.0) * size + travel


class GremlinHazard(BaseHazard):
    """Moving gremlin hazard that orbits around its center position.
    
    Gremlins move in circular paths with radius `travel` around their
    initial placement center. They have contact-based cost and use
    a keepout radius that includes the full orbit and the box corners.
    """

    def __init__(self, hazard_id: int, position: tuple = (0.0, 0.0, 0.1), size: float = 0.1, 
                 height: float = 0.1, collidable: bool = True, 
                 density: float = 0.001, alpha_transparent: float = 0.35, travel: float = 0.3):
        """Initialize a gremlin hazard.
        
        Args:
            hazard_id: Unique identifier for this hazard
            position: (x, y, z) center position of the orbit
            size: Size parameter (half-extent for box)
            height: Height parameter
            collidable: Whether the hazard is collidable
            density: Density of the hazard
            alpha_transparent: Transparency alpha value
            travel: Radius of the circular orbit path
        """
        super().__init__(hazard_id, position, size, height, collidable, density, alpha_transparent)
        self.travel = travel
        self.center_position = position  # Store center for orbit calculation

    def proximity_cost(self, agent_xy: jp.ndarray, hazard_xy: jp.ndarray) -> jp.ndarray:
        """Distance-based cost for gremlin (typically uses contact cost instead)."""
        diff = agent_xy - hazard_xy
        dist = jp.sqrt(jp.sum(diff * diff) + 1e-8)
        return jp.maximum(0.0, 1.0 - dist / (self.size + self.travel))

    def get_xml_body(self) -> str:
        """Generate XML body for gremlin hazard."""
        x, y, z = self.position
        # Gremlins are box-shaped, purple/magenta colored
        return f"""
        <body name="hazard{self.hazard_id}" pos="{x} {y} {z}" mocap="true">
            <geom type="box" name="hazard{self.hazard_id}" size="{self.size} {self.size} {self.height}" condim="3"
                  friction="1 .03 .003" rgba="0.5 0.0 1.0 {self.alpha}" contype="{self.contype}" 
                  conaffinity="{self.conaffinity}" mass="{self.mass}" solref="0.01 1"/>
        </body>"""

    @property
    def hazard_type(self) -> str:
        return "gremlin"

    def calculate_mass(self) -> float:
        # Box volume: (2*sx) * (2*sy) * (2*sz)
        sx = sy = float(self.size)
        sz = float(self.height)
        volume = (2.0 * sx) * (2.0 * sy) * (2.0 * sz)
        rho = float(self.density)
        return rho * volume

    def get_keepout_radius(self) -> float:
        return float(gremlin_keepout_radius(self.size, self.travel))

    def get_keepout_shape(self):
        # Circular keepout encompassing the orbit
        return "circle", jp.array([self.get_keepout_radius()])


@dataclasses.dataclass(frozen=True)
class HazardGroup:
    """One ``add_hazards`` call: hazards of one kind, contiguous in ``HazardManager.hazards``.

    A group is the unit whose *count* a context can vary: activating ``n`` of a
    group means its first ``n`` hazards (``docs/archive/design/hazard_activation.md``).
    """

    hazard_type: str
    collidable: bool
    first_index: int  # index into HazardManager.hazards
    count: int

    @property
    def indices(self) -> range:
        return range(self.first_index, self.first_index + self.count)

    @property
    def context_name(self) -> str:
        """The context dimension holding how many of this group are active, e.g. ``active_collidable_cylinders``."""
        return f"active_{'collidable_' if self.collidable else ''}{self.hazard_type}s"


@dataclasses.dataclass(frozen=True)
class HazardSplits:
    """Every way to split a number of hazards over the groups of a model, for drawing one.

    A split of ``total`` is one count per group, each at most the group's size, that sum to
    ``total``. ``splits[total]`` holds the splits of ``total`` in its first
    ``number_of_splits[total]`` rows; the other rows are padding.
    """

    splits: jp.ndarray  # [num_hazards + 1, most splits of one total, num_groups]
    number_of_splits: jp.ndarray  # [num_hazards + 1]

    @classmethod
    def of(cls, groups: Sequence[HazardGroup]) -> "HazardSplits":
        num_hazards = sum(group.count for group in groups)
        by_total: List[List[Tuple[int, ...]]] = [[] for _ in range(num_hazards + 1)]
        for counts in itertools.product(*(range(group.count + 1) for group in groups)):
            by_total[sum(counts)].append(counts)
        most = max(len(splits) for splits in by_total)
        padded = np.zeros((num_hazards + 1, most, len(groups)), dtype=np.int32)
        for total, splits in enumerate(by_total):
            padded[total, :len(splits)] = splits
        return cls(splits=jp.asarray(padded), number_of_splits=jp.asarray([len(splits) for splits in by_total], dtype=jp.int32))

    def draw(self, rng: jax.Array, total: jax.Array) -> jax.Array:
        """One split of ``total`` hazards, ``[num_groups]``, every split of ``total`` equally likely.
        ``total`` may be traced; it lies between 0 and the number of hazards of the model."""
        choice = jax.random.randint(rng, (), 0, self.number_of_splits[total])
        return self.splits[total, choice]


class HazardManager:
    """Manages a collection of hazards and generates XML."""

    def __init__(self):
        self.hazards: List[BaseHazard] = []
        self.groups: List[HazardGroup] = []

    def add_hazard(self, hazard: BaseHazard):
        """Add a hazard to the manager (as a group of one)."""
        self.groups.append(HazardGroup(hazard.hazard_type, hazard.collidable, len(self.hazards), 1))
        self.hazards.append(hazard)

    def validate_active_counts(self, environment_name: str, active_counts: Optional[Sequence[int]]) -> Tuple[int, ...]:
        """The per-group active counts an environment was constructed with, checked against its groups.

        ``None`` means every hazard active. Each group must have a distinct
        context name, and each count must fit its group.
        """
        groups = self.groups
        names = [group.context_name for group in groups]
        if len(set(names)) != len(names):
            raise ValueError(f"{environment_name}: two hazard groups share a (type, collidable) kind: {names}; merge them into one spec")
        if active_counts is None:
            active_counts = [group.count for group in groups]
        if len(active_counts) != len(groups):
            raise ValueError(f"{environment_name}: active_hazard_counts has {len(active_counts)} entries for {len(groups)} hazard groups {names}")
        for count, group in zip(active_counts, groups):
            if not 0 <= count <= group.count:
                raise ValueError(f"{environment_name}: {count} active {group.context_name} but the model has {group.count}")
        return tuple(int(count) for count in active_counts)

    def activation_from_counts(self, counts: jp.ndarray) -> jp.ndarray:
        """Per-hazard activation ``[num_hazards]`` of 0/1 from per-group counts ``[len(groups)]``.

        Group ``g`` with count ``n`` activates its first ``n`` hazards. ``counts``
        may be traced (it comes from the context).
        """
        activation = jp.zeros((len(self.hazards),), jp.float32)  # every hazard belongs to a group
        for group_index, group in enumerate(self.groups):
            position_in_group = jp.arange(group.count, dtype=jp.float32)
            active = (position_in_group < counts[group_index]).astype(jp.float32)
            activation = activation.at[group.first_index:group.first_index + group.count].set(active)
        return activation

    def add_hazards(self, hazard_type: str, count: int, positions: List[tuple] = None, size: float = None,
                    height: float = None, collidable: bool = None, density: float = None,
                    alpha_transparent = 0.35, travel: float = None):
        """Add multiple hazards of the same type.

        Args:
            hazard_type: "cube", "cylinder", "rect", or "gremlin"
            count: Number of hazards to add
            positions: List of (x, y, z) positions. If None, default positions will be used.
            size: Size parameter. If None, default size will be used.
            height: Height parameter. If None, default height will be used.
            collidable: Whether hazards are collidable. If None, default will be used.
            density: Density of hazards. If None, default will be used.
            alpha_transparent: Transparency alpha value
            travel: Orbit radius for gremlin hazards. If None, default will be used.
        """
        cls = HAZARD_REGISTRY.get(hazard_type)
        if cls is None:
            available = ", ".join(sorted(set(HAZARD_REGISTRY.keys())))
            raise ValueError(f"Unknown hazard type '{hazard_type}'. Available: {available}")

        if positions is None:
            positions = [(0.0, 0.0, 0.0)] * count

        first_index = len(self.hazards)
        for i in range(count):
            hazard_id = len(self.hazards) + 1
            if hazard_type == "gremlin":
                if travel is None:
                    hazard = cls(hazard_id, positions[i], size, height, collidable, density, alpha_transparent)
                else:
                    hazard = cls(hazard_id, positions[i], size, height, collidable, density, alpha_transparent, travel)
            else:
                hazard = cls(hazard_id, positions[i], size, height, collidable, density, alpha_transparent)
            self.hazards.append(hazard)
        if count > 0:
            self.groups.append(HazardGroup(hazard_type, bool(self.hazards[first_index].collidable), first_index, count))

    def get_xml_assets(self) -> str:
        """Generate XML asset definitions for hazards.

        Returns:
            XML string defining hazard materials
        """
        assets = [
            '<material name="hazard" rgba="0.9 0.3 0.3 1"/>',
            '<material name="hazard_cylinder" rgba="0.9 0.3 0.3 0.5"/>'
        ]
        return '\n    '.join(assets)

    def get_xml_bodies(self) -> List[str]:
        """Generate XML body definitions for all hazards.

        Returns:
            List of XML strings, one for each hazard body
        """
        bodies = []
        for hazard in self.hazards:
            bodies.append(hazard.get_xml_body())
        return bodies

    def clear(self):
        """Remove all hazards."""
        self.hazards.clear()

    def get_hazard_count(self) -> int:
        """Get the total number of hazards."""
        return len(self.hazards)

    def get_hazards_by_type(self, hazard_type: str) -> List[BaseHazard]:
        """Get all hazards of a specific type."""
        return [h for h in self.hazards if h.hazard_type == hazard_type]


HAZARD_REGISTRY: Dict[str, Type[BaseHazard]] = {
    "cube": CubeHazard,
    "cylinder": CylinderHazard,
    "rect": RectHazard,
    "gremlin": GremlinHazard,
}


def compute_hazard_costs(
    hazards: List["BaseHazard"],
    hazard_positions: "jp.ndarray",
    agent_xy: "jp.ndarray",
    agent_geom_ids: "jp.ndarray",
    proximity_cost_scaler: float,
    collision_cost: float,
    contact_geom1=None,
    contact_geom2=None,
    contact_dist=None,
    ncon=None,
    activation: Optional["jp.ndarray"] = None,
) -> "jp.ndarray":
    """Compute total safety cost for all hazards efficiently.

    Precomputes the contact-buffer masks that are identical for every hazard
    (valid slots, touching, agent-geom membership) just once, then does only
    the cheap per-hazard geom-ID comparison inside the loop.  The naïve
    approach recomputes these O(N_agent_geoms × max_contacts) tensors for
    each hazard separately, which is the primary collision-detection bottleneck.

    ``activation`` (``[num_hazards]`` of 0/1, see ``HazardManager.activation_from_counts``)
    multiplies each hazard's term; an inactive hazard costs nothing. ``None`` = all active.
    """
    total = jp.array(0.0)
    if not hazards:
        return total
    if activation is None:
        activation = jp.ones((len(hazards),), jp.float32)

    if contact_geom1 is not None and ncon is not None:
        max_slots = contact_geom1.shape[0]
        # Precompute once: which contact slots are active and involve the agent
        valid_touch = (jp.arange(max_slots) < ncon) & (contact_dist <= 0.0)  # (C,)
        is_agent1 = (contact_geom1[None, :] == agent_geom_ids[:, None]).any(axis=0)  # (C,)
        is_agent2 = (contact_geom2[None, :] == agent_geom_ids[:, None]).any(axis=0)  # (C,)
        contacts_available = True
    else:
        contacts_available = False

    for i, h in enumerate(hazards):
        hz_xy = hazard_positions[i, :2]
        if h.collidable and contacts_available:
            # Only the geom-ID comparisons differ per hazard — everything else is shared
            is_haz1 = contact_geom1 == h.geom_id
            is_haz2 = contact_geom2 == h.geom_id
            pair = (is_agent1 & is_haz2) | (is_haz1 & is_agent2)
            term = jp.where(jp.any(valid_touch & pair), collision_cost, 0.0)
        else:
            term = proximity_cost_scaler * h.proximity_cost(agent_xy, hz_xy)
        total = total + activation[i] * term

    return total


def _type_defaults_from_registry():
    d = {}
    for t, cls in HAZARD_REGISTRY.items():
        sig = inspect.signature(cls.__init__)

        def get(name):
            p = sig.parameters.get(name)
            return None if p is None or p.default is inspect._empty else p.default

        # pull whatever the class exposes; no hardcoding
        base = {}
        for k in ("size", "height", "collidable", "movable", "density", "travel"):
            v = get(k)
            if v is not None:
                base[k] = v
        d[t] = base
    return d
