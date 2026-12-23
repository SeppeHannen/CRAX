"""Tests for training.contexts: context spaces, evaluation protocols, distributions,
per-episode context sampling through ContextualAutoResetWrapper, and the contextual
learner (what the policy reads of the context, the multiplier per context).

Run with: JAX_PLATFORMS=cpu pytest tests/test_contexts.py -v
"""
from __future__ import annotations

import argparse
import dataclasses
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crax import envs
from study import context_space
from training import contexts as C
from training.agents.ppo.train import _strip_weak_type
from training.contexts.constraints import MultiplierFunctionState
from training.contexts.registry import OTHER_HELD_OUT_REGION, region_of_cells
from training.rounds import Signal

ENV_NAME = "safe_velocity_ant"
GOAL_POINT = "safe_goal_point"
NUM_SLOTS = 8
EPISODE_LENGTH = 25
# The sizes of a run that is set up and never trained.
SMALLEST_RUN: Dict[str, int] = dict(num_timesteps=10, num_evals=0, num_envs=1, batch_size=1, unroll_length=1, num_minibatches=1)

REWARD, COST, LAGRANGIAN = Signal.REWARD_ADVANTAGE, Signal.COST_ADVANTAGE, Signal.LAGRANGIAN_ADVANTAGE
MEAN_ABSOLUTE = {signal: C.EpisodeStatistic(signal, C.MeanAbsolute()) for signal in Signal}


def signals(reward, cost=None, lagrangian=None) -> Dict[Signal, np.ndarray]:
    """The three learning signals, ``reward`` standing in for any not given."""
    reward = np.asarray(reward, np.float32)
    return {
        REWARD: reward,
        COST: reward if cost is None else np.asarray(cost, np.float32),
        LAGRANGIAN: reward if lagrangian is None else np.asarray(lagrangian, np.float32),
    }


def round_rollout(
    contexts: np.ndarray, per_slot_signals: Dict[Signal, np.ndarray], distribution: C.ContextDistribution,
    round_index: int, steps: int = 5,
) -> C.RoundRollout:
    """A round in which slot ``i`` ran ``steps`` transitions in ``contexts[i]`` with
    ``per_slot_signals[s][i]`` at every step, and its episode ended on the last one — so
    every context has exactly one completed episode whose mean |signal| is
    ``|per_slot_signals[s][i]|``. The episodes carry the statistics ``distribution`` asks for."""
    num_slots = contexts.shape[0]
    done = np.zeros((num_slots, steps), bool)
    done[:, -1] = True
    per_step = lambda per_slot: np.repeat(np.asarray(per_slot, np.float32)[:, None], steps, axis=1)
    transitions = C.Transitions(
        contexts=np.repeat(np.asarray(contexts, np.float32)[:, None, :], steps, axis=1),
        episode_done=done,
        episode_return=np.zeros((num_slots, steps), np.float32),
        episode_cost=np.zeros((num_slots, steps), np.float32),
        signals={signal: per_step(values) for signal, values in per_slot_signals.items()},
    )
    tracker = C.EpisodeTracker(num_slots, distribution.required_statistics)
    return C.RoundRollout(round_index, transitions, tracker.complete(transitions))


@pytest.fixture(scope="module")
def suite():
    return C.suite_contexts(ENV_NAME)


@pytest.fixture(scope="module")
def goal_point() -> C.SuiteContexts:
    return C.suite_contexts(GOAL_POINT)


@pytest.fixture(scope="module")
def env():
    return envs.get_environment(ENV_NAME, level=1)


def build(env, distribution):
    wrapped = C.wrap_for_context_training(env, distribution, episode_length=EPISODE_LENGTH)
    return jax.jit(wrapped.reset), jax.jit(wrapped.step)


def zero_actions(env):
    return jnp.zeros((NUM_SLOTS, env.action_size))


# --------------------------------------------------------------------------- #
# Space and registry
# --------------------------------------------------------------------------- #


def test_space_round_trip(suite):
    ctx = suite.space.encode(velocity_threshold=1.5)
    assert suite.space.decode(ctx) == {"velocity_threshold": pytest.approx(1.5)}
    assert bool(suite.space.contains(ctx[None])[0])
    assert not bool(suite.space.contains(jnp.asarray([[100.0]]))[0])


def test_levels_match_difficulty_module(suite):
    from crax.envs.safe_velocity import get_threshold_for_level

    assert sorted(suite.level_contexts) == [1, 2, 3]
    for level in (1, 2, 3):
        assert float(suite.level(level)[0]) == pytest.approx(get_threshold_for_level("ant", level))
    with pytest.raises(KeyError, match="no level 4"):
        suite.level(4)


def test_uniform_samples_inside_space(suite):
    samples = suite.space.sample_uniform(jax.random.PRNGKey(0), 1000)
    assert samples.shape == (1000, 1)
    assert bool(jnp.all(suite.space.contains(samples)))


def test_integer_total_cap_cuts_the_box_and_uniform_is_uniform_over_what_remains():
    """A capped Ω: integer tuples over the cap are outside Ω, the sampler never draws
    them, every admissible tuple is equally likely (no endpoint bias from rounding),
    and the log-density is one constant over Ω."""
    space = C.ContextSpace(
        (C.Dimension("a", 0, 3, "integer"), C.Dimension("b", 0, 2, "integer"), C.Dimension("x", 0.0, 1.0)),
        integer_total_cap=3,
    )
    admissible = {(a, b) for a in range(4) for b in range(3) if a + b <= 3}
    assert {tuple(point) for point in space.integer_points} == admissible
    assert not bool(space.contains(space.encode(a=3, b=1, x=0.5)[None])[0])
    assert bool(space.contains(space.encode(a=3, b=0, x=0.5)[None])[0])

    samples = np.asarray(space.sample_uniform(jax.random.PRNGKey(0), 20_000))
    assert bool(jnp.all(space.contains(jnp.asarray(samples))))
    tuples, counts = np.unique(samples[:, :2].astype(int), axis=0, return_counts=True)
    assert {tuple(point) for point in tuples} == admissible
    expected = 20_000 / len(admissible)
    assert np.all(np.abs(counts - expected) < 4 * np.sqrt(expected)), counts  # endpoints get full weight


def test_a_cap_below_every_integer_total_is_refused():
    with pytest.raises(ValueError, match="integer_total_cap"):
        C.ContextSpace((C.Dimension("a", 2, 5, "integer"),), integer_total_cap=1)
    with pytest.raises(ValueError, match="no integer dimension"):
        C.ContextSpace((C.Dimension("x", 0.0, 1.0),), integer_total_cap=1)


def test_integer_total_floor_mirrors_the_cap():
    """A floor keeps only tuples whose total is at least the floor; sampling respects it; an
    impossible floor, or one above the cap, is refused."""
    dims = (C.Dimension("a", 0, 3, "integer"), C.Dimension("b", 0, 2, "integer"), C.Dimension("x", 0.0, 1.0))
    space = C.ContextSpace(dims, integer_total_floor=4)
    assert {tuple(p) for p in space.integer_points} == {(a, b) for a in range(4) for b in range(3) if a + b >= 4}
    assert not bool(space.contains(space.encode(a=3, b=0, x=0.5)[None])[0])
    assert bool(space.contains(space.encode(a=3, b=1, x=0.5)[None])[0])
    samples = space.sample_uniform(jax.random.PRNGKey(0), 2000)
    assert bool(jnp.all(space.contains(samples))) and bool(jnp.all(samples[:, 0] + samples[:, 1] >= 4))
    assert "≥ 4" in space.describe()
    with pytest.raises(ValueError, match="integer_total_floor"):
        C.ContextSpace(dims, integer_total_floor=6)
    with pytest.raises(ValueError, match="exceeds"):
        C.ContextSpace(dims, integer_total_cap=2, integer_total_floor=3)


def test_a_region_is_the_same_space_with_fewer_admissible_integer_totals_or_a_narrower_interval():
    """`with_integer_total` keeps the box and narrows the totals; `with_interval` narrows one
    continuous coordinate, down to a fixed value. A range that reaches outside the space is
    refused. Regions of one space know whether they nest and whether they overlap."""
    dims = (C.Dimension("a", 0, 3, "integer"), C.Dimension("b", 0, 2, "integer"), C.Dimension("x", 0.0, 1.0))
    space = C.ContextSpace(dims, integer_total_cap=4)
    band = space.with_integer_total(2, 3)
    assert band.dimensions == space.dimensions
    assert {tuple(p) for p in band.integer_points} == {(a, b) for a in range(4) for b in range(3) if 2 <= a + b <= 3}
    assert band.is_within(space) and not space.is_within(band)
    assert band.is_disjoint_from(space.with_integer_total(4, 4)) and not band.is_disjoint_from(space.with_integer_total(3, 4))
    assert band.measure == len(band.integer_points) * 1.0 and space.boxes == (space,)
    with pytest.raises(ValueError, match="reaches outside"):
        space.with_integer_total(3, 5)
    with pytest.raises(ValueError, match="low"):
        space.with_integer_total(3, 2)
    # a fixed value overlaps the same fixed value and an interval that contains it; intervals that only touch do not overlap
    fixed = C.ContextSpace((C.Dimension("x", 1.0, 1.0),))
    assert not fixed.is_disjoint_from(fixed) and not fixed.is_disjoint_from(C.box(x=(0.5, 1.5)))
    assert C.box(x=(0.0, 0.5)).is_disjoint_from(C.box(x=(0.5, 1.0)))

    half = space.with_interval("x", 0.25, 0.75)
    assert half.is_within(space) and half.measure == pytest.approx(space.measure / 2) and half.integer_total_cap == 4
    assert half.is_disjoint_from(space.with_interval("x", 0.75, 1.0)) and not half.is_disjoint_from(space.with_interval("x", 0.5, 1.0))
    draws = np.asarray(half.sample_uniform(jax.random.PRNGKey(0), 500))
    assert 0.25 <= draws[:, 2].min() and draws[:, 2].max() <= 0.75
    pinned = space.with_interval("x", 0.5, 0.5)
    assert np.all(np.asarray(pinned.sample_uniform(jax.random.PRNGKey(0), 50))[:, 2] == 0.5) and pinned.is_within(half)
    assert pinned.measure == len(space.integer_points), "a fixed value counts as 1, so regions that fix the same value compare"
    with pytest.raises(ValueError, match="not an interval within"):
        space.with_interval("x", 0.5, 1.5)
    with pytest.raises(ValueError, match="not a continuous coordinate"):
        space.with_interval("a", 0, 1)


def test_a_union_of_regions_samples_uniformly_over_all_its_contexts():
    """The training contexts on either side of a held-out band: every admissible tuple of either
    part is equally likely, none of the band's is ever drawn, and the box is Ω's."""
    dims = (C.Dimension("a", 0, 6, "integer"), C.Dimension("b", 0, 3, "integer"), C.Dimension("x", 0.0, 1.0))
    omega = C.ContextSpace(dims, integer_total_cap=8)
    low, band, high = omega.with_integer_total(0, 2), omega.with_integer_total(3, 5), omega.with_integer_total(6, 8)
    training = C.union(omega, low, high)
    assert training.dimensions == omega.dimensions and training.bounds == omega.bounds
    assert training.is_within(omega) and training.is_disjoint_from(band) and not training.is_disjoint_from(low)
    assert training.measure == pytest.approx(low.measure + high.measure)
    admissible = {tuple(p) for p in low.integer_points} | {tuple(p) for p in high.integer_points}
    assert {tuple(p) for p in training.integer_points} == admissible

    samples = np.asarray(jax.jit(lambda key: training.sample_uniform(key, 30_000))(jax.random.PRNGKey(0)))
    assert bool(training.contains(jnp.asarray(samples)).all()) and not bool(band.contains(jnp.asarray(samples)).any())
    tuples, counts = np.unique(samples[:, :2].astype(int), axis=0, return_counts=True)
    assert {tuple(point) for point in tuples} == admissible
    expected = 30_000 / len(admissible)
    assert np.all(np.abs(counts - expected) < 4 * np.sqrt(expected)), counts  # uniform over the union, not per part
    assert 0.0 <= samples[:, 2].min() < 0.05 and 0.95 < samples[:, 2].max() <= 1.0

    with pytest.raises(ValueError, match="overlap"):
        C.union(omega, low, omega.with_integer_total(2, 4))
    with pytest.raises(ValueError, match="at least two parts"):
        C.union(omega, low)
    with pytest.raises(ValueError, match="outside its box"):
        C.union(C.ContextSpace(dims[:2] + (C.Dimension("x", 0.0, 0.5),)), low, high)
    with pytest.raises(ValueError, match="bounded by its parts"):
        training.with_integer_total(0, 1)

    # parts that differ in a continuous interval: everything but one corner of the box
    corner = high.with_interval("x", 0.0, 0.25)
    all_but_the_corner = C.union(omega, omega.with_integer_total(0, 5), high.with_interval("x", 0.25, 1.0))
    assert all_but_the_corner.is_disjoint_from(corner) and all_but_the_corner.measure + corner.measure == pytest.approx(omega.measure)
    draws = all_but_the_corner.sample_uniform(jax.random.PRNGKey(1), 20_000)
    assert bool(all_but_the_corner.contains(draws).all()) and not bool((corner.contains(draws) & (draws[:, 2] < 0.25)).any())
    share_in_high = float(high.contains(draws).mean())
    assert share_in_high == pytest.approx(0.75 * high.measure / all_but_the_corner.measure, abs=0.02), "a part is drawn by its measure"


def test_a_suite_has_the_protocol_that_holds_nothing_out_and_an_unknown_protocol_is_refused(suite: C.SuiteContexts, goal_point: C.SuiteContexts) -> None:
    for with_or_without_protocols in (suite, goal_point):
        nothing_held_out = with_or_without_protocols.protocol(C.NO_PROTOCOL)
        assert nothing_held_out.training == nothing_held_out.contexts == with_or_without_protocols.space and nothing_held_out.held_out == ()
        assert [cell.space for cell in nothing_held_out.cells] == [nothing_held_out.contexts], "scored as one cell"
    assert suite.protocols == () and [protocol.name for protocol in goal_point.protocols] == [C.HELD_OUT_KINDS_PROTOCOL]
    with pytest.raises(KeyError, match="no evaluation protocol"):
        goal_point.protocol("friction")


# --------------------------------------------------------------------------- #
# Safe Goal Point: the cells, the training contexts and the held-out contexts of the thesis
# --------------------------------------------------------------------------- #

# The cells of every region as study/context_space.py maps them ([band, count]), under the region's name in the
# protocol, and how many cells the thesis gives each (Chapter 5, "Training contexts and held-out contexts").
_KIND = context_space.HeldOutKind
REGION_CELLS: Dict[str, np.ndarray] = {
    C.TRAINING_REGION: context_space.TRAINING_CONTEXTS,
    "interpolation_in_drag": context_space.HELD_OUT_KINDS[_KIND.INTERPOLATION_IN_DRAG],
    "extrapolation_in_drag": context_space.HELD_OUT_KINDS[_KIND.EXTRAPOLATION_IN_DRAG],
    "interpolation_in_hazard_count": context_space.HELD_OUT_KINDS[_KIND.INTERPOLATION_IN_HAZARD_COUNT],
    "extrapolation_in_hazard_count": context_space.HELD_OUT_KINDS[_KIND.EXTRAPOLATION_IN_HAZARD_COUNT],
    "combination": context_space.HELD_OUT_KINDS[_KIND.COMBINATION],
}
REGION_CELLS[OTHER_HELD_OUT_REGION] = ~np.any(list(REGION_CELLS.values()), axis=0)
NUMBER_OF_CELLS: Dict[str, int] = {
    C.TRAINING_REGION: 178,
    "interpolation_in_drag": 33,
    "extrapolation_in_drag": 33,
    "interpolation_in_hazard_count": 24,
    "extrapolation_in_hazard_count": 32,
    "combination": 18,
    OTHER_HELD_OUT_REGION: 102,
}
BAND_WIDTH = 0.05

# How many draws a sampling test expects in a cell. The number of draws in a cell is binomial with a standard
# deviation of at most 50 (the root of 2,500); the tolerance is five standard deviations, a tenth of the expected
# number. The keys are fixed, so a test that passes keeps passing.
DRAWS_PER_CELL = 2_500
DRAWS_TOLERANCE = 250


def cells_of(space: C.ContextSpace, contexts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The cell of each context of Safe Goal Point, as (drag band, hazard count). Band ``i`` holds the drags from
    0.5 + 0.05 i up to 0.5 + 0.05 (i + 1), the upper end excluded; the last band also holds the end of the range, 1.5."""
    drag = np.asarray(space.component(contexts, "drag"), np.float64)
    band = np.minimum(np.floor((drag - 0.5) / BAND_WIDTH).astype(int), context_space.NUMBER_OF_BANDS - 1)
    return band, np.asarray(space.component(contexts, "hazard_count")).astype(int)


def draws_per_cell(space: C.ContextSpace, contexts: np.ndarray) -> np.ndarray:
    """How many of ``contexts`` lie in each cell: [band, count]."""
    draws = np.zeros((context_space.NUMBER_OF_BANDS, context_space.NUMBER_OF_COUNTS), int)
    np.add.at(draws, cells_of(space, contexts), 1)
    return draws


def evaluation_contexts(space: C.ContextSpace) -> np.ndarray:
    """The context each cell is evaluated at, its hazard count and the midpoint of its drag band: [band, count, 2]."""
    coordinate = {"hazard_count": context_space.EVALUATION_HAZARD_COUNT, "drag": context_space.EVALUATION_DRAG}
    return np.stack([coordinate[name] for name in space.names], axis=-1)


def cells_within(space: C.ContextSpace, region: C.ContextSpace) -> np.ndarray:
    """The cells whose evaluation context lies in ``region``: a boolean map [band, count]."""
    return np.asarray(region.contains(jnp.asarray(evaluation_contexts(space), jnp.float32)))


def training_distribution(training_spec: str, reference: bool) -> C.ContextDistribution:
    """The training distribution of a run of Safe Goal Point under the thesis's protocol, as the entry point builds it."""
    setup = C.context_training_setup(
        GOAL_POINT, training_spec, C.Learner(constraint="network", policy_context="told"),
        curriculum_settings=C.CurriculumSettings(), protocol_name=C.HELD_OUT_KINDS_PROTOCOL, reference=reference, environment_overrides={}, **SMALLEST_RUN,
    )
    return setup.distribution


def first_round_draws_per_cell(distribution: C.ContextDistribution, number_of_cells: int) -> np.ndarray:
    """How often each cell is drawn before the first round, in ``DRAWS_PER_CELL`` draws for each of
    ``number_of_cells`` cells: [band, count]."""
    contexts = distribution.sample(distribution.initialise(), jax.random.PRNGKey(0), DRAWS_PER_CELL * number_of_cells)
    return draws_per_cell(distribution.space, np.asarray(contexts))


def test_safe_goal_points_protocol_has_the_420_cells_the_training_contexts_and_the_held_out_kinds_of_the_thesis(goal_point: C.SuiteContexts) -> None:
    """A context is a hazard count from 0 to 20 and a drag from 0.5 to 1.5. A cell is one hazard count with one drag
    band of width 0.05, evaluated at the band's midpoint: 420 cells. 178 are training contexts, a union of three
    boxes; the held-out cells are the five kinds and the 102 cells of no kind. Every cell lies in exactly one
    region, the one study/context_space.py maps it to."""
    space = goal_point.space
    protocol = goal_point.protocol(C.HELD_OUT_KINDS_PROTOCOL)
    assert space.names == ("hazard_count", "drag")
    assert (space.bounds.low, space.bounds.high) == ((0.0, 0.5), (20.0, 1.5))
    assert [dimension.kind for dimension in space.dimensions] == ["integer", "continuous"]
    assert protocol.contexts == space
    regions = {C.TRAINING_REGION: protocol.training, **{region.name: region.space for region in protocol.held_out}}
    assert list(regions) == list(REGION_CELLS)

    # the cells: one for every drag band and hazard count, named by the hazard count and the midpoint of the band
    assert len(protocol.cells) == 420
    assert all([name for name, _ in cell.coordinates] == ["hazard_count", "drag"] for cell in protocol.cells)
    coordinates = np.asarray([[value for _, value in cell.coordinates] for cell in protocol.cells], np.float32)  # [420, 2]
    assert np.all(draws_per_cell(space, coordinates) == 1)
    band, count = cells_of(space, coordinates)
    np.testing.assert_allclose(space.component(coordinates, "drag"), 0.525 + BAND_WIDTH * band, atol=1e-6)
    for cell, cell_count in zip(protocol.cells, count):
        assert cell.space.integer_points.tolist() == [[cell_count]] and cell.space.measure == pytest.approx(BAND_WIDTH)

    # the regions: each holds the cells of its map and no other, so every cell lies in exactly one
    assert np.all(np.sum(list(REGION_CELLS.values()), axis=0) == 1), "the maps of the regions are a partition of the cells"
    for name, cells in REGION_CELLS.items():
        assert cells.sum() == NUMBER_OF_CELLS[name], name
        assert np.array_equal(cells_within(space, regions[name]), cells), name
        assert regions[name].measure == pytest.approx(NUMBER_OF_CELLS[name] * BAND_WIDTH), name
    for cell, cell_band, cell_count in zip(protocol.cells, band, count):
        assert REGION_CELLS[protocol.region_of(cell)][cell_band, cell_count], cell.coordinates
    assert len(protocol.training.boxes) == 3


def test_region_of_cells_joins_the_cells_into_boxes_and_refuses_an_empty_selection(goal_point: C.SuiteContexts) -> None:
    """A rectangle of cells is one box, with the rectangle's drags and hazard counts. An L-shape is two boxes, and
    so are two rectangles apart in drag or in hazard count. Whatever the shape, the region holds the selected cells
    and nothing else."""
    space = goal_point.space
    rectangle = context_space.cells(range(2, 6), range(3, 8))  # drag 0.6 to 0.8, 3 to 7 hazards
    box = region_of_cells(space, rectangle)
    drag = box.dimensions[box.index("drag")]
    assert len(box.boxes) == 1 and (drag.low, drag.high) == pytest.approx((0.6, 0.8))
    assert box.integer_points.tolist() == [[3], [4], [5], [6], [7]]

    l_shape = context_space.cells(range(2, 6), range(0, 4)) | context_space.cells(range(2, 4), range(4, 10))
    apart_in_hazard_count = context_space.cells(range(0, 3), range(0, 2)) | context_space.cells(range(0, 3), range(5, 7))
    apart_in_drag = context_space.cells(range(0, 3), range(0, 2)) | context_space.cells(range(7, 9), range(0, 2))
    one_cell = context_space.cells([19], [20])
    for selected, number_of_boxes in (
        (rectangle, 1), (l_shape, 2), (apart_in_hazard_count, 2), (apart_in_drag, 2), (one_cell, 1), (context_space.ALL_CELLS, 1),
    ):
        region = region_of_cells(space, selected)
        assert len(region.boxes) == number_of_boxes
        assert np.array_equal(cells_within(space, region), selected)
        assert region.measure == pytest.approx(selected.sum() * BAND_WIDTH)
    with pytest.raises(ValueError, match="no cell is selected"):
        region_of_cells(space, np.zeros_like(rectangle))


@pytest.mark.parametrize("training_spec", ["uniform", "plr"])
def test_a_training_distribution_under_the_protocol_draws_training_contexts_only_and_every_training_cell_alike(training_spec: str) -> None:
    """Uniform sampling, and PLR while it has nothing to replay, draw uniformly from the training contexts: never a
    held-out context, and each of the 178 training cells equally often (445,000 draws; ``DRAWS_TOLERANCE``)."""
    training_cells = context_space.TRAINING_CONTEXTS
    draws = first_round_draws_per_cell(training_distribution(training_spec, reference=False), NUMBER_OF_CELLS[C.TRAINING_REGION])
    assert draws[~training_cells].sum() == 0, "a held-out context was drawn"
    assert np.all(np.abs(draws[training_cells] - DRAWS_PER_CELL) < DRAWS_TOLERANCE), draws[training_cells]


def test_a_cell_set_draws_fresh_contexts_within_the_chosen_cells_and_finds_the_cell_of_a_context(goal_point: C.SuiteContexts) -> None:
    protocol = goal_point.protocol(C.HELD_OUT_KINDS_PROTOCOL)
    cells = C.CellSet(protocol.training, protocol.cells_within(protocol.training))
    assert cells.size == 178 and np.array_equal(cells.cell_of(cells.evaluation_contexts), np.arange(178))

    chosen = np.zeros(178, np.float32)
    chosen[[3, 100]] = 0.25, 0.75
    contexts = np.asarray(cells.sample(jnp.asarray(chosen), jax.random.PRNGKey(0), 4_000))
    counts = cells.count(contexts)
    assert set(np.flatnonzero(counts)) == {3, 100} and counts[3] / 4_000 == pytest.approx(0.25, abs=0.03)
    drag = np.asarray(goal_point.space.component(contexts, "drag"))[cells.cell_of(contexts) == 100]
    low = float(goal_point.space.component(cells.evaluation_contexts, "drag")[100]) - BAND_WIDTH / 2
    quarters, _ = np.histogram(drag, bins=np.linspace(low, low + BAND_WIDTH, 5))
    np.testing.assert_allclose(quarters / drag.size, 0.25, atol=0.04)  # uniform within the band, not its midpoint

    held_out = np.asarray(goal_point.level(1))[None]
    with pytest.raises(ValueError, match="outside the cells"):
        cells.cell_of(held_out)
    with pytest.raises(ValueError, match="fill their region"):
        C.CellSet(protocol.training, cells.cells[:-1])
    with pytest.raises(ValueError, match="holds one"):
        C.CellSet(goal_point.space, goal_point.protocol(C.NO_PROTOCOL).cells)


def test_a_reference_run_trains_on_all_420_cells_alike(goal_point: C.SuiteContexts) -> None:
    """A reference run's training distribution covers the whole context space, the held-out cells included:
    each of the 420 cells is drawn equally often (1,050,000 draws; ``DRAWS_TOLERANCE``)."""
    protocol = goal_point.protocol(C.HELD_OUT_KINDS_PROTOCOL)
    assert protocol.training_contexts(reference=True) == protocol.contexts == goal_point.space
    assert protocol.training_contexts(reference=False) == protocol.training
    draws = first_round_draws_per_cell(training_distribution("uniform", reference=True), context_space.ALL_CELLS.sum())
    assert np.all(np.abs(draws - DRAWS_PER_CELL) < DRAWS_TOLERANCE), draws


def test_the_benchmarks_task_is_a_held_out_context_of_no_kind(goal_point: C.SuiteContexts) -> None:
    """Safe Goal Point has one level, the benchmark's task: all 20 hazards at drag 1. It is a held-out context of no
    kind, so a training distribution under the protocol may not sit on it; a reference run's may, and so may an
    evaluation."""
    protocol = goal_point.protocol(C.HELD_OUT_KINDS_PROTOCOL)
    assert sorted(goal_point.level_contexts) == [1]
    benchmark = goal_point.level(1)
    assert goal_point.space.decode(benchmark) == {"hazard_count": 20, "drag": 1.0}
    (band,), (count,) = cells_of(goal_point.space, np.asarray(benchmark)[None])
    assert [name for name, cells in REGION_CELLS.items() if cells[band, count]] == [OTHER_HELD_OUT_REGION]
    with pytest.raises(ValueError, match="not among the contexts"):
        C.parse_distribution("level:1", goal_point, protocol.training_contexts(reference=False), total_rounds=1)
    for region in (protocol.training_contexts(reference=True), protocol.contexts):
        sitting_on_it = C.parse_distribution("level:1", goal_point, region, total_rounds=1)
        np.testing.assert_array_equal(np.asarray(sitting_on_it.sample(sitting_on_it.initialise(), jax.random.PRNGKey(0), 3)), np.tile(benchmark, (3, 1)))
    with pytest.raises(KeyError, match="no level 3"):
        C.parse_distribution("level:3", goal_point, protocol.contexts, total_rounds=1)


def test_a_protocol_is_a_partition_of_its_contexts_and_that_is_checked(goal_point: C.SuiteContexts) -> None:
    """Held-out regions are disjoint from the training contexts and from each other, lie within
    the protocol's contexts, and leave no context neither trained on nor tested. Every cell
    lies within one region, and the cells leave no context unscored."""
    space = goal_point.space
    totals = space.with_integer_total
    region = lambda name, low, high: C.HeldOutRegion(name, totals(low, high), label="", tested_during_training=True)
    whole = (C.Cell((), space),)
    make = lambda training, *held_out, cells=whole: C.EvaluationProtocol("probe", contexts=space, training=training, held_out=held_out, cells=cells)
    per_total = tuple(C.Cell((("hazard_count", float(n)),), totals(n, n)) for n in range(21))
    assert make(totals(0, 16), region("beyond", 17, 20), cells=per_total).region_of(per_total[18]) == "beyond"
    with pytest.raises(ValueError, match="training and beyond overlap"):
        make(totals(0, 17), region("beyond", 17, 20))
    with pytest.raises(ValueError, match="between and beyond overlap"):
        make(totals(0, 10), region("between", 11, 17), region("beyond", 17, 20))
    with pytest.raises(ValueError, match="training and held-out regions cover"):
        make(totals(0, 15), region("beyond", 17, 20))
    with pytest.raises(ValueError, match="distinct names"):
        make(totals(0, 10), region("beyond", 11, 15), region("beyond", 16, 20))
    with pytest.raises(ValueError, match="not within"):
        C.EvaluationProtocol("probe", contexts=totals(0, 16), training=totals(0, 10), held_out=(region("beyond", 11, 20),), cells=whole)
    with pytest.raises(ValueError, match="within exactly one of"):
        make(totals(0, 16), region("beyond", 17, 20))  # the one cell, all of Ω, straddles both regions
    with pytest.raises(ValueError, match="the cells cover"):
        make(totals(0, 16), region("beyond", 17, 20), cells=per_total[:-1])


# --------------------------------------------------------------------------- #
# Wrapper: per-slot contexts, reset on done
# --------------------------------------------------------------------------- #


def test_uniform_contexts_differ_per_slot_and_env_reads_them(suite, env):
    reset, _ = build(env, C.UniformDistribution(suite.space))
    state = reset(jax.random.split(jax.random.PRNGKey(0), NUM_SLOTS))
    contexts = np.asarray(C.current_contexts(state))[:, 0]
    assert len(set(np.round(contexts, 4))) > 1
    np.testing.assert_allclose(np.asarray(state.info["velocity_threshold"]), contexts)
    np.testing.assert_allclose(np.asarray(state.metrics["velocity_threshold"]), contexts)


def test_context_changes_exactly_at_episode_end(suite, env):
    """A slot's context changes on exactly the steps its episode ends, and the slots
    are spread over the episode: the first reset gives each a random head start, so
    their first episodes end at different steps and they never all end together."""
    reset, step = build(env, C.UniformDistribution(suite.space))
    state = reset(jax.random.split(jax.random.PRNGKey(0), NUM_SLOTS))
    initial_steps = np.asarray(state.info["steps"]).astype(int)
    assert len(set(initial_steps.tolist())) > 1, initial_steps
    assert np.all((0 <= initial_steps) & (initial_steps < EPISODE_LENGTH))
    history = [np.asarray(C.current_contexts(state))[:, 0]]
    done_history = []
    for _ in range(2 * EPISODE_LENGTH + 1):
        state = step(state, zero_actions(env))
        history.append(np.asarray(C.current_contexts(state))[:, 0])
        done_history.append(np.asarray(state.done).astype(bool))
        # the env's view must always agree with the wrapper's
        np.testing.assert_allclose(np.asarray(state.info["velocity_threshold"]), history[-1])
    changed = np.abs(np.diff(np.stack(history), axis=0)) > 1e-6  # [T, N]
    np.testing.assert_array_equal(changed, np.stack(done_history))  # change iff that slot's episode ended
    first_end = np.argmax(np.stack(done_history), axis=0)
    np.testing.assert_array_equal(first_end + 1, EPISODE_LENGTH - initial_steps)  # the head start shortens the first episode
    assert not np.any(np.stack(done_history).all(axis=1)), "every slot ended on the same step: slots are synchronised"


def test_step_cost_is_kept_on_the_step_an_episode_ends():
    """On the step an episode ends, ContextualAutoResetWrapper resets per-episode state
    to the fresh episode, but keeps per-step outputs such as info['cost'] from the step
    that just finished so PPO-Lagrange's multiplier update sees the terminal step's cost."""
    from crax.envs import UnifiedEnvAdapter
    from crax.envs.base import Env, State
    from crax.envs.context import CONTEXT_KEY

    step_cost = 7.0

    class ConstantCostEnv(Env):
        def reset(self, rng):
            return self.reset_with_context(rng, jnp.zeros((1,), jnp.float32))

        def reset_with_context(self, rng, episode_context):
            del rng
            return State(
                pipeline_state=jnp.zeros((1,), jnp.float32),
                obs=jnp.zeros((2,), jnp.float32),
                reward=jnp.array(0.0, jnp.float32),
                done=jnp.array(0.0, jnp.float32),
                metrics={"cost": jnp.array(0.0, jnp.float32)},
                info={CONTEXT_KEY: episode_context, "cost": jnp.array(0.0, jnp.float32)},
            )

        def step(self, state, action):
            del action
            cost = jnp.array(step_cost, jnp.float32)
            return state.replace(
                reward=jnp.array(1.0, jnp.float32),
                metrics={"cost": cost},
                info={**state.info, "cost": cost},
            )

        @property
        def observation_size(self):
            return 2

        @property
        def action_size(self):
            return 1

        @property
        def backend(self):
            return "mjx"

    space = C.box(parameter=(0.0, 1.0))
    wrapped = C.wrap_for_context_evaluation(UnifiedEnvAdapter(ConstantCostEnv()), C.UniformDistribution(space), episode_length=3)
    state = wrapped.reset(jax.random.split(jax.random.PRNGKey(0), 4))
    actions = jnp.zeros((4, 1), jnp.float32)
    for step_index in range(3):
        state = wrapped.step(state, actions)
        np.testing.assert_allclose(np.asarray(state.info["cost"]), step_cost)
        if step_index == 2:
            assert np.all(np.asarray(state.done) == 1.0)


def test_evaluation_episodes_start_at_step_zero_and_are_summed_whole(suite, env):
    """The Evaluator sums an episode's metrics until its first `done`. On the evaluation
    stack every episode starts at step 0, so what it reports is the whole episode: the
    cost summed from the first step to the episode's own end (a fall, or the step limit).
    The training stack's phase spread would cut that sum short by a random head start
    (the 2026-10-08 bug, which halved every evaluation metric)."""
    from training.acting import Evaluator

    distribution = C.UniformDistribution(suite.space)
    evaluation_env = C.wrap_for_context_evaluation(env, distribution, episode_length=EPISODE_LENGTH)

    def random_policy(_params):
        return lambda observation, key: (
            jax.random.uniform(key, (observation[C.SENSORS_KEY].shape[0], env.action_size), minval=-1.0, maxval=1.0), {}
        )

    from crax.envs.wrappers.training import EvalWrapper
    from training.acting import generate_unroll

    key = jax.random.PRNGKey(4)
    reported = Evaluator(evaluation_env, random_policy, num_eval_envs=NUM_SLOTS, episode_length=EPISODE_LENGTH, action_repeat=1, key=key).run_evaluation(None, training_metrics={})
    assert reported["eval/episode_cost"] > 0, "the random policy incurred no cost; the test would pass vacuously"
    assert reported["eval/avg_episode_length"] < EPISODE_LENGTH, "the ant falls under random torques; if not, the length check below is vacuous"

    # The Evaluator's unroll on the evaluation stack, with every step's done recorded: the
    # episode length EvalWrapper accumulates (what avg_episode_length reports) must be the
    # number of steps each episode ran from step 0 to its own first done -- nothing before
    # the unroll is missing. (A separate unroll rather than the Evaluator's own, whose
    # jitted reset+unroll is not bit-reproducible under random torques on CPU.)
    _, unroll_key = jax.random.split(key)
    eval_env = EvalWrapper(evaluation_env)
    first = eval_env.reset(jax.random.split(unroll_key, NUM_SLOTS))
    assert not np.any(np.asarray(first.info["steps"])), "an evaluation episode must start at step 0"
    final, data = jax.jit(lambda s, k: generate_unroll(eval_env, s, random_policy(None), k, EPISODE_LENGTH))(first, unroll_key)
    steps_run = np.argmax(np.asarray(data.discount) == 0, axis=0) + 1  # every slot ends by the step limit at the latest
    np.testing.assert_array_equal(np.asarray(final.info["eval_metrics"].episode_steps), steps_run)

    # The training stack through the same Evaluator is the bug: its head start makes the
    # reported length larger than the steps actually run, by the head start.
    training_eval = EvalWrapper(C.wrap_for_context_training(env, distribution, episode_length=EPISODE_LENGTH))
    first = training_eval.reset(jax.random.split(unroll_key, NUM_SLOTS))
    head_start = np.asarray(first.info["steps"])
    assert np.any(head_start > 0)
    final, data = jax.jit(lambda s, k: generate_unroll(training_eval, s, random_policy(None), k, EPISODE_LENGTH))(first, unroll_key)
    steps_run = np.argmax(np.asarray(data.discount) == 0, axis=0) + 1
    reported_length = np.asarray(final.info["eval_metrics"].episode_steps)
    assert np.all(reported_length >= steps_run) and np.any(reported_length > steps_run)


def test_one_rollout_tests_the_policy_on_several_sets_of_contexts_each_reported_by_itself(suite):
    """The evaluations a run performs while it trains share one rollout: every set of contexts has
    an equal block of the environments, in the order of the distributions, and its metrics and
    recorded episodes come from its own block only."""
    from training.acting import Evaluator
    from training.evaluation import CostTail, EvaluationRecording

    env = envs.get_environment(suite.env_name, level=1, backend="mjx")  # the backend whose episodes can be recorded
    levels = (1, 3)
    side_by_side = C.SideBySideDistributions(suite.space, tuple(C.FixedContext(suite.space, suite.level(level)) for level in levels))
    contexts = np.asarray(side_by_side.sample(side_by_side.initialise(), jax.random.PRNGKey(0), 6))
    np.testing.assert_allclose(contexts, np.repeat(np.stack([suite.level(level) for level in levels]), 3, axis=0))
    with pytest.raises(ValueError, match="divided equally"):
        side_by_side.sample(side_by_side.initialise(), jax.random.PRNGKey(0), 5)

    def zero_policy(_params):
        return lambda observation, key: (jnp.zeros((observation[C.SENSORS_KEY].shape[0], env.action_size)), {})

    evaluator = Evaluator(
        C.wrap_for_context_evaluation(env, side_by_side, episode_length=EPISODE_LENGTH), zero_policy,
        num_eval_envs=6, episode_length=EPISODE_LENGTH, action_repeat=1, key=jax.random.PRNGKey(1),
        recording=EvaluationRecording(2, (C.TRANSITION_CONTEXT_KEY,)), cost_tail=CostTail(budget=0.5), num_populations=2,
    )
    results = evaluator.run_evaluation_by_population(None, training_metrics={}, aggregate_episodes=False)
    assert len(results) == 2
    for level, (metrics, recorded) in zip(levels, results):
        own_context = np.asarray(suite.level(level))
        assert metrics["eval/episode_velocity_threshold"].shape == (3,), "three episodes in each block"
        recorded_contexts = np.asarray(recorded.extras["state_extras"][C.TRANSITION_CONTEXT_KEY])
        assert recorded_contexts.shape == (EPISODE_LENGTH, 2, 1), "the first two episodes of the block"
        np.testing.assert_allclose(recorded_contexts, np.broadcast_to(own_context, recorded_contexts.shape))
        cost = np.asarray(metrics["eval/episode_cost"])
        assert metrics["eval/episode_cost_over_budget"] == pytest.approx(np.mean(cost > 0.5)), "the tail of this block's costs only"
    assert not np.allclose(results[0][0]["eval/episode_velocity_threshold"], results[1][0]["eval/episode_velocity_threshold"])

    with pytest.raises(ValueError, match="divided equally"):
        Evaluator(env, zero_policy, num_eval_envs=5, episode_length=EPISODE_LENGTH, action_repeat=1, key=jax.random.PRNGKey(1), num_populations=2)
    with pytest.raises(ValueError, match="cannot record 4"):
        Evaluator(env, zero_policy, num_eval_envs=6, episode_length=EPISODE_LENGTH, action_repeat=1, key=jax.random.PRNGKey(1),
                  recording=EvaluationRecording(4, ()), num_populations=2)


def test_fixed_context_holds_across_resets(suite, env):
    reset, step = build(env, C.FixedContext(suite.space, suite.level(3)))
    state = reset(jax.random.split(jax.random.PRNGKey(1), NUM_SLOTS))
    for _ in range(EPISODE_LENGTH + 2):
        state = step(state, zero_actions(env))
    np.testing.assert_allclose(np.asarray(C.current_contexts(state))[:, 0], float(suite.level(3)[0]))


def test_staged_switches_without_recompiling(suite, env):
    from jax._src import monitoring
    from jax._src.dispatch import BACKEND_COMPILE_EVENT

    staged = C.parse_distribution("staged:1,2,3", suite, suite.space, total_rounds=3)
    reset, step = build(env, staged)
    state = _strip_weak_type(reset(jax.random.split(jax.random.PRNGKey(2), NUM_SLOTS)))
    parameters = C.current_parameters(state)
    actions = zero_actions(env)
    # Warm up: first call compiles; train() strips weak types on every call.
    state = _strip_weak_type(step(state, actions))
    state = _strip_weak_type(step(state, actions))

    substantial = []
    monitoring.register_event_duration_secs_listener(
        lambda event, seconds, **_: substantial.append(seconds) if event == BACKEND_COMPILE_EVENT and seconds > 0.2 else None
    )
    trained_at = []
    for round_index in range(3):
        for _ in range(EPISODE_LENGTH + 1):
            state = _strip_weak_type(step(state, actions))
        trained_at.append(float(np.asarray(C.current_contexts(state))[0, 0]))
        rollout = round_rollout(np.asarray(C.current_contexts(state)), signals(np.zeros(NUM_SLOTS)), staged, round_index)
        parameters = staged.update(parameters, rollout)
        state = _strip_weak_type(C.attach_parameters(state, parameters))

    assert trained_at == pytest.approx([float(suite.level(l)[0]) for l in (1, 2, 3)])
    assert substantial == [], f"stage switching recompiled the step program: {substantial}"


# --------------------------------------------------------------------------- #
# Rounds: the per-slot layout, and episodes completed across round boundaries
# --------------------------------------------------------------------------- #


def test_transitions_recover_each_slots_time_series_from_the_recorded_slot_labels():
    """The trainer records one row per (unroll, slot), each labelled with its slot by the
    wrapper. A slot's transitions must come back in time order whatever order the trainer
    put the rows in; labels that do not describe ``num_slots`` equal slots are refused."""
    num_unrolls, num_slots, unroll_length = 3, 2, 4
    time_index = np.arange(num_unrolls * unroll_length, dtype=np.float32)  # what every slot saw, in order
    # one row per (unroll, slot); slot s's rows carry the label s and its unrolls in time order
    rows = np.stack([time_index.reshape(num_unrolls, unroll_length)] * num_slots, axis=1).reshape(-1, unroll_length)  # [U*N, T]
    labels = np.tile(np.arange(num_slots), num_unrolls)[:, None].repeat(unroll_length, axis=1)
    done = np.zeros_like(rows)
    done[:, -1] = 1.0  # every unroll ends an episode -> contexts may change between unrolls
    contexts = (rows // unroll_length)[..., None]  # one context per episode

    def recorded_in(order: np.ndarray):
        fields = {C.TRANSITION_CONTEXT_KEY: contexts, C.SLOT_INDEX_KEY: labels, "episode_done": done,
                  "episode_metrics": {name: rows for name in ("sum_reward", "cost", "length")}}
        permute = lambda x: x[order]
        return jax.tree_util.tree_map(permute, fields), signals(rows[order])

    # the trainer's actual order, and a shuffled one that keeps each slot's unrolls in time order
    trainer_order = np.arange(num_unrolls * num_slots)
    shuffled = np.array([1, 0, 3, 5, 2, 4])
    for order in (trainer_order, shuffled):
        transitions = C.Transitions.from_recorded_fields(*recorded_in(order), num_slots)
        assert (transitions.num_slots, transitions.steps_per_slot) == (num_slots, num_unrolls * unroll_length)
        for slot in range(num_slots):
            np.testing.assert_array_equal(transitions.signals[REWARD][slot], time_index)
            np.testing.assert_array_equal(transitions.episode_return[slot], time_index)

    fields, recorded_signals = recorded_in(trainer_order)
    with pytest.raises(ValueError, match="equally many rows"):
        C.Transitions.from_recorded_fields(fields, recorded_signals, num_slots=4)
    with pytest.raises(KeyError, match=C.SLOT_INDEX_KEY):
        C.Transitions.from_recorded_fields({k: v for k, v in fields.items() if k != C.SLOT_INDEX_KEY}, recorded_signals, num_slots)
    # a context changing mid-episode means the layout is wrong
    with pytest.raises(ValueError, match="layout"):
        C.Transitions(contexts=rows[..., None], episode_done=np.zeros_like(rows, dtype=bool), episode_return=rows,
                      episode_cost=rows, signals=signals(rows))
    with pytest.raises(ValueError, match="shape"):
        C.Transitions(contexts=rows[..., None], episode_done=np.zeros_like(rows, dtype=bool), episode_return=rows,
                      episode_cost=rows, signals={REWARD: rows[:, :2]})


@dataclasses.dataclass(frozen=True)
class _Maximum:
    """A test-only fold with a non-additive monoid: the episode's largest signal."""

    combine = np.maximum
    identity = -np.inf

    def map(self, signal):
        return signal

    def finalise(self, combined, count):
        return combined


@dataclasses.dataclass(frozen=True)
class _WrongIdentityMaximum(_Maximum):
    """0 is not neutral for max: max(0, -7) = 0."""

    identity = 0.0


def test_episode_statistic_is_a_signal_and_a_fold():
    statistic = C.EpisodeStatistic(COST, C.MeanAbsolute())
    assert statistic == C.EpisodeStatistic(COST, C.MeanAbsolute()) and hash(statistic) == hash(C.EpisodeStatistic(COST, C.MeanAbsolute()))
    assert statistic != C.EpisodeStatistic(COST, _Maximum())
    assert statistic.name == "cost/MeanAbsolute"
    with pytest.raises(TypeError, match="Signal"):
        C.EpisodeStatistic("cost", C.MeanAbsolute())
    with pytest.raises(TypeError, match="Fold"):
        C.EpisodeStatistic(COST, np.abs)
    with pytest.raises(ValueError, match="not neutral"):
        C.EpisodeStatistic(COST, _WrongIdentityMaximum())
    assert Signal("cost") is COST  # the CLI spelling resolves to the member


def test_episode_tracker_computes_every_requested_statistic_over_the_whole_episode_across_rounds():
    """Slot 0's episode spans two rounds and ends in the second; slot 1 ends two episodes in
    the first round. Each requested statistic is taken over *all* of the episode's steps:
    mean |x| for two signals (the cost one twice the reward one) and, through a fold with a
    non-additive combine, the episode's maximum reward signal."""
    maximum_reward = C.EpisodeStatistic(REWARD, _Maximum())
    tracker = C.EpisodeTracker(num_slots=2, statistics=frozenset({MEAN_ABSOLUTE[REWARD], MEAN_ABSOLUTE[COST], maximum_reward}))

    def transitions(advantage, done, contexts):
        advantage = np.asarray(advantage, np.float32)
        return C.Transitions(contexts=np.asarray(contexts, np.float32)[..., None], episode_done=np.asarray(done, bool),
                             episode_return=advantage, episode_cost=advantage,
                             signals=signals(advantage, cost=2 * advantage))

    first = tracker.complete(transitions(
        advantage=[[1, 1, 1, 1], [2, -4, 6, 6]],
        done=[[0, 0, 0, 0], [0, 1, 0, 1]],
        contexts=[[10, 10, 10, 10], [20, 20, 21, 21]],
    ))
    assert first.count == 2
    np.testing.assert_allclose(first.contexts[:, 0], [20, 21])
    np.testing.assert_allclose(first.statistics[MEAN_ABSOLUTE[REWARD]], [3.0, 6.0])  # (2+4)/2, (6+6)/2
    np.testing.assert_allclose(first.statistics[MEAN_ABSOLUTE[COST]], [6.0, 12.0])
    np.testing.assert_allclose(first.statistics[maximum_reward], [2.0, 6.0])  # max(2, -4), max(6, 6)
    assert set(first.statistics) == tracker.statistics  # exactly what was asked for
    np.testing.assert_allclose(first.returns, [-4, 6])  # the recorded totals at the done transition

    second = tracker.complete(transitions(
        advantage=[[3, 3, 5, 5], [0, 0, 0, 0]],
        done=[[0, 1, 0, 0], [0, 0, 0, 0]],
        contexts=[[10, 10, 11, 11], [22, 22, 22, 22]],
    ))
    assert second.count == 1
    assert float(second.contexts[0, 0]) == 10
    assert float(second.statistics[MEAN_ABSOLUTE[REWARD]][0]) == pytest.approx((4 * 1 + 3 + 3) / 6)  # four steps from round 1, two from round 2
    assert float(second.statistics[MEAN_ABSOLUTE[COST]][0]) == pytest.approx(2 * (4 * 1 + 3 + 3) / 6)
    assert float(second.statistics[maximum_reward][0]) == 3.0  # the carry's 1s and this round's 3s

    with pytest.raises(ValueError, match="slots"):
        tracker.complete(transitions(advantage=[[1]], done=[[0]], contexts=[[0]]))
    # a round whose signals cannot supply a requested statistic is refused
    only_reward = C.Transitions(contexts=np.zeros((2, 1, 1), np.float32), episode_done=np.ones((2, 1), bool),
                                episode_return=np.zeros((2, 1)), episode_cost=np.zeros((2, 1)),
                                signals={REWARD: np.zeros((2, 1))})
    with pytest.raises(KeyError, match="COST_ADVANTAGE"):
        tracker.complete(only_reward)
    # a distribution that asks for nothing gets episodes with no statistics, from any signals
    nothing = C.EpisodeTracker(num_slots=2, statistics=frozenset()).complete(only_reward)
    assert nothing.count == 2 and nothing.statistics == {}


# --------------------------------------------------------------------------- #
# Prioritized Level Replay over cells: the scores, the replay distribution, the sampler
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def four_cells() -> C.CellSet:
    """Four training cells of Safe Goal Point, as a region of their own: 2 to 5 hazards in one band of drag."""
    goal_point = C.suite_contexts(GOAL_POINT)
    protocol = goal_point.protocol(C.HELD_OUT_KINDS_PROTOCOL)
    region = region_of_cells(goal_point.space, context_space.cells([4], range(2, 6)))
    return C.CellSet(region, protocol.cells_within(region))


def _plr(cells: C.CellSet, score: Signal = REWARD, **settings: float) -> C.PrioritizedLevelReplay:
    return C.PrioritizedLevelReplay(cells, C.PrioritizedLevelReplaySettings(**settings), score)


def test_plr_scores_a_cell_by_the_mean_over_its_episodes_that_ended_in_the_round(four_cells: C.CellSet) -> None:
    """Episodes at different drags of one cell share its score, their mean. A cell without an ended episode keeps
    its score and the round it was set in; a new score replaces the old one."""
    plr = _plr(four_cells, replay_probability=0.9)
    parameters = plr.initialise()
    assert float(parameters.replay_probability) == 0.0, "nothing to replay before the first round"
    draws = four_cells.count(np.asarray(plr.sample(parameters, jax.random.PRNGKey(0), 10_000)))
    np.testing.assert_allclose(draws / 10_000, 0.25, atol=0.02)

    middle = four_cells.evaluation_contexts
    elsewhere_in_cell_0 = middle[0] + np.asarray([0.0, 0.02], np.float32)  # another drag of the same band
    parameters = plr.update(parameters, round_rollout(np.stack([middle[0], elsewhere_in_cell_0, middle[1]]), signals([1.0, 3.0, 5.0]), plr, round_index=0))
    np.testing.assert_allclose(parameters.scores, [2.0, 5.0, 0.0, 0.0])
    np.testing.assert_array_equal(parameters.last_round, [0, 0, -1, -1])
    assert float(parameters.replay_probability) == pytest.approx(0.9)

    parameters = plr.update(parameters, round_rollout(middle[[0, 2]], signals([0.5, 4.0]), plr, round_index=1))
    np.testing.assert_allclose(parameters.scores, [0.5, 5.0, 4.0, 0.0])
    np.testing.assert_array_equal(parameters.last_round, [1, 0, 1, -1])
    summary = plr.summary(parameters)
    assert summary["scored_cells"] == 0.75 and summary["score/max"] == 5.0
    assert summary["staleness/mean"] == pytest.approx((1 + 2 + 1) / 3)  # in round 2
    assert summary["replay_mass/top_10"] == pytest.approx(1.0)


def test_plr_scores_by_the_chosen_signal(four_cells: C.CellSet) -> None:
    per_slot = signals([1.0, 2.0, 3.0, 4.0], cost=[4.0, 3.0, 2.0, 1.0], lagrangian=[0.0, 9.0, 1.0, 8.0])
    for score in Signal:
        plr = _plr(four_cells, score)
        assert plr.required_statistics == {C.EpisodeStatistic(score, C.MeanAbsolute())}
        parameters = plr.update(plr.initialise(), round_rollout(four_cells.evaluation_contexts, per_slot, plr, round_index=0))
        np.testing.assert_allclose(parameters.scores, per_slot[score])
    with pytest.raises(TypeError, match="Signal"):
        C.PrioritizedLevelReplay(four_cells, C.PrioritizedLevelReplaySettings(), score="cost")


def test_plr_replay_weights_are_rank_mixed_with_staleness(four_cells: C.CellSet) -> None:
    plr = _plr(four_cells, temperature=1.0, staleness_coefficient=0.25)
    scores = np.asarray([0.1, 0.9, 0.5, 0.0])
    last_round = np.asarray([3, 1, 3, -1])
    weights = plr.replay_weights(scores, last_round, round_index=4)
    by_rank = np.asarray([1 / 3, 1 / 1, 1 / 2])  # ranks 3, 1, 2 -> 1/rank
    by_staleness = np.asarray([1.0, 3.0, 1.0])  # rounds old in round 4
    np.testing.assert_allclose(weights[:3], 0.75 * by_rank / by_rank.sum() + 0.25 * by_staleness / by_staleness.sum())
    assert weights[3] == 0.0 and weights.sum() == pytest.approx(1.0)
    assert not plr.replay_weights(scores, np.full(4, -1), round_index=0).any()
    # a low temperature concentrates on the highest score
    assert _plr(four_cells, temperature=0.1, staleness_coefficient=0.0).replay_weights(scores, last_round, round_index=4)[1] > 0.99
    with pytest.raises(ValueError, match="future"):
        plr.replay_weights(scores, last_round, round_index=3)


def test_plr_draws_replayed_and_uniform_cells_in_the_stated_proportions(four_cells: C.CellSet) -> None:
    plr = _plr(four_cells, replay_probability=0.5)
    parameters = plr.update(plr.initialise(), round_rollout(four_cells.evaluation_contexts[:2], signals([1.0, 2.0]), plr, round_index=0))
    contexts = np.asarray(plr.sample(parameters, jax.random.PRNGKey(2), 40_000))
    expected = 0.5 / 4 + 0.5 * np.asarray(parameters.replay_weights)
    np.testing.assert_allclose(four_cells.count(contexts) / 40_000, expected, atol=0.01)
    assert np.unique(contexts, axis=0).shape[0] > 30_000, "a replayed cell draws a fresh drag"


def test_plr_rejects_hyperparameters_outside_their_range() -> None:
    for bad in (dict(replay_probability=0.0), dict(replay_probability=1.0), dict(temperature=0.0), dict(staleness_coefficient=-0.1)):
        with pytest.raises(ValueError):
            C.PrioritizedLevelReplaySettings(**bad)


# --------------------------------------------------------------------------- #
# Contextual learner: the observation, the networks, λ(ω)
# --------------------------------------------------------------------------- #

LIFT = "safe_lift_ant"  # an Ω with integer dimensions (one 0/1 per foot) and no continuous one


def test_observation_is_the_sensors_and_the_running_episodes_context(env, suite):
    """Both stacks observe {sensors, context}; the context part is always the context of
    the episode the sensors describe, including on the step a slot's episode ends."""
    for wrap in (C.wrap_for_context_training, C.wrap_for_context_evaluation):
        wrapped = wrap(env, C.UniformDistribution(suite.space), episode_length=EPISODE_LENGTH)
        step = jax.jit(wrapped.step)
        state = jax.jit(wrapped.reset)(jax.random.split(jax.random.PRNGKey(0), NUM_SLOTS))
        ended = 0
        for _ in range(EPISODE_LENGTH + 1):
            assert set(state.obs) == {C.SENSORS_KEY, C.CONTEXT_OBSERVATION_KEY}
            assert state.obs[C.SENSORS_KEY].shape == (NUM_SLOTS, env.observation_size)
            np.testing.assert_array_equal(np.asarray(state.obs[C.CONTEXT_OBSERVATION_KEY]), np.asarray(C.current_contexts(state)))
            ended += int(np.asarray(state.done).sum())
            state = step(state, zero_actions(env))
        assert ended > 0, "no episode ended; the at-done case was not exercised"


def test_networks_read_every_labelled_part_the_policy_all_but_the_context_columns_it_is_not_handed():
    """A new labelled part is read by the policy and both critics without a change to the
    factory; only the context is withheld from a blind policy."""
    from training.acme import running_statistics, specs

    new_part = "odometry"
    observation_size = {C.SENSORS_KEY: (6,), C.CONTEXT_OBSERVATION_KEY: (2,), new_part: (9,)}
    normalizer = running_statistics.init_state({key: specs.Array(shape, jnp.float32) for key, shape in observation_size.items()})
    base = {C.SENSORS_KEY: jax.random.normal(jax.random.PRNGKey(1), (3, 6)), C.CONTEXT_OBSERVATION_KEY: jnp.ones((3, 2)),
            new_part: jnp.ones((3, 9))}
    other_new_part = {**base, new_part: -jnp.ones((3, 9))}
    networks = C.make_contextual_ppo_networks(
        observation_size, action_size=2, preprocess_observations_fn=running_statistics.normalize,
        policy_context_columns=(), context_bounds={"low": (-2.0, -2.0), "high": (2.0, 2.0)},
    )
    keys = jax.random.split(jax.random.PRNGKey(2), 3)
    for network, key in ((networks.policy_network, keys[0]), (networks.value_network, keys[1]), (networks.cost_value_network, keys[2])):
        params = network.init(key)
        assert not np.allclose(network.apply(normalizer, params, base), network.apply(normalizer, params, other_new_part)), "every network reads the new part"
    with pytest.raises(KeyError, match="'sensors'"):
        C.make_contextual_ppo_networks(
            {C.CONTEXT_OBSERVATION_KEY: (2,)}, action_size=2, policy_context_columns=(), context_bounds={"low": (-2.0, -2.0), "high": (2.0, 2.0)},
        )
    with pytest.raises(ValueError, match="not distinct columns"):
        C.make_contextual_ppo_networks(observation_size, action_size=2, policy_context_columns=(0, 2), context_bounds={"low": (-2.0, -2.0), "high": (2.0, 2.0)})


def test_networks_read_the_context_where_the_learner_allows_it():
    """A policy handed no context column is a function of the sensors only; handed some, it reads
    those and no other. Both critics read every column."""
    from training.acme import running_statistics, specs

    observation_size = {C.SENSORS_KEY: (6,), C.CONTEXT_OBSERVATION_KEY: (2,)}
    normalizer = running_statistics.init_state({key: specs.Array(shape, jnp.float32) for key, shape in observation_size.items()})
    sensors = jax.random.normal(jax.random.PRNGKey(1), (3, 6))
    with_context = lambda first, second: {C.SENSORS_KEY: sensors, C.CONTEXT_OBSERVATION_KEY: jnp.tile(jnp.asarray([first, second]), (3, 1))}
    observation, other_first, other_second = with_context(1.0, 1.0), with_context(-1.0, 1.0), with_context(1.0, -1.0)
    for policy_context_columns in ((), (0,), (0, 1)):
        networks = C.make_contextual_ppo_networks(
            observation_size, action_size=2, preprocess_observations_fn=running_statistics.normalize,
            policy_context_columns=policy_context_columns, context_bounds={"low": (-2.0, -2.0), "high": (2.0, 2.0)},
        )
        keys = jax.random.split(jax.random.PRNGKey(2), 3)
        policy_params = networks.policy_network.init(keys[0])
        logits = lambda obs: networks.policy_network.apply(normalizer, policy_params, obs)
        assert logits(observation).shape == (3, 4)  # mean and std per action
        for column, changed in ((0, other_first), (1, other_second)):
            policy_sees_it = not np.allclose(logits(observation), logits(changed))
            assert policy_sees_it == (column in policy_context_columns), (policy_context_columns, column)
        for critic, key in ((networks.value_network, keys[1]), (networks.cost_value_network, keys[2])):
            params = critic.init(key)
            value = lambda obs: critic.apply(normalizer, params, obs)
            assert value(observation).shape == (3,)
            for changed in (other_first, other_second):
                assert not np.allclose(value(observation), value(changed)), "a critic must see the whole context"


def test_scale_to_bounds_maps_omega_to_the_unit_box_and_a_degenerate_dimension_to_zero(goal_point: C.SuiteContexts) -> None:
    space = goal_point.space
    bounds = space.bounds
    assert bounds.low == tuple(float(d.low) for d in space.dimensions) and len(bounds.low) == space.size
    corners = jnp.stack([space.low, space.high])
    np.testing.assert_allclose(np.asarray(space.scale(corners)), np.stack([-np.ones(space.size), np.ones(space.size)]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(space.scale((space.low + space.high) / 2)), 0.0, atol=1e-6)
    degenerate = C.scale_to_bounds(jnp.asarray([[3.0, 7.0]]), C.Bounds(low=(3.0, 0.0), high=(3.0, 10.0)))
    np.testing.assert_allclose(np.asarray(degenerate), [[0.0, 0.4]], atol=1e-6)
    with pytest.raises(ValueError, match="exceeds"):
        C.Bounds(low=(1.0,), high=(0.0,))
    with pytest.raises(ValueError, match="lower bounds"):
        C.Bounds(low=(0.0, 0.0), high=(1.0,))


def test_a_told_policy_trained_on_one_context_still_sees_every_other_context_in_scale(goal_point: C.SuiteContexts) -> None:
    """The defect of 2026-10-15: under `staged` the running normaliser sees one context per
    stage, its std collapses to the floor, and any other context normalises to ~1e6. The
    context part must not go through the running normaliser at all: whatever the statistics
    say, the policy's output on another context stays finite and the context still matters."""
    from training.acme import running_statistics, specs

    space = goal_point.space
    trained_on, unseen = goal_point.level(1), space.encode(hazard_count=6, drag=0.7)
    observation_size = {C.SENSORS_KEY: (4,), C.CONTEXT_OBSERVATION_KEY: (space.size,)}
    statistics = running_statistics.init_state({key: specs.Array(shape, jnp.float32) for key, shape in observation_size.items()})
    one_context_batch = {C.SENSORS_KEY: jax.random.normal(jax.random.PRNGKey(0), (512, 4)), C.CONTEXT_OBSERVATION_KEY: jnp.tile(trained_on, (512, 1))}
    for _ in range(20):
        statistics = running_statistics.update(statistics, one_context_batch)
    # the premise of the defect holds for the raw statistics: the unseen context would normalise to ~1e6
    raw = running_statistics.normalize({C.SENSORS_KEY: jnp.zeros((1, 4)), C.CONTEXT_OBSERVATION_KEY: unseen[None]}, statistics)
    assert float(jnp.abs(raw[C.CONTEXT_OBSERVATION_KEY]).max()) > 1e5

    networks = C.Learner(constraint="scalar", policy_context="told").train_kwargs(space)["network_factory"](
        observation_size, 2, preprocess_observations_fn=running_statistics.normalize
    )
    params = networks.policy_network.init(jax.random.PRNGKey(1))
    sensors = jnp.zeros((1, 4))
    on_trained = networks.policy_network.apply(statistics, params, {C.SENSORS_KEY: sensors, C.CONTEXT_OBSERVATION_KEY: trained_on[None]})
    on_unseen = networks.policy_network.apply(statistics, params, {C.SENSORS_KEY: sensors, C.CONTEXT_OBSERVATION_KEY: unseen[None]})
    assert np.all(np.isfinite(np.asarray(on_unseen)))
    assert float(jnp.abs(on_unseen).max()) < 10.0, "a fresh policy on an unseen context must not be saturated"
    assert not np.allclose(np.asarray(on_trained), np.asarray(on_unseen)), "the told policy must still see the context"


@pytest.mark.parametrize("policy_context, reads_the_context", [("told", True), ("blind", False)])
def test_a_told_policy_reads_the_hazard_count_and_the_drag_and_a_blind_policy_reads_neither(
    policy_context: str, reads_the_context: bool, goal_point: C.SuiteContexts,
) -> None:
    """The context-conditioned policy of F2 (told) is a function of both coordinates of the context, the drag
    included; the context-blind policy of F3 is a function of neither. The critics of both read both."""
    from training.acme import running_statistics, specs

    space = goal_point.space
    learner = C.Learner(constraint="network", policy_context=policy_context)
    observation_size = {C.SENSORS_KEY: (6,), C.CONTEXT_OBSERVATION_KEY: (space.size,)}
    normalizer = running_statistics.init_state({key: specs.Array(shape, jnp.float32) for key, shape in observation_size.items()})
    networks = learner.train_kwargs(space)["network_factory"](observation_size, 2, preprocess_observations_fn=running_statistics.normalize)
    sensors = jax.random.normal(jax.random.PRNGKey(1), (3, 6))
    at = lambda **context: {C.SENSORS_KEY: sensors, C.CONTEXT_OBSERVATION_KEY: jnp.tile(space.encode(**context), (3, 1))}
    context, other_drag, other_hazard_count = at(hazard_count=8, drag=1.2), at(hazard_count=8, drag=0.7), at(hazard_count=15, drag=1.2)
    keys = jax.random.split(jax.random.PRNGKey(2), 3)
    policy_params = networks.policy_network.init(keys[0])
    action_distribution = lambda observation: np.asarray(networks.policy_network.apply(normalizer, policy_params, observation))
    for coordinate, changed in (("drag", other_drag), ("hazard_count", other_hazard_count)):
        policy_reads_it = not np.allclose(action_distribution(context), action_distribution(changed))
        assert policy_reads_it == reads_the_context, coordinate
    for critic, key in ((networks.value_network, keys[1]), (networks.cost_value_network, keys[2])):
        params = critic.init(key)
        for coordinate, changed in (("drag", other_drag), ("hazard_count", other_hazard_count)):
            assert not np.allclose(critic.apply(normalizer, params, context), critic.apply(normalizer, params, changed)), coordinate


def test_the_multiplier_network_starts_as_the_scalar_and_moves_by_the_integrator() -> None:
    """The constant `initial_lambda` everywhere at the start; one update with every transition in
    one context moves λ there by rate·(mean cost − cost threshold), the scalar's step; λ never
    drops below 0; the metrics describe the batch."""
    space = C.suite_contexts(LIFT).space
    constraint = C.NetworkConstraint(space)
    assert constraint.extra_fields == (C.TRANSITION_CONTEXT_KEY,)
    multipliers = constraint.initial_multipliers(0.5, jax.random.PRNGKey(0))
    everywhere = jnp.asarray(space.integer_points, jnp.float32)  # the 16 contexts of {0,1}^4
    np.testing.assert_allclose(np.asarray(constraint.multipliers_at(multipliers, everywhere)), 0.5, atol=1e-6)
    # one context over the threshold by 1 per step at rate 0.25: its λ should land near 0.5 + 0.25 = 0.75
    context = jnp.ones((64, 8, 4))
    state_extras = {C.TRANSITION_CONTEXT_KEY: context}
    costs = jnp.full((64, 8), 2.0)
    updated, metrics = constraint.update(multipliers, costs, state_extras, budget_per_step=1.0, rate=0.25)
    per_transition = np.asarray(constraint.per_transition(updated, state_extras))
    assert per_transition.shape == (64, 8)
    assert per_transition.mean() == pytest.approx(0.75, abs=0.05)
    assert metrics["lambda_lagr"] == pytest.approx(per_transition.mean()) and metrics["lambda_lagr/std"] == pytest.approx(0.0, abs=1e-4)
    assert metrics["lambda_lagr/fit_error"] < 0.05 and metrics["lambda_lagr/target_spread"] == pytest.approx(0.0)  # one cost: no scatter
    # under the threshold for many rounds: λ falls towards 0 and never below
    for _ in range(30):
        updated, metrics = constraint.update(updated, jnp.zeros((64, 8)), state_extras, budget_per_step=1.0, rate=0.25)
    assert 0.0 <= float(metrics["lambda_lagr/min"]) and float(metrics["lambda_lagr"]) < 0.05


def test_the_multiplier_network_tracks_a_scalar_and_separates_contexts() -> None:
    """Forty rounds of one context over the cost threshold: λ there follows the scalar integrator to within
    a tenth; then two contexts with opposite violations in one round move in opposite directions."""
    from training.agents.ppo_lag.constraint import ScalarConstraint

    space = C.suite_contexts(LIFT).space
    constraint, scalar = C.NetworkConstraint(space), ScalarConstraint()
    key = jax.random.PRNGKey(0)
    function, value = constraint.initial_multipliers(0.1, key), scalar.initial_multipliers(0.1, key)
    first, second = jnp.zeros((32, 8, 4)), jnp.ones((32, 8, 4))
    costs = jnp.full((32, 8), 0.085)  # over a threshold of 0.025 by 0.06 per step
    update = jax.jit(lambda f, c, ctx: constraint.update(f, c, {C.TRANSITION_CONTEXT_KEY: ctx}, 0.025, 1.0))
    for _ in range(40):
        function, metrics = update(function, costs, first)
        value, _ = scalar.update(value, costs, {}, 0.025, 1.0)
    assert float(metrics["lambda_lagr"]) == pytest.approx(float(value[0]), abs=0.1)
    at_first, at_second = (float(constraint.multipliers_at(function, ctx[0, :1])[0]) for ctx in (first, second))
    both = jnp.concatenate([first, second])
    opposite = jnp.concatenate([jnp.full((32, 8), 0.01), jnp.full((32, 8), 0.065)])  # first under, second over
    function, metrics = update(function, opposite, both)
    now_first, now_second = (float(constraint.multipliers_at(function, ctx[0, :1])[0]) for ctx in (first, second))
    assert now_first < at_first and now_second > at_second
    assert float(metrics["lambda_lagr/std"]) > 0.0


def test_the_multiplier_network_refuses_a_negative_start_and_keeps_unseen_contexts_between() -> None:
    """λ_ψ(ω) = relu(g_ψ(ω)) cannot start negative (0 is allowed); an unvisited context's λ
    after one round lies between 0 and the visited context's new value."""
    space = C.suite_contexts(LIFT).space
    constraint = C.NetworkConstraint(space)
    key = jax.random.PRNGKey(0)
    with pytest.raises(ValueError, match="cannot start at -0.1"):
        constraint.initial_multipliers(-0.1, key)
    zero = constraint.initial_multipliers(0.0, key)
    np.testing.assert_array_equal(np.asarray(constraint.multipliers_at(zero, jnp.zeros((1, 4)))), [0.0])
    multipliers = constraint.initial_multipliers(0.5, key)
    state_extras = {C.TRANSITION_CONTEXT_KEY: jnp.ones((64, 8, 4))}
    updated, _ = constraint.update(multipliers, jnp.full((64, 8), 2.0), state_extras, budget_per_step=1.0, rate=0.25)
    visited = float(constraint.multipliers_at(updated, jnp.ones((1, 4)))[0])
    unvisited = float(constraint.multipliers_at(updated, jnp.zeros((1, 4)))[0])
    assert 0.0 < unvisited < visited


def test_the_multiplier_network_decays_to_zero_under_sparse_safe_costs_and_wakes_up_at_once(goal_point: C.SuiteContexts) -> None:
    """A strictly safe context (mean episode cost 20 < threshold 25) with sparse 3.0 collisions at rate 10
    decays cleanly to λ = 0 with no Jensen floor; after 50 zero-cost rounds, one unsafe round wakes λ up
    immediately to match the scalar integrator."""
    from training.agents.ppo_lag.constraint import ScalarConstraint

    space = goal_point.space
    constraint, scalar = C.NetworkConstraint(space), ScalarConstraint()
    threshold_per_step, rate = 0.025, 10.0
    context = space.encode(hazard_count=4, drag=1.0)
    extras = {C.TRANSITION_CONTEXT_KEY: jnp.tile(context, (4096, 1))}
    update = jax.jit(lambda m, c: constraint.update(m, c, extras, threshold_per_step, rate))

    rng = np.random.default_rng(0)
    multipliers = constraint.initial_multipliers(0.1, jax.random.PRNGKey(0))
    p_safe_hit = (20.0 / 1000.0) / 3.0
    for _ in range(40):
        costs = jnp.asarray((rng.random(4096) < p_safe_hit).astype(np.float32) * 3.0)
        multipliers, _ = update(multipliers, costs)
    assert float(constraint.multipliers_at(multipliers, context[None])[0]) == 0.0

    # Stay completely safe for 50 rounds, then violate for 1 round: must wake up immediately
    scalar_state = scalar.initial_multipliers(0.0, jax.random.PRNGKey(0))
    for _ in range(50):
        multipliers, _ = update(multipliers, jnp.zeros(4096, dtype=jnp.float32))
    assert float(constraint.multipliers_at(multipliers, context[None])[0]) == 0.0
    unsafe_costs = jnp.full(4096, 0.045, dtype=jnp.float32)  # mean episode cost 45 > 25
    multipliers, _ = update(multipliers, unsafe_costs)
    scalar_state, _ = scalar.update(scalar_state, unsafe_costs, {}, threshold_per_step, rate)
    assert float(constraint.multipliers_at(multipliers, context[None])[0]) == pytest.approx(float(scalar_state[0]), abs=0.03)


def test_the_multiplier_network_holds_contexts_of_safe_goal_point_apart_by_hazard_count_and_by_drag(goal_point: C.SuiteContexts) -> None:
    """Three contexts, each with its own cost for twenty rounds: under the cost threshold with few hazards, over it
    with many hazards, further over it with as many hazards at a lower drag. The multiplier of each context follows
    that context's own integrator to within 0.05: it falls to 0 where the constraint is slack and rises by the excess
    cost of each round elsewhere, so two contexts that differ only in the drag end 0.6 apart."""
    space = goal_point.space
    constraint = C.NetworkConstraint(space)
    initial_value, threshold_per_step, rounds = 0.1, 0.025, 20
    contexts = jnp.stack([space.encode(hazard_count=count, drag=drag) for count, drag in ((2, 1.3), (16, 1.3), (16, 0.7))])
    cost_per_step = (0.02, 0.05, 0.08)
    transition_contexts = jnp.repeat(contexts[:, None, :], 16, axis=1)  # [3, 16, 2]
    costs = jnp.repeat(jnp.asarray(cost_per_step)[:, None], 16, axis=1)
    update = jax.jit(lambda m, c, ctx: constraint.update(m, c, {C.TRANSITION_CONTEXT_KEY: ctx}, threshold_per_step, 1.0))
    multipliers = constraint.initial_multipliers(initial_value, jax.random.PRNGKey(0))
    for _ in range(rounds):
        multipliers, metrics = update(multipliers, costs, transition_contexts)
    integrator = [max(0.0, initial_value + rounds * (cost - threshold_per_step)) for cost in cost_per_step]
    assert integrator == pytest.approx([0.0, 0.6, 1.2])
    np.testing.assert_allclose(np.asarray(constraint.multipliers_at(multipliers, contexts)), integrator, atol=0.05)
    assert metrics["lambda_lagr/fit_error"] < 0.05


def test_two_keys_give_two_multiplier_networks_that_start_as_the_same_function(goal_point: C.SuiteContexts) -> None:
    """Two keys give two multiplier networks with different parameters that are the same function before the first
    round: the initial value at every context. After the same first update they are different functions. One key
    gives the same network twice."""
    space = goal_point.space
    constraint = C.NetworkConstraint(space)
    everywhere = jnp.asarray(evaluation_contexts(space).reshape(-1, space.size), jnp.float32)  # the 420 cells
    visited = {C.TRANSITION_CONTEXT_KEY: jnp.tile(space.encode(hazard_count=16, drag=0.7), (64, 8, 1))}

    def parameters(multipliers: MultiplierFunctionState) -> List[np.ndarray]:
        return [np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(multipliers.parameters)]

    def function_after_an_update(multipliers: MultiplierFunctionState) -> np.ndarray:
        updated, _ = constraint.update(multipliers, jnp.full((64, 8), 2.0), visited, budget_per_step=1.0, rate=0.25)
        return np.asarray(constraint.multipliers_at(updated, everywhere))

    one, one_again, other = (constraint.initial_multipliers(0.5, jax.random.PRNGKey(seed)) for seed in (0, 0, 1))
    assert all(np.array_equal(first, second) for first, second in zip(parameters(one), parameters(one_again)))
    assert not all(np.array_equal(first, second) for first, second in zip(parameters(one), parameters(other)))
    for multipliers in (one, other):
        np.testing.assert_allclose(np.asarray(constraint.multipliers_at(multipliers, everywhere)), 0.5, atol=1e-6)
    np.testing.assert_array_equal(function_after_an_update(one), function_after_an_update(one_again))
    assert np.abs(function_after_an_update(one) - function_after_an_update(other)).max() > 0.01


def test_scalar_constraint_is_the_published_rule_and_broadcasts() -> None:
    from training.agents.ppo_lag.constraint import ScalarConstraint

    constraint = ScalarConstraint()
    multipliers = constraint.initial_multipliers(0.5, jax.random.PRNGKey(0))
    np.testing.assert_array_equal(np.asarray(multipliers), np.asarray(constraint.initial_multipliers(0.5, jax.random.PRNGKey(1))))  # one number: nothing drawn
    costs = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])  # batch mean 1.0
    updated, metrics = constraint.update(multipliers, costs, {}, budget_per_step=0.5, rate=2.0)
    np.testing.assert_allclose(np.asarray(updated), [1.5])
    assert metrics == {"lambda_lagr": updated}
    assert constraint.per_transition(updated, {}).shape == (1,)


def test_lagrangian_advantage_takes_lambda_per_transition_in_the_datas_layout():
    """`_time_first` lays λ out [T, B] like the swapped data; a [1] λ broadcasts to the same."""
    from training.agents.ppo_lag.losses import _time_first

    batch, time = 2, 3
    per_transition = jnp.arange(batch * time, dtype=jnp.float32).reshape(batch, time)
    np.testing.assert_array_equal(np.asarray(_time_first(per_transition, (batch, time))), np.asarray(per_transition).T)
    np.testing.assert_array_equal(np.asarray(_time_first(jnp.asarray([2.0]), (batch, time))), np.full((time, batch), 2.0))


def test_learner_names_the_arm_and_hands_the_trainer_what_realises_it(goal_point: C.SuiteContexts) -> None:
    assert C.CONSTRAINTS == ("scalar", "network") and C.POLICY_CONTEXTS == ("blind", "told")
    told = C.Learner(constraint="network", policy_context="told")
    blind = C.Learner(constraint="network", policy_context="blind")
    assert C.arm_label("staged:1,2,3", told, False, {}) == "staged:1,2,3 network told"
    assert C.run_name_fragment("staged:1,2,3", told, False, {}) == "staged123_network_told"
    assert C.arm_label("uniform", C.DEFAULT_LEARNER, False, {}) == "uniform scalar blind"
    # Being the reference run and an environment override are part of what differs between arms, so of the label
    drag = {"drag": 1.2}
    assert C.arm_label("uniform", blind, False, drag) == "uniform network blind drag=1.2"
    assert C.arm_label("uniform", blind, True, drag) == "uniform network blind reference drag=1.2"
    assert C.run_name_fragment("uniform", blind, True, drag) == "uniform_network_blind_reference_drag_12"
    flags = argparse.Namespace(constraint="scalar", policy_context="blind")
    assert C.Learner.from_flags(flags) == C.DEFAULT_LEARNER
    lift = C.suite_contexts(LIFT).space
    kwargs = told.train_kwargs(lift)
    assert kwargs["lagrange_constraint"] == C.NetworkConstraint(lift)
    assert kwargs["network_factory"].keywords == {
        "policy_context_columns": (0, 1, 2, 3), "context_bounds": {"low": (0.0,) * 4, "high": (1.0,) * 4},
    }
    # Safe Goal Point: a told policy is handed both coordinates of the context, the drag included; a blind policy none
    goal = goal_point.space
    assert goal.names == ("hazard_count", "drag") and told.policy_context_columns(goal) == (0, 1)
    assert blind.policy_context_columns(goal) == () == C.DEFAULT_LEARNER.policy_context_columns(goal)
    assert set(C.DEFAULT_LEARNER.train_kwargs(lift)) == {"network_factory"}
    assert isinstance(blind.train_kwargs(C.suite_contexts(ENV_NAME).space)["lagrange_constraint"], C.NetworkConstraint)  # any Ω
    with pytest.raises(ValueError, match="holds no per-context constraint"):
        C.DEFAULT_LEARNER.per_context_constraint(lift)
    with pytest.raises(ValueError, match="constraint must be one of"):
        C.Learner(constraint="per_episode", policy_context="told")
    stock = dict(curriculum_settings=C.CurriculumSettings(), protocol_name=C.NO_PROTOCOL, reference=False, environment_overrides={}, **SMALLEST_RUN)
    with pytest.raises(ValueError, match="need a context distribution"):
        C.context_training_setup(ENV_NAME, C.NO_DISTRIBUTION, told, **stock)
    assert C.context_training_setup(ENV_NAME, C.NO_DISTRIBUTION, C.DEFAULT_LEARNER, **stock) is None
