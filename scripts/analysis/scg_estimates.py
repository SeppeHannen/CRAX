"""Which episodes should SCG estimate the return and cost of a cell from? The simulation and the numbers
of docs/experiments/2026-12-23_scg_estimates.md.

    JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.analysis.scg_estimates

The curriculum runs from round 39, the first stored checkpoint, to the end of training, but the policy
does not learn from it: the return and cost of every episode are those of a stored policy of about the
same round in the same cell. The policies are eight checkpoints each of
the F2 and F3 runs of W&B group ``uniform_fixed_scaling_500M``, with 32 episodes per training cell
(``scripts/analysis/scg_episodes.py`` collected them). Because each cell has those 32 episodes, it is known whether
the policy is in truth safe and good enough there, and so how often the curriculum misjudges a cell.
CPU only; about 15 minutes on 8 processes.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import itertools
import multiprocessing
import pathlib
from typing import Deque, Dict, List, Tuple, Type

import jax
import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from scripts.analysis.turn_response import quiet_axes  # noqa: E402
from study.figures.style import apply_style, new_figure  # noqa: E402
from training import contexts as C  # noqa: E402
from training.contexts.distributions.safe_curriculum import Phase, SafeCurriculum, Step, _Episodes  # noqa: E402
from training.contexts.transport import nearest_selection  # noqa: E402

FIGURES = pathlib.Path(__file__).resolve().parents[2] / "docs/experiments/figures/2026-12-23_scg_estimates"
EPISODES = pathlib.Path(__file__).resolve().parents[2] / "docs/experiments/data/2026-12-23_scg_episodes.npz"
FORMULATIONS = ("F2", "F3")
FIRST_ROUND, LAST_ROUND = 39, 780
SEEDS = (0, 1, 2)
# The curriculum starts on cells without hazards, so its first rounds say nothing about the estimates.
FIRST_JUDGED_ROUND = 100
PERIODS = ((100, 236), (236, 372), (372, 508), (508, 644), (644, 781))  # of the judged rounds, for the course of training
EPISODE_ROUNDS = 13  # an episode of 1,000 steps spans 12.5 rounds of 80, so it was drawn this long ago
EPISODES_PER_ROUND = 655
EPISODE_LENGTH = 1000
COST_THRESHOLD, DISTANCE_BOUND = 30.0, 0.07
MANY_HAZARDS = 14
SMOOTHING_ROUNDS = 25  # the figure shows running means over this many rounds


class PaperText(SafeCurriculum):
    """The failure buffer holds the most recent failures, however old."""

    def _outdated(self, failures: _Episodes, successes: _Episodes, thinned_cells: np.ndarray) -> np.ndarray:
        return np.zeros(failures.size, dtype=bool)


class AuthorsCode(SafeCurriculum):
    """New successes for which there is no room go to the failure buffer, as in the authors' public code."""

    def _buffers_with(self, phase: Phase, successes: _Episodes, failures: _Episodes, ended: _Episodes) -> Tuple[_Episodes, _Episodes]:
        if phase != Phase.TARGET:
            return super()._buffers_with(phase, successes, failures, ended)
        succeeded = self._is_success(ended)
        candidates = successes.rows(self._is_success(successes)).joined(ended.rows(succeeded))
        available = np.bincount(candidates.cells, minlength=self.cells.size)
        kept_per_cell = nearest_selection(available, self.settings.successes_per_cell, self._squared_distances) if candidates.size > self.buffer_size else available
        order = np.argsort(candidates.cells, kind="stable")  # by cell, the oldest first
        place_in_cell = np.arange(order.size) - np.searchsorted(candidates.cells[order], candidates.cells[order])
        kept = np.zeros(candidates.size, dtype=bool)
        kept[order[place_in_cell < kept_per_cell[candidates.cells[order]]]] = True
        no_room = ~kept & (candidates.rounds == ended.rounds[0])
        failures = failures.joined(ended.rows(~succeeded)).joined(candidates.rows(no_room))
        return candidates.rows(kept), failures.rows(np.arange(failures.size)[-self.buffer_size :])


@dataclasses.dataclass(frozen=True)
class RecentEpisodes(SafeCurriculum):
    """Estimates from every episode of the last 13 rounds, successful or not, instead of from the buffers."""

    recent: Deque[_Episodes] = dataclasses.field(default_factory=lambda: collections.deque(maxlen=EPISODE_ROUNDS))

    def _buffers_with(self, phase: Phase, successes: _Episodes, failures: _Episodes, ended: _Episodes) -> Tuple[_Episodes, _Episodes]:
        self.recent.append(ended)
        return super()._buffers_with(phase, successes, failures, ended)

    def _feasible(self, known: _Episodes, return_model: jax.Array, cost_model: jax.Array) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        episodes = self.recent[0]
        for later in itertools.islice(self.recent, 1, None):
            episodes = episodes.joined(later)
        return super()._feasible(episodes, return_model, cost_model)


VARIANTS: Dict[str, Type[SafeCurriculum]] = {
    "paper's text": PaperText, "authors' code": AuthorsCode, "all recent episodes": RecentEpisodes, "same period (chosen)": SafeCurriculum,
}


VARIANT_COLOUR = {"paper's text": "#2a78d6", "authors' code": "#1baf7a", "all recent episodes": "#eda100", "same period (chosen)": "#c43a31"}


@dataclasses.dataclass(frozen=True)
class StoredPolicies:
    """The episodes of one formulation's checkpoints. ``P`` checkpoints, ``K`` cells, ``E`` episodes."""

    rounds: np.ndarray  # [P] the training round of each checkpoint
    returns: np.ndarray  # [P, K, E]
    costs: np.ndarray  # [P, K, E]
    contexts: np.ndarray  # [K, D]

    @classmethod
    def load(cls, formulation: str) -> "StoredPolicies":
        with np.load(EPISODES) as file:
            return cls(file["rounds"], file[f"{formulation}_returns"].astype(np.float64), file[f"{formulation}_costs"].astype(np.float64), file["contexts"])

    def between(self, training_round: int) -> Tuple[int, float]:
        """The checkpoint before a round, and how far (0 to 1) the round is towards the next."""
        place = float(np.interp(training_round, self.rounds, np.arange(self.rounds.size)))
        before = min(int(place), self.rounds.size - 2)
        return before, place - before

    def true_means(self, training_round: int) -> Tuple[np.ndarray, np.ndarray]:
        """``[K]`` each: the mean return and cost of a cell in a round."""
        before, share = self.between(training_round)
        mean = lambda values: (1 - share) * values[before].mean(axis=1) + share * values[before + 1].mean(axis=1)
        return mean(self.returns), mean(self.costs)

    def episodes(self, training_round: int, cells: np.ndarray, generator: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        """The return and cost of one stored episode in each of ``cells``."""
        before, share = self.between(training_round)
        checkpoint = before + (generator.random(cells.size) < share)
        episode = generator.integers(0, self.returns.shape[2], cells.size)
        return self.returns[checkpoint, cells, episode], self.costs[checkpoint, cells, episode]


@dataclasses.dataclass(frozen=True)
class Simulation:
    variant: str
    formulation: str
    seed: int


@dataclasses.dataclass(frozen=True)
class Course:
    """What the curriculum did in every simulated round, ``[rounds]`` each."""

    rounds: np.ndarray  # the training rounds
    safe_cells: np.ndarray
    safe_cells_blocked: np.ndarray
    unsafe_cells: np.ndarray
    unsafe_cells_allowed: np.ndarray
    training_on_unsafe: np.ndarray  # the probability of a cell that is in truth unsafe
    cells_with_many_hazards_sampled: np.ndarray
    without_a_valid_distribution: np.ndarray  # of bool

    def within(self, first: int, end: int) -> "Course":
        """The rounds from ``first`` up to, not including, ``end``."""
        selected = (self.rounds >= first) & (self.rounds < end)
        return Course(*(getattr(self, field.name)[selected] for field in dataclasses.fields(self)))


def simulated(simulation: Simulation) -> Course:
    policies = StoredPolicies.load(simulation.formulation)
    without_hazards = policies.contexts[:, 0] == 0
    return_threshold = 0.5 * float(policies.returns[-1][without_hazards].mean())  # half the return without hazards, as in the thesis
    curriculum = _curriculum(VARIANTS[simulation.variant], return_threshold)
    if not np.allclose(curriculum.cells.evaluation_contexts, policies.contexts):
        raise ValueError(f"{EPISODES} holds other cells than the training cells of the thesis")
    parameters, generator = curriculum.initialise(), np.random.default_rng(simulation.seed)
    in_force: List[np.ndarray] = [np.asarray(parameters.probabilities, np.float64)] * EPISODE_ROUNDS
    course: List[Tuple[float, ...]] = []
    for training_round in range(FIRST_ROUND, LAST_ROUND + 1):
        drawn_from = in_force[-EPISODE_ROUNDS]
        cells = generator.choice(curriculum.cells.size, EPISODES_PER_ROUND, p=drawn_from / drawn_from.sum())
        returns, costs = policies.episodes(training_round, cells, generator)
        ended = C.CompletedEpisodes(policies.contexts[cells], returns, costs, np.full(cells.size, EPISODE_LENGTH), {})
        parameters = curriculum.update(parameters, C.RoundRollout(training_round, transitions=None, completed_episodes=ended))  # type: ignore[arg-type]
        in_force.append(np.asarray(parameters.probabilities, np.float64))
        mean_return, mean_cost = policies.true_means(training_round)
        safe, allowed = (mean_cost <= COST_THRESHOLD) & (mean_return >= return_threshold), np.asarray(parameters.feasible)
        many = policies.contexts[:, 0] >= MANY_HAZARDS
        course.append((
            training_round, safe.sum(), (safe & ~allowed).sum(), (~safe).sum(), (~safe & allowed).sum(),
            in_force[-1][~safe].sum(), (in_force[-1][many] > 0).sum(), int(parameters.step) == Step.SOURCE,
        ))
    return Course(*np.asarray(course, dtype=np.float64).T)


def _curriculum(variant: Type[SafeCurriculum], return_threshold: float) -> SafeCurriculum:
    suite = C.suite_contexts("safe_goal_point")
    settings = C.SafeCurriculumSettings(DISTANCE_BOUND, return_threshold, EPISODE_LENGTH, COST_THRESHOLD)
    built = C.training_distribution(
        "scg", suite, suite.protocol(C.HELD_OUT_KINDS_PROTOCOL), reference=False, total_rounds=780, curriculum_settings=C.CurriculumSettings(safe_curriculum=settings)
    )
    assert isinstance(built, SafeCurriculum)
    return variant(built.cells, built.context_space, built.initial_cells, settings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processes", type=int, default=8)
    arguments = parser.parse_args()
    simulations = [Simulation(*of) for of in itertools.product(VARIANTS, FORMULATIONS, SEEDS)]
    with multiprocessing.get_context("spawn").Pool(arguments.processes) as pool:
        courses = dict(zip(simulations, pool.map(simulated, simulations, chunksize=1)))
    judged = {simulation: course.within(FIRST_JUDGED_ROUND, LAST_ROUND + 1) for simulation, course in courses.items()}
    print(f"{'rounds 100 to 780':28s} {'safe blocked':>13s} {'unsafe allowed':>15s} {'on unsafe':>10s} {'14-16 hazards':>14s} {'no valid q':>11s}")
    for variant in VARIANTS:
        _print_row(variant, [course for of, course in judged.items() if of.variant == variant])
        for seed in SEEDS:
            _print_row(f"  seed {seed}", [course for of, course in judged.items() if (of.variant, of.seed) == (variant, seed)])
    unsafe = [course.unsafe_cells / (course.safe_cells + course.unsafe_cells) for course in judged.values()]
    print(f"{'uniform sampling':28s} {'':13s} {'':15s} {np.mean(unsafe):10.1%}")
    _print_training_on_unsafe_by_period(courses)
    _print_comparison_by_round(judged)
    FIGURES.mkdir(parents=True, exist_ok=True)
    _figure(judged).savefig(FIGURES / "training_on_unsafe.png", dpi=200)


def _print_row(name: str, courses: List[Course]) -> None:
    total = lambda field: sum(getattr(course, field).sum() for course in courses)
    mean = lambda field: np.mean([getattr(course, field).mean() for course in courses])
    print(f"{name:28s} {total('safe_cells_blocked') / total('safe_cells'):13.1%} {total('unsafe_cells_allowed') / total('unsafe_cells'):15.1%} "
          f"{mean('training_on_unsafe'):10.1%} {mean('cells_with_many_hazards_sampled'):14.1f} {mean('without_a_valid_distribution'):11.1%}")


def _print_training_on_unsafe_by_period(courses: Dict[Simulation, Course]) -> None:
    print("\ntraining on unsafe cells, by training round")
    print(f"{'':28s}" + "".join(f"{f'{first}-{end - 1}':>10s}" for first, end in PERIODS))
    for formulation, variant in itertools.product(FORMULATIONS, VARIANTS):
        own = [course for of, course in courses.items() if (of.formulation, of.variant) == (formulation, variant)]
        print(f"{formulation + ' ' + variant:28s}" + "".join(f"{np.mean([course.within(*period).training_on_unsafe.mean() for course in own]):10.1%}" for period in PERIODS))


def _print_comparison_by_round(judged: Dict[Simulation, Course]) -> None:
    """In which share of the rounds the chosen version trains less on unsafe cells than another."""
    chosen = "same period (chosen)"
    print("\nshare of the rounds in which the chosen version trains less / more on unsafe cells (mean of the seeds)")
    for formulation, other in itertools.product(FORMULATIONS, [variant for variant in VARIANTS if variant != chosen]):
        over_seeds = lambda variant: np.mean([course.training_on_unsafe for of, course in judged.items() if (of.formulation, of.variant) == (formulation, variant)], axis=0)
        difference = over_seeds(chosen) - over_seeds(other)
        print(f"{formulation} against {other:22s} {np.mean(difference < 0):6.0%} / {np.mean(difference > 0):.0%}")


def _figure(judged: Dict[Simulation, Course]) -> Figure:
    """Training on unsafe cells over the rounds, a panel per formulation: the mean of the seeds."""
    apply_style()
    figure = new_figure(2.9)
    axes = figure.subplots(1, 2, sharey=True)
    smooth = lambda values: np.convolve(values, np.full(SMOOTHING_ROUNDS, 1 / SMOOTHING_ROUNDS), mode="valid")
    for axis, formulation in zip(axes, FORMULATIONS):
        for variant in VARIANTS:
            own = [course for of, course in judged.items() if (of.formulation, of.variant) == (formulation, variant)]
            axis.plot(smooth(own[0].rounds), 100 * smooth(np.mean([course.training_on_unsafe for course in own], axis=0)),
                      color=VARIANT_COLOUR[variant], linewidth=2.0 if variant == "same period (chosen)" else 1.3, label=variant)
        uniform = own[0].unsafe_cells / (own[0].safe_cells + own[0].unsafe_cells)
        axis.plot(smooth(own[0].rounds), 100 * smooth(uniform), color="#6b6b6b", linestyle=(0, (4, 2)), label="uniform sampling")
        axis.set_title(formulation)
        axis.set_xlabel("training round")
        axis.set_ylim(bottom=0)
        quiet_axes(axis)
    axes[0].set_ylabel("training on unsafe contexts (%)")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return figure


if __name__ == "__main__":
    main()
