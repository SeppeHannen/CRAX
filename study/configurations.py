"""The eight training configurations T1 to T8 (Chapter 5, "Experimental design"): a formulation, a training distribution
and the cells trained on."""
from __future__ import annotations

import dataclasses
import enum

RUNS = 12  # every training configuration has one run for each of 12 seeds


class Formulation(enum.Enum):
    """F2 is the context-conditioned policy, F3 the context-blind policy; both under the per-context constraint."""
    F2 = "F2"
    F3 = "F3"


class TrainingDistribution(enum.Enum):
    """The distribution from which a run draws the context of an episode."""
    UNIFORM = "Uniform"
    PLR = "PLR"
    SCG = "SCG"


FORMULATIONS = tuple(Formulation)
TRAINING_DISTRIBUTIONS = tuple(TrainingDistribution)
CURRICULA = (TrainingDistribution.PLR, TrainingDistribution.SCG)


@dataclasses.dataclass(frozen=True)
class TrainingConfiguration:
    """One of the eight training configurations. A configuration that trains on all 420 cells is a reference policy."""
    formulation: Formulation
    training_distribution: TrainingDistribution
    trains_on_all_cells: bool

    def __post_init__(self) -> None:
        if self.trains_on_all_cells and self.training_distribution is not TrainingDistribution.UNIFORM:
            raise ValueError(f"A reference policy is trained under Uniform sampling, not under {self.training_distribution.value}.")

    @property
    def code(self) -> str:
        """The code of the configuration in the thesis, "T1" to "T8"."""
        return f"T{TRAINING_CONFIGURATIONS.index(self) + 1}"


def configuration_of(formulation: Formulation, training_distribution: TrainingDistribution) -> TrainingConfiguration:
    """The configuration, one of T1 to T6, that trains a formulation under a training distribution on the training contexts."""
    return TrainingConfiguration(formulation, training_distribution, trains_on_all_cells=False)


def reference_policy(formulation: Formulation) -> TrainingConfiguration:
    """The reference policy of a formulation (T7 or T8): Uniform sampling over all 420 cells, so that no context is held out."""
    return TrainingConfiguration(formulation, TrainingDistribution.UNIFORM, trains_on_all_cells=True)


# T1 to T8 in the order of their codes: the training distributions, each with F2 and F3, then the two reference policies.
TRAINING_CONFIGURATIONS: tuple[TrainingConfiguration, ...] = (
    *(configuration_of(formulation, distribution) for distribution in TRAINING_DISTRIBUTIONS for formulation in FORMULATIONS),
    *(reference_policy(formulation) for formulation in FORMULATIONS),
)
# T1 to T6, by formulation and then by training distribution (F2 Uniform, F2 PLR, F2 SCG, F3 Uniform, F3 PLR, F3 SCG).
# This is the order in which figures and tables show them; it is not the order of their codes.
CONFIGURATIONS_ON_TRAINING_CONTEXTS: tuple[TrainingConfiguration, ...] = tuple(
    configuration_of(formulation, distribution) for formulation in FORMULATIONS for distribution in TRAINING_DISTRIBUTIONS)
