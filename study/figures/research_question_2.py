"""The figures of RQ2: the three training distributions during training and for the final policy (SQ2.1 to SQ2.3), and
the multiplier variation (SQ2.4)."""
from __future__ import annotations

from typing import Callable

import numpy as np
from matplotlib.figure import Figure

from study.configurations import (CONFIGURATIONS_ON_TRAINING_CONTEXTS, CURRICULA, FORMULATIONS, TRAINING_DISTRIBUTIONS, Formulation, TrainingConfiguration,
                                  TrainingDistribution, configuration_of)
from study.data import Study
from study.figures.style import (DISTRIBUTION_COLOUR, DISTRIBUTION_LINE, FORMULATION_MARKER, FORMULATION_OFFSET, INK, TEXT_WIDTH, distribution_handles,
                                 draw_measure_panels, formulation_handles, interval, new_figure)
from study.quantities import curve_excess, curve_return, excess_after_warm_up, final_measures
from study.statistics import Estimate, estimate, estimate_of_ratio

# The two panels of a figure of training curves: the label of the value axis and the quantity [run, checkpoint].
CurveMeasure = Callable[[Study, TrainingConfiguration], np.ndarray]
CURVE_MEASURES: tuple[tuple[str, CurveMeasure], ...] = (("return (goals)", curve_return), ("excess violation", curve_excess))


def curve_estimates(values: np.ndarray) -> list[Estimate]:
    """One estimate per checkpoint of a [run, checkpoint] array."""
    return [estimate(values[:, checkpoint]) for checkpoint in range(values.shape[1])]


def curve_limits(study: Study) -> list[float]:
    """The upper y-limit of each curve measure, common to F2 and F3."""
    return [1.08 * max(estimates.high
                       for configuration in CONFIGURATIONS_ON_TRAINING_CONTEXTS for estimates in curve_estimates(measure(study, configuration)))
            for _, measure in CURVE_MEASURES]


def draw_training_curves(study: Study, formulation: Formulation) -> Figure:
    """Return and excess violation on the training contexts during training, one line per training distribution."""
    figure = new_figure(2.5)
    axes = figure.subplots(1, 2, sharex=True)
    for axis, (label, measure), upper in zip(axes, CURVE_MEASURES, curve_limits(study)):
        for distribution in TRAINING_DISTRIBUTIONS:
            estimates = curve_estimates(measure(study, configuration_of(formulation, distribution)))
            colour = DISTRIBUTION_COLOUR[distribution]
            axis.fill_between(study.curve_steps, [value.low for value in estimates], [value.high for value in estimates],
                              color=colour, alpha=0.18, linewidth=0.0)
            axis.plot(study.curve_steps, [value.value for value in estimates], color=colour, linestyle=DISTRIBUTION_LINE[distribution],
                      marker=FORMULATION_MARKER[formulation], markersize=2.8, markerfacecolor=colour if formulation is Formulation.F2 else "white",
                      markeredgewidth=0.7)
        axis.set_xlim(0.0, 530.0)
        axis.set_xticks([0, 250, 500])
        axis.set_ylim(0.0, upper)
        axis.grid(axis="y")
        axis.set_title(f"{formulation.value}: {label}")
        axis.set_xlabel("time steps (millions)")
        axis.set_ylabel(label)
    figure.legend(handles=distribution_handles(TRAINING_DISTRIBUTIONS), loc="outside upper center", ncols=3, handlelength=2.2, columnspacing=1.4)
    return figure


def draw_rq2_training_f2(study: Study) -> Figure:
    """Figure (SQ2.1): training curves of F2."""
    return draw_training_curves(study, Formulation.F2)


def draw_rq2_training_f3(study: Study) -> Figure:
    """Figure (SQ2.2): training curves of F3."""
    return draw_training_curves(study, Formulation.F3)


def draw_rq2_measures(study: Study) -> Figure:
    """Figure (SQ2.1 to SQ2.3): the four measures of the final policy on the training contexts for each training
    distribution, F2 and F3 side by side (the levels of tables sq2_1 and sq2_2)."""
    points = [(position + FORMULATION_OFFSET[formulation], formulation, final_measures(study, configuration_of(formulation, distribution)))
              for position, distribution in enumerate(TRAINING_DISTRIBUTIONS) for formulation in FORMULATIONS]
    figure = draw_measure_panels(points, tuple(distribution.value for distribution in TRAINING_DISTRIBUTIONS), 2.3)
    figure.legend(handles=formulation_handles(), loc="outside upper center", ncols=2, handlelength=1.0, columnspacing=1.6)
    return figure


def draw_rq2_multipliers(study: Study) -> Figure:
    """Figure (SQ2.4): multiplier variation relative to Uniform sampling, and its relation to the excess violation during training."""
    figure = new_figure(3.0, 0.85 * TEXT_WIDTH)
    ratio, scatter = figure.subplots(1, 2, width_ratios=[0.8, 1.0])
    ratio.axhline(1.0, color=INK, linewidth=0.6)
    position, tick_positions, tick_labels = 0.0, [], []
    for formulation in FORMULATIONS:
        for distribution in CURRICULA:
            value = estimate_of_ratio(study.multiplier_variation[configuration_of(formulation, distribution)],
                                      study.multiplier_variation[configuration_of(formulation, TrainingDistribution.UNIFORM)])
            interval(ratio, value, position, DISTRIBUTION_COLOUR[distribution], FORMULATION_MARKER[formulation], filled=formulation is Formulation.F2)
            tick_positions.append(position)
            tick_labels.append(f"{formulation.value}\n{distribution.value}")
            position += 1.0
        position += 0.5
    ratio.set_xticks(tick_positions, tick_labels)
    ratio.set_xlim(-0.6, position - 0.9)
    ratio.margins(y=0.2)
    ratio.set_ylabel("S(λ) relative to Uniform")
    ratio.grid(axis="y")
    for configuration in CONFIGURATIONS_ON_TRAINING_CONTEXTS:
        colour = DISTRIBUTION_COLOUR[configuration.training_distribution]
        scatter.plot(study.multiplier_variation[configuration], excess_after_warm_up(study, configuration), linestyle="none",
                     marker=FORMULATION_MARKER[configuration.formulation], markersize=3.8,
                     markerfacecolor=colour if configuration.formulation is Formulation.F2 else "white", markeredgecolor=colour, markeredgewidth=0.8)
    scatter.set_xlabel("multiplier variation S(λ)")
    scatter.set_ylabel("excess violation during training")
    scatter.set_xlim(0.0, scatter.get_xlim()[1] * 1.05)
    scatter.set_ylim(0.0, scatter.get_ylim()[1] * 1.05)
    scatter.grid(True)
    handles = formulation_handles() + distribution_handles(TRAINING_DISTRIBUTIONS)
    figure.legend(handles=handles, loc="outside upper center", ncols=5, handlelength=2.0, columnspacing=1.4)
    return figure
