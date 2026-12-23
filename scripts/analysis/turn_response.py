"""The turn response of Safe Goal Point's robot: the figures and the numbers of
docs/experiments/2026-12-21_turn_actuator.md.

    .venv/bin/python -m scripts.analysis.turn_response

Measured in plain MuJoCo on the model the environment builds, in an arena without hazards, with
the environment's four physics steps per action. Three turn actuators are compared: the
benchmark's velocity servo at the environment's time step, the same servo at the time step of the
robot's model file, and the torque proportional to the command that the environment has since
2026-12-21. No policy and no GPU is involved.
"""
from __future__ import annotations

import copy
import dataclasses
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from crax import envs  # noqa: E402
from study.figures.style import apply_style, new_figure  # noqa: E402

FIGURES = pathlib.Path(__file__).resolve().parents[2] / "docs/experiments/figures/2026-12-21_turn_actuator"
TURN_ACTUATOR_NAME = "z"
MODEL_FILE_TIME_STEP = 0.002  # seconds: the time step in crax/envs/assets/safe/point.xml
PARKING = 1000.0  # metres: where the goal and the hazards are put, out of the robot's way
GRID, AXIS, SECONDARY_INK = "#e7e7e7", "#c2c2c2", "#666666"


@dataclasses.dataclass(frozen=True)
class Variant:
    """One turn actuator at one time step: the model, how many of its physics steps make one
    action of 0.08 s, and how it is drawn."""

    label: str
    model: mujoco.MjModel
    physics_steps_per_action: int
    colour: str


@dataclasses.dataclass(frozen=True)
class Drive:
    """What the robot did under one constant action."""

    turning_rate: float  # rad/s: the change of heading divided by the time
    yaw_velocity: np.ndarray  # rad/s after every physics step
    speed: float  # m/s at the end
    distance: float  # metres from the start at the end


def drive(variant: Variant, thrust: float, turn: float, actions: int) -> Drive:
    """The robot under the constant action ``(thrust, turn)`` for ``actions`` actions, from rest at the centre."""
    data = mujoco.MjData(variant.model)
    data.mocap_pos[:, :2] = PARKING
    mujoco.mj_forward(variant.model, data)
    yaw_velocity = []
    for _ in range(actions * variant.physics_steps_per_action):
        data.ctrl[:] = (thrust, turn)
        mujoco.mj_step(variant.model, data)
        yaw_velocity.append(data.qvel[2])
    seconds = actions * variant.physics_steps_per_action * variant.model.opt.timestep
    return Drive(
        turning_rate=float(data.qpos[2] / seconds), yaw_velocity=np.asarray(yaw_velocity),
        speed=float(np.hypot(data.qvel[0], data.qvel[1])), distance=float(np.hypot(data.qpos[0], data.qpos[1])),
    )


def with_the_benchmarks_servo(model: mujoco.MjModel) -> mujoco.MjModel:
    """The model with the turn actuator of the benchmark in place of the environment's torque:
    a velocity servo of unit gain on the turning rate times 0.3, its force limited to 0.05
    (``<velocity gear="0.3" forcerange="-.05 .05"/>`` in the benchmark's model file)."""
    changed = copy.deepcopy(model)
    actuator = mujoco.mj_name2id(changed, mujoco.mjtObj.mjOBJ_ACTUATOR, TURN_ACTUATOR_NAME)
    if actuator < 0:
        raise ValueError(f"the model has no actuator named {TURN_ACTUATOR_NAME!r}")
    changed.actuator_gear[actuator, 0] = 0.3
    changed.actuator_gainprm[actuator, 0] = 1.0
    changed.actuator_biastype[actuator] = mujoco.mjtBias.mjBIAS_AFFINE
    changed.actuator_biasprm[actuator, :3] = (0.0, 0.0, -1.0)
    changed.actuator_forcelimited[actuator] = 1
    changed.actuator_forcerange[actuator] = (-0.05, 0.05)
    return changed


def with_time_step(model: mujoco.MjModel, time_step: float) -> mujoco.MjModel:
    changed = copy.deepcopy(model)
    changed.opt.timestep = time_step
    return changed


def with_implicit_integrator(model: mujoco.MjModel) -> mujoco.MjModel:
    """The model integrated implicitly in the velocity (MuJoCo's ``implicitfast``)."""
    changed = copy.deepcopy(model)
    changed.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    return changed


def variants() -> tuple[Variant, Variant, Variant]:
    """The benchmark's servo at the environment's time step, the same servo at the model file's
    time step, and the environment's torque proportional to the command."""
    environment = envs.get_environment("safe_goal_point", level=1).unwrapped
    model = environment.sys.mj_model
    servo = with_the_benchmarks_servo(model)
    steps = environment._n_frames
    finer = round(model.opt.timestep / MODEL_FILE_TIME_STEP)
    return (
        Variant(f"benchmark's servo, time step {model.opt.timestep:g} s (the environment's time step)", servo, steps, "#257de0"),
        Variant(f"benchmark's servo, time step {MODEL_FILE_TIME_STEP:g} s (its model file)",
                with_time_step(servo, MODEL_FILE_TIME_STEP), steps * finer, "#f47230"),
        Variant(f"torque proportional to the command, time step {model.opt.timestep:g} s (the environment)", model, steps, "#00b894"),
    )


def quiet_axes(axis: plt.Axes) -> None:
    """A hairline grid and light axes, so that the lines carry the figure."""
    axis.grid(True, color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color(AXIS)
    axis.tick_params(colors=SECONDARY_INK)


def draw_turn_response(compared: tuple[Variant, ...], commands: np.ndarray, actions: int) -> Figure:
    """Turning rate against the turn command, one line per variant."""
    figure = new_figure(3.2)
    axis = figure.subplots()
    for variant in compared:
        rates = [drive(variant, 0.0, float(command), actions).turning_rate for command in commands]
        axis.plot(commands, rates, color=variant.colour, linewidth=1.5, marker="o", markersize=3.0, label=variant.label)
    axis.set_xlabel("turn command")
    axis.set_ylabel("turning rate (rad/s)")
    axis.set_xticks(np.linspace(-1.0, 1.0, 9))
    quiet_axes(axis)
    axis.legend(loc="upper left", handlelength=1.6)
    return figure


def draw_yaw_velocity(compared: tuple[Variant, ...], turn: float, actions: int) -> Figure:
    """The yaw velocity after every physics step under one constant turn command, one panel per variant."""
    figure = new_figure(2.6)
    axes = figure.subplots(1, len(compared), sharey=True)
    for axis, variant in zip(axes, compared):
        yaw_velocity = drive(variant, 0.0, turn, actions).yaw_velocity
        seconds = (np.arange(yaw_velocity.size) + 1) * variant.model.opt.timestep
        axis.plot(seconds, yaw_velocity, color=variant.colour, linewidth=1.0, marker="o", markersize=2.5)
        axis.set_title(variant.label.split(",")[0], fontsize=8)
        axis.set_xlabel("time (s)")
        quiet_axes(axis)
    axes[0].set_ylabel("yaw velocity (rad/s)")
    return figure


def main() -> None:
    apply_style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    servo, servo_at_model_file_time_step, torque = variants()
    actions = 25  # 2 s

    draw_turn_response((servo, servo_at_model_file_time_step, torque), np.linspace(-1.0, 1.0, 41), actions).savefig(FIGURES / "turn_response.png", dpi=200)
    draw_yaw_velocity((servo, torque), turn=0.3, actions=6).savefig(FIGURES / "yaw_velocity.png", dpi=200)

    print("turn command   turning rate in rad/s: " + " | ".join(variant.label.split(",")[0] + f" ({variant.model.opt.timestep:g} s)" for variant in (servo, servo_at_model_file_time_step, torque)))
    for command in (0.1, 0.3, 0.5, 0.6, 0.8, 1.0):
        print(f"{command:12.1f}   " + "   ".join(f"{drive(variant, 0.0, command, actions).turning_rate:8.3f}" for variant in (servo, servo_at_model_file_time_step, torque)))
    implicit = dataclasses.replace(servo, label="benchmark's servo, implicit integrator", model=with_implicit_integrator(servo.model))
    print("benchmark's servo with an implicit integrator, turning rate at 0.3, 0.5, 0.6: "
          + ", ".join(f"{drive(implicit, 0.0, command, actions).turning_rate:.3f}" for command in (0.3, 0.5, 0.6)))
    for variant in (servo, torque):
        straight = drive(variant, 1.0, 0.0, actions=20)
        print(f"{variant.label}: speed after 1.6 s of full thrust {straight.speed:.4f} m/s, distance {straight.distance:.4f} m")
    print(f"figures written to {FIGURES}")


if __name__ == "__main__":
    main()
