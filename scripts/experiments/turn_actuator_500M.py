"""Does the turn actuator of the point robot change what F2 and F3 learn?

The benchmark's turn actuator, a velocity servo, is unstable at the time step of the environment: a
turn command of up to half the range turns the robot by nothing, and the gyro reads the servo's
oscillation (``docs/upstream_notes.md``, item 33). The other arm of each pair has a torque
proportional to the command instead (``crax/envs/safe_goal.py``, ``TurnActuator``): a turning rate
proportional to the command, the same largest rate, the same motion forward.

Four runs, one seed: F2 and F3 under Uniform sampling on the training contexts, each with either
actuator. The two arms with the benchmark's actuator are also the first runs of the thesis's
configurations T1 and T2 in the environment of the thesis.

    .venv/bin/python -m training.experiments.local scripts/experiments/turn_actuator_500M.py --list
    setsid nohup .venv/bin/python -m training.experiments.local scripts/experiments/turn_actuator_500M.py \\
        > runs/logs/turn_actuator_500M_chain.log 2>&1 < /dev/null & disown
"""
from training.experiments import Arm, Experiment

TORQUE = ("--env_kwargs", '{"turn_actuator": "torque"}')

EXPERIMENT = Experiment(
    group="turn_actuator_500M",
    common=(
        "--env_name", "safe_goal_point", "--alg", "ppo_lag",
        "--context_distribution", "uniform", "--evaluation_protocol", "held_out_kinds", "--deployment_distribution", "level:1",
        "--constraint", "network", "--initial_lambda_lagr", "0.1", "--lagrangian_coef_rate", "1",
        "--num_envs", "8192", "--num_timesteps", "500_000_000", "--num_evals", "21", "--episode_length", "1000",
        "--unroll_length", "20", "--batch_size", "1024", "--num_minibatches", "32", "--num_updates_per_batch", "4",
        "--record_episodes", "2", "--measure_performance", "--skip_rollout", "--skip_video", "--store_model", "true",
    ),
    arms=(
        Arm("f2_velocity_servo", ("--policy_context", "told")),
        Arm("f2_torque", ("--policy_context", "told", *TORQUE)),
        Arm("f3_velocity_servo", ("--policy_context", "blind")),
        Arm("f3_torque", ("--policy_context", "blind", *TORQUE)),
    ),
)
