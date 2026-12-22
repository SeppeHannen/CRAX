"""The trainer's metrics logger (``training/logger.py``): its two callbacks arrive on different threads.

Run with: JAX_PLATFORMS=cpu pytest tests/test_logger.py -q  (a second)
"""
from __future__ import annotations

import threading
import types
from typing import Dict, List, Tuple

import numpy as np

from training.logger import MetricsLogger

STEPS_PER_ROUND = 80
EPISODIC_KEYS = 19
KEYS_BEFORE_THE_OTHER_CALLBACK = 3


class MetricThatLetsTheOtherCallbackIn:
    """An episode metric whose values take a moment to read, as an array on a GPU does: reading it tells the
    other thread that the environment callback is half way, and waits a moment for that thread to act."""

    def __init__(self, half_way: threading.Event) -> None:
        self._half_way = half_way

    def __getitem__(self, selected: np.ndarray) -> np.ndarray:
        self._half_way.set()
        threading.Event().wait(0.2)
        return np.ones(int(selected.sum()))


def test_a_round_is_logged_whole_when_its_two_callbacks_arrive_at_the_same_time() -> None:
    """The training callback arrives while the environment callback has stored 3 of its 19 episode metrics.
    The round's flush must still hold all 19."""
    flushes: List[Tuple[int, Dict[str, float]]] = []
    logger = MetricsLogger(buffer_size=10, steps_between_logging=STEPS_PER_ROUND, progress_fn=lambda step, metrics: flushes.append((step, dict(metrics))))
    half_way = threading.Event()
    episode_metrics = {f"metric_{index}": np.ones(4) for index in range(EPISODIC_KEYS)}
    episode_metrics[f"metric_{KEYS_BEFORE_THE_OTHER_CALLBACK}"] = MetricThatLetsTheOtherCallbackIn(half_way)
    environment_steps = types.SimpleNamespace(hi=0, lo=STEPS_PER_ROUND)

    def training_callback() -> None:
        half_way.wait()
        logger.update_train_metrics({"loss": np.asarray(1.0)}, environment_steps)

    other_thread = threading.Thread(target=training_callback)
    other_thread.start()
    logger.update_env_metrics(episode_metrics, np.ones(4), environment_steps)
    other_thread.join()

    episodic_keys_per_flush = [sum(key.startswith("episodic/") for key in metrics) for _, metrics in flushes]
    assert episodic_keys_per_flush == [EPISODIC_KEYS]
