from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import gymnasium as gym
from gymnasium.error import ResetNeeded

from gym_bullet_chess.env import BulletChessEnv


def clock_target(env: gym.Env) -> BulletChessEnv:
    target = env.unwrapped
    if not isinstance(target, BulletChessEnv):
        raise TypeError("clock wrappers require a BulletChessEnv")
    return target


class RealTimeClock(gym.Wrapper):
    """
    Charge wall time between an observation return and the next step call.

    Model inference, tool calls, network latency, and any other agent-side work
    performed during that interval all consume the chess clock.
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        super().__init__(env)
        self._target = clock_target(env)
        self._timer = timer
        self._observation_returned_at: float | None = None

    def reset(self, **kwargs: Any):
        observation, info = self.env.reset(**kwargs)
        self._observation_returned_at = self._timer()
        return observation, info

    def step(self, action: Any):
        if self._observation_returned_at is None:
            raise ResetNeeded("reset() must be called before step()")
        action_received_at = self._timer()
        elapsed = action_received_at - self._observation_returned_at
        if not math.isfinite(elapsed) or elapsed < 0.0:
            raise RuntimeError("wall-clock timer returned a non-monotonic value")

        self._target.set_next_move_elapsed(elapsed)
        try:
            result = self.env.step(action)
        except Exception:
            self._target._clear_pending_elapsed()
            raise
        self._observation_returned_at = self._timer()
        return result


class SimulatedClock(gym.Wrapper):
    """Inject reproducible synthetic latency without changing the action space."""

    def __init__(
        self,
        env: gym.Env,
        think_time: float | Callable[[int, Any], float],
    ) -> None:
        super().__init__(env)
        self._target = clock_target(env)
        self._think_time = think_time
        self._decision_index = 0

        if not callable(think_time):
            value = float(think_time)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError("think_time must be finite and non-negative")
            self._think_time = value

    def reset(self, **kwargs: Any):
        self._decision_index = 0
        return self.env.reset(**kwargs)

    def step(self, action: Any):
        if callable(self._think_time):
            elapsed = float(self._think_time(self._decision_index, action))
        else:
            elapsed = self._think_time
        if not math.isfinite(elapsed) or elapsed < 0.0:
            raise ValueError("simulated think time must be finite and non-negative")

        self._target.set_next_move_elapsed(elapsed)
        try:
            result = self.env.step(action)
        except Exception:
            self._target._clear_pending_elapsed()
            raise
        self._decision_index += 1
        return result
