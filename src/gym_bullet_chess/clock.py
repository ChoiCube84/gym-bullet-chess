from __future__ import annotations

import math
from dataclasses import dataclass

import chess
import numpy as np


def finite_nonnegative(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class TimeControl:
    """Fischer time control expressed in seconds."""

    initial_seconds: float = 60.0
    increment_seconds: float = 0.0

    def __post_init__(self) -> None:
        initial = float(self.initial_seconds)
        increment = finite_nonnegative("increment_seconds", self.increment_seconds)
        if not math.isfinite(initial) or initial <= 0.0:
            raise ValueError(
                f"initial_seconds must be finite and positive, got {initial!r}"
            )
        object.__setattr__(self, "initial_seconds", initial)
        object.__setattr__(self, "increment_seconds", increment)


class ChessClock:
    """Two-sided chess clock with increment applied after a completed move."""

    def __init__(self, time_control: TimeControl) -> None:
        self.time_control = time_control
        self._remaining: dict[chess.Color, float] = {}
        self.reset()

    def reset(self) -> None:
        initial = self.time_control.initial_seconds
        self._remaining = {chess.WHITE: initial, chess.BLACK: initial}

    def charge(self, color: chess.Color, elapsed_seconds: float) -> bool:
        elapsed = finite_nonnegative("elapsed_seconds", elapsed_seconds)
        self._remaining[color] = max(0.0, self._remaining[color] - elapsed)
        return self._remaining[color] <= 0.0

    def complete_move(self, color: chess.Color) -> None:
        self._remaining[color] += self.time_control.increment_seconds

    def remaining(self, color: chess.Color) -> float:
        return self._remaining[color]

    def as_array(self) -> np.ndarray:
        return np.asarray(
            [self._remaining[chess.WHITE], self._remaining[chess.BLACK]],
            dtype=np.float32,
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "white": self._remaining[chess.WHITE],
            "black": self._remaining[chess.BLACK],
        }
