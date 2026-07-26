from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import chess
import numpy as np


@dataclass(frozen=True, slots=True)
class OpponentDecision:
    move: chess.Move
    elapsed_seconds: float = 0.0

    def __post_init__(self) -> None:
        elapsed = float(self.elapsed_seconds)
        if not math.isfinite(elapsed) or elapsed < 0.0:
            raise ValueError("opponent elapsed_seconds must be finite and non-negative")
        object.__setattr__(self, "elapsed_seconds", elapsed)


class OpponentPolicy(Protocol):
    """Minimal interface for an external opponent implementation."""

    def select_move(
        self, board: chess.Board, rng: np.random.Generator
    ) -> OpponentDecision | chess.Move: ...


@dataclass(frozen=True, slots=True)
class RandomOpponent:
    """Seeded baseline opponent. It is deliberately not a chess engine."""

    min_think_seconds: float = 0.0
    max_think_seconds: float = 0.0

    def __post_init__(self) -> None:
        minimum = float(self.min_think_seconds)
        maximum = float(self.max_think_seconds)
        if (
            not math.isfinite(minimum)
            or not math.isfinite(maximum)
            or minimum < 0.0
            or maximum < minimum
        ):
            raise ValueError(
                "opponent think-time bounds must be finite and satisfy "
                "0 <= min_think_seconds <= max_think_seconds"
            )
        object.__setattr__(self, "min_think_seconds", minimum)
        object.__setattr__(self, "max_think_seconds", maximum)

    def select_move(
        self, board: chess.Board, rng: np.random.Generator
    ) -> OpponentDecision:
        legal_moves = sorted(board.legal_moves, key=chess.Move.uci)
        if not legal_moves:
            raise RuntimeError("opponent was asked to move in a terminal position")
        move = legal_moves[int(rng.integers(len(legal_moves)))]
        if self.max_think_seconds == self.min_think_seconds:
            elapsed = self.min_think_seconds
        else:
            elapsed = float(rng.uniform(self.min_think_seconds, self.max_think_seconds))
        return OpponentDecision(move=move, elapsed_seconds=elapsed)
