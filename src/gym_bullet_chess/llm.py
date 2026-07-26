from __future__ import annotations

import string
from typing import Any

import chess
import gymnasium as gym
from gymnasium import spaces

from gym_bullet_chess.constants import CLAIM_DRAW_ACTION
from gym_bullet_chess.env import BulletChessEnv

UCI_CHARSET = frozenset(string.ascii_letters + string.digits + "_")


class UCIActionWrapper(gym.Wrapper):
    """Let a language-model agent submit UCI strings instead of integers."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        target = env.unwrapped
        if not isinstance(target, BulletChessEnv):
            raise TypeError("UCIActionWrapper requires a BulletChessEnv")
        self._target = target
        self.action_space = spaces.Text(
            min_length=4,
            max_length=10,
            charset=UCI_CHARSET,
        )

    def step(self, action: str):
        if not isinstance(action, str):
            raise TypeError("UCI action must be a string")
        action = action.strip().lower()
        if action == "claim_draw":
            encoded = CLAIM_DRAW_ACTION
        else:
            try:
                chess.Move.from_uci(action)
            except ValueError as exc:
                raise ValueError(f"invalid UCI action: {action!r}") from exc
            encoded = self._target.action_for_uci(action)
        return self.env.step(encoded)


def format_position_for_llm(info: dict[str, Any]) -> str:
    """Format stable position context without engine advice."""
    clocks = info["remaining_seconds"]
    legal_moves = " ".join(info["legal_moves_uci"])
    claim = "yes" if info["can_claim_draw"] else "no"
    return "\n".join(
        (
            f"FEN: {info['fen']}",
            f"Turn: {info['turn']}",
            f"White clock: {clocks['white']:.3f}s",
            f"Black clock: {clocks['black']:.3f}s",
            f"Can claim draw: {claim}",
            f"Legal UCI moves: {legal_moves}",
        )
    )
