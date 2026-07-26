from __future__ import annotations

from gymnasium.envs.registration import register

from gym_bullet_chess.actions import action_to_move, legal_action_mask, move_to_action
from gym_bullet_chess.clock import TimeControl
from gym_bullet_chess.constants import ACTION_COUNT, CLAIM_DRAW_ACTION
from gym_bullet_chess.env import BulletChessEnv
from gym_bullet_chess.llm import UCIActionWrapper, format_position_for_llm
from gym_bullet_chess.opponents import (
    OpponentDecision,
    OpponentPolicy,
    RandomOpponent,
)
from gym_bullet_chess.wrappers import RealTimeClock, SimulatedClock

register(
    id="BulletChess-v0",
    entry_point="gym_bullet_chess.env:BulletChessEnv",
)

__all__ = [
    "ACTION_COUNT",
    "CLAIM_DRAW_ACTION",
    "BulletChessEnv",
    "OpponentDecision",
    "OpponentPolicy",
    "RandomOpponent",
    "RealTimeClock",
    "SimulatedClock",
    "TimeControl",
    "UCIActionWrapper",
    "action_to_move",
    "format_position_for_llm",
    "legal_action_mask",
    "move_to_action",
]

__version__ = "0.1.0"
