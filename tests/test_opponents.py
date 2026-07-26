from __future__ import annotations

import chess
import numpy as np
import pytest

from gym_bullet_chess import BulletChessEnv, OpponentDecision, RandomOpponent


class IllegalOpponent:
    def select_move(self, board: chess.Board, rng: np.random.Generator):
        return chess.Move.from_uci("a1a8")


class TimeoutOpponent:
    def select_move(self, board: chess.Board, rng: np.random.Generator):
        return OpponentDecision(next(iter(board.legal_moves)), elapsed_seconds=2.0)


def test_seeded_random_opponent_is_reproducible() -> None:
    env_a = BulletChessEnv(opponent="random")
    env_b = BulletChessEnv(opponent="random")
    env_a.reset(seed=17)
    env_b.reset(seed=17)

    result_a = env_a.step(env_a.action_for_uci("e2e4"))
    result_b = env_b.step(env_b.action_for_uci("e2e4"))

    assert result_a[4]["fen"] == result_b[4]["fen"]
    assert result_a[4]["last_move_uci"] == result_b[4]["last_move_uci"]


def test_opponent_latency_is_charged_to_opponent_clock() -> None:
    env = BulletChessEnv(
        initial_seconds=1.0,
        increment_seconds=0.1,
        opponent=RandomOpponent(0.2, 0.2),
    )
    env.reset(seed=1)

    observation, reward, terminated, truncated, info = env.step_timed(
        env.action_for_uci("e2e4"), 0.1
    )

    assert not terminated and not truncated
    assert reward == 0.0
    np.testing.assert_allclose(observation["clocks"], [1.0, 0.9])
    assert info["opponent_elapsed_seconds"] == 0.2
    assert info["turn"] == "white"
    assert len(env.episode_trace) == 2
    assert env.episode_trace[1]["source"] == "opponent"


def test_opponent_timeout_is_agent_win() -> None:
    env = BulletChessEnv(
        initial_seconds=0.1,
        opponent=RandomOpponent(0.2, 0.2),
    )
    env.reset(seed=2)

    _, reward, terminated, truncated, info = env.step(env.action_for_uci("e2e4"))

    assert terminated and not truncated
    assert reward == 1.0
    assert info["event"] == "opponent_timeout"
    assert info["outcome"]["winner"] == "white"


def test_illegal_custom_opponent_move_is_contract_error() -> None:
    env = BulletChessEnv(opponent=IllegalOpponent())
    env.reset()

    with pytest.raises(RuntimeError, match="illegal move"):
        env.step(env.action_for_uci("e2e4"))


def test_agent_can_play_black_after_opening_opponent_move() -> None:
    env = BulletChessEnv(
        opponent=RandomOpponent(),
        agent_color="black",
        perspective="agent",
    )
    observation, info = env.reset(seed=8)

    assert env.board.turn == chess.BLACK
    assert info["turn"] == "black"
    assert info["view"] == "black"
    assert int(observation["action_mask"].sum()) > 0
    assert len(env.episode_trace) == 1
    assert env.episode_trace[0]["source"] == "opponent"


def test_terminal_opening_opponent_transition_is_not_hidden_by_reset() -> None:
    env = BulletChessEnv(
        initial_seconds=1.0,
        opponent=TimeoutOpponent(),
        agent_color="black",
    )

    with pytest.raises(RuntimeError, match="ended the episode during reset"):
        env.reset()


def test_opponent_decision_validates_elapsed_time() -> None:
    with pytest.raises(ValueError):
        OpponentDecision(chess.Move.from_uci("e2e4"), elapsed_seconds=-0.1)
