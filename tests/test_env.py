from __future__ import annotations

import chess
import numpy as np
import pytest
from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env

from gym_bullet_chess import CLAIM_DRAW_ACTION, BulletChessEnv


def play_uci(env: BulletChessEnv, uci: str, elapsed: float = 0.0):
    return env.step_timed(env.action_for_uci(uci), elapsed)


def test_gymnasium_contract() -> None:
    check_env(BulletChessEnv(), skip_render_check=True)


def test_reset_observation_and_info_are_complete() -> None:
    env = BulletChessEnv()
    observation, info = env.reset(seed=4)

    assert env.observation_space.contains(observation)
    assert observation["board"].shape == (8, 8, 18)
    assert observation["state"].shape == (10,)
    assert observation["clocks"].tolist() == [60.0, 60.0]
    assert int(observation["action_mask"].sum()) == 20
    assert info["fen"] == chess.STARTING_FEN
    assert info["turn"] == "white"
    assert len(info["legal_moves_uci"]) == 20


def test_timed_move_and_increment_are_recorded() -> None:
    env = BulletChessEnv(initial_seconds=1.0, increment_seconds=0.2)
    env.reset()

    observation, reward, terminated, truncated, info = play_uci(
        env, "e2e4", elapsed=0.4
    )

    assert not terminated and not truncated
    assert reward == 0.0
    np.testing.assert_allclose(observation["clocks"], [0.8, 1.0])
    assert info["agent_elapsed_seconds"] == 0.4
    assert info["turn"] == "black"
    assert env.episode_trace[0]["uci"] == "e2e4"
    assert env.episode_trace[0]["san"] == "e4"


def test_timeout_happens_before_move_and_increment() -> None:
    env = BulletChessEnv(initial_seconds=1.0, increment_seconds=2.0)
    env.reset()
    action = env.action_for_uci("e2e4")

    observation, reward, terminated, truncated, info = env.step_timed(action, 1.0)

    assert terminated and not truncated
    assert reward == -1.0
    assert info["event"] == "timeout"
    assert info["outcome"] == {
        "winner": "black",
        "termination": "timeout",
        "result": "0-1",
    }
    assert observation["clocks"][0] == 0.0
    assert env.board.fen() == chess.STARTING_FEN


def test_timeout_is_draw_when_opponent_cannot_mate() -> None:
    env = BulletChessEnv(initial_seconds=1.0)
    env.reset(options={"fen": "7k/8/8/8/8/8/Q7/K7 w - - 0 1"})

    _, reward, terminated, truncated, info = env.step_timed(
        env.action_for_uci("a2a3"),
        1.0,
    )

    assert terminated and not truncated
    assert reward == 0.0
    assert info["outcome"] == {
        "winner": None,
        "termination": "timeout",
        "result": "1/2-1/2",
    }


@pytest.mark.parametrize("elapsed", [-1.0, float("nan"), float("inf")])
def test_invalid_elapsed_time_is_rejected(elapsed: float) -> None:
    env = BulletChessEnv()
    env.reset()
    with pytest.raises(ValueError):
        env.set_next_move_elapsed(elapsed)


def test_duplicate_elapsed_injection_is_rejected() -> None:
    env = BulletChessEnv()
    env.reset()
    env.set_next_move_elapsed(0.1)
    with pytest.raises(RuntimeError):
        env.set_next_move_elapsed(0.2)


def test_illegal_move_ends_episode() -> None:
    env = BulletChessEnv()
    env.reset()

    _, reward, terminated, truncated, info = play_uci(env, "a1a8")

    assert terminated and not truncated
    assert reward == -1.0
    assert info["event"] == "illegal_move"
    assert info["outcome"]["winner"] == "black"
    with pytest.raises(ResetNeeded):
        env.step(0)


def test_checkmate_reward_is_for_the_actor_in_self_play() -> None:
    env = BulletChessEnv()
    env.reset(options={"fen": "7k/Q7/5K2/8/8/8/8/8 w - - 0 1"})

    _, reward, terminated, truncated, info = play_uci(env, "a7g7")

    assert terminated and not truncated
    assert reward == 1.0
    assert info["outcome"] == {
        "winner": "white",
        "termination": "checkmate",
        "result": "1-0",
    }


def test_black_checkmate_also_rewards_the_actor() -> None:
    env = BulletChessEnv()
    env.reset()

    result = None
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        result = play_uci(env, uci)

    assert result is not None
    _, reward, terminated, truncated, info = result
    assert terminated and not truncated
    assert reward == 1.0
    assert info["outcome"]["winner"] == "black"
    assert info["outcome"]["termination"] == "checkmate"


def test_threefold_repetition_can_be_claimed() -> None:
    env = BulletChessEnv()
    observation, _ = env.reset()

    for uci in ("g1f3", "g8f6", "f3g1", "f6g8") * 2:
        observation, _, terminated, _, _ = play_uci(env, uci)
        assert not terminated

    assert observation["action_mask"][CLAIM_DRAW_ACTION] == 1
    _, reward, terminated, truncated, info = env.step(CLAIM_DRAW_ACTION)

    assert terminated and not truncated
    assert reward == 0.0
    assert info["event"] == "draw_claim"
    assert info["outcome"]["result"] == "1/2-1/2"


def test_black_perspective_rotates_actions_with_observation() -> None:
    env = BulletChessEnv(perspective="black")
    observation, _ = env.reset()
    action = env.action_for_uci("e2e4")

    assert observation["action_mask"][action] == 1
    _, _, terminated, _, _ = env.step(action)
    assert not terminated
    assert env.board.peek() == chess.Move.from_uci("e2e4")


def test_invalid_reset_positions_are_rejected() -> None:
    env = BulletChessEnv()
    with pytest.raises(ValueError):
        env.reset(options={"fen": "not a fen"})
    with pytest.raises(ValueError):
        env.reset(options={"fen": "8/8/8/8/8/8/8/8 w - - 0 1"})
