from __future__ import annotations

from collections.abc import Iterator

import pytest
from gymnasium import spaces

from gym_bullet_chess import (
    BulletChessEnv,
    RealTimeClock,
    SimulatedClock,
    UCIActionWrapper,
    format_position_for_llm,
)


def fake_timer(values: list[float]):
    iterator: Iterator[float] = iter(values)
    return lambda: next(iterator)


def test_real_time_wrapper_charges_observation_to_action_interval() -> None:
    base = BulletChessEnv(initial_seconds=1.0)
    env = RealTimeClock(base, timer=fake_timer([10.0, 10.25, 10.30]))
    observation, _ = env.reset()
    action = base.action_for_uci("e2e4")

    observation, _, terminated, _, info = env.step(action)

    assert not terminated
    assert observation["clocks"][0] == pytest.approx(0.75)
    assert info["agent_elapsed_seconds"] == pytest.approx(0.25)
    assert isinstance(env.action_space, spaces.Discrete)


def test_real_time_wrapper_rejects_non_monotonic_timer() -> None:
    base = BulletChessEnv()
    env = RealTimeClock(base, timer=fake_timer([10.0, 9.0]))
    env.reset()

    with pytest.raises(RuntimeError, match="non-monotonic"):
        env.step(base.action_for_uci("e2e4"))


def test_simulated_clock_constant_and_schedule() -> None:
    constant_base = BulletChessEnv(initial_seconds=1.0)
    constant = SimulatedClock(constant_base, 0.2)
    constant.reset()
    observation, *_ = constant.step(constant_base.action_for_uci("e2e4"))
    assert observation["clocks"][0] == pytest.approx(0.8)

    scheduled_base = BulletChessEnv(initial_seconds=1.0)
    scheduled = SimulatedClock(
        scheduled_base,
        lambda decision_index, action: 0.1 + decision_index * 0.1,
    )
    scheduled.reset()
    scheduled.step(scheduled_base.action_for_uci("e2e4"))
    observation, *_ = scheduled.step(scheduled_base.action_for_uci("e7e5"))
    assert observation["clocks"][1] == pytest.approx(0.8)


def test_uci_wrapper_accepts_language_agent_actions() -> None:
    base = BulletChessEnv()
    env = UCIActionWrapper(base)
    env.reset()

    _, reward, terminated, truncated, info = env.step("e2e4")

    assert not terminated and not truncated
    assert reward == 0.0
    assert info["last_move_uci"] == "e2e4"
    assert env.action_space.contains("e2e4")


def test_uci_and_real_time_wrappers_compose_without_action_contract_violation() -> None:
    base = BulletChessEnv(initial_seconds=1.0)
    env = RealTimeClock(
        UCIActionWrapper(base),
        timer=fake_timer([20.0, 20.4, 20.5]),
    )
    env.reset()

    observation, *_ = env.step("e2e4")

    assert observation["clocks"][0] == pytest.approx(0.6)
    assert env.action_space.contains("e2e4")


def test_invalid_uci_is_rejected_before_environment_step() -> None:
    env = UCIActionWrapper(BulletChessEnv())
    env.reset()
    with pytest.raises(ValueError, match="invalid UCI"):
        env.step("not-a-move")


def test_rejected_wrapped_action_does_not_poison_next_clock_injection() -> None:
    base = BulletChessEnv(initial_seconds=1.0)
    env = RealTimeClock(
        UCIActionWrapper(base),
        timer=fake_timer([10.0, 10.1, 10.2, 10.3]),
    )
    env.reset()

    with pytest.raises(ValueError, match="invalid UCI"):
        env.step("garbage")

    observation, *_ = env.step("e2e4")
    assert observation["clocks"][0] == pytest.approx(0.8)


def test_llm_formatter_contains_position_clock_and_legal_moves() -> None:
    env = BulletChessEnv(initial_seconds=12.5)
    _, info = env.reset()

    text = format_position_for_llm(info)

    assert f"FEN: {info['fen']}" in text
    assert "White clock: 12.500s" in text
    assert "Legal UCI moves:" in text
    assert "e2e4" in text
