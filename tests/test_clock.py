from __future__ import annotations

import chess
import numpy as np
import pytest

from gym_bullet_chess.clock import ChessClock, TimeControl


@pytest.mark.parametrize("initial", [0.0, -1.0, float("nan"), float("inf")])
def test_initial_time_must_be_finite_and_positive(initial: float) -> None:
    with pytest.raises(ValueError):
        TimeControl(initial_seconds=initial)


@pytest.mark.parametrize("increment", [-1.0, float("nan"), float("inf")])
def test_increment_must_be_finite_and_nonnegative(increment: float) -> None:
    with pytest.raises(ValueError):
        TimeControl(increment_seconds=increment)


def test_clock_charges_then_adds_increment() -> None:
    clock = ChessClock(TimeControl(initial_seconds=1.0, increment_seconds=0.2))

    assert not clock.charge(chess.WHITE, 0.4)
    clock.complete_move(chess.WHITE)

    np.testing.assert_allclose(clock.as_array(), [0.8, 1.0])


def test_exactly_exhausting_clock_is_timeout() -> None:
    clock = ChessClock(TimeControl(initial_seconds=1.0))

    assert clock.charge(chess.BLACK, 1.0)
    assert clock.remaining(chess.BLACK) == 0.0
