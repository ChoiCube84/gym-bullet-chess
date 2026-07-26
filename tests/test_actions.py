from __future__ import annotations

import chess
import numpy as np
import pytest

from gym_bullet_chess.actions import (
    action_to_move,
    legal_action_mask,
    move_to_action,
)
from gym_bullet_chess.constants import CLAIM_DRAW_ACTION


@pytest.mark.parametrize("view_color", [chess.WHITE, chess.BLACK])
@pytest.mark.parametrize(
    "uci",
    ["e2e4", "e7e8q", "e7e8r", "e7e8b", "e7e8n"],
)
def test_move_actions_round_trip_for_both_perspectives(
    view_color: chess.Color, uci: str
) -> None:
    move = chess.Move.from_uci(uci)
    action = move_to_action(move, view_color)
    assert action_to_move(action, view_color) == move


def test_starting_position_mask_contains_exactly_twenty_moves() -> None:
    board = chess.Board()
    mask = legal_action_mask(board, chess.WHITE)

    assert mask.dtype == np.int8
    assert int(mask.sum()) == 20
    assert mask[move_to_action(chess.Move.from_uci("e2e4"), chess.WHITE)] == 1
    assert mask[CLAIM_DRAW_ACTION] == 0


def test_all_four_promotion_choices_are_represented() -> None:
    board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    mask = legal_action_mask(board, chess.WHITE)

    promotion_actions = {
        move_to_action(chess.Move.from_uci(f"a7a8{piece}"), chess.WHITE)
        for piece in "qrbn"
    }
    assert len(promotion_actions) == 4
    assert all(mask[action] for action in promotion_actions)


def test_claim_draw_has_a_dedicated_action() -> None:
    board = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8") * 2:
        board.push_uci(uci)

    assert board.can_claim_threefold_repetition()
    assert legal_action_mask(board, chess.WHITE)[CLAIM_DRAW_ACTION] == 1
