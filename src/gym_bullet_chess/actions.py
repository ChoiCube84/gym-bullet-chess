from __future__ import annotations

import chess
import numpy as np

from gym_bullet_chess.constants import (
    ACTION_COUNT,
    CLAIM_DRAW_ACTION,
    MOVE_ACTION_COUNT,
    PROMOTION_PIECES,
    PROMOTION_TO_INDEX,
)


def rotate_square(square: chess.Square, view_color: chess.Color) -> chess.Square:
    """Map an absolute square into coordinates seen by ``view_color``."""
    return square if view_color == chess.WHITE else 63 - square


def move_to_action(move: chess.Move, view_color: chess.Color) -> int:
    """Encode every standard chess move, including all underpromotions."""
    try:
        promotion_index = PROMOTION_TO_INDEX[move.promotion]
    except KeyError as exc:
        raise ValueError(f"unsupported promotion piece: {move.promotion}") from exc

    from_square = rotate_square(move.from_square, view_color)
    to_square = rotate_square(move.to_square, view_color)
    return ((from_square * 64) + to_square) * len(PROMOTION_PIECES) + promotion_index


def action_to_move(action: int, view_color: chess.Color) -> chess.Move:
    """Decode a move action from the current observation perspective."""
    if not 0 <= action < MOVE_ACTION_COUNT:
        raise ValueError(f"move action out of range: {action}")

    square_pair, promotion_index = divmod(action, len(PROMOTION_PIECES))
    from_square, to_square = divmod(square_pair, 64)
    from_square = rotate_square(from_square, view_color)
    to_square = rotate_square(to_square, view_color)
    return chess.Move(
        from_square,
        to_square,
        promotion=PROMOTION_PIECES[promotion_index],
    )


def legal_action_mask(board: chess.Board, view_color: chess.Color) -> np.ndarray:
    """Return a mask aligned with the environment's discrete action space."""
    mask = np.zeros(ACTION_COUNT, dtype=np.int8)
    for move in board.legal_moves:
        mask[move_to_action(move, view_color)] = 1
    if board.can_claim_draw():
        mask[CLAIM_DRAW_ACTION] = 1
    return mask


def legal_actions(board: chess.Board, view_color: chess.Color) -> tuple[int, ...]:
    """Return legal action indices without scanning the full action space."""
    actions = [move_to_action(move, view_color) for move in board.legal_moves]
    if board.can_claim_draw():
        actions.append(CLAIM_DRAW_ACTION)
    return tuple(actions)
