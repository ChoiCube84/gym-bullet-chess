from __future__ import annotations

import chess

PROMOTION_PIECES: tuple[int | None, ...] = (
    None,
    chess.QUEEN,
    chess.ROOK,
    chess.BISHOP,
    chess.KNIGHT,
)
PROMOTION_TO_INDEX = {
    piece_type: index for index, piece_type in enumerate(PROMOTION_PIECES)
}

MOVE_ACTION_COUNT = 64 * 64 * len(PROMOTION_PIECES)
CLAIM_DRAW_ACTION = MOVE_ACTION_COUNT
ACTION_COUNT = MOVE_ACTION_COUNT + 1

BOARD_PLANES = 18
STATE_FEATURES = 10
DEFAULT_IMAGE_SIZE = 512
