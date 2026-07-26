from __future__ import annotations

import chess
import numpy as np

from gym_bullet_chess.actions import rotate_square
from gym_bullet_chess.constants import BOARD_PLANES, STATE_FEATURES


def encode_board(board: chess.Board, view_color: chess.Color) -> np.ndarray:
    """Encode pieces and rule metadata as 18 spatial planes."""
    tensor = np.zeros((8, 8, BOARD_PLANES), dtype=np.float32)

    for square, piece in board.piece_map().items():
        display_square = rotate_square(square, view_color)
        row = 7 - chess.square_rank(display_square)
        column = chess.square_file(display_square)
        color_offset = 0 if piece.color == chess.WHITE else 6
        tensor[row, column, color_offset + piece.piece_type - 1] = 1.0

    tensor[:, :, 12] = float(board.turn == chess.WHITE)
    tensor[:, :, 13] = float(board.has_kingside_castling_rights(chess.WHITE))
    tensor[:, :, 14] = float(board.has_queenside_castling_rights(chess.WHITE))
    tensor[:, :, 15] = float(board.has_kingside_castling_rights(chess.BLACK))
    tensor[:, :, 16] = float(board.has_queenside_castling_rights(chess.BLACK))

    if board.ep_square is not None:
        display_square = rotate_square(board.ep_square, view_color)
        row = 7 - chess.square_rank(display_square)
        column = chess.square_file(display_square)
        tensor[row, column, 17] = 1.0

    return tensor


def encode_rule_state(board: chess.Board) -> np.ndarray:
    """Encode non-piece state relevant to legal moves and draw decisions."""
    state = np.zeros(STATE_FEATURES, dtype=np.float32)
    state[0] = float(board.turn == chess.WHITE)
    state[1] = float(board.has_kingside_castling_rights(chess.WHITE))
    state[2] = float(board.has_queenside_castling_rights(chess.WHITE))
    state[3] = float(board.has_kingside_castling_rights(chess.BLACK))
    state[4] = float(board.has_queenside_castling_rights(chess.BLACK))
    state[5] = float(board.ep_square is not None)
    state[6] = float(board.halfmove_clock)
    state[7] = float(board.is_repetition(2))
    state[8] = float(board.can_claim_fifty_moves())
    state[9] = float(board.can_claim_threefold_repetition())
    return state
