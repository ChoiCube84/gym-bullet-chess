from __future__ import annotations

from importlib import resources
from typing import BinaryIO

import chess
import numpy as np
from PIL import Image, ImageDraw

from gym_bullet_chess.actions import rotate_square

PIECE_ASSETS = {
    "P": "wP.png",
    "N": "wN.png",
    "B": "wB.png",
    "R": "wR.png",
    "Q": "wQ.png",
    "K": "wK.png",
    "p": "bP.png",
    "n": "bN.png",
    "b": "bB.png",
    "r": "bR.png",
    "q": "bQ.png",
    "k": "bK.png",
}


def validate_image_size(image_size: int) -> int:
    if (
        isinstance(image_size, bool)
        or not isinstance(image_size, int)
        or image_size < 128
        or image_size % 8 != 0
    ):
        raise ValueError("image_size must be an integer >= 128 and divisible by 8")
    return image_size


class BoardRenderer:
    """Headless RGB renderer using packaged Cburnett piece assets."""

    def __init__(self, image_size: int = 512) -> None:
        self.image_size = validate_image_size(image_size)
        self.square_size = image_size // 8
        self._pieces = self._load_pieces()

    def _load_pieces(self) -> dict[str, Image.Image]:
        piece_images: dict[str, Image.Image] = {}
        asset_root = resources.files("gym_bullet_chess.assets")
        piece_size = int(self.square_size * 0.9)

        for symbol, filename in PIECE_ASSETS.items():
            resource = asset_root.joinpath(filename)
            if not resource.is_file():
                raise FileNotFoundError(
                    f"packaged chess piece asset is missing: {filename}"
                )
            with resource.open("rb") as handle:
                image = self._open_piece(handle)
            piece_images[symbol] = image.resize(
                (piece_size, piece_size), Image.Resampling.LANCZOS
            )
        return piece_images

    @staticmethod
    def _open_piece(handle: BinaryIO) -> Image.Image:
        with Image.open(handle) as image:
            return image.convert("RGBA")

    def render(
        self,
        board: chess.Board,
        view_color: chess.Color,
        last_move: chess.Move | None = None,
    ) -> np.ndarray:
        light = (238, 216, 181)
        dark = (181, 136, 99)
        highlight = (246, 246, 105, 120)
        canvas = Image.new("RGB", (self.image_size, self.image_size))
        draw = ImageDraw.Draw(canvas, "RGBA")

        highlighted: set[chess.Square] = set()
        if last_move is not None:
            highlighted = {last_move.from_square, last_move.to_square}

        for row in range(8):
            for column in range(8):
                x0 = column * self.square_size
                y0 = row * self.square_size
                bounds = (x0, y0, x0 + self.square_size, y0 + self.square_size)
                draw.rectangle(bounds, fill=light if (row + column) % 2 == 0 else dark)

                display_square = chess.square(column, 7 - row)
                square = rotate_square(display_square, view_color)
                if square in highlighted:
                    draw.rectangle(bounds, fill=highlight)

                piece = board.piece_at(square)
                if piece is None:
                    continue
                image = self._pieces[piece.symbol()]
                offset = (self.square_size - image.width) // 2
                canvas.paste(image, (x0 + offset, y0 + offset), image)

        return np.asarray(canvas, dtype=np.uint8).copy()
