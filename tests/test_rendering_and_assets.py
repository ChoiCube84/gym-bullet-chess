from __future__ import annotations

import hashlib
from importlib import resources

import numpy as np
import pytest
from PIL import Image

from gym_bullet_chess import BulletChessEnv
from gym_bullet_chess.renderer import PIECE_ASSETS


def test_vlm_observation_is_nonblank_rgb_board() -> None:
    env = BulletChessEnv(include_board_image=True, image_size=256)
    observation, _ = env.reset()
    image = observation["board_image"]

    assert env.observation_space.contains(observation)
    assert image.shape == (256, 256, 3)
    assert image.dtype == np.uint8
    assert len(np.unique(image.reshape(-1, 3), axis=0)) > 16


@pytest.mark.parametrize("image_size", [127, 129, 128.0, True])
def test_image_size_is_validated_at_environment_construction(image_size) -> None:
    with pytest.raises(ValueError, match="image_size"):
        BulletChessEnv(image_size=image_size)


def test_rgb_array_and_ansi_render_modes() -> None:
    rgb_env = BulletChessEnv(render_mode="rgb_array", image_size=256)
    rgb_env.reset()
    image = rgb_env.render()
    assert isinstance(image, np.ndarray)
    assert image.shape == (256, 256, 3)

    ansi_env = BulletChessEnv(render_mode="ansi")
    ansi_env.reset()
    text = ansi_env.render()
    assert isinstance(text, str)
    assert "a" in text and "8" in text


def test_all_piece_assets_are_packaged_pngs() -> None:
    asset_root = resources.files("gym_bullet_chess.assets")

    for filename in PIECE_ASSETS.values():
        resource = asset_root.joinpath(filename)
        assert resource.is_file()
        with resource.open("rb") as handle, Image.open(handle) as image:
            assert image.size == (250, 250)
            assert image.format == "PNG"


def test_asset_hashes_are_recorded_in_attribution() -> None:
    asset_root = resources.files("gym_bullet_chess.assets")
    attribution = asset_root.joinpath("ATTRIBUTION.md").read_text(encoding="utf-8")

    for filename in PIECE_ASSETS.values():
        digest = hashlib.sha256(asset_root.joinpath(filename).read_bytes()).hexdigest()
        assert f"{digest}  {filename}" in attribution
    assert "BSD 3-Clause License" in attribution
    assert "Wikimedia Commons" in attribution
