"""Task-independent camera frame composition for simulation outputs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from PIL.Image import Resampling

DEFAULT_TILE_W = 320
DEFAULT_TILE_H = 240
INFO_BAR_H = 28
SEPARATOR_W = 2
SEPARATOR_VALUE = 60


@dataclass
class CameraView:
    """A named camera image."""

    name: str
    image: np.ndarray


def _to_uint8(image: Any) -> np.ndarray:
    if hasattr(image, "cpu"):
        image = image.cpu().numpy()
    array = np.asarray(image)
    if array.ndim == 4:
        array = array[0]
    if array.dtype != np.uint8:
        array = (np.clip(array, 0.0, 1.0) * 255).astype(np.uint8)
    return array


def _resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.array(
        Image.fromarray(image).resize((width, height), Resampling.BILINEAR)
    )


def _add_label(image: np.ndarray, text: str) -> np.ndarray:
    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)
    draw.rectangle([0, 0, len(text) * 7 + 6, 15], fill=(0, 0, 0))
    draw.text((3, 2), text, fill=(255, 255, 255))
    return np.array(pil)


def _make_info_bar(width: int, step: int, reward: float, success: bool) -> np.ndarray:
    bar = np.full((INFO_BAR_H, width, 3), 20, dtype=np.uint8)
    pil = Image.fromarray(bar)
    draw = ImageDraw.Draw(pil)
    text = f"step: {step:>4d}   reward: {reward:+.4f}   success: {success}"
    color = (100, 220, 100) if success else (210, 210, 210)
    draw.text((8, (INFO_BAR_H - 11) // 2), text, fill=color)
    return np.array(pil)


def compose_frame(
    views: Sequence[CameraView],
    tile_w: int = DEFAULT_TILE_W,
    tile_h: int = DEFAULT_TILE_H,
    step: int | None = None,
    reward: float | None = None,
    success: bool | None = None,
) -> np.ndarray:
    """Tile camera views with labels, separators, and an optional info bar."""
    tiles = [
        _add_label(_resize(_to_uint8(view.image), tile_w, tile_h), view.name)
        for view in views
    ]
    if not tiles:
        raise ValueError("compose_frame requires at least one camera view")

    parts: list[np.ndarray] = []
    for index, tile in enumerate(tiles):
        if index:
            parts.append(
                np.full(
                    (tile_h, SEPARATOR_W, 3),
                    SEPARATOR_VALUE,
                    dtype=np.uint8,
                )
            )
        parts.append(tile)
    composed = np.concatenate(parts, axis=1)

    if step is not None and reward is not None and success is not None:
        composed = np.concatenate(
            [composed, _make_info_bar(composed.shape[1], step, reward, success)],
            axis=0,
        )
    return composed


__all__ = ["CameraView", "compose_frame"]
