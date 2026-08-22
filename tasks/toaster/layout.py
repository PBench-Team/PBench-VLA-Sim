"""Numbered fixed layouts for the toaster scene."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from tasks.assets.toaster.model import ToasterScene

LAYOUT_IDS = (0, 1, 2, 3)
DEFAULT_LAYOUT_ID = 0

# Image order supplied for the physical 450 x 450 mm perforated work surface.
# +X points right and +Y points away from the robot (toward the image top).
TOASTER_LAYOUTS: Mapping[int, ToasterScene] = MappingProxyType(
    {
        0: ToasterScene(
            toaster_center_xy_m=(0.110, 0.345),
            bread_box_center_m=(-0.120, 0.315, 0.005),
        ),
        1: ToasterScene(
            toaster_center_xy_m=(0.075, 0.350),
            bread_box_center_m=(-0.155, 0.210, 0.005),
        ),
        2: ToasterScene(
            toaster_center_xy_m=(0.075, 0.345),
            bread_box_center_m=(0.145, 0.155, 0.005),
        ),
        3: ToasterScene(
            toaster_center_xy_m=(-0.050, 0.350),
            bread_box_center_m=(0.145, 0.305, 0.005),
        ),
    }
)

def scene_for_layout(layout_id: int) -> ToasterScene:
    """Return the immutable scene matching an attached-image layout number."""

    if isinstance(layout_id, bool):
        raise KeyError(f"unknown toaster layout {layout_id!r}")
    try:
        return TOASTER_LAYOUTS[layout_id]
    except (KeyError, TypeError) as error:
        raise KeyError(f"unknown toaster layout {layout_id!r}") from error


def layout_id_for_scene(scene: ToasterScene) -> int:
    """Return the numbered layout owning ``scene``; reject untracked scenes."""

    for layout_id, candidate in TOASTER_LAYOUTS.items():
        if scene == candidate:
            return layout_id
    raise KeyError("toaster scene is not one of the four numbered layouts")


__all__ = [
    "DEFAULT_LAYOUT_ID",
    "LAYOUT_IDS",
    "TOASTER_LAYOUTS",
    "layout_id_for_scene",
    "scene_for_layout",
]
