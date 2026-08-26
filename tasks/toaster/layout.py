"""Numbered fixed layouts for the toaster scene."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from tasks.assets.toaster.model import ToasterScene

LAYOUT_IDS = (0, 1, 2, 3)
DEFAULT_LAYOUT_ID = 0

# Image order supplied for the physical 450 x 450 mm perforated work surface.
# +X points right and +Y points away from the robot (toward the image top).
#
# The four placements are registered against the toaster_v21 real dataset rather
# than eyeballed from the reference photographs.  Each real grasp frame is pushed
# through the simulator's own SO101 model, which puts the bread's mid-plane
# between the jaw pads; a least-squares fit over those constraints gives the
# object translation, and a replay grid search resolves the residual millimetres.
# Evidence: artifacts/tasks/toaster/202608261241_real_sim_layout_gap/
# (fit_scene.py, grid_sweep.py, eval_matrix.py).  Replaying raw real joint
# trajectories lands 37/75 transfers here versus 3/75 with the earlier
# hand-placed coordinates.
TOASTER_LAYOUTS: Mapping[int, ToasterScene] = MappingProxyType(
    {
        0: ToasterScene(
            toaster_center_xy_m=(0.124, 0.331),
            bread_box_center_m=(-0.116, 0.270, 0.005),
        ),
        1: ToasterScene(
            toaster_center_xy_m=(0.070, 0.342),
            bread_box_center_m=(-0.128, 0.165, 0.005),
        ),
        2: ToasterScene(
            toaster_center_xy_m=(0.075, 0.330),
            bread_box_center_m=(0.166, 0.144, 0.005),
        ),
        3: ToasterScene(
            toaster_center_xy_m=(-0.045, 0.327),
            bread_box_center_m=(0.140, 0.243, 0.005),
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
