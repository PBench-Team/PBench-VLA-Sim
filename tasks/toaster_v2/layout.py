"""Five frozen toaster / container poses, one per real-dataset layout.

The numbered scenes are the only legal placements.  They may be fine-tuned so
that replayed real trajectories meet the simulated objects, but the result is
still five poses: never a per-episode scene.  What is left after that is fixed
per episode on the trajectory or the bread, not by moving the furniture.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType

from tasks.assets.toaster.model import ToasterScene
from tasks.toaster_v2.ids import LAYOUT_IDS

DEFAULT_LAYOUT_ID = 0

# Nearest-anchor match must still split layout2 from layout4 (57 mm toaster x).
LAYOUT_MATCH_TOLERANCE_M = 0.050

# Registered against toaster_v21, then refit 2026-11-03 for the v1 robot: the open-loop
# replay of every real episode (delayed pos_action, production home) was searched per
# layout and confirmed on a +-5 mm grid (artifacts/tasks/toaster_v2/real2sim/01_baseline,
# 215/430 passing; no +-5 mm neighbour scores higher).  Refit moved the furniture 5-20 mm away from
# the robot (y); the old values are in that directory's base_t2c1.json offsets.
# Toasters refit again 2026-11-05 for the series link compliance (so101.xml *_flex): layout0
# (-5, +5) mm, layouts 1 and 2 (+10, 0) mm, bread boxes unchanged; 242 -> 280/430 passing in the
# fit (271 in the production rerun), no +-5 mm neighbour scores higher
# (artifacts/tasks/toaster_v2/202611051400_series_compliance).
TOASTER_LAYOUTS: Mapping[int, ToasterScene] = MappingProxyType(
    {
        0: ToasterScene(
            toaster_center_xy_m=(0.129, 0.341),
            bread_box_center_m=(-0.116, 0.280, 0.005),
        ),
        1: ToasterScene(
            toaster_center_xy_m=(0.085, 0.347),
            bread_box_center_m=(-0.148, 0.185, 0.005),
        ),
        2: ToasterScene(
            toaster_center_xy_m=(0.085, 0.350),
            bread_box_center_m=(0.166, 0.164, 0.005),
        ),
        3: ToasterScene(
            toaster_center_xy_m=(-0.055, 0.337),
            bread_box_center_m=(0.150, 0.263, 0.005),
        ),
        4: ToasterScene(
            toaster_center_xy_m=(0.028, 0.350),
            bread_box_center_m=(0.166, 0.144, 0.005),
        ),
    }
)

def scene_for_layout(layout_id: int) -> ToasterScene:
    """Return the frozen scene for a numbered layout."""

    if isinstance(layout_id, bool):
        raise KeyError(f"unknown toaster layout {layout_id!r}")
    try:
        return TOASTER_LAYOUTS[layout_id]
    except (KeyError, TypeError) as error:
        raise KeyError(f"unknown toaster layout {layout_id!r}") from error


def shifted_scene(
    layout_id: int,
    *,
    toaster_shift_m: tuple[float, float] = (0.0, 0.0),
    container_shift_m: tuple[float, float] = (0.0, 0.0),
) -> ToasterScene:
    """Translate one numbered layout in the table plane.

    Alignment search uses this to try a candidate.  A candidate that wins is
    written back into ``TOASTER_LAYOUTS``; it is never kept as a per-clip scene.
    """

    base = scene_for_layout(layout_id)
    return ToasterScene(
        toaster_center_xy_m=(
            base.toaster_center_xy_m[0] + float(toaster_shift_m[0]),
            base.toaster_center_xy_m[1] + float(toaster_shift_m[1]),
        ),
        toaster_yaw_rad=base.toaster_yaw_rad,
        bread_box_center_m=(
            base.bread_box_center_m[0] + float(container_shift_m[0]),
            base.bread_box_center_m[1] + float(container_shift_m[1]),
            base.bread_box_center_m[2],
        ),
        bread_box_yaw_rad=base.bread_box_yaw_rad,
    )


def _distance_m(left: ToasterScene, right: ToasterScene) -> float:
    parts = (
        left.toaster_center_xy_m[0] - right.toaster_center_xy_m[0],
        left.toaster_center_xy_m[1] - right.toaster_center_xy_m[1],
        left.bread_box_center_m[0] - right.bread_box_center_m[0],
        left.bread_box_center_m[1] - right.bread_box_center_m[1],
    )
    return math.sqrt(sum(value * value for value in parts))


def layout_id_for_scene(
    scene: ToasterScene, *, tolerance_m: float = LAYOUT_MATCH_TOLERANCE_M
) -> int:
    """Return the numbered layout ``scene`` belongs to."""

    candidates = [
        (_distance_m(scene, candidate), layout_id)
        for layout_id, candidate in TOASTER_LAYOUTS.items()
        if scene.toaster_yaw_rad == candidate.toaster_yaw_rad
        and scene.bread_box_yaw_rad == candidate.bread_box_yaw_rad
        and scene.bread_box_center_m[2] == candidate.bread_box_center_m[2]
    ]
    if not candidates:
        raise KeyError("toaster scene is not one of the numbered layouts")
    distance, layout_id = min(candidates)
    if distance > tolerance_m:
        raise KeyError(
            "toaster scene is not one of the numbered layouts: nearest is "
            f"layout{layout_id} at {distance * 1000.0:.1f} mm, over the "
            f"{tolerance_m * 1000.0:.0f} mm tolerance"
        )
    return layout_id


__all__ = [
    "DEFAULT_LAYOUT_ID",
    "LAYOUT_IDS",
    "LAYOUT_MATCH_TOLERANCE_M",
    "TOASTER_LAYOUTS",
    "layout_id_for_scene",
    "scene_for_layout",
    "shifted_scene",
]
