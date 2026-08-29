"""Five frozen toaster / container poses, one per real-dataset layout.

The numbered scenes are the only legal placements.  They may be fine-tuned so
that real trajectories meet the simulated objects, but the result is still five
poses: never a per-episode or per-clip scene.  Trajectory residuals after that
are handled by ``replay.correction``, not by moving the furniture.
"""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import Mapping

import numpy as np

from tasks.assets.toaster.model import ToasterScene
from tasks.toaster_v2.ids import LAYOUT_IDS

DEFAULT_LAYOUT_ID = 0
OBJECTS = ("toaster", "container")

# Nearest-anchor match must still split layout2 from layout4 (47 mm toaster x).
LAYOUT_MATCH_TOLERANCE_M = 0.050

# Registered against toaster_v21.  These are the starting point for v2; a later
# fine-tune may shift them by a few millimetres, then freeze the new five
# values in place of these.  Evidence for the current numbers:
# artifacts/tasks/toaster/202608261241_real_sim_layout_gap/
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
        4: ToasterScene(
            toaster_center_xy_m=(0.028, 0.330),
            bread_box_center_m=(0.166, 0.144, 0.005),
        ),
    }
)

# Shared tool residual per layout, applied to every clip of that layout.
# Median of the two baseline-task historical furniture biases, in metres.
# Evidence: artifacts/tasks/toaster_v2/202608291915_baseline_align/fit.json
LAYOUT_RESIDUAL_M: Mapping[int, Mapping[str, tuple[float, float, float]]] = (
    MappingProxyType(
        {
            0: MappingProxyType(
                {
                    "toaster": (-0.0045, -0.0020, 0.0000),
                    "container": (-0.0025, -0.0050, -0.0040),
                }
            ),
            1: MappingProxyType(
                {
                    "toaster": (-0.0050, 0.0000, -0.0030),
                    "container": (0.0050, -0.0100, -0.0060),
                }
            ),
            2: MappingProxyType(
                {
                    "toaster": (-0.0005, -0.0045, -0.0015),
                    "container": (0.0000, 0.0015, -0.0040),
                }
            ),
            3: MappingProxyType(
                {
                    "toaster": (0.0000, 0.0000, -0.0020),
                    "container": (-0.0040, -0.0035, -0.0020),
                }
            ),
            4: MappingProxyType(
                {
                    "toaster": (0.0030, -0.0040, -0.0015),
                    "container": (-0.0080, -0.0080, -0.0080),
                }
            ),
        }
    )
)


def scene_for_layout(layout_id: int) -> ToasterScene:
    """Return the frozen scene for a numbered layout."""

    if isinstance(layout_id, bool):
        raise KeyError(f"unknown toaster layout {layout_id!r}")
    try:
        return TOASTER_LAYOUTS[layout_id]
    except (KeyError, TypeError) as error:
        raise KeyError(f"unknown toaster layout {layout_id!r}") from error


def object_residual_m(layout_id: int) -> dict[str, np.ndarray]:
    """Shared xyz tool residual for every clip of this layout, in metres."""

    if isinstance(layout_id, bool) or layout_id not in LAYOUT_RESIDUAL_M:
        raise KeyError(f"unknown toaster layout {layout_id!r}")
    residual = LAYOUT_RESIDUAL_M[layout_id]
    return {owner: np.asarray(residual[owner], dtype=float) for owner in OBJECTS}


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
    "LAYOUT_RESIDUAL_M",
    "OBJECTS",
    "TOASTER_LAYOUTS",
    "layout_id_for_scene",
    "object_residual_m",
    "scene_for_layout",
    "shifted_scene",
]
