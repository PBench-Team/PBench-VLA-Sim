"""Five shared scene poses, one per numbered layout.

toaster_v2 freezes the registered furniture and warps the tool.  This package
keeps one toaster XY and one container XY per layout, and one table height
shared by all five.  Every clip of a layout uses the same scene; there is no
per-episode pose.  A missed grasp moves the seated slice, not the furniture.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from tasks.assets.toaster.model import ToasterScene
from tasks.toaster_v2.ids import LAYOUT_IDS
from tasks.toaster_v2.layout import scene_for_layout as registered_scene
from tasks.toaster_v2.layout import shifted_scene
from tasks.toaster_v3.bread import BreadShift
from tasks.toaster_v3.pose import PoseShift

# Frozen millimetre shift off the v2 registered pose.  One pose per numbered
# layout, shared by every clip of that layout.  Table height may only stay or
# drop (SHARED_TABLE_Z_M <= 0); raising clamps to 0.  Joint (x, y, z) search
# on 0..-20 mm / 4 mm plus 1 mm refine locked z=0; XY and bread from combo
# descent.  44/82 on the covered slice.
# Evidence: artifacts/tasks/toaster_v3/202608302132_search_xyz32_covered/
LAYOUT_SHIFTS: Mapping[int, PoseShift] = MappingProxyType(
    {
        0: PoseShift(
            toaster_xy_m=(-0.0090, 0.0060),
            container_xy_m=(0.0000, 0.0000),
            table_z_m=0.0000,
        ),
        1: PoseShift(
            toaster_xy_m=(-0.0030, 0.0010),
            container_xy_m=(0.0000, 0.0000),
            table_z_m=0.0000,
        ),
        2: PoseShift(
            toaster_xy_m=(0.0000, 0.0000),
            container_xy_m=(0.0000, 0.0000),
            table_z_m=0.0000,
        ),
        3: PoseShift(
            toaster_xy_m=(0.0020, -0.0010),
            container_xy_m=(-0.0080, -0.0050),
            table_z_m=0.0000,
        ),
        4: PoseShift(
            toaster_xy_m=(-0.0110, 0.0000),
            container_xy_m=(0.0030, 0.0030),
            table_z_m=0.0000,
        ),
    }
)

# One table height for every numbered layout, baked into LAYOUT_SHIFTS.
SHARED_TABLE_Z_M: float | None = 0.0000

# Shared slice-frame bread offset per layout.  Grasp-side search only.
LAYOUT_BREAD_SHIFTS: Mapping[int, BreadShift] = MappingProxyType(
    {
        0: BreadShift(),
        1: BreadShift(container_along_m=-0.0030),
        2: BreadShift(),
        3: BreadShift(slot_along_m=-0.0010, container_along_m=0.0070),
        4: BreadShift(slot_along_m=-0.0010),
    }
)


def layout_shift(layout_id: int) -> PoseShift:
    """Return the frozen shared shift for one numbered layout."""

    if isinstance(layout_id, bool) or layout_id not in LAYOUT_SHIFTS:
        raise KeyError(f"unknown toaster layout {layout_id!r}")
    pose = LAYOUT_SHIFTS[layout_id]
    if SHARED_TABLE_Z_M is None:
        return pose
    return pose.with_table_z(SHARED_TABLE_Z_M)


def layout_bread(layout_id: int) -> BreadShift:
    """Return the frozen bread offset for one numbered layout."""

    if isinstance(layout_id, bool) or layout_id not in LAYOUT_BREAD_SHIFTS:
        raise KeyError(f"unknown toaster layout {layout_id!r}")
    return LAYOUT_BREAD_SHIFTS[layout_id]


def table_z_is_shared() -> bool:
    if SHARED_TABLE_Z_M is not None:
        return True
    return len({pose.table_z_m for pose in LAYOUT_SHIFTS.values()}) == 1


def scene_for_pose(layout_id: int, pose: PoseShift | None = None) -> ToasterScene:
    """Registered layout, optionally translated in the table plane."""

    if pose is None:
        return registered_scene(layout_id)
    pose = pose.clamped().rounded()
    if pose.toaster_xy_m == (0.0, 0.0) and pose.container_xy_m == (0.0, 0.0):
        return registered_scene(layout_id)
    return shifted_scene(
        layout_id,
        toaster_shift_m=pose.toaster_xy_m,
        container_shift_m=pose.container_xy_m,
    )


def scene_for_layout(layout_id: int) -> ToasterScene:
    """Frozen v3 scene for this numbered layout (XY only; table z is on the env)."""

    return scene_for_pose(layout_id, layout_shift(layout_id))


__all__ = [
    "LAYOUT_BREAD_SHIFTS",
    "LAYOUT_IDS",
    "LAYOUT_SHIFTS",
    "SHARED_TABLE_Z_M",
    "layout_bread",
    "layout_shift",
    "scene_for_layout",
    "scene_for_pose",
    "table_z_is_shared",
]
