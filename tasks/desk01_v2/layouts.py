"""Authoritative named box layouts for DESK01 v2."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from tasks.desk01_v2.layout import AssetPlacement

# D4 places all four blocks, so the unrestricted calibrated reach disk admits
# rear-table poses that are individually reachable but rarely support a full
# four-object continuous plan. This limit applies only to the explicit
# task_layout_restricted sampling mode.
TASK_BLOCK_CENTER_Y_MAX_M = {"D4": 0.180}

# Named layouts for the D1--D5 production task. Coordinates
# are box centers in the shared table frame: x<0 is left, y=0 is the robot edge.
TASK_BOX_LAYOUTS_M: dict[str, dict[str, dict[str, tuple[float, float]]]] = {
    "D1": {
        "blue_left_red_right": {
            "small_blue": (-0.090, 0.320),
            "small_red": (0.090, 0.320),
        },
        "blue_right_red_left": {
            "small_blue": (0.090, 0.320),
            "small_red": (-0.090, 0.320),
        },
    },
    "D2": {
        "medium_left_5cm": {"medium_red": (-0.050, 0.270)},
    },
    "D3": {
        "medium_right_5cm": {"medium_blue": (0.050, 0.270)},
    },
    "D4": {
        "red_left_yellow_right": {
            "medium_red": (-0.090, 0.270),
            "small_yellow": (0.140, 0.270),
        },
        "red_right_yellow_left": {
            "medium_red": (0.090, 0.270),
            "small_yellow": (-0.140, 0.270),
        },
    },
    "D5": {
        "box_middle_right": {"medium_yellow": (0.075, 0.250)},
        "box_middle_left": {"medium_yellow": (-0.075, 0.250)},
    },
}


def task_layout_ids(scene: dict[str, Any], task_index: int) -> tuple[str, ...]:
    """Return the named box layouts allowed for one scene/task pair."""
    scene_id = scene["scene_id"]
    if scene_id == "D1":
        expected = {
            0: "blue_left_red_right",
            1: "blue_right_red_left",
        }
        try:
            return (expected[task_index],)
        except KeyError as exc:
            raise IndexError(f"D1 has no task_layout for task {task_index}") from exc
    try:
        return tuple(TASK_BOX_LAYOUTS_M[scene_id])
    except KeyError as exc:
        raise ValueError(f"scene {scene_id!r} has no task_layout definitions") from exc


def restricted_task_block_center_y_max(scene: dict[str, Any]) -> float:
    """Return the explicit center-Y ceiling for restricted task layouts."""
    scene_id = scene["scene_id"]
    try:
        return TASK_BLOCK_CENTER_Y_MAX_M[scene_id]
    except KeyError as exc:
        raise ValueError(
            f"scene {scene_id!r} has no task_layout_restricted block threshold"
        ) from exc


def task_box_placements(
    scene: dict[str, Any],
    task_index: int,
    layout_id: str | None = None,
) -> tuple[AssetPlacement, ...]:
    """Materialize one named D1--D5 box layout at zero yaw."""
    allowed = task_layout_ids(scene, task_index)
    if layout_id is None:
        if len(allowed) != 1:
            raise ValueError(
                f"scene {scene['scene_id']}/task{task_index} requires layout_id; "
                f"choose one of {allowed}"
            )
        layout_id = allowed[0]
    if layout_id not in allowed:
        raise ValueError(
            f"layout_id {layout_id!r} is invalid for "
            f"{scene['scene_id']}/task{task_index}; choose one of {allowed}"
        )
    centers = TASK_BOX_LAYOUTS_M[scene["scene_id"]][layout_id]
    expected_ids = {box["id"] for box in scene["boxes"]}
    if set(centers) != expected_ids:
        raise ValueError(
            f"layout {layout_id!r} boxes {sorted(centers)} do not match "
            f"scene boxes {sorted(expected_ids)}"
        )
    return tuple(
        AssetPlacement(
            asset_id=box["id"],
            role="box",
            center_m=(*centers[box["id"]], 0.0),
            yaw_rad=0.0,
        )
        for box in scene["boxes"]
    )


def validate_task_layout(
    scene: dict[str, Any],
    task_index: int,
    layout_id: str | None,
    boxes: Sequence[AssetPlacement],
) -> list[str]:
    """Validate that a task_layout uses its exact named fixed box poses."""
    expected = task_box_placements(scene, task_index, layout_id)
    if tuple(boxes) != expected:
        return ["task_layout: box placements do not match the named layout"]
    return []


__all__ = [
    "TASK_BLOCK_CENTER_Y_MAX_M",
    "TASK_BOX_LAYOUTS_M",
    "restricted_task_block_center_y_max",
    "task_box_placements",
    "task_layout_ids",
    "validate_task_layout",
]
