"""Fixed-box layout geometry for the simplified DESK01 collection mode."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from tasks.desk01.catalog import BOX_OUTER_X_M, BOX_OUTER_Y_M
from tasks.desk01.layout import (
    ASSET_CLEARANCE_M,
    TABLE_EDGE_CLEARANCE_M,
    TABLE_X_BOUNDS_M,
    TABLE_Y_BOUNDS_M,
    AssetPlacement,
    placement_corners,
)

FAR_EDGE_CLEARANCE_M = 0.080
BOX_GAP_M = 0.080


def fixed_box_placements(scene: dict[str, Any]) -> tuple[AssetPlacement, ...]:
    """Place a centered row of zero-yaw boxes against the far table edge."""
    boxes = scene["boxes"]
    widths = [BOX_OUTER_X_M[box["size"]] for box in boxes]
    row_width = sum(widths) + BOX_GAP_M * max(0, len(widths) - 1)
    available_width = (
        TABLE_X_BOUNDS_M[1]
        - TABLE_X_BOUNDS_M[0]
        - 2.0 * TABLE_EDGE_CLEARANCE_M
    )
    if row_width > available_width + 1e-12:
        raise ValueError(
            f"scene {scene['scene_id']!r} fixed box row needs "
            f"{row_width:.3f} m but only {available_width:.3f} m is available"
        )

    cursor = -row_width / 2.0
    placements = []
    for box, width in zip(boxes, widths, strict=True):
        depth = BOX_OUTER_Y_M[box["size"]]
        center_x = round(cursor + width / 2.0, 12)
        center_y = round(
            TABLE_Y_BOUNDS_M[1] - FAR_EDGE_CLEARANCE_M - depth / 2.0,
            12,
        )
        placements.append(
            AssetPlacement(
                asset_id=box["id"],
                role="box",
                center_m=(center_x, center_y, 0.0),
                yaw_rad=0.0,
            )
        )
        cursor += width + BOX_GAP_M
    return tuple(placements)


def block_region_y_max(scene: dict[str, Any]) -> float:
    """Return the farthest allowed block footprint coordinate in world Y."""
    boxes = fixed_box_placements(scene)
    front_edges = (
        placement.center_m[1] - BOX_OUTER_Y_M[box["size"]] / 2.0
        for placement, box in zip(boxes, scene["boxes"], strict=True)
    )
    return min(front_edges) - ASSET_CLEARANCE_M


def block_fits_foreground(
    placement: AssetPlacement,
    attrs: dict[str, str],
    y_max: float,
) -> bool:
    """Require every exact footprint corner to remain in front of the boxes."""
    return bool(
        all(
            np.all(corners[:, 1] <= y_max + 1e-12)
            for corners in placement_corners(placement, attrs)
        )
    )


def validate_simple_layout(
    scene: dict[str, Any],
    boxes: Sequence[AssetPlacement],
    blocks: Sequence[AssetPlacement],
) -> list[str]:
    """Validate the fixed boxes and foreground-only block contract."""
    errors: list[str] = []
    expected_boxes = fixed_box_placements(scene)
    if tuple(boxes) != expected_boxes:
        errors.append("fixed_boxes: box placements do not match the simple layout")

    attrs_by_id = {block["id"]: block for block in scene["blocks"]}
    y_max = block_region_y_max(scene)
    for block in blocks:
        attrs = attrs_by_id.get(block.asset_id)
        if attrs is not None and not block_fits_foreground(block, attrs, y_max):
            errors.append(
                f"{block.asset_id}: footprint exceeds fixed_boxes foreground "
                f"limit y={y_max:.3f} m"
            )
    return errors


__all__ = [
    "BOX_GAP_M",
    "FAR_EDGE_CLEARANCE_M",
    "block_fits_foreground",
    "block_region_y_max",
    "fixed_box_placements",
    "validate_simple_layout",
]
