"""Authoritative scene and metric for sorting blocks into same-color boxes."""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from tasks.assets.desk.model import (
    BLOCK_SPECS,
    BlockInstance,
    BoxInstance,
    compile_model,
)
from tasks.common.desk_success import MIN_SOLID_XY_FRACTION, placement_metrics
from tasks.common.scene_base import TaskCameraRenderer

TASK = {
    "name": "desk_sort_same_color",
    "instruction": "Place each block into the box with the same color.",
    "success_criteria": {
        "all_blocks_in_same_color_box": True,
        "one_block_per_box": True,
        "minimum_solid_xy_fraction": MIN_SOLID_XY_FRACTION,
        "all_blocks_supported_by_target_box": True,
        "no_block_contacts_table_or_robot": True,
        "all_blocks_stable": True,
    },
}

BOX_Y = 0.35
BLOCK_XY = {
    "l_block": (0.0, 0.15),
    "cuboid": (-0.08, 0.15),
    "cube": (0.0, 0.215),
}


def _x_positions(count: int, spacing: float) -> np.ndarray:
    return (np.arange(count, dtype=float) - (count - 1) / 2.0) * spacing


def target_centers(env: DeskSortSameColorEnv) -> dict[str, np.ndarray]:
    """Return the box-floor target for each block name."""
    by_color = {box.color: box for box in env.boxes}
    return {
        block.name: np.array(
            [
                *by_color[block.color].center_xy,
                0.005 + BLOCK_SPECS[block.shape]["extent_m"][2] / 2.0,
            ]
        )
        for block in env.blocks
    }


def task_info(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    boxes: tuple[BoxInstance, ...],
    blocks: tuple[BlockInstance, ...],
) -> dict:
    """Return the color assignment matrix and authoritative success."""
    metrics = placement_metrics(model, data, boxes, blocks)
    matrix = {
        block.name: {
            box.name: metrics[block.name][box.name]["in_box"] for box in boxes
        }
        for block in blocks
    }
    assignments = {}
    stable = {}
    for block in blocks:
        containing = [box for box in boxes if matrix[block.name][box.name]]
        assignments[block.name] = containing[0].name if len(containing) == 1 else None
        stable[block.name] = metrics[block.name][boxes[0].name]["stable"]

    correct = {
        block.name: bool(
            assignments[block.name]
            and next(box for box in boxes if box.name == assignments[block.name]).color
            == block.color
            and stable[block.name]
        )
        for block in blocks
    }
    occupied = {
        box.name: sum(matrix[block.name][box.name] for block in blocks) for box in boxes
    }
    success = all(correct.values()) and all(value == 1 for value in occupied.values())
    return {
        "success": bool(success),
        "num_blocks": len(blocks),
        "num_correctly_placed": int(sum(correct.values())),
        "num_wrongly_placed": int(
            sum(value is not None for value in assignments.values())
            - sum(correct.values())
        ),
        "assignments": assignments,
        "correct": correct,
        "stable": stable,
        "box_occupancy": occupied,
        "containment_matrix": matrix,
        "placement_metrics": metrics,
    }


@dataclass
class DeskSortSameColorEnv:
    model: mujoco.MjModel
    data: mujoco.MjData
    boxes: tuple[BoxInstance, ...]
    blocks: tuple[BlockInstance, ...]
    _camera_renderer: TaskCameraRenderer | None = field(default=None, init=False, repr=False)

    def get_info(self) -> dict:
        return task_info(self.model, self.data, self.boxes, self.blocks)

    def reset(self) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        return self.get_info()

    def render_cameras(self) -> dict[str, np.ndarray]:
        if self._camera_renderer is None:
            self._camera_renderer = TaskCameraRenderer(self.model)
        return self._camera_renderer.render(self.data)

    def close(self) -> None:
        if self._camera_renderer is not None:
            self._camera_renderer.close()
            self._camera_renderer = None


def make_env(
    shapes: tuple[str, ...] = ("cube", "cuboid", "l_block"),
    box_colors: tuple[str, ...] = ("red", "green", "blue"),
    block_colors: tuple[str, ...] = ("blue", "red", "green"),
) -> DeskSortSameColorEnv:
    """Construct one X=2 or X=3 same-color sorting scene."""
    count = len(shapes)
    if count not in (2, 3):
        raise ValueError("same-color sorting requires two or three blocks")
    if len(box_colors) != count or len(block_colors) != count:
        raise ValueError("shape, box-color, and block-color counts must match")
    if set(box_colors) != set(block_colors) or len(set(box_colors)) != count:
        raise ValueError("box and block colors must be the same unique set")
    if len(set(shapes)) != count:
        raise ValueError("feasibility scenes use unique block shapes")

    boxes = tuple(
        BoxInstance(f"box_{color}", "small", (float(x), BOX_Y), color)
        for x, color in zip(_x_positions(count, 0.15), box_colors, strict=True)
    )
    blocks = tuple(
        BlockInstance(
            name=f"block_{index}_{shape}",
            shape=shape,
            center_m=(
                *BLOCK_XY[shape],
                float(BLOCK_SPECS[shape]["extent_m"][2] / 2.0),
            ),
            color=color,
        )
        for index, (shape, color) in enumerate(zip(shapes, block_colors, strict=True))
    )
    model = compile_model(TASK["name"], boxes, blocks)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return DeskSortSameColorEnv(model=model, data=data, boxes=boxes, blocks=blocks)
