"""Authoritative scene and success metric for placing all blocks in one box."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from tasks.assets.desk.model import (
    BLOCK_SPECS,
    BlockInstance,
    BoxInstance,
    box_interior,
    compile_model,
)
from tasks.common.desk_success import MIN_SOLID_XY_FRACTION, placement_metrics
from tasks.common.scene_base import TaskCameraRenderer

TASK = {
    "name": "desk_place_all",
    "instruction_template": "Place {blocks} into the {box}",
    "success_criteria": {
        "all_block_centers_over_box_opening": True,
        "minimum_solid_xy_fraction": MIN_SOLID_XY_FRACTION,
        "all_blocks_supported_by_box": True,
        "no_block_contacts_table_or_robot": True,
        "all_blocks_stable": True,
    },
}

BOX_CENTER = (0.0, 0.34)
SHAPE_COLORS = {"cube": "red", "cuboid": "yellow", "l_block": "blue"}
COLORS = ("red", "yellow", "blue")
SHAPES = ("l_block", "cuboid", "cube")
COLLECTION_BOX_KINDS = ("medium", "large")
BOX_CENTER_X_RANGE = (-0.020, 0.020)
BOX_CENTER_Y_RANGE = (0.335, 0.340)
SPAWN_CLEARANCE_M = 0.008


@dataclass(frozen=True)
class SceneSpec:
    """Fully sampled episode scene; tuple order is also the pickup order."""

    box_kind: str
    box_center: tuple[float, float]
    box_color: str
    shapes: tuple[str, ...]
    block_colors: tuple[str, ...]
    block_centers: tuple[tuple[float, float, float], ...]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable scene parameters for ``trials.jsonl``."""
        return {
            "box_kind": self.box_kind,
            "box_center_m": list(self.box_center),
            "box_color": self.box_color,
            "shapes": list(self.shapes),
            "block_colors": list(self.block_colors),
            "block_centers_m": [list(center) for center in self.block_centers],
        }


SHAPE_DESCRIPTIONS = {
    "cube": "small {color} cube",
    "cuboid": "medium {color} rectangular block",
    "l_block": "large {color} L-shaped block",
}


def scene_instruction(scene: SceneSpec) -> str:
    """Generate the only language instruction used for one sampled scene."""
    blocks = [
        SHAPE_DESCRIPTIONS[shape].format(color=color)
        for shape, color in zip(scene.shapes, scene.block_colors, strict=True)
    ]
    if len(blocks) == 1:
        block_text = blocks[0]
    elif len(blocks) == 2:
        block_text = " and ".join(blocks)
    else:
        block_text = f"{', '.join(blocks[:-1])}, and {blocks[-1]}"
    return TASK["instruction_template"].format(
        blocks=block_text,
        box=f"{scene.box_kind} {scene.box_color} box",
    )


def _footprints_overlap(
    center_a: np.ndarray,
    extent_a: np.ndarray,
    center_b: np.ndarray,
    extent_b: np.ndarray,
    clearance_m: float,
) -> bool:
    limit = 0.5 * (extent_a[:2] + extent_b[:2]) + clearance_m
    return bool(np.all(np.abs(center_a[:2] - center_b[:2]) < limit))


def _sample_block_centers(
    rng: np.random.Generator,
    box_kind: str,
    box_center: tuple[float, float],
    shapes: tuple[str, ...],
) -> tuple[tuple[float, float, float], ...]:
    if len(shapes) == 1:
        anchors = {
            "l_block": np.array([0.0, 0.155]),
            "cuboid": np.array([0.0, 0.160]),
            "cube": np.array([0.0, 0.185]),
        }
    else:
        anchors = {
            "l_block": np.array([0.0, 0.145]),
            "cuboid": np.array([-0.080, 0.150]),
            "cube": np.array([0.0, 0.210]),
        }
    box_extent = np.asarray(
        {
            "medium": (0.200, 0.200),
            "large": (0.300, 0.200),
        }[box_kind],
        dtype=float,
    )
    box_xy = np.asarray(box_center, dtype=float)

    for _ in range(200):
        candidates: list[np.ndarray] = []
        for shape in shapes:
            xy = anchors[shape] + rng.uniform(-0.008, 0.008, size=2)
            extent = np.asarray(BLOCK_SPECS[shape]["extent_m"], dtype=float)
            candidates.append(np.array([xy[0], xy[1], extent[2] / 2.0]))
        if any(
            _footprints_overlap(
                center,
                np.asarray(BLOCK_SPECS[shape]["extent_m"], dtype=float),
                np.array([*box_xy, 0.0]),
                box_extent,
                SPAWN_CLEARANCE_M,
            )
            for shape, center in zip(shapes, candidates, strict=True)
        ):
            continue
        if any(
            _footprints_overlap(
                candidates[i],
                np.asarray(BLOCK_SPECS[shapes[i]]["extent_m"], dtype=float),
                candidates[j],
                np.asarray(BLOCK_SPECS[shapes[j]]["extent_m"], dtype=float),
                SPAWN_CLEARANCE_M,
            )
            for i in range(len(candidates))
            for j in range(i + 1, len(candidates))
        ):
            continue
        return tuple(tuple(float(value) for value in center) for center in candidates)
    raise RuntimeError("failed to sample non-overlapping desk_place_all positions")


def sample_scene(seed: int) -> SceneSpec:
    """Sample one reproducible S3 scene inside the S2-validated envelope."""
    rng = np.random.default_rng(seed)
    count = int(rng.integers(1, 4))
    sampled_shapes = {str(shape) for shape in rng.choice(SHAPES, size=count, replace=False)}
    # The validated near-to-far order clears the large L block before reaching
    # past it. Random order can make the wrist hit a still-unmoved foreground block.
    shapes = tuple(shape for shape in SHAPES if shape in sampled_shapes)
    box_kind = str(rng.choice(COLLECTION_BOX_KINDS))
    box_center = (
        float(rng.uniform(*BOX_CENTER_X_RANGE)),
        float(rng.uniform(*BOX_CENTER_Y_RANGE)),
    )
    block_colors = tuple(str(rng.choice(COLORS)) for _ in shapes)
    return SceneSpec(
        box_kind=box_kind,
        box_center=box_center,
        box_color=str(rng.choice(COLORS)),
        shapes=shapes,
        block_colors=block_colors,
        block_centers=_sample_block_centers(
            rng,
            box_kind,
            box_center,
            shapes,
        ),
    )


def _spawn_positions(shapes: tuple[str, ...]) -> list[tuple[float, float, float]]:
    if len(shapes) > 1:
        xy_by_shape = {
            "l_block": (0.0, 0.15),
            "cuboid": (-0.08, 0.15),
            "cube": (0.0, 0.215),
        }
        return [
            (
                *xy_by_shape[shape],
                float(BLOCK_SPECS[shape]["extent_m"][2] / 2.0),
            )
            for shape in shapes
        ]
    shape = shapes[0]
    return [(0.0, 0.15, float(BLOCK_SPECS[shape]["extent_m"][2] / 2.0))]


def target_centers(
    box_kind: str,
    shapes: tuple[str, ...],
    box_center: tuple[float, float] = BOX_CENTER,
) -> dict[str, np.ndarray]:
    """Return deterministic, non-overlapping feasibility placement slots."""
    if box_kind == "small" and len(shapes) != 1:
        raise ValueError("the small-box feasibility stratum only supports one block")
    if set(shapes) == {"cube", "cuboid", "l_block"}:
        center = np.asarray(box_center, dtype=float)
        return {
            "l_block": np.array([center[0] - 0.045, center[1], 0.020]),
            "cuboid": np.array([center[0] + 0.045, center[1] - 0.025, 0.020]),
            "cube": np.array([center[0] + 0.045, center[1] + 0.035, 0.020]),
        }
    widths = [float(BLOCK_SPECS[shape]["extent_m"][0]) for shape in shapes]
    gap = 0.015
    total = sum(widths) + gap * max(0, len(widths) - 1)
    cursor = -total / 2.0
    targets = {}
    for shape, width in zip(shapes, widths, strict=True):
        x = box_center[0] + cursor + width / 2.0
        targets[shape] = np.array([x, box_center[1], 0.005 + 0.015])
        cursor += width + gap
    return targets


def task_info(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    box: BoxInstance,
    blocks: tuple[BlockInstance, ...],
) -> dict:
    """Return per-block placement metrics and the authoritative decision."""
    metrics = placement_metrics(model, data, (box,), blocks)
    statuses = {
        block.name: metrics[block.name][box.name] for block in blocks
    }
    correctly_placed = sum(status["in_box"] for status in statuses.values())
    success = correctly_placed == len(blocks)
    return {
        "success": bool(success),
        "num_blocks": len(blocks),
        "num_correctly_placed": int(correctly_placed),
        "num_remaining": int(len(blocks) - correctly_placed),
        "box_kind": box.kind,
        "box_interior_m": box_interior(box, clearance_m=0.001),
        "blocks": statuses,
    }


@dataclass
class DeskPlaceAllEnv:
    """Compiled task scene with public reset, metric, and camera methods."""

    model: mujoco.MjModel
    data: mujoco.MjData
    box: BoxInstance
    blocks: tuple[BlockInstance, ...]
    scene_spec: SceneSpec | None = None
    _camera_renderer: TaskCameraRenderer | None = field(default=None, init=False, repr=False)

    def get_info(self) -> dict:
        """Return the authoritative task metrics for the current state."""
        return task_info(self.model, self.data, self.box, self.blocks)

    def reset(self) -> dict:
        """Reset the compiled model to its authored deterministic state."""
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        return self.get_info()

    def render_cameras(self) -> dict[str, np.ndarray]:
        """Render synchronized wrist and fixed third-person RGB frames."""
        if self._camera_renderer is None:
            self._camera_renderer = TaskCameraRenderer(self.model)
        return self._camera_renderer.render(self.data)

    def close(self) -> None:
        """Release the lazily created camera renderer."""
        if self._camera_renderer is not None:
            self._camera_renderer.close()
            self._camera_renderer = None


def make_env(
    box_kind: str = "large",
    shapes: tuple[str, ...] = ("cube", "cuboid", "l_block"),
    scene_spec: SceneSpec | None = None,
) -> DeskPlaceAllEnv:
    """Construct the only scene used by feasibility, collection, and evaluation."""
    if scene_spec is not None:
        box_kind = scene_spec.box_kind
        shapes = scene_spec.shapes
    if box_kind not in ("large", "medium", "small"):
        raise ValueError(f"unknown box kind: {box_kind!r}")
    if len(set(shapes)) != len(shapes) or not 1 <= len(shapes) <= 3:
        raise ValueError("shapes must contain one to three unique values")
    if box_kind == "small" and len(shapes) != 1:
        raise ValueError("small box is sampled only with one block")

    if scene_spec is None:
        box_center = BOX_CENTER
        box_color = "gray"
        block_colors = tuple(SHAPE_COLORS[shape] for shape in shapes)
        block_centers = tuple(_spawn_positions(shapes))
    else:
        box_center = scene_spec.box_center
        box_color = scene_spec.box_color
        block_colors = scene_spec.block_colors
        block_centers = scene_spec.block_centers
        if not (
            len(shapes) == len(block_colors) == len(block_centers)
            and all(color in COLORS for color in (box_color, *block_colors))
        ):
            raise ValueError("scene_spec has inconsistent or unsupported colors")

    box = BoxInstance("target_box", box_kind, box_center, box_color)
    blocks = tuple(
        BlockInstance(
            name=f"block_{shape}",
            shape=shape,
            center_m=center,
            color=color,
        )
        for shape, center, color in zip(
            shapes,
            block_centers,
            block_colors,
            strict=True,
        )
    )
    model = compile_model(TASK["name"], (box,), blocks)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return DeskPlaceAllEnv(
        model=model,
        data=data,
        box=box,
        blocks=blocks,
        scene_spec=scene_spec,
    )
