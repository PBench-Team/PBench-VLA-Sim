"""Frozen D1-D5 scene catalog and language instructions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SCENES_PATH = HERE / "data" / "scenes.json"
TASK_NAME = "desk01_v2"

BOX_COLORS = {"red", "yellow", "blue"}
BLOCK_COLORS = {"red", "yellow", "blue", "green", "black", "white"}
BOX_SIZES = {"large", "medium", "small"}
BLOCK_SHAPES = {"cube", "cuboid", "l_block"}

BOX_OUTER_X_M = {"large": 0.300, "medium": 0.200, "small": 0.100}
BOX_OUTER_Y_M = {"large": 0.200, "medium": 0.200, "small": 0.100}
BOX_CAPACITY = {"large": 4, "medium": 3, "small": 2}
BLOCK_EXTENT_XY_M = {
    "cube": (0.030, 0.030),
    "cuboid": (0.030, 0.050),
    "l_block": (0.060, 0.080),
}
SHAPE_WORDS = {
    "cube": "cube",
    "cuboid": "rectangular block",
    "l_block": "L-shaped block",
}


def _box(box_id: str) -> dict[str, str]:
    size, color = box_id.rsplit("_", 1)
    if size not in BOX_SIZES or color not in BOX_COLORS:
        raise ValueError(f"invalid DESK01 box id: {box_id!r}")
    return {"id": box_id, "size": size, "color": color}


def _block(block_id: str) -> dict[str, str]:
    shape, color = block_id.rsplit("_", 1)
    if shape not in BLOCK_SHAPES or color not in BLOCK_COLORS:
        raise ValueError(f"invalid DESK01 block id: {block_id!r}")
    return {"id": block_id, "shape": shape, "color": color}


def _expand_scene(raw: dict[str, Any]) -> dict[str, Any]:
    tasks = []
    for raw_task in raw["tasks"]:
        task: dict[str, Any] = {"targets": dict(raw_task["targets"])}
        if "blocks" in raw_task:
            task["blocks"] = [_block(block_id) for block_id in raw_task["blocks"]]
        tasks.append(task)
    return {
        "scene_id": str(raw["id"]),
        "boxes": [_box(box_id) for box_id in raw["boxes"]],
        "blocks": [_block(block_id) for block_id in raw.get("blocks", [])],
        "tasks": tasks,
    }


def task_blocks(scene: dict[str, Any], task_index: int) -> list[dict[str, str]]:
    if not 0 <= task_index < len(scene["tasks"]):
        raise IndexError(
            f"task index {task_index} is outside scene {scene['scene_id']}"
        )
    task = scene["tasks"][task_index]
    return list(task.get("blocks", scene["blocks"]))


def scene_for_task(scene: dict[str, Any], task_index: int) -> dict[str, Any]:
    """Return the task-specific asset set, notably for D4."""
    return {**scene, "blocks": task_blocks(scene, task_index)}


def _validate_scene(scene: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    scene_id = scene["scene_id"]
    boxes = scene["boxes"]
    if len({box["id"] for box in boxes}) != len(boxes):
        errors.append(f"{scene_id}: duplicate box ids")
    box_by_id = {box["id"]: box for box in boxes}
    for task_index, task in enumerate(scene["tasks"]):
        tag = f"{scene_id}/task{task_index}"
        blocks = task.get("blocks", scene["blocks"])
        block_ids = [block["id"] for block in blocks]
        if len(set(block_ids)) != len(block_ids):
            errors.append(f"{tag}: duplicate block ids")
        targets = task["targets"]
        if set(targets) != set(block_ids):
            errors.append(f"{tag}: targets must cover exactly the active blocks")
            continue
        counts: dict[str, int] = {}
        for target in targets.values():
            if target is None:
                continue
            if target not in box_by_id:
                errors.append(f"{tag}: unknown target box {target!r}")
                continue
            counts[target] = counts.get(target, 0) + 1
        for box_id, count in counts.items():
            if count > BOX_CAPACITY[box_by_id[box_id]["size"]]:
                errors.append(f"{tag}: box {box_id} exceeds its capacity")
    return errors


def load_scenes(path: Path = SCENES_PATH) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    scenes = [_expand_scene(raw) for raw in payload["scenes"]]
    if [scene["scene_id"] for scene in scenes] != ["D1", "D2", "D3", "D4", "D5"]:
        raise ValueError("DESK01 catalog must contain D1-D5 in order")
    errors = [error for scene in scenes for error in _validate_scene(scene)]
    if errors:
        raise ValueError("; ".join(errors))
    return scenes


def get_scene(scene_id: str, path: Path = SCENES_PATH) -> dict[str, Any]:
    for scene in load_scenes(path):
        if scene["scene_id"] == scene_id:
            return scene
    raise KeyError(f"scene {scene_id!r} is not in {path}")


def _blocks_for_targets(
    scene: dict[str, Any], targets: dict[str, str | None]
) -> list[dict[str, str]]:
    known = {
        block["id"]: block
        for block in (
            *scene.get("blocks", []),
            *(block for task in scene["tasks"] for block in task.get("blocks", [])),
        )
    }
    return [known.get(block_id, _block(block_id)) for block_id in targets]


def _block_phrase(block: dict[str, str]) -> str:
    return f"{block['color']} {SHAPE_WORDS[block['shape']]}"


def _join_phrases(phrases: list[str]) -> str:
    if len(phrases) == 1:
        return phrases[0]
    if len(phrases) == 2:
        return f"{phrases[0]} and {phrases[1]}"
    return ", ".join(phrases[:-1]) + f", and {phrases[-1]}"


def build_instruction(
    scene: dict[str, Any], targets: dict[str, str | None]
) -> str:
    """Name every target box and explicitly list blocks left on the desk."""
    blocks = _blocks_for_targets(scene, targets)
    clauses = []
    for box in scene["boxes"]:
        members = [
            block for block in blocks if targets.get(block["id"]) == box["id"]
        ]
        if members:
            subject = _join_phrases([_block_phrase(block) for block in members])
            clauses.append(f"{subject} into the {box['size']} {box['color']} box")
    if len(clauses) == 2 and any(" and " in clause for clause in clauses):
        body = f"{clauses[0]}, and {clauses[1]}"
    else:
        body = _join_phrases(clauses) if clauses else ""
    text = f"Place {body}" if body else ""
    leftovers = [block for block in blocks if targets.get(block["id"]) is None]
    if leftovers:
        phrase = _join_phrases([_block_phrase(block) for block in leftovers])
        text += (
            f", and leave {phrase} on the desk"
            if text
            else f"Leave {phrase} on the desk"
        )
    return text


__all__ = [
    "BLOCK_EXTENT_XY_M",
    "BOX_OUTER_X_M",
    "BOX_OUTER_Y_M",
    "SCENES_PATH",
    "TASK_NAME",
    "build_instruction",
    "get_scene",
    "load_scenes",
    "scene_for_task",
    "task_blocks",
]
