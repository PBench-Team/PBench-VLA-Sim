"""Loose, support-aware placement metrics for DESK_STL tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np

from tasks.assets.desk.model import (
    BlockInstance,
    BoxInstance,
    body_aabb,
    box_interior,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

MIN_SOLID_XY_FRACTION = 0.5
_SAMPLES_PER_AXIS = 7
_SAMPLE_AXIS = (
    2.0 * (np.arange(_SAMPLES_PER_AXIS, dtype=float) + 0.5) / _SAMPLES_PER_AXIS
    - 1.0
)
_UNIT_BOX_SAMPLES = np.stack(
    np.meshgrid(_SAMPLE_AXIS, _SAMPLE_AXIS, _SAMPLE_AXIS, indexing="ij"), axis=-1
).reshape(-1, 3)


def _collision_geoms(model: mujoco.MjModel, body_name: str) -> list[int]:
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    return [
        geom
        for geom in range(model.ngeom)
        if model.geom_bodyid[geom] == body and model.geom_contype[geom] != 0
    ]


def _solid_fractions(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    bounds: dict[str, float],
) -> tuple[float, float]:
    """Estimate solid volume above the opening and below the rim."""
    xy_fractions = []
    below_rim_fractions = []
    volumes = []
    for geom in _collision_geoms(model, body_name):
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError("desk placement sampling expects box collision primitives")
        size = np.asarray(model.geom_size[geom], dtype=float).copy()
        rotation = np.asarray(data.geom_xmat[geom], dtype=float).reshape(3, 3).copy()
        position = np.asarray(data.geom_xpos[geom], dtype=float).copy()
        if not (
            np.all(np.isfinite(size))
            and np.all(np.isfinite(rotation))
            and np.all(np.isfinite(position))
        ):
            raise FloatingPointError(f"non-finite pose for collision geom {geom}")
        world = (_UNIT_BOX_SAMPLES * size) @ rotation.T + position
        inside_xy = (
            (bounds["x_min"] <= world[:, 0])
            & (world[:, 0] <= bounds["x_max"])
            & (bounds["y_min"] <= world[:, 1])
            & (world[:, 1] <= bounds["y_max"])
        )
        xy_fractions.append(float(np.mean(inside_xy)))
        below_rim_fractions.append(
            float(
                np.mean(
                    inside_xy
                    & (bounds["bottom_z"] <= world[:, 2])
                    & (world[:, 2] <= bounds["rim_z"])
                )
            )
        )
        volumes.append(float(np.prod(2.0 * size)))
    if not volumes:
        raise ValueError(f"body {body_name!r} has no collision primitives")
    return (
        float(np.average(xy_fractions, weights=volumes)),
        float(np.average(below_rim_fractions, weights=volumes)),
    )


def _contact_context(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    boxes: Sequence[BoxInstance],
    blocks: Sequence[BlockInstance],
) -> tuple[dict[str, set[str]], dict[str, bool], dict[str, bool]]:
    block_bodies = {
        block.name: mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, block.name
        )
        for block in blocks
    }
    box_bodies = {
        box.name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, box.name)
        for box in boxes
    }
    task_bodies = set(block_bodies.values()) | set(box_bodies.values())
    table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    graph: dict[int, set[int]] = {}
    table_contact = {block.name: False for block in blocks}
    robot_contact = {block.name: False for block in blocks}

    for index in range(data.ncon):
        contact = data.contact[index]
        geoms = (int(contact.geom1), int(contact.geom2))
        bodies = tuple(int(model.geom_bodyid[geom]) for geom in geoms)
        if bodies[0] in task_bodies and bodies[1] in task_bodies:
            graph.setdefault(bodies[0], set()).add(bodies[1])
            graph.setdefault(bodies[1], set()).add(bodies[0])
        for name, body in block_bodies.items():
            if body not in bodies:
                continue
            other_index = 1 if bodies[0] == body else 0
            other_geom = geoms[other_index]
            other_body = bodies[other_index]
            table_contact[name] |= other_geom == table
            robot_contact[name] |= (
                other_geom != table and other_body not in task_bodies
            )

    supported: dict[str, set[str]] = {}
    block_body_set = set(block_bodies.values())
    for box_name, box_body in box_bodies.items():
        allowed = block_body_set | {box_body}
        visited = {box_body}
        frontier = [box_body]
        while frontier:
            current = frontier.pop()
            for neighbor in graph.get(current, ()):
                if neighbor in allowed and neighbor not in visited:
                    visited.add(neighbor)
                    frontier.append(neighbor)
        supported[box_name] = {
            name for name, body in block_bodies.items() if body in visited
        }
    return supported, table_contact, robot_contact


def placement_metrics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    boxes: Sequence[BoxInstance],
    blocks: Sequence[BlockInstance],
    min_solid_xy_fraction: float = MIN_SOLID_XY_FRACTION,
) -> dict[str, dict[str, dict]]:
    """Return support-aware placement metrics for every block-box pair."""
    mujoco.mj_forward(model, data)
    supported, table_contact, robot_contact = _contact_context(
        model, data, boxes, blocks
    )
    result: dict[str, dict[str, dict]] = {}
    for block in blocks:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, block.name)
        center = np.asarray(data.xipos[body], dtype=float)
        low, high = body_aabb(model, data, block.name)
        speed = float(np.linalg.norm(data.cvel[body, 3:]))
        angular_speed = float(np.linalg.norm(data.cvel[body, :3]))
        stable = speed <= 0.05 and angular_speed <= 0.5
        result[block.name] = {}
        for box in boxes:
            bounds = box_interior(box, clearance_m=0.0)
            strict_bounds = box_interior(box, clearance_m=0.001)
            center_inside = bool(
                bounds["x_min"] <= center[0] <= bounds["x_max"]
                and bounds["y_min"] <= center[1] <= bounds["y_max"]
            )
            solid_xy_fraction, solid_below_rim_fraction = _solid_fractions(
                model, data, block.name, bounds
            )
            legacy_fully_inside = bool(
                strict_bounds["x_min"] <= low[0]
                and high[0] <= strict_bounds["x_max"]
                and strict_bounds["y_min"] <= low[1]
                and high[1] <= strict_bounds["y_max"]
                and strict_bounds["bottom_z"] - 0.003 <= low[2]
                and low[2] <= strict_bounds["bottom_z"] + 0.010
            )
            supported_by_box = block.name in supported[box.name]
            released = not robot_contact[block.name]
            in_box = bool(
                center_inside
                and solid_xy_fraction >= min_solid_xy_fraction
                and supported_by_box
                and not table_contact[block.name]
                and released
                and stable
            )
            result[block.name][box.name] = {
                "in_box": in_box,
                "center_xy_inside": center_inside,
                "solid_xy_fraction": solid_xy_fraction,
                "solid_below_rim_fraction": solid_below_rim_fraction,
                "minimum_solid_xy_fraction": min_solid_xy_fraction,
                "supported_by_box": supported_by_box,
                "table_contact": table_contact[block.name],
                "robot_contact": robot_contact[block.name],
                "released": released,
                "stable": stable,
                "speed_m_s": speed,
                "angular_speed_rad_s": angular_speed,
                "center_m": center.tolist(),
                "aabb_m": {"min": low.tolist(), "max": high.tolist()},
                "legacy_fully_inside": legacy_fully_inside,
            }
    return result
