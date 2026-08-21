"""容器无关的「物体是否被放进容器」度量。

这里只做几何与接触推理，不认识任何具体资产：容器由开口中心、局部半尺寸和 yaw 描述，
同时兼容旧的世界轴 ``bounds``；物体由 body 名描述。desk 的盒/块语义在
``tasks/desk01_v2/success.py`` 里适配。

判定不用「AABB 完全包含」——L 形块的 AABB 是 60×80 mm，比小盒 80×80 mm 的开口还大，
完全包含判据会把合法放置判成失败。改为对碰撞基元采样求实体占比，并沿接触图确认承托。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

MIN_SOLID_XY_FRACTION = 0.5
_SAMPLES_PER_AXIS = 7
_SAMPLE_AXIS = (
    2.0 * (np.arange(_SAMPLES_PER_AXIS, dtype=float) + 0.5) / _SAMPLES_PER_AXIS
    - 1.0
)
_UNIT_BOX_SAMPLES = np.stack(
    np.meshgrid(_SAMPLE_AXIS, _SAMPLE_AXIS, _SAMPLE_AXIS, indexing="ij"), axis=-1
).reshape(-1, 3)
_AABB_CORNER_SIGNS = np.array(
    [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
)


def collision_geoms(model: mujoco.MjModel, body_name: str) -> list[int]:
    """返回该 body 上参与碰撞的 geom id。"""
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    return [
        geom
        for geom in range(model.ngeom)
        if model.geom_bodyid[geom] == body and model.geom_contype[geom] != 0
    ]


def body_aabb(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """返回该 body 全部碰撞 geom 在世界系下的 AABB ``(low, high)``。"""
    lows, highs = [], []
    for geom in collision_geoms(model, body_name):
        center, half = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
        corners = center + half * _AABB_CORNER_SIGNS
        rotation = np.asarray(data.geom_xmat[geom], dtype=float).reshape(3, 3)
        world = corners @ rotation.T + np.asarray(data.geom_xpos[geom], dtype=float)
        lows.append(world.min(axis=0))
        highs.append(world.max(axis=0))
    if not lows:
        raise ValueError(f"body {body_name!r} 没有碰撞基元")
    return np.min(lows, axis=0), np.max(highs, axis=0)


def solid_fractions(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    bounds: Mapping[str, Any],
) -> tuple[float, float]:
    """估算物体实体在容器开口俯视投影内的占比，以及其中位于开口平面以下的占比。

    对每个碰撞基元做体素采样，按基元体积加权。要求碰撞基元是 box。
    """
    xy_fractions = []
    below_rim_fractions = []
    volumes = []
    for geom in collision_geoms(model, body_name):
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError("实体占比采样要求碰撞基元为 box")
        size = np.asarray(model.geom_size[geom], dtype=float).copy()
        rotation = np.asarray(data.geom_xmat[geom], dtype=float).reshape(3, 3).copy()
        position = np.asarray(data.geom_xpos[geom], dtype=float).copy()
        if not (
            np.all(np.isfinite(size))
            and np.all(np.isfinite(rotation))
            and np.all(np.isfinite(position))
        ):
            raise FloatingPointError(f"碰撞 geom {geom} 位姿含非有限值")
        world = (_UNIT_BOX_SAMPLES * size) @ rotation.T + position
        inside_xy = inside_container_xy(world[:, :2], bounds)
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
        raise ValueError(f"body {body_name!r} 没有碰撞基元")
    return (
        float(np.average(xy_fractions, weights=volumes)),
        float(np.average(below_rim_fractions, weights=volumes)),
    )


def inside_container_xy(
    points_xy: np.ndarray,
    bounds: Mapping[str, Any],
) -> np.ndarray:
    """Return whether world XY points lie inside an axis-aligned or yawed opening."""
    points = np.asarray(points_xy, dtype=float)
    if "center_xy_m" not in bounds:
        return (
            (bounds["x_min"] <= points[:, 0])
            & (points[:, 0] <= bounds["x_max"])
            & (bounds["y_min"] <= points[:, 1])
            & (points[:, 1] <= bounds["y_max"])
        )

    center = np.asarray(bounds["center_xy_m"], dtype=float)
    half = np.asarray(bounds["half_opening_xy_m"], dtype=float)
    yaw = float(bounds.get("yaw_rad", 0.0))
    c, s = np.cos(yaw), np.sin(yaw)
    world_to_local = np.array([[c, s], [-s, c]])
    local = (points - center) @ world_to_local.T
    return np.all(np.abs(local) <= half + 1e-12, axis=1)


def contact_context(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    container_names: Sequence[str],
    item_names: Sequence[str],
    *,
    support_geom: str = "table",
) -> tuple[dict[str, set[str]], dict[str, bool], dict[str, bool]]:
    """沿接触图判断每个容器直接或间接承托了哪些物体。

    返回 ``(supported, support_geom_contact, external_contact)``：

    - ``supported``：容器名 → 由它经物体堆叠链承托的物体名集合
    - ``support_geom_contact``：物体名 → 是否仍接触 ``support_geom``（如桌面）
    - ``external_contact``：物体名 → 是否接触任务之外的实体（机械臂等），用于判断是否已松手
    """
    item_bodies = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in item_names
    }
    container_bodies = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in container_names
    }
    task_bodies = set(item_bodies.values()) | set(container_bodies.values())
    support = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, support_geom)
    graph: dict[int, set[int]] = {}
    support_contact = {name: False for name in item_names}
    external_contact = {name: False for name in item_names}

    for index in range(data.ncon):
        contact = data.contact[index]
        geoms = (int(contact.geom1), int(contact.geom2))
        bodies = tuple(int(model.geom_bodyid[geom]) for geom in geoms)
        if bodies[0] in task_bodies and bodies[1] in task_bodies:
            graph.setdefault(bodies[0], set()).add(bodies[1])
            graph.setdefault(bodies[1], set()).add(bodies[0])
        for name, body in item_bodies.items():
            if body not in bodies:
                continue
            other_index = 1 if bodies[0] == body else 0
            other_geom = geoms[other_index]
            other_body = bodies[other_index]
            support_contact[name] |= other_geom == support
            external_contact[name] |= (
                other_geom != support and other_body not in task_bodies
            )

    supported: dict[str, set[str]] = {}
    item_body_set = set(item_bodies.values())
    for container_name, container_body in container_bodies.items():
        allowed = item_body_set | {container_body}
        visited = {container_body}
        frontier = [container_body]
        while frontier:
            current = frontier.pop()
            for neighbor in graph.get(current, ()):
                if neighbor in allowed and neighbor not in visited:
                    visited.add(neighbor)
                    frontier.append(neighbor)
        supported[container_name] = {
            name for name, body in item_bodies.items() if body in visited
        }
    return supported, support_contact, external_contact


def containment_metrics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    containers: Mapping[str, Mapping[str, float]],
    items: Sequence[str],
    *,
    min_solid_xy_fraction: float = MIN_SOLID_XY_FRACTION,
    support_geom: str = "table",
) -> dict[str, dict[str, dict]]:
    """返回每个 (物体, 容器) 组合的承托感知放置指标。

    ``containers`` 为容器名 → 内腔描述。推荐字段是
    ``center_xy_m/half_opening_xy_m/yaw_rad/bottom_z/rim_z``；旧的
    ``x_min/x_max/y_min/y_max`` 仍受支持。
    ``contained`` 是总判据：质心落在开口俯视投影内、实体占比达标、被该容器承托、
    不再接触支撑面、已脱离机械臂，且已静止。
    """
    mujoco.mj_forward(model, data)
    supported, support_contact, external_contact = contact_context(
        model, data, list(containers), items, support_geom=support_geom
    )
    result: dict[str, dict[str, dict]] = {}
    for item in items:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, item)
        center = np.asarray(data.xipos[body], dtype=float)
        low, high = body_aabb(model, data, item)
        speed = float(np.linalg.norm(data.cvel[body, 3:]))
        angular_speed = float(np.linalg.norm(data.cvel[body, :3]))
        stable = speed <= 0.05 and angular_speed <= 0.5
        result[item] = {}
        for container, bounds in containers.items():
            center_inside = bool(inside_container_xy(center[None, :2], bounds)[0])
            solid_xy_fraction, solid_below_rim_fraction = solid_fractions(
                model, data, item, bounds
            )
            supported_by_container = item in supported[container]
            released = not external_contact[item]
            result[item][container] = {
                "contained": bool(
                    center_inside
                    and solid_xy_fraction >= min_solid_xy_fraction
                    and supported_by_container
                    and not support_contact[item]
                    and released
                    and stable
                ),
                "center_xy_inside": center_inside,
                "solid_xy_fraction": solid_xy_fraction,
                "solid_below_rim_fraction": solid_below_rim_fraction,
                "minimum_solid_xy_fraction": min_solid_xy_fraction,
                "supported_by_container": supported_by_container,
                "support_geom_contact": support_contact[item],
                "external_contact": external_contact[item],
                "released": released,
                "stable": stable,
                "speed_m_s": speed,
                "angular_speed_rad_s": angular_speed,
                "center_m": center.tolist(),
                "aabb_m": {"min": low.tolist(), "max": high.tolist()},
            }
    return result
