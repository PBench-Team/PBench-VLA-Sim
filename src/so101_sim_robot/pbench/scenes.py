"""Explicit-layout scene construction and live PBench condition evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from tasks.common.scene_base import TABLE_RGBA

from .layouts import yaw_from_pose


def _rgba(value: str) -> tuple[float, float, float, float]:
    parts = tuple(float(part) for part in value.split())
    if len(parts) != 4:
        raise ValueError(f"rgba must have 4 components, got {value!r}")
    return parts


# Column of the 3x3 suite: X-1 keeps the shared orange desk, X-2 gray, X-3 white.
# Gray geom is pre-divided by scene lighting so eval cameras read ~sRGB 142,141,148.
TABLE_RGBA_ORANGE = _rgba(TABLE_RGBA)
TABLE_RGBA_GRAY = (0.358, 0.359, 0.377, 1.0)
TABLE_RGBA_WHITE = (0.95, 0.95, 0.95, 1.0)
_TABLE_RGBA_BY_COLUMN = {
    "1": TABLE_RGBA_ORANGE,
    "2": TABLE_RGBA_GRAY,
    "3": TABLE_RGBA_WHITE,
}

# PBench only asks the policy to expose the drawer, so it relaxes the microwave
# task's 90 mm pull to 70 mm of the 110 mm travel.  The atomic microwave task and
# its collection contract keep tasks.microwave.success.DRAWER_OPEN_MIN_M.
PBENCH_DRAWER_OPEN_MIN_M = 0.070


def _contained_without_rest(metrics: Mapping[str, Any]) -> bool:
    """PBench place success: in the container/seat and released.  Motion is ignored."""

    if "supported_by_floor" in metrics:
        return bool(metrics["supported_by_floor"] and metrics["released"])
    if "supported_by_box" in metrics:
        return bool(
            metrics["center_xy_inside"]
            and metrics["solid_xy_fraction"]
            >= float(metrics["minimum_solid_xy_fraction"])
            and metrics["supported_by_box"]
            and not metrics["table_contact"]
            and metrics["released"]
        )
    return bool(
        metrics["center_xy_inside"]
        and metrics["solid_xy_fraction"] >= float(metrics["minimum_solid_xy_fraction"])
        and metrics["supported_by_container"]
        and not metrics["support_geom_contact"]
        and metrics["released"]
    )


def table_rgba_for_task(task_id: str) -> tuple[float, float, float, float]:
    try:
        column = task_id.split("-", 1)[1]
        return _TABLE_RGBA_BY_COLUMN[column]
    except (IndexError, KeyError) as error:
        raise ValueError(f"unknown PBench table color for {task_id!r}") from error


def _apply_table_rgba(model: mujoco.MjModel, task_id: str) -> None:
    geom = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table"))
    if geom < 0:
        raise KeyError("MuJoCo geom 'table' is missing")
    model.geom_rgba[geom] = table_rgba_for_task(task_id)


@dataclass
class _SimpleEnv:
    model: mujoco.MjModel
    data: mujoco.MjData
    _camera_renderer: Any = field(default=None, init=False, repr=False)

    def render_cameras(self) -> dict[str, Any]:
        from tasks.common.scene_base import TaskCameraRenderer

        if self._camera_renderer is None:
            self._camera_renderer = TaskCameraRenderer(self.model)
        return self._camera_renderer.render(self.data)

    def close(self) -> None:
        if self._camera_renderer is not None:
            self._camera_renderer.close()
            self._camera_renderer = None


def _body_id(model: mujoco.MjModel, name: str) -> int:
    value = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
    if value < 0:
        raise KeyError(f"MuJoCo body {name!r} is missing")
    return value


def _joint_qpos(env: Any, name: str) -> float:
    joint = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name))
    if joint < 0:
        raise KeyError(f"MuJoCo joint {name!r} is missing")
    return float(env.data.qpos[env.model.jnt_qposadr[joint]])


def _free_body_pose(env: Any, body_name: str) -> dict[str, list[float]]:
    body = _body_id(env.model, body_name)
    joint = next(
        (
            joint_id
            for joint_id in range(env.model.njnt)
            if int(env.model.jnt_bodyid[joint_id]) == body
            and int(env.model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE)
        ),
        None,
    )
    if joint is None:
        return {
            "position_m": np.asarray(env.data.xpos[body], dtype=float).tolist(),
            "quaternion_wxyz": np.asarray(env.data.xquat[body], dtype=float).tolist(),
        }
    address = int(env.model.jnt_qposadr[joint])
    return {
        "position_m": np.asarray(
            env.data.qpos[address : address + 3], dtype=float
        ).tolist(),
        "quaternion_wxyz": np.asarray(
            env.data.qpos[address + 3 : address + 7], dtype=float
        ).tolist(),
    }


def _set_free_body_pose(env: Any, body_name: str, pose: Mapping[str, Any]) -> None:
    body = _body_id(env.model, body_name)
    joint = next(
        (
            joint_id
            for joint_id in range(env.model.njnt)
            if int(env.model.jnt_bodyid[joint_id]) == body
            and int(env.model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE)
        ),
        None,
    )
    if joint is None:
        raise ValueError(f"body {body_name!r} does not have a free joint")
    qpos = int(env.model.jnt_qposadr[joint])
    dof = int(env.model.jnt_dofadr[joint])
    env.data.qpos[qpos : qpos + 3] = pose["position_m"]
    env.data.qpos[qpos + 3 : qpos + 7] = pose["quaternion_wxyz"]
    env.data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)


@dataclass
class PBenchScene:
    kind: str
    env: Any
    arm: Any
    logical_bodies: dict[str, str]
    layout: dict[str, Any]
    boxes: tuple[Any, ...] = ()
    blocks: tuple[Any, ...] = ()
    board: Any = None
    initial_heights_m: dict[str, float] = field(default_factory=dict)
    _robot_geoms_cache: set[int] | None = field(default=None, init=False, repr=False)

    @property
    def model(self) -> mujoco.MjModel:
        return self.env.model

    @property
    def data(self) -> mujoco.MjData:
        return self.env.data

    def close(self) -> None:
        self.env.close()

    def freeze_initial_state(self) -> None:
        mujoco.mj_forward(self.model, self.data)
        self.initial_heights_m = {
            logical: float(self.data.xpos[_body_id(self.model, body), 2])
            for logical, body in self.logical_bodies.items()
        }

    def object_height(self, target: str) -> float:
        return float(self.object_position(target)[2])

    def object_position(self, target: str) -> np.ndarray:
        mujoco.mj_forward(self.model, self.data)
        return np.asarray(
            self.data.xpos[_body_id(self.model, self.logical_bodies[target])],
            dtype=float,
        ).copy()

    def bread_ids(self) -> tuple[str, ...]:
        if self.kind != "toaster":
            return ()
        return tuple(self.logical_bodies)

    def bread_occupied_seats(self, target: str) -> tuple[str, ...]:
        """Seats whose collision geoms currently touch the bread.

        Floor, walls and rim all count.  This is not the place-success floor
        support check: a slice leaning on the box wall is still in that box.
        """
        if self.kind != "toaster":
            return ()
        from tasks.toaster_v2.success import seat_geometry

        mujoco.mj_forward(self.model, self.data)
        bread_body = _body_id(self.model, self.logical_bodies[target])
        occupied: list[str] = []
        for name, seat in seat_geometry(self.env).items():
            seat_geoms = seat["geoms"]
            for contact in self.data.contact:
                bodies = (
                    int(self.model.geom_bodyid[int(contact.geom1)]),
                    int(self.model.geom_bodyid[int(contact.geom2)]),
                )
                if bread_body not in bodies:
                    continue
                seat_geom = int(
                    contact.geom2 if bodies[0] == bread_body else contact.geom1
                )
                if seat_geom in seat_geoms:
                    occupied.append(name)
                    break
        return tuple(occupied)

    def bread_seat(self, target: str) -> str | None:
        occupied = self.bread_occupied_seats(target)
        return occupied[0] if occupied else None

    def _robot_geoms(self) -> set[int]:
        if self._robot_geoms_cache is None:
            base = _body_id(self.model, "base")
            robot_bodies = set()
            for candidate in range(self.model.nbody):
                cursor = candidate
                while cursor > 0:
                    if cursor == base:
                        robot_bodies.add(candidate)
                        break
                    cursor = int(self.model.body_parentid[cursor])
            self._robot_geoms_cache = {
                geom
                for geom in range(self.model.ngeom)
                if int(self.model.geom_bodyid[geom]) in robot_bodies
            }
        return self._robot_geoms_cache

    def touched(self, target: str) -> tuple[bool, dict[str, Any]]:
        mujoco.mj_forward(self.model, self.data)
        body_name = self.logical_bodies[target]
        target_geoms = self.arm.body_geoms(body_name)
        robot_geoms = self._robot_geoms()
        contacts = []
        for contact in self.data.contact:
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            if not (
                (geom1 in target_geoms and geom2 in robot_geoms)
                or (geom2 in target_geoms and geom1 in robot_geoms)
            ):
                continue
            contacts.append(
                {
                    "target_geom": mujoco.mj_id2name(
                        self.model,
                        mujoco.mjtObj.mjOBJ_GEOM,
                        geom1 if geom1 in target_geoms else geom2,
                    ),
                    "robot_geom": mujoco.mj_id2name(
                        self.model,
                        mujoco.mjtObj.mjOBJ_GEOM,
                        geom1 if geom1 in robot_geoms else geom2,
                    ),
                    "position_m": np.asarray(contact.pos, dtype=float).tolist(),
                }
            )
        return bool(contacts), {
            "target": target,
            "body": body_name,
            "contacts": contacts,
        }

    def _grasp(
        self, target: str, baseline_z_m: float | None
    ) -> tuple[bool, dict[str, Any]]:
        body_name = self.logical_bodies[target]
        body_geoms = self.arm.body_geoms(body_name)
        contacts = {"static": False, "moving": False}
        for contact in self.data.contact:
            pair = {int(contact.geom1), int(contact.geom2)}
            if not pair & body_geoms:
                continue
            for side, pads in self.arm.pads.items():
                contacts[side] |= bool(pair & set(pads))
        body = _body_id(self.model, body_name)
        baseline = (
            float(baseline_z_m)
            if baseline_z_m is not None
            else self.initial_heights_m[target]
        )
        lift_m = float(self.data.xpos[body, 2]) - baseline
        return bool(all(contacts.values()) and lift_m >= 0.005), {
            "body": body_name,
            "pad_contacts": contacts,
            "baseline_z_m": baseline,
            "lift_m": lift_m,
            "minimum_lift_m": 0.005,
        }

    def _tic_tac_toe_piece_metrics(
        self, target: str, destination: int
    ) -> dict[str, Any]:
        from tasks.common.placement import collision_geoms
        from tasks.tic_tac_toe.layout import footprint_inside_cell

        body_name = self.logical_bodies[target]
        body = _body_id(self.model, body_name)
        corners = []
        for geom in collision_geoms(self.model, body_name):
            half = np.asarray(self.model.geom_size[geom], dtype=float)
            local = np.array(
                [
                    [sx * half[0], sy * half[1], sz * half[2]]
                    for sx in (-1, 1)
                    for sy in (-1, 1)
                    for sz in (-1, 1)
                ]
            )
            rotation = np.asarray(self.data.geom_xmat[geom], dtype=float).reshape(3, 3)
            corners.extend((local @ rotation.T + self.data.geom_xpos[geom])[:, :2])
        board_body = _body_id(self.model, "board")
        board_contact = False
        robot_contact = False
        robot_bodies = set()
        base = _body_id(self.model, "base")
        for candidate in range(self.model.nbody):
            cursor = candidate
            while cursor > 0:
                if cursor == base:
                    robot_bodies.add(candidate)
                    break
                cursor = int(self.model.body_parentid[cursor])
        for contact in self.data.contact:
            bodies = {
                int(self.model.geom_bodyid[int(contact.geom1)]),
                int(self.model.geom_bodyid[int(contact.geom2)]),
            }
            if body in bodies:
                board_contact |= board_body in bodies
                robot_contact |= bool(bodies & robot_bodies)
        speed = float(np.linalg.norm(self.data.cvel[body, 3:]))
        angular_speed = float(np.linalg.norm(self.data.cvel[body, :3]))
        stable = speed <= 0.05 and angular_speed <= 0.5
        inside = footprint_inside_cell(self.board, np.asarray(corners), destination)
        return {
            "body": body_name,
            "destination_cell": destination,
            "inside_cell": inside,
            "board_contact": board_contact,
            "released": not robot_contact,
            "stable": stable,
            "speed_m_s": speed,
            "angular_speed_rad_s": angular_speed,
        }

    def board_state_preserved(self, target: str) -> dict[str, Any]:
        preplaced = {}
        board_preserved = True
        for item in self.layout["pieces"]:
            cell = item["initial_cell"]
            if item["id"] == target or cell is None:
                continue
            metrics = self._tic_tac_toe_piece_metrics(item["id"], int(cell))
            preserved = bool(
                metrics["inside_cell"]
                and metrics["board_contact"]
                and metrics["released"]
                and metrics["stable"]
            )
            metrics["preserved"] = preserved
            preplaced[item["id"]] = metrics
            board_preserved &= preserved
        return {
            "board_state_preserved": board_preserved,
            "preplaced_pieces": preplaced,
        }

    def _tic_tac_toe_place(
        self, target: str, destination: int
    ) -> tuple[bool, dict[str, Any]]:
        active = self._tic_tac_toe_piece_metrics(target, destination)
        active_success = bool(
            active["inside_cell"] and active["board_contact"] and active["released"]
        )
        board = self.board_state_preserved(target)
        return active_success, {
            "active_piece": active,
            "active_success": active_success,
            **board,
        }

    def _desk_place(self, target: str, destination: str) -> tuple[bool, dict[str, Any]]:
        from tasks.desk01_v2.success import placement_metrics

        metrics = placement_metrics(self.model, self.data, self.boxes, self.blocks)
        value = metrics[target][destination]
        return _contained_without_rest(value), value

    def _remain_on_desk(self, target: str) -> tuple[bool, dict[str, Any]]:
        from tasks.desk01_v2.success import placement_metrics

        metrics = placement_metrics(self.model, self.data, self.boxes, self.blocks)
        by_box = metrics[target]
        representative = next(iter(by_box.values()))
        success = bool(
            not any(value["in_box"] for value in by_box.values())
            and representative["table_contact"]
            and representative["released"]
            and representative["stable"]
            and not representative["robot_contact"]
        )
        return success, {"boxes": by_box, "on_desk": success}

    def _toaster_place(
        self, target: str, destination: str
    ) -> tuple[bool, dict[str, Any]]:
        from tasks.toaster_v2.success import bread_target_metrics

        body_name = self.logical_bodies[target]
        bread = body_name.removeprefix("toaster_bread_")
        metrics = bread_target_metrics(self.env, bread, destination)
        return _contained_without_rest(metrics), metrics

    def _microwave_place(self) -> tuple[bool, dict[str, Any]]:
        from tasks.microwave.success import tiramisu_placement_metrics

        metrics = tiramisu_placement_metrics(self.env)
        return _contained_without_rest(metrics), metrics

    def _front_container_has_bread(self) -> tuple[bool, dict[str, Any]]:
        candidates = {
            bread: diagnostic
            for bread in self.bread_ids()
            for success, diagnostic in [self._toaster_place(bread, "front_container")]
            if success
        }
        bound_target = (
            max(
                candidates,
                key=lambda bread: float(candidates[bread]["floor_support_fraction"]),
            )
            if candidates
            else None
        )
        return bool(bound_target), {
            "check": "front_container_has_bread",
            "destination": "front_container",
            "bound_target": bound_target,
            "selection": "maximum_floor_support_fraction",
            "candidates": candidates,
        }

    def _mechanism(self, target: str, destination: str) -> tuple[bool, dict[str, Any]]:
        if self.kind == "toaster":
            from tasks.toaster_v2.instance import ROCKER_JOINT_NAME, SLIDER_JOINT_NAME
            from tasks.toaster_v2.success import slider_endpoint, switch_endpoint

            if target == "slider":
                value = _joint_qpos(self.env, SLIDER_JOINT_NAME)
                endpoint = slider_endpoint(value)
            elif target == "switch":
                value = _joint_qpos(self.env, ROCKER_JOINT_NAME)
                endpoint = switch_endpoint(value)
            else:
                raise ValueError(f"unknown toaster mechanism {target!r}")
            return endpoint == destination, {
                "value": value,
                "endpoint": endpoint,
                "target": destination,
            }

        from tasks.microwave.success import (
            DOOR_CLOSED_MAX_RAD,
            DOOR_OPEN_MIN_RAD,
            DRAWER_CLOSED_MAX_M,
            KNOB_LEFT_MAX_RAD,
            KNOB_RIGHT_MIN_RAD,
        )

        names = {
            "door": "microwave_right_door_joint",
            "drawer": "microwave_drawer_joint",
            "knob": "microwave_lever_joint",
        }
        value = _joint_qpos(self.env, names[target])
        checks = {
            ("door", "open"): value >= DOOR_OPEN_MIN_RAD,
            ("door", "closed"): value <= DOOR_CLOSED_MAX_RAD,
            ("drawer", "open"): value >= PBENCH_DRAWER_OPEN_MIN_M,
            ("drawer", "closed"): value <= DRAWER_CLOSED_MAX_M,
            ("knob", "left"): value <= KNOB_LEFT_MAX_RAD,
            ("knob", "right"): value >= KNOB_RIGHT_MIN_RAD,
        }
        return bool(checks[(target, destination)]), {
            "value": value,
            "target": destination,
        }

    def evaluate(self, condition: Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
        mujoco.mj_forward(self.model, self.data)
        kind = condition["kind"]
        target = condition.get("target")
        destination = condition.get("destination")
        if kind == "grasp":
            baseline = condition.get("grasp_baseline_z_m")
            return self._grasp(
                str(target), None if baseline is None else float(baseline)
            )
        if kind == "place":
            if self.kind == "tic_tac_toe":
                return self._tic_tac_toe_place(str(target), int(destination))
            if self.kind == "desk":
                return self._desk_place(str(target), str(destination))
            if self.kind == "toaster":
                return self._toaster_place(str(target), str(destination))
            return self._microwave_place()
        if kind == "remain_on_desk":
            return self._remain_on_desk(str(target))
        if kind in {"mechanism", "mechanism_at"}:
            return self._mechanism(str(target), str(destination))
        if kind == "bread_at":
            return self._toaster_place(str(target), str(destination))
        if kind == "tiramisu_at":
            return self._microwave_place()
        if (
            kind == "state_check"
            and condition.get("check") == "front_container_has_bread"
        ):
            return self._front_container_has_bread()
        raise ValueError(f"unsupported PBench condition kind {kind!r}")

    def snapshot(self) -> dict[str, Any]:
        mujoco.mj_forward(self.model, self.data)
        bodies = {
            logical: _free_body_pose(self.env, body)
            for logical, body in self.logical_bodies.items()
        }
        mechanisms: dict[str, float] = {}
        if self.kind == "toaster":
            from tasks.toaster_v2.instance import ROCKER_JOINT_NAME, SLIDER_JOINT_NAME

            mechanisms = {
                "switch_qpos_rad": _joint_qpos(self.env, ROCKER_JOINT_NAME),
                "slider_qpos_m": _joint_qpos(self.env, SLIDER_JOINT_NAME),
            }
        elif self.kind == "microwave":
            mechanisms = {
                "door_angle_rad": _joint_qpos(self.env, "microwave_right_door_joint"),
                "drawer_extension_m": _joint_qpos(self.env, "microwave_drawer_joint"),
                "knob_angle_rad": _joint_qpos(self.env, "microwave_lever_joint"),
            }
        return {
            "robot_qpos_rad": np.asarray(
                self.data.qpos[self.arm.qadr], dtype=float
            ).tolist(),
            "bodies": bodies,
            "mechanisms": mechanisms,
        }


def _make_tic_tac_toe(layout: dict[str, Any]) -> PBenchScene:
    from tasks.assets.tic_tac_toe.model import (
        BoardInstance,
        PieceInstance,
        compile_model,
    )
    from tasks.common.arm import Arm
    from tasks.common.scene_base import reset_task_data

    board_pose = layout["board"]
    board = BoardInstance(
        center_xy=tuple(board_pose["position_m"][:2]),
        yaw_rad=yaw_from_pose(board_pose, "board quaternion"),
        center_z_m=float(board_pose["position_m"][2]),
    )
    pieces = tuple(
        PieceInstance(
            name=item["id"],
            side=item["color"],
            center_m=tuple(item["pose"]["position_m"]),
            initial_cell=item["initial_cell"],
            quaternion_wxyz=tuple(item["pose"]["quaternion_wxyz"]),
        )
        for item in layout["pieces"]
    )
    model = compile_model("pbench_tic_tac_toe", board, pieces)
    data = mujoco.MjData(model)
    reset_task_data(model, data)
    env = _SimpleEnv(model, data)
    return PBenchScene(
        "tic_tac_toe",
        env,
        Arm(model, data),
        {item.name: item.name for item in pieces},
        layout,
        board=board,
    )


def _make_desk(layout: dict[str, Any]) -> PBenchScene:
    from tasks.assets.desk.model import BlockInstance, BoxInstance, compile_model
    from tasks.common.arm import Arm
    from tasks.common.scene_base import reset_task_data

    boxes = tuple(
        BoxInstance(
            name=item["id"],
            kind=item["size"],
            center_xy=tuple(item["pose"]["position_m"][:2]),
            color=item["color"],
            yaw_rad=yaw_from_pose(item["pose"], f"box {item['id']} quaternion"),
            center_z_m=float(item["pose"]["position_m"][2]),
        )
        for item in layout["boxes"]
    )
    blocks = tuple(
        BlockInstance(
            name=item["id"],
            shape=item["shape"],
            center_m=tuple(item["pose"]["position_m"]),
            color=item["color"],
            quaternion_wxyz=tuple(item["pose"]["quaternion_wxyz"]),
        )
        for item in layout["blocks"]
    )
    model = compile_model("pbench_desk", boxes, blocks)
    data = mujoco.MjData(model)
    reset_task_data(model, data)
    env = _SimpleEnv(model, data)
    return PBenchScene(
        "desk",
        env,
        Arm(model, data),
        {item.name: item.name for item in blocks},
        layout,
        boxes=boxes,
        blocks=blocks,
    )


def _make_toaster(layout: dict[str, Any]) -> PBenchScene:
    from tasks.assets.toaster.model import ToasterScene
    from tasks.common.arm import Arm
    from tasks.toaster_v2.environment import make_env
    from tasks.toaster_v2.instance import BreadPose, ToasterInstance

    toaster = layout["toaster"]
    front = layout["front_box"]
    rear = layout["rear_box"]
    scene = ToasterScene(
        toaster_center_xy_m=tuple(toaster["position_m"][:2]),
        toaster_yaw_rad=yaw_from_pose(toaster, "toaster quaternion"),
        toaster_z_m=float(toaster["position_m"][2]),
        front_box_position_m=tuple(front["position_m"]),
        front_box_quaternion_wxyz=tuple(front["quaternion_wxyz"]),
        rear_box_position_m=tuple(rear["position_m"]),
        rear_box_quaternion_wxyz=tuple(rear["quaternion_wxyz"]),
    )
    physical = {item["model_id"]: item for item in layout["breads"]}
    instance = ToasterInstance(
        bread_poses={
            model_id: BreadPose(
                position_m=tuple(item["pose"]["position_m"]),
                quaternion_wxyz=tuple(item["pose"]["quaternion_wxyz"]),
            )
            for model_id, item in physical.items()
        },
        switch_state=f"{layout['mechanisms']['switch']}_pressed",
        slider_state=layout["mechanisms"]["slider"],
    )
    env = make_env(scene, instance=instance)
    logical = {
        item["id"]: f"toaster_bread_{item['model_id']}" for item in layout["breads"]
    }
    return PBenchScene("toaster", env, Arm(env.model, env.data), logical, layout)


def _make_microwave(layout: dict[str, Any]) -> PBenchScene:
    from tasks.assets.microwave.model import MicrowavePose
    from tasks.common.arm import Arm
    from tasks.microwave.config import TiramisuEpisodePose
    from tasks.microwave.environment import make_env

    root = layout["microwave"]
    mechanisms = layout["mechanisms"]
    tiramisu = layout["tiramisu"]
    pose = MicrowavePose(
        drawer_extension_m=mechanisms["drawer_extension_m"],
        door_angle_rad=mechanisms["door_angle_rad"],
        lever_angle_rad=mechanisms["knob_angle_rad"],
        root_position_m=tuple(root["position_m"]),
        root_yaw_rad=yaw_from_pose(root, "microwave quaternion"),
    )
    temp = TiramisuEpisodePose(
        initial_center_m=tuple(tiramisu["position_m"]),
        initial_yaw_rad=0.0,
        release_center_xy_m=tuple(tiramisu["position_m"][:2]),
        requested_side="left",
    )
    env = make_env(pose, tiramisu_pose=temp)
    _set_free_body_pose(env, "tiramisu", tiramisu)
    return PBenchScene(
        "microwave", env, Arm(env.model, env.data), {"tiramisu": "tiramisu"}, layout
    )


def collection_arm_dynamics(kind: str) -> dict[str, float] | None:
    """该场景在采集时用的机械臂动力学，和评测资产里的不同才返回。

    四个任务的机械臂参数逐条比对过（dof damping / frictionloss / armature、
    actuator kp / kv / forcerange、ctrlrange、jnt_range 与 opt.*），两端现在完全
    一致，所以恒为 ``None``。2026-09-09 之前 desk01_v2 的专家会在
    ``execute_episode_plan`` 里就地把前 5 个关节的 damping 抬到 2.0、actuator kv
    抬到 4.0，那个覆盖已经删了，`--arm-dynamics collect` 随之退化成历史开关。
    """
    del kind
    return None


def apply_collection_arm_dynamics(scene: PBenchScene) -> dict[str, Any]:
    """把评测场景的机械臂改成该任务采集时的那一套，让两端跑同一个机械臂。"""
    overrides = collection_arm_dynamics(scene.kind)
    if overrides is None:
        return {"kind": scene.kind, "applied": False}
    scene.model.dof_damping[scene.arm.dadr[:5]] = overrides["joint_damping"]
    scene.model.actuator_biasprm[scene.arm.aids[:5], 2] = -overrides["actuator_kv"]
    return {"kind": scene.kind, "applied": True, **overrides}


def make_scene(task_id: str, layout: dict[str, Any]) -> PBenchScene:
    if task_id == "1-1":
        scene = _make_tic_tac_toe(layout)
    elif task_id.startswith("1-"):
        scene = _make_desk(layout)
    elif task_id.startswith("2-"):
        scene = _make_toaster(layout)
    else:
        scene = _make_microwave(layout)
    _apply_table_rgba(scene.model, task_id)
    return scene


__all__ = [
    "TABLE_RGBA_GRAY",
    "TABLE_RGBA_ORANGE",
    "TABLE_RGBA_WHITE",
    "PBenchScene",
    "apply_collection_arm_dynamics",
    "collection_arm_dynamics",
    "make_scene",
    "table_rgba_for_task",
]
