"""Microwave-local grasp candidate and kinematic planner for the tiramisu."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

import mujoco
import numpy as np

from tasks.assets.microwave.model import TIRAMISU_HALF_SIZE_M
from tasks.common.arm import Arm
from tasks.microwave.catalog import get_task
from tasks.microwave.config import MicrowaveEpisodeConfig
from tasks.microwave.strategy import PlaceTiramisuStrategy
from tasks.microwave.success import drawer_interior_bounds

FIXED_JAW_REFERENCE_GEOM = "fixed_jaw_box4"
MOVING_JAW_REFERENCE_GEOM = "moving_jaw_box2"
GRASP_APPROACH = np.array([0.0, 0.0, -1.0])
FIXED_JAW_FACE_CLEARANCE_M = 0.010
TANGENTIAL_OFFSETS_M = (-0.006, 0.0, 0.006)
HEIGHT_OFFSETS_M = (0.0, 0.004)
COLLISION_JOINT_STEP_RAD = 0.04
COLLISION_CARTESIAN_STEP_M = 0.010
TRACKING_ENVELOPE_QPOS_RAD = np.deg2rad((0.1, 0.25, 0.25, -0.25, 0.1, 0.0))

ReferencePoseSolver = Callable[..., tuple[np.ndarray, dict[str, float]]]


class TiramisuPlanningError(RuntimeError):
    pass


@dataclass(frozen=True)
class TiramisuGraspCandidate:
    candidate_id: str
    local_point_m: tuple[float, float, float]
    local_pinch_axis: tuple[float, float, float]
    world_point_m: tuple[float, float, float]
    world_pinch_axis: tuple[float, float, float]
    required_opening_m: float
    fixed_jaw_side: str

    def fixed_jaw_target_m(self) -> np.ndarray:
        return np.asarray(self.world_point_m, dtype=float) - (
            self.required_opening_m / 2.0 + FIXED_JAW_FACE_CLEARANCE_M
        ) * np.asarray(self.world_pinch_axis, dtype=float)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "local_point_m": list(self.local_point_m),
            "local_pinch_axis": list(self.local_pinch_axis),
            "world_point_m": list(self.world_point_m),
            "world_pinch_axis": list(self.world_pinch_axis),
            "required_opening_m": self.required_opening_m,
            "fixed_jaw_side": self.fixed_jaw_side,
        }


@dataclass(frozen=True)
class TiramisuJointWaypoint:
    stage: str
    qpos_rad: tuple[float, ...]
    object_center_m: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "qpos_rad": list(self.qpos_rad),
            "object_center_m": list(self.object_center_m),
        }


@dataclass(frozen=True)
class TiramisuPlan:
    grasp: TiramisuGraspCandidate
    waypoints: tuple[TiramisuJointWaypoint, ...]
    joint_path_length: float
    grasp_position_residual_m: float
    grasp_approach_error_rad: float
    grasp_closure_axis_error_rad: float
    rejected_candidates: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "grasp": self.grasp.to_dict(),
            "waypoints": [waypoint.to_dict() for waypoint in self.waypoints],
            "joint_path_length": self.joint_path_length,
            "grasp_position_residual_m": self.grasp_position_residual_m,
            "grasp_approach_error_rad": self.grasp_approach_error_rad,
            "grasp_closure_axis_error_rad": self.grasp_closure_axis_error_rad,
            "rejected_candidates": dict(self.rejected_candidates),
        }


def _body_id(model: mujoco.MjModel, name: str) -> int:
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body < 0:
        raise TiramisuPlanningError(f"missing body {name}")
    return body


def generate_tiramisu_candidates(
    env: Any, *, heights_m: tuple[float, ...] = HEIGHT_OFFSETS_M
) -> tuple[TiramisuGraspCandidate, ...]:
    """Generate the 24 signed, object-local X/Y grasp candidates."""

    body = _body_id(env.model, "tiramisu")
    center = np.asarray(env.data.xpos[body], dtype=float)
    rotation = np.asarray(env.data.xmat[body], dtype=float).reshape(3, 3)
    half_size = np.asarray(TIRAMISU_HALF_SIZE_M, dtype=float)
    candidates: list[TiramisuGraspCandidate] = []
    for axis_name, axis_index, tangent_index in (("x", 0, 1), ("y", 1, 0)):
        for tangent_mm, tangent_offset in zip(
            (-6, 0, 6), TANGENTIAL_OFFSETS_M, strict=True
        ):
            for height_offset in heights_m:
                height_mm = round(height_offset * 1000)
                local_point = np.zeros(3, dtype=float)
                local_point[tangent_index] = tangent_offset
                local_point[2] = height_offset
                for fixed_side, sign in (("negative", 1.0), ("positive", -1.0)):
                    local_axis = np.zeros(3, dtype=float)
                    local_axis[axis_index] = sign
                    world_axis = rotation @ local_axis
                    world_axis[2] = 0.0
                    world_axis /= np.linalg.norm(world_axis)
                    world_point = center + rotation @ local_point
                    candidates.append(
                        TiramisuGraspCandidate(
                            candidate_id=(
                                f"{axis_name}_t{tangent_mm:+d}_z{height_mm}_"
                                f"fixed_{fixed_side}"
                            ),
                            local_point_m=tuple(float(value) for value in local_point),
                            local_pinch_axis=tuple(
                                float(value) for value in local_axis
                            ),
                            world_point_m=tuple(float(value) for value in world_point),
                            world_pinch_axis=tuple(
                                float(value) for value in world_axis
                            ),
                            required_opening_m=float(2.0 * half_size[axis_index]),
                            fixed_jaw_side=fixed_side,
                        )
                    )
    return tuple(candidates)


class _CopiedStateCollisionChecker:
    """Evaluate robot and held-object collisions without mutating the episode."""

    def __init__(self, env: Any, arm: Arm, yaw_rad: float):
        self.model = env.model
        self.data = mujoco.MjData(env.model)
        self.data.qpos[:] = env.data.qpos
        self.data.qvel[:] = env.data.qvel
        self.data.ctrl[:] = env.data.ctrl
        self.arm = arm
        self.yaw_rad = float(yaw_rad)
        self.robot_bodies = self._robot_body_ids()
        self.pad_geoms = set(arm.pads["static"]) | set(arm.pads["moving"])
        self.tiramisu_body = _body_id(env.model, "tiramisu")
        self.last_collision: tuple[tuple[str, str], ...] = ()
        joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "tiramisu_free")
        self.tiramisu_qpos_address = int(env.model.jnt_qposadr[joint])

    def _robot_body_ids(self) -> set[int]:
        base = _body_id(self.model, "base")
        result: set[int] = set()
        for body in range(self.model.nbody):
            cursor = body
            while cursor > 0:
                if cursor == base:
                    result.add(body)
                    break
                cursor = int(self.model.body_parentid[cursor])
        return result

    def _set_object_center(self, center_m: np.ndarray) -> None:
        address = self.tiramisu_qpos_address
        half_yaw = self.yaw_rad / 2.0
        self.data.qpos[address : address + 3] = center_m
        self.data.qpos[address + 3 : address + 7] = (
            math.cos(half_yaw),
            0.0,
            0.0,
            math.sin(half_yaw),
        )

    def collisions(
        self,
        qpos_rad: np.ndarray,
        object_center_m: np.ndarray,
        *,
        allow_pad_object: bool,
        held_object: bool,
    ) -> tuple[tuple[str, str], ...]:
        self.data.qpos[self.arm.qadr] = qpos_rad
        self._set_object_center(np.asarray(object_center_m, dtype=float))
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        collisions: list[tuple[str, str]] = []
        for contact in self.data.contact:
            if contact.dist >= 0.0:
                continue
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            body1 = int(self.model.geom_bodyid[geom1])
            body2 = int(self.model.geom_bodyid[geom2])
            robot1 = body1 in self.robot_bodies
            robot2 = body2 in self.robot_bodies
            object1 = body1 == self.tiramisu_body
            object2 = body2 == self.tiramisu_body
            is_pad_object = (geom1 in self.pad_geoms and object2) or (
                geom2 in self.pad_geoms and object1
            )
            if allow_pad_object and is_pad_object:
                continue
            reject = robot1 or robot2
            if held_object and (object1 or object2):
                reject = True
            if not reject:
                continue
            collisions.append(
                (
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom1)
                    or f"geom_{geom1}",
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom2)
                    or f"geom_{geom2}",
                )
            )
        return tuple(collisions)

    def edge_is_free(
        self,
        start_q: np.ndarray,
        goal_q: np.ndarray,
        start_object_center_m: np.ndarray,
        goal_object_center_m: np.ndarray,
        *,
        allow_pad_object: bool,
        held_object: bool,
    ) -> bool:
        start_q = np.asarray(start_q, dtype=float)
        goal_q = np.asarray(goal_q, dtype=float)
        start_center = np.asarray(start_object_center_m, dtype=float)
        goal_center = np.asarray(goal_object_center_m, dtype=float)
        steps = max(
            1,
            int(
                math.ceil(
                    float(np.max(np.abs(goal_q - start_q))) / COLLISION_JOINT_STEP_RAD
                )
            ),
            int(
                math.ceil(
                    float(np.linalg.norm(goal_center - start_center))
                    / COLLISION_CARTESIAN_STEP_M
                )
            ),
        )
        for index, alpha in enumerate(np.linspace(0.0, 1.0, steps + 1)):
            qpos = (1.0 - alpha) * start_q + alpha * goal_q
            center = (1.0 - alpha) * start_center + alpha * goal_center
            sample_held = held_object and index > 0
            for tracking_sign in (0.0, -1.0, 1.0):
                sample_qpos = qpos + tracking_sign * TRACKING_ENVELOPE_QPOS_RAD
                collisions = self.collisions(
                    sample_qpos,
                    center,
                    allow_pad_object=allow_pad_object,
                    held_object=sample_held,
                )
                if collisions:
                    self.last_collision = collisions
                    return False
        self.last_collision = ()
        return True


def _solve_waypoint(
    arm: Arm,
    solver: ReferencePoseSolver,
    target: np.ndarray,
    candidate: TiramisuGraspCandidate,
    *,
    grip_pct: float,
    seed_qpos_rad: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]] | None:
    try:
        qpos, diagnostics = solver(
            arm,
            target,
            reference_geom_name=FIXED_JAW_REFERENCE_GEOM,
            approach=GRASP_APPROACH,
            closure_axis=np.asarray(candidate.world_pinch_axis, dtype=float),
            grip_pct=grip_pct,
            seed_qpos_rad=np.asarray(seed_qpos_rad, dtype=float)[:5],
        )
    except Exception:
        return None
    if (
        diagnostics["reference_error_m"] > 0.010
        or diagnostics["approach_error_rad"] > math.radians(70.0)
        or diagnostics["closure_axis_error_rad"] > math.radians(45.0)
    ):
        return None
    return np.array([*qpos, arm.grip_rad(grip_pct)], dtype=float), diagnostics


def _object_center_for_fixed_pad(
    fixed_pad_target_m: np.ndarray,
    candidate: TiramisuGraspCandidate,
    local_offset_world_m: np.ndarray,
) -> np.ndarray:
    return (
        np.asarray(fixed_pad_target_m, dtype=float)
        - local_offset_world_m
        + (candidate.required_opening_m / 2.0 + FIXED_JAW_FACE_CLEARANCE_M)
        * np.asarray(candidate.world_pinch_axis, dtype=float)
    )


def _route_cost(qposes: list[np.ndarray]) -> float:
    return float(
        sum(
            np.linalg.norm(second[:5] - first[:5])
            for first, second in zip(qposes, qposes[1:], strict=False)
        )
    )


def plan_tiramisu(
    env: Any,
    arm: Arm,
    config: MicrowaveEpisodeConfig,
    strategy: PlaceTiramisuStrategy,
    solver: ReferencePoseSolver,
    *,
    _heights_m: tuple[float, ...] = HEIGHT_OFFSETS_M,
) -> TiramisuPlan:
    """Choose the shortest candidate whose complete copied-state path is free."""

    if config.tiramisu is None:
        raise TiramisuPlanningError("episode config has no tiramisu pose")
    tiramisu_body = _body_id(env.model, "tiramisu")
    initial_center = np.asarray(env.data.xpos[tiramisu_body], dtype=float).copy()
    release_xy = np.asarray(config.tiramisu.release_center_xy_m, dtype=float)
    if "close_door" in get_task(config.task_id).steps:
        # The open drawer's front region is not all usable once the door closes.
        # Keep the cake footprint behind the panel's swept volume.
        release_xy[1] = max(
            release_xy[1], drawer_interior_bounds(env)["center_xy_m"][1] - 0.025
        )
    checker = _CopiedStateCollisionChecker(env, arm, config.tiramisu.initial_yaw_rad)
    handle_top = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_SITE, "microwave_drawer_handle_top_site"
    )
    release_fixed_z = float(
        env.data.site_xpos[handle_top][2]
        + min(0.036, strategy.maximum_release_height_above_handle_top_m)
    )
    clearance_extra = 0.010 if config.path_template == "high_clearance" else 0.0
    route_y = 0.110 if config.path_template == "wide_standoff" else 0.120
    start_q = arm.qpos().copy()
    feasible: list[TiramisuPlan] = []
    rejections: Counter[str] = Counter()

    for candidate in generate_tiramisu_candidates(env, heights_m=_heights_m):
        fixed_initial = candidate.fixed_jaw_target_m()
        local_offset_world = np.asarray(candidate.world_point_m) - initial_center
        pregrasp_target = fixed_initial + (
            strategy.pregrasp_lift_m + clearance_extra
        ) * np.array([0.0, 0.0, 1.0])
        pregrasp = _solve_waypoint(
            arm,
            solver,
            pregrasp_target,
            candidate,
            grip_pct=strategy.approach_grip_pct,
            seed_qpos_rad=start_q,
        )
        grasp = _solve_waypoint(
            arm,
            solver,
            fixed_initial,
            candidate,
            grip_pct=strategy.approach_grip_pct,
            seed_qpos_rad=pregrasp[0] if pregrasp else start_q,
        )
        if pregrasp is None or grasp is None:
            rejections["pickup_ik"] += 1
            continue
        closed_q = grasp[0].copy()
        closed_q[5] = arm.grip_rad(strategy.grasp_grip_pct)
        lifted_center = initial_center + np.array([0.0, 0.0, strategy.transport_lift_m])
        fixed_lift = fixed_initial + np.array([0.0, 0.0, strategy.transport_lift_m])
        lift = _solve_waypoint(
            arm,
            solver,
            fixed_lift,
            candidate,
            grip_pct=strategy.grasp_grip_pct,
            seed_qpos_rad=closed_q,
        )
        if lift is None:
            rejections["lift_ik"] += 1
            continue

        carry_z = float(fixed_lift[2])
        release_fixed = np.array(
            [
                release_xy[0] + local_offset_world[0],
                release_xy[1] + local_offset_world[1],
                release_fixed_z,
            ],
            dtype=float,
        ) - (
            candidate.required_opening_m / 2.0 + FIXED_JAW_FACE_CLEARANCE_M
        ) * np.asarray(candidate.world_pinch_axis, dtype=float)
        fixed_targets = (
            np.array([release_fixed[0], route_y, carry_z]),
            np.array([release_fixed[0], route_y, release_fixed_z]),
            release_fixed,
        )
        solved_transport: list[tuple[np.ndarray, dict[str, float]]] = []
        seed = lift[0]
        for target in fixed_targets:
            solved = _solve_waypoint(
                arm,
                solver,
                target,
                candidate,
                grip_pct=strategy.grasp_grip_pct,
                seed_qpos_rad=seed,
            )
            if solved is None:
                break
            solved_transport.append(solved)
            seed = solved[0]
        if len(solved_transport) != len(fixed_targets):
            rejections["transport_ik"] += 1
            continue

        release_center = _object_center_for_fixed_pad(
            release_fixed, candidate, local_offset_world
        )
        transport_centers = [
            _object_center_for_fixed_pad(target, candidate, local_offset_world)
            for target in fixed_targets
        ]
        open_release_q = solved_transport[-1][0].copy()
        open_release_q[5] = arm.grip_rad(strategy.approach_grip_pct)
        path_q = [
            start_q,
            pregrasp[0],
            grasp[0],
            closed_q,
            lift[0],
            *(solved[0] for solved in solved_transport),
            open_release_q,
        ]
        path_centers = [
            initial_center,
            initial_center,
            initial_center,
            initial_center,
            lifted_center,
            *transport_centers,
            release_center,
        ]
        edge_modes = [
            (False, False),
            (False, False),
            (True, False),
            (True, True),
            *((True, True) for _ in solved_transport),
            (True, True),
        ]
        collision_free = True
        collision_reason = "collision"
        edge_names = (
            "home_to_pregrasp",
            "pregrasp_to_grasp",
            "close",
            "lift",
            *((f"transport_{index}" for index in range(len(solved_transport)))),
            "release",
        )
        for (
            first_q,
            second_q,
            first_center,
            second_center,
            (allow_pad_object, held_object),
            edge_name,
        ) in zip(
            path_q[:-1],
            path_q[1:],
            path_centers[:-1],
            path_centers[1:],
            edge_modes,
            edge_names,
            strict=True,
        ):
            if checker.edge_is_free(
                first_q,
                second_q,
                first_center,
                second_center,
                allow_pad_object=allow_pad_object,
                held_object=held_object,
            ):
                continue
            collision_free = False
            pair = checker.last_collision[0] if checker.last_collision else ()
            pair_suffix = "_with_".join(pair) if pair else "unknown"
            collision_reason = f"collision_{edge_name}:{pair_suffix}"
            break
        if not collision_free:
            rejections[collision_reason] += 1
            continue

        waypoint_names = (
            "tiramisu_top_down_pregrasp",
            "tiramisu_top_down_grasp",
            "tiramisu_lift",
            "tiramisu_loaded_transport_fast_0",
            "tiramisu_loaded_transport_fast_1",
            "tiramisu_loaded_insert",
        )
        waypoint_q = [
            pregrasp[0],
            grasp[0],
            lift[0],
            *(solved[0] for solved in solved_transport),
        ]
        waypoint_centers = [
            initial_center,
            initial_center,
            lifted_center,
            *transport_centers,
        ]
        waypoints = tuple(
            TiramisuJointWaypoint(
                stage=name,
                qpos_rad=tuple(float(value) for value in qpos),
                object_center_m=tuple(float(value) for value in center),
            )
            for name, qpos, center in zip(
                waypoint_names, waypoint_q, waypoint_centers, strict=True
            )
        )
        feasible.append(
            TiramisuPlan(
                grasp=candidate,
                waypoints=waypoints,
                joint_path_length=_route_cost(path_q),
                grasp_position_residual_m=grasp[1]["reference_error_m"],
                grasp_approach_error_rad=grasp[1]["approach_error_rad"],
                grasp_closure_axis_error_rad=grasp[1]["closure_axis_error_rad"],
                rejected_candidates={},
            )
        )

    if not feasible:
        if _heights_m == HEIGHT_OFFSETS_M:
            # Try the upper face only when the standard routes are blocked;
            # the same IK, path collision and tracking-envelope checks apply.
            return plan_tiramisu(
                env, arm, config, strategy, solver, _heights_m=(0.008,)
            )
        raise TiramisuPlanningError(
            "no complete tiramisu grasp route is IK- and collision-feasible: "
            f"{dict(rejections)}"
        )
    feasible.sort(key=lambda plan: (plan.joint_path_length, plan.grasp.candidate_id))
    selected = feasible[0]
    return TiramisuPlan(
        grasp=selected.grasp,
        waypoints=selected.waypoints,
        joint_path_length=selected.joint_path_length,
        grasp_position_residual_m=selected.grasp_position_residual_m,
        grasp_approach_error_rad=selected.grasp_approach_error_rad,
        grasp_closure_axis_error_rad=selected.grasp_closure_axis_error_rad,
        rejected_candidates=dict(rejections),
    )


__all__ = [
    "FIXED_JAW_FACE_CLEARANCE_M",
    "HEIGHT_OFFSETS_M",
    "TANGENTIAL_OFFSETS_M",
    "TiramisuGraspCandidate",
    "TiramisuJointWaypoint",
    "TiramisuPlan",
    "TiramisuPlanningError",
    "generate_tiramisu_candidates",
    "plan_tiramisu",
]
