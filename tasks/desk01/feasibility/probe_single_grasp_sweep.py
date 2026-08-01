"""Run the staged desk01 single-block grasp reliability benchmark.

The benchmark contains one block, no box, and no other object.  Phase A
re-baselines the production 4/8/10 candidates, phase B evaluates the expanded
36/36/30 library and writes a v2 calibration, and phase C validates the
promoted policy on independent poses.  Every candidate rollout starts from a
fresh simulator instance of the exact same sampled pose.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from tasks.assets.desk.model import (  # noqa: E402
    BLOCK_SPECS,
    DESK_PHYSICS_TIMESTEP_S,
    BlockInstance,
    compile_model,
)
from tasks.common.arm import Arm, SUBSTEPS  # noqa: E402
from tasks.common.scene_base import (  # noqa: E402
    ROBOT_INITIAL_QPOS_RAD,
    reset_task_data,
)
from tasks.desk01.expert.executor import ExecutionConfig  # noqa: E402
from tasks.desk01.grasp_quality import (  # noqa: E402
    MAXIMUM_GRIPPER_PENETRATION_M,
    MINIMUM_CONTACT_NORMAL_ALIGNMENT,
    MINIMUM_INITIAL_CONTACT_FORCE_N,
    PreReleaseContactTracker,
    acquisition_failure_reason,
    intended_pad_geoms,
    observe_acquisition,
)
from tasks.desk01.grasp_reliability import (  # noqa: E402
    estimate_grasp_reliability,
    radial_alignment_bin,
)
from tasks.desk01.layout import (  # noqa: E402
    BLOCK_REACH_RADIUS_M,
    TABLE_X_BOUNDS_M,
    TABLE_Y_BOUNDS_M,
    AssetPlacement,
    _center_sampling_bounds,
    placement_overlaps_initial_robot,
)
from tasks.desk01.planning import (  # noqa: E402
    CLOSED_GRIPPER_PCT,
    GRASP_APPROACH_LIMIT_RAD,
    GRASP_PINCH_AXIS_SCORE_MIN,
    OPEN_GRIPPER_PCT,
    PREGRASP_HEIGHT_M,
    GraspCandidate,
    JointWaypoint,
    KinematicCollisionChecker,
    _grasp_reference_ids,
    _pad_span_m,
    _route_between,
    _route_cost,
    _solve_grasp_center_pose,
    _waypoints_with_labels,
    generate_grasp_candidates,
    grasp_geometry_priority,
    pick_fixed_pad_target,
)

SHAPES = ("cube", "cuboid", "l_block")
X_LABELS = ("left", "center", "right")
Y_LABELS = ("near", "middle", "far")
EXCLUDED_CELLS_BY_SHAPE = {
    "cube": (),
    "cuboid": (),
    # The deployment layout's initial-robot proxy covers this entire
    # shape-aware bin for every L-block yaw.
    "l_block": ("center_near",),
}
BLOCK_NAME = "probe_block"
CARTESIAN_NODE_M = 0.005
SHORT_LIFT_M = 0.030
SHORT_TRANSLATION_M = 0.020
MAX_PUTBACK_ERROR_M = 0.010
MAX_HOME_ERROR_RAD = 0.020
MAX_SETTLE_DRIFT_M = 0.002
UNEXPECTED_CONTACT_DEPTH_TOLERANCE_M = 2e-5
TABLE_CENTER_XY_M = np.array(
    [
        sum(TABLE_X_BOUNDS_M) / 2.0,
        sum(TABLE_Y_BOUNDS_M) / 2.0,
    ],
    dtype=float,
)
PHASE_DEFAULTS = {
    "a": {"seed": 11_101, "poses_per_cell": 4, "profile": "production"},
    "b": {"seed": 22_202, "poses_per_cell": 2, "profile": "expanded_v2"},
    "c": {"seed": 33_303, "poses_per_cell": 20, "profile": "expanded_v2"},
}
ARTIFACT_ROOT = HERE.parents[3] / "artifacts" / "desk01_grasp_benchmark"
DEFAULT_CALIBRATION = ARTIFACT_ROOT / "desk01_grasp_reliability_v2.json"
RADIAL_SCORE_PRIOR_STRENGTH = 4.0


@dataclass
class SingleBlockEnv:
    model: mujoco.MjModel
    data: mujoco.MjData
    blocks: tuple[BlockInstance, ...]
    boxes: tuple[()] = ()

    def close(self) -> None:
        pass


@dataclass(frozen=True)
class PickCyclePlan:
    grasp: GraspCandidate
    waypoints: tuple[JointWaypoint, ...]
    joint_path_length: float
    planned_at_grasp_position_residual_m: float
    planned_at_grasp_pinch_axis_score: float
    planned_at_grasp_approach_error_rad: float
    predicted_retention_success: float
    predicted_acquisition_success: float
    predicted_penetration_p95_m: float
    reliability_source: str


class GraspSweepMonitor:
    """Track 50 Hz retention gaps, penetration, contacts, and a compact trace."""

    def __init__(
        self,
        env: SingleBlockEnv,
        frame_callback: Callable[[mujoco.MjData, str], None] | None = None,
    ) -> None:
        self.env = env
        self.frame_callback = frame_callback
        self.arm: Arm | None = None
        self.robot_bodies: set[int] = set()
        self.robot_geoms: set[int] = set()
        self.target_geoms: set[int] = set()
        self.allowed_target_geoms: set[int] = set()
        self.maximum_penetration_m = 0.0
        self.unexpected_contacts: list[dict[str, Any]] = []
        self.stage = "initial"
        self.preclose_reference_m: np.ndarray | None = None
        self.maximum_preclose_displacement_m = 0.0
        self.retention_active = False
        self.retention_tracker: PreReleaseContactTracker | None = None
        self.trace: list[dict[str, Any]] = []

    def bind_arm(self, arm: Arm) -> None:
        self.arm = arm
        base = mujoco.mj_name2id(
            self.env.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "base",
        )
        for body in range(self.env.model.nbody):
            cursor = body
            while cursor > 0:
                if cursor == base:
                    self.robot_bodies.add(body)
                    break
                cursor = int(self.env.model.body_parentid[cursor])
        self.robot_geoms = {
            geom
            for geom in range(self.env.model.ngeom)
            if int(self.env.model.geom_bodyid[geom]) in self.robot_bodies
        }
        self.target_geoms = arm.body_geoms(BLOCK_NAME)
        # Tips and neighboring jaw geoms may supplement a valid planar pinch;
        # they simply cannot establish acquisition on their own.
        self.allowed_target_geoms = (
            set(arm.pads["static"]) | set(arm.pads["moving"])
        )

    def set_stage(self, stage: str) -> None:
        self.stage = stage
        if stage.startswith("close"):
            self.preclose_reference_m = None

    def begin_preclose_tracking(self, object_center_m: np.ndarray) -> None:
        self.preclose_reference_m = np.asarray(
            object_center_m,
            dtype=float,
        ).copy()

    def begin_retention(self) -> PreReleaseContactTracker:
        self.retention_active = True
        self.retention_tracker = PreReleaseContactTracker()
        return self.retention_tracker

    def end_retention(self) -> None:
        self.retention_active = False

    def snapshot(self) -> None:
        assert self.arm is not None
        body = mujoco.mj_name2id(
            self.env.model,
            mujoco.mjtObj.mjOBJ_BODY,
            BLOCK_NAME,
        )
        self.trace.append(
            {
                "stage": self.stage,
                "object_center_m": [
                    float(value) for value in self.env.data.xpos[body]
                ],
                "robot_qpos_rad": [
                    float(value) for value in self.arm.qpos()
                ],
                "contact_gap_frames": (
                    0
                    if self.retention_tracker is None
                    else self.retention_tracker.maximum_gap_frames
                ),
            }
        )

    def _name(self, kind: mujoco.mjtObj, item_id: int) -> str:
        return (
            mujoco.mj_id2name(self.env.model, kind, item_id)
            or f"id_{item_id}"
        )

    def _has_robot_target_contact(self, data: mujoco.MjData) -> bool:
        return any(
            bool(
                {int(contact.geom1), int(contact.geom2)} & self.target_geoms
                and {int(contact.geom1), int(contact.geom2)}
                & self.robot_geoms
            )
            for contact in data.contact
        )

    def capture(self, data: mujoco.MjData) -> None:
        assert self.arm is not None
        if self.preclose_reference_m is not None:
            body = mujoco.mj_name2id(
                self.env.model,
                mujoco.mjtObj.mjOBJ_BODY,
                BLOCK_NAME,
            )
            self.maximum_preclose_displacement_m = max(
                self.maximum_preclose_displacement_m,
                float(
                    np.linalg.norm(
                        data.xpos[body] - self.preclose_reference_m
                    )
                ),
            )
        if self.retention_active:
            assert self.retention_tracker is not None
            self.retention_tracker.observe(
                has_robot_contact=self._has_robot_target_contact(data),
                stage=self.stage,
            )
        for contact in data.contact:
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            pair = {geom1, geom2}
            robot_pair = pair & self.robot_geoms
            target_pair = pair & self.target_geoms
            if robot_pair and target_pair and contact.dist < 0.0:
                self.maximum_penetration_m = max(
                    self.maximum_penetration_m,
                    -float(contact.dist),
                )
            if contact.dist >= -UNEXPECTED_CONTACT_DEPTH_TOLERANCE_M:
                continue
            body1 = int(self.env.model.geom_bodyid[geom1])
            body2 = int(self.env.model.geom_bodyid[geom2])
            robot1 = body1 in self.robot_bodies
            robot2 = body2 in self.robot_bodies
            if robot1 == robot2:
                continue
            robot_geom = geom1 if robot1 else geom2
            other_geom = geom2 if robot1 else geom1
            if (
                robot_geom in self.allowed_target_geoms
                and other_geom in self.target_geoms
            ):
                continue
            key = (self.stage, min(geom1, geom2), max(geom1, geom2))
            if any(item["key"] == key for item in self.unexpected_contacts):
                continue
            self.unexpected_contacts.append(
                {
                    "key": key,
                    "stage": self.stage,
                    "geom1": self._name(
                        mujoco.mjtObj.mjOBJ_GEOM,
                        geom1,
                    ),
                    "geom2": self._name(
                        mujoco.mjtObj.mjOBJ_GEOM,
                        geom2,
                    ),
                    "depth_m": -float(contact.dist),
                }
            )
        if self.frame_callback is not None:
            self.frame_callback(data, self.stage)


def make_single_block_env(
    shape: str,
    center_xy: tuple[float, float],
    yaw_rad: float,
) -> SingleBlockEnv:
    z = float(BLOCK_SPECS[shape]["extent_m"][2] / 2.0)
    block = BlockInstance(
        BLOCK_NAME,
        shape,
        (float(center_xy[0]), float(center_xy[1]), z),
        "red",
        yaw_rad=float(yaw_rad),
    )
    model = compile_model(f"desk01_grasp_sweep_{shape}", (), (block,))
    data = mujoco.MjData(model)
    reset_task_data(model, data)
    return SingleBlockEnv(model=model, data=data, blocks=(block,))


def _reset_and_settle(
    env: SingleBlockEnv,
    *,
    settle_frames: int,
) -> tuple[np.ndarray, float, tuple[dict[str, Any], ...]]:
    reset_task_data(env.model, env.data)
    arm = Arm(env.model, env.data)
    contacts = KinematicCollisionChecker(env, arm).contacts(arm.qpos())
    body = mujoco.mj_name2id(
        env.model,
        mujoco.mjtObj.mjOBJ_BODY,
        BLOCK_NAME,
    )
    before = env.data.xpos[body].copy()
    arm.step_frames(settle_frames)
    after = env.data.xpos[body].copy()
    return after, float(np.linalg.norm(after - before)), contacts


def _cartesian_route(
    checker: KinematicCollisionChecker,
    arm: Arm,
    start_q: np.ndarray,
    start_fixed_pad: np.ndarray,
    goal_fixed_pad: np.ndarray,
    pinch_axis: np.ndarray,
    *,
    grip_pct: float,
) -> tuple[np.ndarray, ...] | None:
    distance = float(
        np.linalg.norm(
            np.asarray(goal_fixed_pad) - np.asarray(start_fixed_pad)
        )
    )
    segments = max(1, int(math.ceil(distance / CARTESIAN_NODE_M)))
    nodes = [np.asarray(start_q)]
    seed = np.asarray(start_q)
    for index in range(1, segments + 1):
        alpha = index / segments
        target = (
            (1.0 - alpha) * np.asarray(start_fixed_pad)
            + alpha * np.asarray(goal_fixed_pad)
        )
        solved = _solve_grasp_center_pose(
            arm,
            target,
            pinch_axis,
            grip_pct=grip_pct,
            start_q=seed,
            position_limit_m=0.015,
            fixed_pad_reference=True,
            signed_pinch_axis=True,
        )
        if solved is None:
            return None
        seed = solved[0]
        if not checker.edge_is_free(
            nodes[-1],
            seed,
            pad_contact_body=BLOCK_NAME,
        ):
            return None
        nodes.append(seed)
    return tuple(nodes)


def _calibrated_score(
    calibration: dict[str, Any] | None,
    shape: str,
    cell: str,
    candidate_id: str,
    center_xy: tuple[float, float],
    pinch_axis: tuple[float, float, float],
) -> tuple[float, float, float, float, str]:
    if calibration is None:
        estimate = estimate_grasp_reliability(
            shape,
            candidate_id,
            center_xy,
            pinch_axis,
        )
        return (
            estimate.probability,
            estimate.probability,
            math.inf,
            math.inf,
            estimate.source,
        )
    shape_data = calibration["by_shape"][shape]
    cell_result = shape_data["candidate_reliability_by_cell"].get(
        cell,
        {},
    ).get(candidate_id)
    global_result = shape_data["candidate_reliability"].get(candidate_id)
    result = cell_result or global_result
    if result is None:
        return 0.5, 0.5, math.inf, math.inf, "v2_unobserved"
    penetration = result.get("penetration_p95_m")
    path_length = result.get("mean_path_length")
    retention = float(result["retention_posterior_mean"])
    acquisition = float(result["acquisition_posterior_mean"])
    source = "v2_cell" if cell_result is not None else "v2_global"
    if calibration["schema"] == "desk01_grasp_reliability_v3":
        alignment_bin = radial_alignment_bin(center_xy, pinch_axis)
        radial_result = shape_data.get(
            "candidate_radial_reliability",
            {},
        ).get(candidate_id, {}).get(alignment_bin)
        if radial_result is not None:
            attempts = int(radial_result["attempts"])
            retention = (
                int(radial_result["retention_successes"])
                + RADIAL_SCORE_PRIOR_STRENGTH * retention
            ) / (attempts + RADIAL_SCORE_PRIOR_STRENGTH)
            acquisition = (
                int(radial_result["acquisition_successes"])
                + RADIAL_SCORE_PRIOR_STRENGTH * acquisition
            ) / (attempts + RADIAL_SCORE_PRIOR_STRENGTH)
            source = f"v3_{source.removeprefix('v2_')}_radial"
    return (
        retention,
        acquisition,
        math.inf if penetration is None else float(penetration),
        math.inf if path_length is None else float(path_length),
        source,
    )


def _plan_pick_cycle_candidates(
    env: SingleBlockEnv,
    *,
    profile: str,
    cell: str,
    calibration: dict[str, Any] | None,
    allowed_candidate_ids: set[str] | None,
    max_feasible_plans: int | None = None,
    include_ik_diagnostics: bool = False,
) -> tuple[tuple[PickCyclePlan, ...], dict[str, int]]:
    """Plan the fixed 30 mm lift and 20 mm horizontal out-and-back cycle."""
    arm = Arm(env.model, env.data)
    checker = KinematicCollisionChecker(env, arm)
    start_q = arm.qpos()
    max_opening = _pad_span_m(arm, OPEN_GRIPPER_PCT) - 0.002
    failures: Counter[str] = Counter()
    plans: list[PickCyclePlan] = []
    body = mujoco.mj_name2id(
        env.model,
        mujoco.mjtObj.mjOBJ_BODY,
        BLOCK_NAME,
    )
    block_center = tuple(
        float(value) for value in env.data.xpos[body, :2]
    )
    home_open_q = ROBOT_INITIAL_QPOS_RAD.copy()
    home_open_q[5] = arm.grip_rad(OPEN_GRIPPER_PCT)
    home_q = ROBOT_INITIAL_QPOS_RAD.copy()

    ranked_grasps = []
    for grasp in generate_grasp_candidates(env, BLOCK_NAME, profile=profile):
        if (
            allowed_candidate_ids is not None
            and grasp.candidate_id not in allowed_candidate_ids
        ):
            continue
        score = _calibrated_score(
            calibration,
            grasp.shape,
            cell,
            grasp.candidate_id,
            block_center,
            grasp.world_pinch_axis,
        )
        ranked_grasps.append((grasp, score))
    ranked_grasps.sort(
        key=lambda item: (
            grasp_geometry_priority(item[0]),
            -item[1][0],
            -item[1][1],
            item[1][2],
            item[1][3],
        )
    )

    for grasp, score in ranked_grasps:
        if grasp.required_opening_m > max_opening:
            failures["gripper_opening"] += 1
            continue
        pinch_axis = np.asarray(grasp.world_pinch_axis)
        fixed_pad = pick_fixed_pad_target(grasp)
        pregrasp_fixed_pad = fixed_pad + np.array(
            [0.0, 0.0, PREGRASP_HEIGHT_M]
        )
        pregrasp_diagnostics: dict[str, Any] | None = (
            {} if include_ik_diagnostics else None
        )
        pregrasp = _solve_grasp_center_pose(
            arm,
            pregrasp_fixed_pad,
            pinch_axis,
            grip_pct=OPEN_GRIPPER_PCT,
            start_q=start_q,
            position_limit_m=0.015,
            fixed_pad_reference=True,
            signed_pinch_axis=True,
            diagnostics=pregrasp_diagnostics,
        )
        at_grasp_diagnostics: dict[str, Any] | None = (
            {} if include_ik_diagnostics else None
        )
        at_grasp = _solve_grasp_center_pose(
            arm,
            fixed_pad,
            pinch_axis,
            grip_pct=OPEN_GRIPPER_PCT,
            start_q=pregrasp[0] if pregrasp else start_q,
            approach_limit_rad=GRASP_APPROACH_LIMIT_RAD,
            pinch_axis_score_min=GRASP_PINCH_AXIS_SCORE_MIN,
            fixed_pad_reference=True,
            signed_pinch_axis=True,
            diagnostics=at_grasp_diagnostics,
        )
        if pregrasp is None or at_grasp is None:
            failures["pick_ik"] += 1
            if include_ik_diagnostics:
                for stage, diagnostics in (
                    ("pregrasp", pregrasp_diagnostics),
                    ("at_grasp", at_grasp_diagnostics),
                ):
                    if diagnostics is None:
                        continue
                    for constraint in diagnostics["failed_constraints"]:
                        failures[f"pick_ik_{stage}_{constraint}"] += 1
            continue
        close_q = at_grasp[0].copy()
        close_q[5] = arm.grip_rad(CLOSED_GRIPPER_PCT)
        lift_target = fixed_pad + np.array([0.0, 0.0, SHORT_LIFT_M])
        direction_xy = TABLE_CENTER_XY_M - lift_target[:2]
        norm = float(np.linalg.norm(direction_xy))
        if norm < 1e-9:
            direction_xy = np.array([1.0, 0.0])
        else:
            direction_xy /= norm
        out_target = lift_target + np.array(
            [
                direction_xy[0] * SHORT_TRANSLATION_M,
                direction_xy[1] * SHORT_TRANSLATION_M,
                0.0,
            ]
        )

        approach_route = _route_between(checker, start_q, pregrasp[0])
        descend_route = _cartesian_route(
            checker,
            arm,
            pregrasp[0],
            pregrasp_fixed_pad,
            fixed_pad,
            pinch_axis,
            grip_pct=OPEN_GRIPPER_PCT,
        )
        close_route = _route_between(
            checker,
            at_grasp[0],
            close_q,
            pad_contact_body=BLOCK_NAME,
        )
        lift_route = _cartesian_route(
            checker,
            arm,
            close_q,
            fixed_pad,
            lift_target,
            pinch_axis,
            grip_pct=CLOSED_GRIPPER_PCT,
        )
        out_route = (
            None
            if lift_route is None
            else _cartesian_route(
                checker,
                arm,
                lift_route[-1],
                lift_target,
                out_target,
                pinch_axis,
                grip_pct=CLOSED_GRIPPER_PCT,
            )
        )
        back_route = (
            None
            if out_route is None
            else tuple(reversed(out_route))
        )
        lower_route = (
            None if back_route is None else tuple(reversed(lift_route))
        )
        release_q = (
            None if lower_route is None else lower_route[-1].copy()
        )
        if release_q is not None:
            release_q[5] = arm.grip_rad(OPEN_GRIPPER_PCT)
        release_route = (
            None
            if release_q is None
            else _route_between(
                checker,
                lower_route[-1],
                release_q,
                pad_contact_body=BLOCK_NAME,
            )
        )
        retreat_route = (
            None
            if release_route is None or descend_route is None
            else tuple(reversed(descend_route))
        )
        home_route = (
            None
            if retreat_route is None
            else _route_between(
                checker,
                retreat_route[-1],
                home_open_q,
            )
        )
        home_close_route = (
            None
            if home_route is None
            else _route_between(checker, home_open_q, home_q)
        )
        labels = (
            "approach",
            "descend",
            "close",
            "lift",
            "translation_out",
            "translation_back",
            "lower",
            "release",
            "retreat",
            "return_home",
            "home_close",
        )
        routes = (
            approach_route,
            descend_route,
            close_route,
            lift_route,
            out_route,
            back_route,
            lower_route,
            release_route,
            retreat_route,
            home_route,
            home_close_route,
        )
        if any(route is None for route in routes):
            failed = next(
                label
                for label, route in zip(labels, routes, strict=True)
                if route is None
            )
            failures[f"unreachable_{failed}"] += 1
            continue
        waypoints = _waypoints_with_labels(
            list(zip(labels, routes, strict=True))  # type: ignore[arg-type]
        )
        qpath = [
            np.asarray(waypoint.qpos_rad) for waypoint in waypoints
        ]
        retention, acquisition, penetration, _, source = score
        plans.append(
            PickCyclePlan(
                grasp=grasp,
                waypoints=waypoints,
                joint_path_length=_route_cost(qpath),
                planned_at_grasp_position_residual_m=at_grasp[1],
                planned_at_grasp_pinch_axis_score=at_grasp[2],
                planned_at_grasp_approach_error_rad=at_grasp[3],
                predicted_retention_success=retention,
                predicted_acquisition_success=acquisition,
                predicted_penetration_p95_m=penetration,
                reliability_source=source,
            )
        )
        if (
            max_feasible_plans is not None
            and len(plans) >= max_feasible_plans
        ):
            break
    plans.sort(
        key=lambda plan: (
            grasp_geometry_priority(plan.grasp),
            -plan.predicted_retention_success,
            -plan.predicted_acquisition_success,
            plan.predicted_penetration_p95_m,
            plan.joint_path_length,
        )
    )
    return tuple(plans), dict(failures)


def _has_table_contact(env: SingleBlockEnv, arm: Arm) -> bool:
    table = mujoco.mj_name2id(
        env.model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "table",
    )
    target_geoms = arm.body_geoms(BLOCK_NAME)
    return any(
        bool(
            table in {int(contact.geom1), int(contact.geom2)}
            and {int(contact.geom1), int(contact.geom2)} & target_geoms
        )
        for contact in env.data.contact
    )


def _loss_failure_stage(stage: str | None) -> str:
    suffix = "" if stage is None else stage.rsplit("/", 1)[-1]
    if suffix.startswith("lift"):
        return "lost_on_lift"
    if suffix.startswith("translation_out"):
        return "lost_on_translation_out"
    if suffix.startswith("translation_back"):
        return "lost_on_translation_back"
    if suffix.startswith("lower"):
        return "putback_failed"
    return "lost_before_release"


def _execute_pick_cycle(
    env: SingleBlockEnv,
    plan: PickCyclePlan,
    *,
    settle_frames: int,
    close_squeeze_pct: float,
    frame_callback: Callable[[mujoco.MjData, str], None] | None = None,
) -> dict[str, Any]:
    initial_center, settle_drift, initial_contacts = _reset_and_settle(
        env,
        settle_frames=settle_frames,
    )
    monitor = GraspSweepMonitor(env, frame_callback)
    arm = Arm(env.model, env.data, monitor)
    monitor.bind_arm(arm)
    monitor.begin_preclose_tracking(initial_center)
    body = mujoco.mj_name2id(
        env.model,
        mujoco.mjtObj.mjOBJ_BODY,
        BLOCK_NAME,
    )
    config = ExecutionConfig(close_squeeze_pct=close_squeeze_pct)
    pads = intended_pad_geoms(env.model)
    holding_gripper: float | None = None
    contacted = False
    acquisition = None
    tracker: PreReleaseContactTracker | None = None
    lifted_center_z = float(initial_center[2])
    realized_grasp_metrics: dict[str, Any] | None = None

    for waypoint in plan.waypoints:
        stage = waypoint.stage
        if stage.startswith("release"):
            monitor.end_retention()
        target_q = np.asarray(waypoint.qpos_rad, dtype=float)
        if holding_gripper is not None and not stage.startswith("release"):
            target_q[5] = holding_gripper
        max_delta = float(
            np.max(np.abs(env.data.ctrl[arm.aids] - target_q))
        )
        frames = max(
            config.minimum_segment_frames,
            int(math.ceil(max_delta / config.max_joint_delta_per_frame_rad)),
        )
        if stage.startswith(("close", "release", "home_close")):
            frames = max(frames, config.gripper_segment_frames)
        monitor.set_stage(stage)
        if stage.startswith("close"):
            if realized_grasp_metrics is None:
                fixed_pad = _grasp_reference_ids(env.model)[0]
                target_axis = np.asarray(
                    plan.grasp.world_pinch_axis,
                    dtype=float,
                )
                target_fixed_pad = pick_fixed_pad_target(plan.grasp)
                approach_world = (
                    np.asarray(
                        env.data.site_xmat[arm.tcp],
                        dtype=float,
                    ).reshape(3, 3)
                    @ arm.approach_axis_local()
                )
                realized_grasp_metrics = {
                    "target_at_grasp_qpos_rad": [
                        float(value) for value in target_q[:5]
                    ],
                    "realized_at_grasp_qpos_rad": [
                        float(value) for value in arm.qpos()[:5]
                    ],
                    "realized_at_grasp_max_joint_error_rad": float(
                        np.max(
                            np.abs(arm.qpos()[:5] - target_q[:5])
                        )
                    ),
                    "realized_at_grasp_max_ctrl_error_rad": float(
                        np.max(
                            np.abs(
                                env.data.ctrl[arm.aids[:5]]
                                - target_q[:5]
                            )
                        )
                    ),
                    "realized_at_grasp_max_joint_velocity_rad_s": float(
                        np.max(np.abs(env.data.qvel[arm.dadr[:5]]))
                    ),
                    "target_fixed_pad_position_m": [
                        float(value) for value in target_fixed_pad
                    ],
                    "realized_fixed_pad_position_m": [
                        float(value)
                        for value in env.data.geom_xpos[fixed_pad]
                    ],
                    "realized_at_grasp_position_residual_m": float(
                        np.linalg.norm(
                            env.data.geom_xpos[fixed_pad]
                            - target_fixed_pad
                        )
                    ),
                    "realized_at_grasp_pinch_axis_score": float(
                        np.dot(arm.pad_axis(), target_axis)
                    ),
                    "realized_at_grasp_approach_error_rad": float(
                        math.acos(
                            np.clip(
                                np.dot(
                                    approach_world,
                                    [0.0, 0.0, -1.0],
                                ),
                                -1.0,
                                1.0,
                            )
                        )
                    ),
                }
            target_q[5] = env.data.ctrl[arm.aids][5]
            arm.move_ctrl(target_q, config.minimum_segment_frames)
            contacted = arm.close_until_contact(
                [BLOCK_NAME],
                min_pct=1.0,
                squeeze_pct=config.close_squeeze_pct,
                max_frames=config.close_max_frames,
                static_contact_geoms=pads["static"],
                moving_contact_geoms=pads["moving"],
                pinch_axis=plan.grasp.world_pinch_axis,
                minimum_contact_force_n=MINIMUM_INITIAL_CONTACT_FORCE_N,
                minimum_normal_alignment=MINIMUM_CONTACT_NORMAL_ALIGNMENT,
            )
            holding_gripper = float(env.data.ctrl[arm.aids][5])
            acquisition = observe_acquisition(
                arm,
                BLOCK_NAME,
                plan.grasp.world_pinch_axis,
                contact_close_succeeded=contacted,
                maximum_penetration_m=monitor.maximum_penetration_m,
            )
            if acquisition_failure_reason(acquisition) is None:
                tracker = monitor.begin_retention()
        else:
            arm.move_ctrl(target_q, frames)
            if stage.startswith("lift"):
                lifted_center_z = max(
                    lifted_center_z,
                    float(env.data.xpos[body, 2]),
                )
            if stage.startswith("release"):
                holding_gripper = None
        monitor.snapshot()

    monitor.end_retention()
    monitor.set_stage("final_settle")
    arm.step_frames(config.object_settle_frames)
    monitor.snapshot()
    final_center = env.data.xpos[body].copy()
    putback_error_m = float(np.linalg.norm(final_center - initial_center))
    speed_m_s = float(np.linalg.norm(env.data.cvel[body, 3:]))
    angular_speed_rad_s = float(np.linalg.norm(env.data.cvel[body, :3]))
    release_stable = bool(
        speed_m_s <= 0.05
        and angular_speed_rad_s <= 0.5
        and _has_table_contact(env, arm)
        and not monitor._has_robot_target_contact(env.data)
    )
    home_error_rad = float(
        np.max(np.abs(arm.qpos() - ROBOT_INITIAL_QPOS_RAD))
    )
    home_ctrl_error_rad = float(
        np.max(
            np.abs(
                env.data.ctrl[arm.aids] - ROBOT_INITIAL_QPOS_RAD
            )
        )
    )
    if acquisition is None:
        raise RuntimeError("pick cycle has no close waypoint")
    if realized_grasp_metrics is None:
        raise RuntimeError("pick cycle has no realized grasp metrics")
    acquisition_failure = acquisition_failure_reason(acquisition)
    acquisition_success = acquisition_failure is None
    pre_release_loss = bool(tracker is not None and tracker.pre_release_loss)
    contact_gap_frames = (
        0 if tracker is None else tracker.maximum_gap_frames
    )
    excessive_penetration = bool(
        monitor.maximum_penetration_m
        > MAXIMUM_GRIPPER_PENETRATION_M
    )
    retention_success = bool(
        acquisition_success
        and not pre_release_loss
        and not excessive_penetration
    )
    robot_home = bool(
        home_error_rad <= MAX_HOME_ERROR_RAD
        and home_ctrl_error_rad <= 1e-9
    )
    cycle_success = bool(
        retention_success
        and putback_error_m <= MAX_PUTBACK_ERROR_M
        and release_stable
        and not monitor.unexpected_contacts
        and robot_home
    )
    if initial_contacts:
        failure_stage = "unexpected_robot_contact"
    elif settle_drift > MAX_SETTLE_DRIFT_M:
        failure_stage = "release_unstable"
    elif acquisition_failure is not None:
        failure_stage = acquisition_failure
    elif excessive_penetration:
        failure_stage = "excessive_penetration"
    elif pre_release_loss:
        failure_stage = _loss_failure_stage(
            None if tracker is None else tracker.failure_stage
        )
    elif monitor.unexpected_contacts:
        failure_stage = "unexpected_robot_contact"
    elif putback_error_m > MAX_PUTBACK_ERROR_M:
        failure_stage = "putback_failed"
    elif not release_stable:
        failure_stage = "release_unstable"
    elif not robot_home:
        failure_stage = "return_home_failed"
    else:
        failure_stage = None
    return {
        "acquisition_success": acquisition_success,
        "retention_success": retention_success,
        "cycle_success": cycle_success,
        "episode_success": cycle_success,
        "pre_release_loss": pre_release_loss,
        "failure_stage": failure_stage,
        "maximum_penetration_m": monitor.maximum_penetration_m,
        "contact_gap_frames": contact_gap_frames,
        "grasp_success": retention_success,
        "success": cycle_success,
        "failure": failure_stage,
        "candidate_id": plan.grasp.candidate_id,
        "candidate_geometry": plan.grasp.to_dict(),
        "joint_path_length": plan.joint_path_length,
        "planned_at_grasp_position_residual_m": (
            plan.planned_at_grasp_position_residual_m
        ),
        "planned_at_grasp_pinch_axis_score": (
            plan.planned_at_grasp_pinch_axis_score
        ),
        "planned_at_grasp_approach_error_rad": (
            plan.planned_at_grasp_approach_error_rad
        ),
        **realized_grasp_metrics,
        "maximum_preclose_displacement_m": (
            monitor.maximum_preclose_displacement_m
        ),
        "predicted_retention_success": (
            plan.predicted_retention_success
        ),
        "predicted_acquisition_success": (
            plan.predicted_acquisition_success
        ),
        "reliability_source": plan.reliability_source,
        "contact_close_succeeded": contacted,
        "fixed_contact_force_n": acquisition.fixed_force_n,
        "moving_contact_force_n": acquisition.moving_force_n,
        "fixed_normal_alignment": acquisition.fixed_normal_alignment,
        "moving_normal_alignment": acquisition.moving_normal_alignment,
        "lift_m": lifted_center_z - float(initial_center[2]),
        "initial_settle_drift_m": settle_drift,
        "initial_robot_contacts": list(initial_contacts),
        "unexpected_contacts": [
            {key: value for key, value in item.items() if key != "key"}
            for item in monitor.unexpected_contacts
        ],
        "putback_error_m": putback_error_m,
        "release_stable": release_stable,
        "final_speed_m_s": speed_m_s,
        "final_angular_speed_rad_s": angular_speed_rad_s,
        "robot_home": robot_home,
        "home_error_rad": home_error_rad,
        "home_ctrl_error_rad": home_ctrl_error_rad,
        "trajectory": monitor.trace,
    }


def _sample_pose(
    rng: np.random.Generator,
    shape: str,
    x_bin: int,
    y_bin: int,
) -> tuple[tuple[float, float], float]:
    def sample_bin(bounds_1d: tuple[float, float], index: int) -> float:
        edges = np.linspace(bounds_1d[0], bounds_1d[1], 4)
        return float(rng.uniform(edges[index], edges[index + 1]))

    attrs = {"id": BLOCK_NAME, "shape": shape}
    for _ in range(10_000):
        yaw = float(rng.uniform(-math.pi, math.pi))
        bounds = _center_sampling_bounds("block", attrs, yaw)
        if bounds is None:
            continue
        x_bounds, y_bounds = bounds
        center_xy = (
            sample_bin(x_bounds, x_bin),
            sample_bin(y_bounds, y_bin),
        )
        radius = float(np.linalg.norm(center_xy))
        if (
            BLOCK_REACH_RADIUS_M[0]
            <= radius
            <= BLOCK_REACH_RADIUS_M[1]
        ):
            placement = AssetPlacement(
                asset_id=BLOCK_NAME,
                role="block",
                center_m=(
                    center_xy[0],
                    center_xy[1],
                    float(BLOCK_SPECS[shape]["extent_m"][2] / 2.0),
                ),
                yaw_rad=yaw,
            )
            if placement_overlaps_initial_robot(placement, attrs):
                continue
            return center_xy, yaw
    raise RuntimeError(
        f"could not sample deployment-valid {shape} pose in bin "
        f"{x_bin}/{y_bin}"
    )


def _included_cells(shape: str) -> tuple[tuple[int, int, str], ...]:
    excluded = set(EXCLUDED_CELLS_BY_SHAPE[shape])
    return tuple(
        (x_bin, y_bin, f"{x_label}_{y_label}")
        for y_bin, y_label in enumerate(Y_LABELS)
        for x_bin, x_label in enumerate(X_LABELS)
        if f"{x_label}_{y_label}" not in excluded
    )


def _yaw_bin(yaw_rad: float) -> str:
    degrees = (math.degrees(yaw_rad) + 180.0) % 360.0 - 180.0
    index = min(7, int((degrees + 180.0) // 45.0))
    low = -180 + index * 45
    return f"{low:+04d}_{low + 45:+04d}deg"


def _new_metric_bucket() -> dict[str, Any]:
    return {
        "attempts": 0,
        "acquisition_successes": 0,
        "retention_successes": 0,
        "cycle_successes": 0,
        "penetrations_m": [],
        "path_lengths": [],
    }


def _update_metric_bucket(
    bucket: dict[str, Any],
    result: dict[str, Any],
) -> None:
    bucket["attempts"] += 1
    bucket["acquisition_successes"] += int(
        result["acquisition_success"]
    )
    bucket["retention_successes"] += int(result["retention_success"])
    bucket["cycle_successes"] += int(result["cycle_success"])
    bucket["penetrations_m"].append(result["maximum_penetration_m"])
    bucket["path_lengths"].append(result["joint_path_length"])


def _metric_payload(bucket: dict[str, Any]) -> dict[str, Any]:
    attempts = int(bucket["attempts"])
    penetration = bucket["penetrations_m"]
    paths = bucket["path_lengths"]
    acquisition = int(bucket["acquisition_successes"])
    retention = int(bucket["retention_successes"])
    cycle = int(bucket["cycle_successes"])
    return {
        "attempts": attempts,
        "acquisition_successes": acquisition,
        "acquisition_success_rate": acquisition / attempts if attempts else 0.0,
        "acquisition_posterior_mean": (acquisition + 1) / (attempts + 2),
        "retention_successes": retention,
        "retention_success_rate": retention / attempts if attempts else 0.0,
        "retention_posterior_mean": (retention + 1) / (attempts + 2),
        "cycle_successes": cycle,
        "cycle_success_rate": cycle / attempts if attempts else 0.0,
        "penetration_p95_m": (
            float(np.percentile(penetration, 95)) if penetration else None
        ),
        "mean_path_length": (
            float(np.mean(paths)) if paths else None
        ),
    }


def _new_stats() -> dict[str, Any]:
    return {
        "proposals": 0,
        "initial_valid": 0,
        "plannable": 0,
        "top1_acquisition_successes": 0,
        "top1_retention_successes": 0,
        "retention_success_at_2": 0,
        "top1_cycle_successes": 0,
        "failure_counts": Counter(),
        "top1_failure_stage_counts": Counter(),
        "candidate_attempt_failure_stage_counts": Counter(),
        "candidate_results": defaultdict(_new_metric_bucket),
        "candidate_cell_results": defaultdict(_new_metric_bucket),
        "radial_results": defaultdict(Counter),
        "yaw_results": defaultdict(Counter),
        "cell_results": defaultdict(Counter),
        "candidate_geometry": {},
        "failure_examples": {},
        "successful_penetrations_m": [],
    }


def _pose_counter_payload(counter: Counter[str]) -> dict[str, Any]:
    denominator = counter["initial_valid"]
    return {
        "initial_valid": denominator,
        "plannable": counter["plannable"],
        "planning_coverage": (
            counter["plannable"] / denominator if denominator else 0.0
        ),
        "top1_acquisition_successes": counter["top1_acquisition"],
        "top1_acquisition_success_rate": (
            counter["top1_acquisition"] / denominator
            if denominator
            else 0.0
        ),
        "top1_retention_successes": counter["top1_retention"],
        "top1_retention_success_rate": (
            counter["top1_retention"] / denominator
            if denominator
            else 0.0
        ),
        "retention_success_at_2": counter["retention_at_2"],
        "retention_success_at_2_rate": (
            counter["retention_at_2"] / denominator
            if denominator
            else 0.0
        ),
        "top1_cycle_successes": counter["top1_cycle"],
        "top1_cycle_success_rate": (
            counter["top1_cycle"] / denominator
            if denominator
            else 0.0
        ),
    }


def _stats_payload(stats: dict[str, Any]) -> dict[str, Any]:
    denominator = stats["initial_valid"]
    candidate_by_cell: dict[str, dict[str, Any]] = defaultdict(dict)
    for (cell, candidate_id), bucket in stats[
        "candidate_cell_results"
    ].items():
        candidate_by_cell[cell][candidate_id] = _metric_payload(bucket)
    return {
        "proposals": stats["proposals"],
        "initial_valid": denominator,
        "plannable": stats["plannable"],
        "planning_coverage": (
            stats["plannable"] / denominator if denominator else 0.0
        ),
        "top1_acquisition_successes": (
            stats["top1_acquisition_successes"]
        ),
        "top1_acquisition_success_rate": (
            stats["top1_acquisition_successes"] / denominator
            if denominator
            else 0.0
        ),
        "top1_retention_successes": (
            stats["top1_retention_successes"]
        ),
        "top1_retention_success_rate": (
            stats["top1_retention_successes"] / denominator
            if denominator
            else 0.0
        ),
        "retention_success_at_2": stats["retention_success_at_2"],
        "retention_success_at_2_rate": (
            stats["retention_success_at_2"] / denominator
            if denominator
            else 0.0
        ),
        "top1_cycle_successes": stats["top1_cycle_successes"],
        "top1_cycle_success_rate": (
            stats["top1_cycle_successes"] / denominator
            if denominator
            else 0.0
        ),
        "failure_counts": dict(stats["failure_counts"]),
        "top1_failure_stage_counts": dict(
            stats["top1_failure_stage_counts"]
        ),
        "candidate_attempt_failure_stage_counts": dict(
            stats["candidate_attempt_failure_stage_counts"]
        ),
        "candidate_reliability": {
            candidate_id: _metric_payload(bucket)
            for candidate_id, bucket in sorted(
                stats["candidate_results"].items()
            )
        },
        "candidate_reliability_by_cell": {
            cell: dict(sorted(results.items()))
            for cell, results in sorted(candidate_by_cell.items())
        },
        "radial_alignment_reliability": {
            key: _pose_counter_payload(counter)
            for key, counter in sorted(stats["radial_results"].items())
        },
        "yaw_reliability": {
            key: _pose_counter_payload(counter)
            for key, counter in sorted(stats["yaw_results"].items())
        },
        "by_cell": {
            key: _pose_counter_payload(counter)
            for key, counter in sorted(stats["cell_results"].items())
        },
        "candidate_geometry": stats["candidate_geometry"],
        "failure_examples": stats["failure_examples"],
        "maximum_successful_penetration_m": max(
            stats["successful_penetrations_m"],
            default=0.0,
        ),
    }


def _promotion_order(results: dict[str, dict[str, Any]]) -> list[str]:
    return sorted(
        (
            candidate_id
            for candidate_id, result in results.items()
            if result["attempts"] > 0
        ),
        key=lambda candidate_id: (
            -results[candidate_id]["retention_posterior_mean"],
            -results[candidate_id]["acquisition_posterior_mean"],
            (
                math.inf
                if results[candidate_id]["penetration_p95_m"] is None
                else results[candidate_id]["penetration_p95_m"]
            ),
            (
                math.inf
                if results[candidate_id]["mean_path_length"] is None
                else results[candidate_id]["mean_path_length"]
            ),
        ),
    )


def reliability_calibration_payload(
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Build the non-destructive v2 calibration and promoted policy."""
    by_shape = {}
    for shape, shape_summary in summary["by_shape"].items():
        global_order = _promotion_order(
            shape_summary["candidate_reliability"]
        )
        promoted = set(global_order[:6])
        for results in shape_summary[
            "candidate_reliability_by_cell"
        ].values():
            promoted.update(_promotion_order(results)[:2])
        by_shape[shape] = {
            "candidate_geometry": shape_summary["candidate_geometry"],
            "candidate_reliability": (
                shape_summary["candidate_reliability"]
            ),
            "candidate_reliability_by_cell": (
                shape_summary["candidate_reliability_by_cell"]
            ),
            "radial_alignment_reliability": (
                shape_summary["radial_alignment_reliability"]
            ),
            "yaw_reliability": shape_summary["yaw_reliability"],
            "global_order": global_order,
            "promoted_candidate_ids": [
                candidate_id
                for candidate_id in global_order
                if candidate_id in promoted
            ],
        }
    return {
        "schema": "desk01_grasp_reliability_v2",
        "source": {
            "phase": summary["phase"],
            "seed": summary["seed"],
            "poses_per_cell": summary["poses_per_cell"],
            "candidate_profile": summary["candidate_profile"],
            "cell_sampling": summary["cell_sampling"],
            "thresholds": summary["thresholds"],
        },
        "ranking_priority": [
            "retention_posterior_mean",
            "acquisition_posterior_mean",
            "penetration_p95_m",
            "mean_path_length",
        ],
        "posterior": "Beta(1,1)",
        "by_shape": by_shape,
    }


def _wilson_interval(successes: int, attempts: int) -> list[float]:
    if attempts == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = successes / attempts
    denominator = 1.0 + z * z / attempts
    center = (p + z * z / (2.0 * attempts)) / denominator
    half = (
        z
        * math.sqrt(
            p * (1.0 - p) / attempts
            + z * z / (4.0 * attempts * attempts)
        )
        / denominator
    )
    return [max(0.0, center - half), min(1.0, center + half)]


def _admission_report(summary: dict[str, Any]) -> dict[str, Any]:
    report = {}
    for shape, metrics in summary["by_shape"].items():
        denominator = metrics["initial_valid"]
        poses_per_cell = int(summary["poses_per_cell"])
        included_cells = summary.get("cell_sampling", {}).get(
            "included_by_shape",
            {},
        ).get(
            shape,
            [
                f"{x_label}_{y_label}"
                for y_label in Y_LABELS
                for x_label in X_LABELS
            ],
        )
        expected_denominator = len(included_cells) * poses_per_cell
        required_cell_top1 = math.ceil(0.80 * poses_per_cell)
        required_top1 = math.ceil(0.90 * expected_denominator)
        required_at_2 = math.ceil(0.95 * expected_denominator)
        cell_pass = set(metrics["by_cell"]) == set(included_cells) and all(
            metrics["by_cell"][cell]["initial_valid"] == poses_per_cell
            and metrics["by_cell"][cell]["top1_retention_successes"]
            >= required_cell_top1
            for cell in included_cells
        )
        top1 = metrics["top1_retention_successes"]
        at2 = metrics["retention_success_at_2"]
        coverage = metrics["planning_coverage"]
        penetration_ok = (
            metrics["maximum_successful_penetration_m"]
            <= MAXIMUM_GRIPPER_PENETRATION_M
        )
        passed = bool(
            denominator == expected_denominator
            and top1 >= required_top1
            and at2 >= required_at_2
            and cell_pass
            and coverage >= 0.95
            and penetration_ok
        )
        report[shape] = {
            "passed": passed,
            "denominator": denominator,
            "expected_denominator": expected_denominator,
            "included_cells": included_cells,
            "required_top1_retention_successes": required_top1,
            "required_retention_success_at_2": required_at_2,
            "required_top1_per_cell": required_cell_top1,
            "top1_retention_successes": top1,
            "top1_retention_rate": (
                top1 / denominator if denominator else 0.0
            ),
            "top1_wilson_95": _wilson_interval(top1, denominator),
            "retention_success_at_2": at2,
            "retention_success_at_2_rate": (
                at2 / denominator if denominator else 0.0
            ),
            "success_at_2_wilson_95": _wilson_interval(at2, denominator),
            "planning_coverage": coverage,
            "all_cells_top1_at_least_16_of_20": cell_pass,
            "all_included_cells_top1_at_least_80pct": cell_pass,
            "successful_penetration_at_most_5mm": penetration_ok,
        }
    return report


def _load_calibration(path: Path) -> dict[str, Any]:
    calibration = json.loads(path.read_text())
    if calibration.get("schema") not in {
        "desk01_grasp_reliability_v2",
        "desk01_grasp_reliability_v3",
    }:
        raise ValueError(f"{path} is not a desk01 v2/v3 grasp calibration")
    return calibration


def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    summaries: dict[str, dict[str, Any]] = {}
    shape_offsets = {"cube": 0, "cuboid": 10_000, "l_block": 20_000}
    calibration = (
        _load_calibration(args.calibration)
        if args.phase == "c"
        else None
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("")

    def record_row(row: dict[str, Any]) -> None:
        with args.output.open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    for shape in args.shapes:
        rng = np.random.default_rng(args.seed + shape_offsets[shape])
        stats = _new_stats()
        allowed = (
            set(
                calibration["by_shape"][shape][
                    "promoted_candidate_ids"
                ]
            )
            if calibration is not None
            else None
        )
        for y_bin, y_label in enumerate(Y_LABELS):
            for x_bin, x_label in enumerate(X_LABELS):
                cell = f"{x_label}_{y_label}"
                if cell in EXCLUDED_CELLS_BY_SHAPE[shape]:
                    continue
                valid_in_cell = 0
                proposals_in_cell = 0
                while (
                    valid_in_cell < args.poses_per_cell
                    and proposals_in_cell < args.max_proposals_per_cell
                ):
                    center_xy, yaw = _sample_pose(
                        rng,
                        shape,
                        x_bin,
                        y_bin,
                    )
                    proposal_index = stats["proposals"]
                    stats["proposals"] += 1
                    proposals_in_cell += 1
                    row: dict[str, Any] = {
                        "phase": args.phase,
                        "shape": shape,
                        "proposal_index": proposal_index,
                        "cell": cell,
                        "center_xy_m": list(center_xy),
                        "yaw_rad": yaw,
                        "yaw_deg": math.degrees(yaw),
                    }
                    env = make_single_block_env(shape, center_xy, yaw)
                    try:
                        _, settle_drift, initial_contacts = _reset_and_settle(
                            env,
                            settle_frames=args.settle_frames,
                        )
                        row["initial_settle_drift_m"] = settle_drift
                        row["initial_robot_contacts"] = list(initial_contacts)
                        if (
                            initial_contacts
                            or settle_drift > MAX_SETTLE_DRIFT_M
                        ):
                            row["status"] = (
                                "initial_robot_contact"
                                if initial_contacts
                                else "initial_settle_drift"
                            )
                            record_row(row)
                            continue
                        valid_in_cell += 1
                        stats["initial_valid"] += 1
                        stats["cell_results"][cell]["initial_valid"] += 1
                        yaw_key = _yaw_bin(yaw)
                        stats["yaw_results"][yaw_key]["initial_valid"] += 1
                        plans, planning_failures = (
                            _plan_pick_cycle_candidates(
                                env,
                                profile=args.candidate_profile,
                                cell=cell,
                                calibration=calibration,
                                allowed_candidate_ids=allowed,
                                max_feasible_plans=(
                                    2 if args.phase == "c" else None
                                ),
                            )
                        )
                    finally:
                        env.close()
                    row["planning_failures"] = planning_failures
                    row["feasible_candidate_count"] = len(plans)
                    if not plans:
                        row.update(
                            {
                                "status": "unreachable",
                                "acquisition_success": False,
                                "retention_success": False,
                                "cycle_success": False,
                                "episode_success": False,
                                "pre_release_loss": False,
                                "failure_stage": "unreachable",
                                "maximum_penetration_m": 0.0,
                                "contact_gap_frames": 0,
                                "candidate_attempts": [],
                            }
                        )
                        stats["failure_counts"]["unreachable"] += 1
                        stats["top1_failure_stage_counts"][
                            "unreachable"
                        ] += 1
                        stats["failure_examples"].setdefault(
                            "unreachable",
                            row.copy(),
                        )
                        record_row(row)
                        continue

                    stats["plannable"] += 1
                    stats["cell_results"][cell]["plannable"] += 1
                    stats["yaw_results"][yaw_key]["plannable"] += 1
                    attempts: list[dict[str, Any]] = []
                    plans_to_run = (
                        plans
                        if args.phase in {"a", "b"}
                        else plans[:2]
                    )
                    for rank, plan in enumerate(plans_to_run, start=1):
                        rollout_env = make_single_block_env(
                            shape,
                            center_xy,
                            yaw,
                        )
                        try:
                            result = _execute_pick_cycle(
                                rollout_env,
                                plan,
                                settle_frames=args.settle_frames,
                                close_squeeze_pct=args.close_squeeze_pct,
                            )
                        finally:
                            rollout_env.close()
                        attempts.append({"rank": rank, **result})
                        stats["candidate_geometry"][
                            result["candidate_id"]
                        ] = {
                            key: value
                            for key, value in result[
                                "candidate_geometry"
                            ].items()
                            if not key.startswith("world_")
                            and key not in {"block_id"}
                        }
                        _update_metric_bucket(
                            stats["candidate_results"][
                                result["candidate_id"]
                            ],
                            result,
                        )
                        _update_metric_bucket(
                            stats["candidate_cell_results"][
                                (cell, result["candidate_id"])
                            ],
                            result,
                        )
                        if result["failure_stage"] is not None:
                            stats["candidate_attempt_failure_stage_counts"][
                                result["failure_stage"]
                            ] += 1
                        if (
                            result["failure_stage"] is not None
                            and result["failure_stage"]
                            not in stats["failure_examples"]
                        ):
                            stats["failure_examples"][
                                result["failure_stage"]
                            ] = {
                                "shape": shape,
                                "cell": cell,
                                "center_xy_m": list(center_xy),
                                "yaw_rad": yaw,
                                **result,
                            }
                        if (
                            args.phase == "c"
                            and result["retention_success"]
                        ):
                            break

                    top1 = attempts[0]
                    retention_at_2 = any(
                        attempt["retention_success"]
                        for attempt in attempts[:2]
                    )
                    stats["top1_acquisition_successes"] += int(
                        top1["acquisition_success"]
                    )
                    stats["top1_retention_successes"] += int(
                        top1["retention_success"]
                    )
                    stats["retention_success_at_2"] += int(retention_at_2)
                    stats["top1_cycle_successes"] += int(
                        top1["cycle_success"]
                    )
                    if top1["failure_stage"] is not None:
                        stats["top1_failure_stage_counts"][
                            top1["failure_stage"]
                        ] += 1
                    for counter in (
                        stats["cell_results"][cell],
                        stats["yaw_results"][yaw_key],
                    ):
                        counter["top1_acquisition"] += int(
                            top1["acquisition_success"]
                        )
                        counter["top1_retention"] += int(
                            top1["retention_success"]
                        )
                        counter["retention_at_2"] += int(retention_at_2)
                        counter["top1_cycle"] += int(
                            top1["cycle_success"]
                        )
                    radial_key = radial_alignment_bin(
                        center_xy,
                        plans[0].grasp.world_pinch_axis,
                    )
                    if radial_key is not None:
                        radial = stats["radial_results"][radial_key]
                        radial["initial_valid"] += 1
                        radial["plannable"] += 1
                        radial["top1_acquisition"] += int(
                            top1["acquisition_success"]
                        )
                        radial["top1_retention"] += int(
                            top1["retention_success"]
                        )
                        radial["retention_at_2"] += int(retention_at_2)
                        radial["top1_cycle"] += int(
                            top1["cycle_success"]
                        )
                    if top1["retention_success"]:
                        stats["successful_penetrations_m"].append(
                            top1["maximum_penetration_m"]
                        )
                    if not retention_at_2:
                        stats["failure_counts"][
                            attempts[-1]["failure_stage"]
                            or "retention_failed"
                        ] += 1
                    row.update(
                        {
                            "status": (
                                "retention_success"
                                if retention_at_2
                                else "retention_failed"
                            ),
                            "acquisition_success": (
                                top1["acquisition_success"]
                            ),
                            "retention_success": (
                                top1["retention_success"]
                            ),
                            "cycle_success": top1["cycle_success"],
                            "episode_success": top1["episode_success"],
                            "pre_release_loss": top1["pre_release_loss"],
                            "failure_stage": top1["failure_stage"],
                            "maximum_penetration_m": (
                                top1["maximum_penetration_m"]
                            ),
                            "contact_gap_frames": (
                                top1["contact_gap_frames"]
                            ),
                            "retention_success_at_2": retention_at_2,
                            "candidate_attempts": attempts,
                        }
                    )
                    record_row(row)
                    print(
                        f"phase={args.phase} shape={shape} cell={cell} "
                        f"valid={valid_in_cell}/{args.poses_per_cell} "
                        f"plans={len(plans)} top1_retention="
                        f"{top1['retention_success']} retention@2="
                        f"{retention_at_2} candidate="
                        f"{top1['candidate_id']}",
                        flush=True,
                    )
                if valid_in_cell < args.poses_per_cell:
                    raise RuntimeError(
                        f"{shape}/{cell}: sampled only {valid_in_cell}/"
                        f"{args.poses_per_cell} initial-valid poses"
                    )
        summaries[shape] = _stats_payload(stats)

    summary = {
        "schema": "desk01_single_grasp_sweep_v2",
        "phase": args.phase,
        "seed": args.seed,
        "shapes": list(args.shapes),
        "poses_per_cell": args.poses_per_cell,
        "max_proposals_per_cell": args.max_proposals_per_cell,
        "candidate_profile": args.candidate_profile,
        "close_squeeze_pct": args.close_squeeze_pct,
        "cell_sampling": {
            "initial_robot_occupancy_filter": (
                "tasks.desk01.layout.placement_overlaps_initial_robot"
            ),
            "included_by_shape": {
                shape: [cell for _, _, cell in _included_cells(shape)]
                for shape in SHAPES
            },
            "excluded_by_shape": {
                shape: list(EXCLUDED_CELLS_BY_SHAPE[shape])
                for shape in SHAPES
            },
        },
        "physics": {
            "timestep_s": DESK_PHYSICS_TIMESTEP_S,
            "substeps_per_control_frame": SUBSTEPS,
            "control_frame_s": DESK_PHYSICS_TIMESTEP_S * SUBSTEPS,
            "control_frequency_hz": 1.0
            / (DESK_PHYSICS_TIMESTEP_S * SUBSTEPS),
        },
        "motion": {
            "cartesian_node_m": CARTESIAN_NODE_M,
            "lift_m": SHORT_LIFT_M,
            "translation_out_m": SHORT_TRANSLATION_M,
            "translation_back_m": SHORT_TRANSLATION_M,
            "translation_direction": "toward_table_center",
            "hold_frames": 0,
        },
        "thresholds": {
            "maximum_gripper_penetration_m": (
                MAXIMUM_GRIPPER_PENETRATION_M
            ),
            "pre_release_loss_gap_frames_50hz": 3,
            "maximum_putback_error_m": MAX_PUTBACK_ERROR_M,
            "maximum_home_error_rad": MAX_HOME_ERROR_RAD,
        },
        "by_shape": summaries,
    }
    if args.phase == "c":
        summary["admission"] = _admission_report(summary)
        summary["all_shapes_passed"] = all(
            item["passed"] for item in summary["admission"].values()
        )

    with args.output.open("a") as stream:
        stream.write(
            json.dumps({"summary": summary}, ensure_ascii=False) + "\n"
        )
    if args.phase == "b":
        payload = reliability_calibration_payload(summary)
        args.reliability_output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        args.reliability_output.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("a", "b", "c"), required=True)
    parser.add_argument(
        "--shape",
        action="append",
        choices=SHAPES,
        dest="shapes",
        help="shape to include; repeatable, default is all three",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--poses-per-cell", type=int)
    parser.add_argument("--max-proposals-per-cell", type=int, default=200)
    parser.add_argument(
        "--close-squeeze-pct",
        type=float,
        default=ExecutionConfig.close_squeeze_pct,
    )
    parser.add_argument("--settle-frames", type=int, default=25)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--reliability-output",
        type=Path,
        default=DEFAULT_CALIBRATION,
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION,
    )
    args = parser.parse_args()
    defaults = PHASE_DEFAULTS[args.phase]
    if args.shapes is None:
        args.shapes = list(SHAPES)
    if args.seed is None:
        args.seed = defaults["seed"]
    if args.poses_per_cell is None:
        args.poses_per_cell = defaults["poses_per_cell"]
    args.candidate_profile = defaults["profile"]
    if args.output is None:
        args.output = ARTIFACT_ROOT / f"phase_{args.phase}_rollouts.jsonl"
    if args.poses_per_cell <= 0:
        parser.error("--poses-per-cell must be positive")
    if args.max_proposals_per_cell < args.poses_per_cell:
        parser.error(
            "--max-proposals-per-cell must be >= --poses-per-cell"
        )
    if args.close_squeeze_pct < 0.0:
        parser.error("--close-squeeze-pct must be non-negative")
    if args.settle_frames < 0:
        parser.error("--settle-frames must be non-negative")
    if args.phase == "c" and not args.calibration.is_file():
        parser.error(f"v2 calibration not found: {args.calibration}")
    return args


def main() -> None:
    run_sweep(parse_args())


if __name__ == "__main__":
    main()
