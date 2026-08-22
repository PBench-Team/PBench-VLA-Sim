"""Continuous joint-space planning for toaster task0 through task9.

The planner is deliberately side-effect free: MuJoCo state is only borrowed
for IK and contact queries and is restored after every query.  Object motion is
performed later by the executor, so consecutive primitives are chained through
their real robot joint endpoint and only the complete task receives a return-
home suffix.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import pairwise
from time import perf_counter
from typing import Any

import mujoco
import numpy as np

from tasks.assets.toaster.model import (
    bread_box_collision_geom_names,
    toaster_slot_collision_geom_names,
)
from tasks.common.arm import REST, Arm
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.toaster.catalog import (
    BreadTransfer,
    MoveSlider,
    PressSwitch,
    PrimitiveStep,
    TaskSpec,
)
from tasks.toaster.expert.models import (
    JointWaypoint,
    PlanningError,
    PrimitivePlan,
    TaskPlan,
)
from tasks.toaster.expert.quality import (
    LIVE_EDGE_MAXIMUM_JOINT_STEP_RAD,
    MAXIMUM_ATTACHED_ENVIRONMENT_PENETRATION_M,
    MINIMUM_PAD_AXIS_ALIGNMENT,
    MINIMUM_TRANSPORT_PAD_AXIS_ALIGNMENT,
    auxiliary_gripper_bread_contact_geoms,
    bread_auxiliary_large_face_contact_allowed,
    bread_contact_allowlist,
    bread_thickness_axis,
    classify_active_bread_surface_contact,
    pad_axis_alignment,
    unexpected_robot_contacts_along_edge,
)
from tasks.toaster.instance import (
    BREAD_COLLISION_HALF_X_M,
    BREAD_COLLISION_HALF_Y_M,
    BREAD_COLLISION_HALF_Z_M,
    BREAD_COLLISION_LOCAL_Z_M,
    BREAD_FREE_JOINT_BY_ID,
    CONTAINER_BODY_BY_POSITION,
    CONTAINER_FLOOR_TOP_Z_M,
    SWITCH_BODY_BY_COLOR,
    SWITCH_GEOM_BY_COLOR,
    TOASTER_SLOT_REFERENCE_SITE_BY_SIDE,
)
from tasks.toaster.strategy import strategy_for_scene
from tasks.toaster.success import (
    MAX_INSERTION_AXIS_ERROR_DEG,
    MAX_INSERTION_LATERAL_STEP_M,
    PRESERVED_ORIENTATION_TOLERANCE_DEG,
    insertion_orientation_metrics,
)

OPEN_GRIPPER_PCT = 60.0
CLOSED_GRIPPER_PCT = 0.0
TOASTER_SLOT_PREGRASP_GRIPPER_PCT = 12.0
GRASP_FACE_PRECONTACT_DISTANCE_M = 0.012
GRASP_FAR_STANDOFF_DISTANCE_M = 0.030
GRASP_FACE_ADVANCE_CARTESIAN_STEP_M = 0.004
GRASP_ENTRY_CARTESIAN_STEP_M = 0.004
GRASP_DESCENT_CARTESIAN_STEP_M = 0.004
GRASP_FRAME_TRANSITION_STEP_RAD = math.radians(20.0)
MINIMUM_CARRY_REFERENCE_Z_M = 0.200
TOASTER_SOURCE_MINIMUM_LIFT_DELTA_Z_M = 0.060
TOASTER_SOURCE_LATERAL_DEPARTURE_M = 0.030
INSERTION_CLEARANCE_M = 0.055
INSERTION_CARTESIAN_STEP_M = 0.004
GUIDED_INSERTION_TARGET_STEP_M = 0.003
GUIDED_INSERTION_RELEASE_CLEARANCE_M = 0.019
GUIDED_RELEASE_FIXED_PAD_DETACH_M = 0.012
RETURN_HOME_CLEARANCE_LIFT_M = 0.100
GRAVITY_RELEASE_JAW_MIDPOINT_ERROR_M = 0.005
CARRY_CARTESIAN_STEP_M = 0.005
CARRY_CARTESIAN_ESCAPE_DISTANCE_M = 0.080
CONTAINER_CARRY_SOLVER_ROTATION_LIMIT_DEG = 20.0
CARRY_AXIS_STEP_RAD = math.radians(5.0)
GUIDED_INSERTION_CENTER_ERROR_M = MAX_INSERTION_LATERAL_STEP_M
GUIDED_INSERTION_AXIS_ERROR_DEG = MAX_INSERTION_AXIS_ERROR_DEG
GUIDED_INSERTION_LONG_AXIS_ERROR_DEG = 5.0
GUIDED_INSERTION_THICKNESS_AXIS_ERROR_DEG = 12.0
HELD_WORLD_POSE_TRANSPORT_LIMIT_DEG = 15.0
TOASTER_SOURCE_EXTRACTION_WORLD_POSE_LIMIT_DEG = 25.0
HELD_WORLD_POSE_PLACEMENT_LIMIT_DEG = 89.0
HELD_WORLD_POSE_TRANSPORT_CENTER_LIMIT_M = 0.005
HELD_PLACEMENT_TOP_AXIS_LIMIT_DEG = 89.0
HELD_PLACEMENT_THICKNESS_AXIS_LIMIT_DEG = GUIDED_INSERTION_THICKNESS_AXIS_ERROR_DEG
GUIDED_INSERTION_MAXIMUM_JOINT_DISTANCE_RAD = 0.25
GUIDED_INSERTION_ALIGNMENT_MAXIMUM_JOINT_DISTANCE_RAD = 1.0
SAFE_ORIENTATION_ALIGNMENT_CENTER_ERROR_M = 0.015
SLIDER_CONTACT_CLEARANCE_M = 0.025
SLIDER_STROKE_M = 0.032
SLIDER_UP_HANDLE_CONTACT_LOCAL_XY_M = (-0.040, -0.014)
SLIDER_UP_SAFE_TRANSIT_LOCAL_XY_M = (-0.070, -0.080)
SLIDER_UP_SAFE_APPROACH_LOCAL_XY_M = (-0.050, -0.045)
SLIDER_UP_DETACH_LOCAL_XY_M = (-0.055, -0.040)
SLIDER_UP_STROKE_START_Z_M = 0.043
SLIDER_UP_STROKE_END_Z_M = 0.095
SLIDER_UP_STROKE_COUNT = 15

IK_REFERENCE_CORRECTION_STEPS = 5
IK_POSITION_LIMIT_M = 0.015
BREAD_PINCH_AXIS_SCORE_MIN = 0.9
BREAD_TRANSPORT_PINCH_AXIS_SCORE_MIN = MINIMUM_TRANSPORT_PAD_AXIS_ALIGNMENT
BREAD_LIFT_PINCH_AXIS_SCORE_MIN = 0.7
MECHANISM_PINCH_AXIS_SCORE_MIN = 0.85
BREAD_APPROACH_LIMIT_RAD = math.radians(75.0)
BREAD_TRANSIT_PINCH_AXIS_SCORE_MIN = 0.75
BREAD_TRANSIT_APPROACH_LIMIT_RAD = math.radians(100.0)
CONTAINER_SOURCE_LIFT_CENTER_LIMIT_M = 0.002
CONTAINER_SOURCE_LIFT_ROTATION_LIMIT_DEG = 10.0
JOINT_COLLISION_STEP_RAD = 0.035
COLLISION_DEPTH_TOLERANCE_M = 2e-5
MEASURED_ACTUATOR_LIMIT_TOLERANCE_RAD = 0.02
BREAD_LM_MAX_ITERATIONS = 120
BREAD_LM_DAMPING = 0.04
BREAD_LM_POSITION_WEIGHT = 1.0
BREAD_LM_AXIS_WEIGHT = 0.06
BREAD_LM_APPROACH_WEIGHT = 0.04
BREAD_LM_MAX_JOINT_STEP_RAD = 0.16
BREAD_LM_MIN_LINE_SEARCH_SCALE = 1.0 / 64.0
HELD_SOLVER_INTERNAL_MARGIN_RATIO = 1e-6
HELD_SOLVER_INTERNAL_CENTER_LIMIT_M = MAX_INSERTION_LATERAL_STEP_M * (
    1.0 - HELD_SOLVER_INTERNAL_MARGIN_RATIO
)
HELD_SOLVER_INTERNAL_ROTATION_LIMIT_RAD = math.radians(
    PRESERVED_ORIENTATION_TOLERANCE_DEG
) * (1.0 - HELD_SOLVER_INTERNAL_MARGIN_RATIO)
HELD_SOLVER_WORKING_MARGIN_RATIO = 2e-6
HELD_SOLVER_WORKING_CENTER_LIMIT_M = MAX_INSERTION_LATERAL_STEP_M * (
    1.0 - HELD_SOLVER_WORKING_MARGIN_RATIO
)
HELD_SOLVER_WORKING_ROTATION_LIMIT_RAD = math.radians(
    PRESERVED_ORIENTATION_TOLERANCE_DEG
) * (1.0 - HELD_SOLVER_WORKING_MARGIN_RATIO)
BREAD_STRICT_SUFFIX_BRANCH_IMPLEMENTATION = (
    "per_source_forward_strict_or_full_reverse_continuation_v2"
)
BREAD_STRICT_SUFFIX_BRANCH_EVIDENCE = "202608220130_task1_right_live_phi_scan"
BREAD_GRASP_SEATING_IMPLEMENTATION = "runtime_live_fixed_pad_seating_v1"
BREAD_GRASP_SEATING_OFFSET_BY_SOURCE = {"front_container": 0.00058}
BREAD_GRASP_SEATING_REALIZATION_LIMIT_M = 0.00025

_JAW_REFERENCE_GEOMS = ("fixed_jaw_box4", "moving_jaw_box2")
_TIP_REFERENCE_GEOMS = ("fixed_jaw_sph_tip1", "moving_jaw_sph_tip1")


@dataclass(frozen=True)
class _BreadSourceCandidate:
    """One fixed-layout source grasp, expressed only in the live bread frame."""

    local_x_m: float
    local_z_m: float
    approach_phi_rad: float
    requested_face_clearance_m: float
    fixed_pad_face_sign: float = 1.0


@dataclass(frozen=True)
class _BreadBranchAnchor:
    """One evidence qpos used only to seed a live target re-solve."""

    candidate_id: str
    endpoint_qpos_rad: tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class _BreadAcquisitionGeometry:
    """Live world-frame geometry for the fixed candidate at one source."""

    endpoint_reference_m: np.ndarray
    face_precontact_reference_m: np.ndarray
    far_standoff_reference_m: np.ndarray
    high_reference_m: np.ndarray
    pinch_axis: np.ndarray
    face_approach_axis: np.ndarray


@dataclass(frozen=True)
class _BreadAcquisitionTarget:
    """One IK target in the deterministic three-leg acquisition path."""

    stage: str
    reference_m: np.ndarray
    approach_axis: np.ndarray
    motion_axis: np.ndarray
    relaxed_constraints: bool = False
    active_bread_contact: bool = False
    pad_axis_edge_required: bool = False


_BREAD_SOURCE_CANDIDATE_BY_LOCATION = {
    "toaster_left_slot": _BreadSourceCandidate(
        0.0,
        0.025,
        math.radians(40.0),
        0.006,
        1.0,
    ),
    "toaster_right_slot": _BreadSourceCandidate(
        0.0,
        0.028,
        math.radians(40.0),
        0.002,
        1.0,
    ),
    "front_container": _BreadSourceCandidate(0.004, 0.025, math.radians(60.0), 0.002),
    "rear_container": _BreadSourceCandidate(
        0.004, 0.025, math.radians(60.0), 0.002261154
    ),
}

_BREAD_BRANCH_POLICY_BY_LOCATION = {
    "toaster_left_slot": "strict_suffix_reverse",
    "toaster_right_slot": "strict_suffix_reverse",
    "front_container": "strict_suffix_reverse",
    "rear_container": "full_path_reverse",
}

_BREAD_STRICT_SUFFIX_BRANCH_ANCHOR_BY_LOCATION = {
    "toaster_left_slot": _BreadBranchAnchor(
        "task1_layout0_left_preclosed_12pct",
        (
            0.20596237503144224,
            0.5903793440872239,
            -1.1808381959445613,
            1.4283454583900475,
            0.19302108742243806,
            0.0558532,
        ),
    ),
    "toaster_right_slot": _BreadBranchAnchor(
        "task1_layout0_right_preclosed_12pct",
        (
            0.43734696767647335,
            0.6267778558124949,
            -1.1118029831171448,
            1.199654738339641,
            0.39550587887677674,
            0.0558532,
        ),
    ),
    "front_container": _BreadBranchAnchor(
        "bdf005603ab56775",
        (
            0.7675567072997191,
            -0.3783702671157478,
            0.5830920707962435,
            0.9105869031856458,
            0.7576940265902493,
            0.977386,
        ),
    ),
    "rear_container": _BreadBranchAnchor(
        "374dd304c2633f31",
        (
            0.4525633019278155,
            0.7489641789441539,
            -0.8775149977052412,
            1.141252567623106,
            0.48401374297288074,
            0.977386,
        ),
    ),
}


@dataclass(frozen=True)
class _BreadAttachment:
    """Frozen bread pose and physical gripper references in the tcp frame."""

    rotation_gripper_bread: np.ndarray
    bread_from_site_gripper_m: np.ndarray
    fixed_pad_from_site_gripper_m: np.ndarray
    pad_axis_gripper: np.ndarray
    approach_axis_gripper: np.ndarray


@dataclass(frozen=True)
class _HeldPose:
    """One algebraically reconstructed held-bread and solver-reference pose."""

    bread_position_m: np.ndarray
    bread_rotation: np.ndarray
    site_gripper_position_m: np.ndarray
    site_gripper_rotation: np.ndarray
    fixed_reference_position_m: np.ndarray
    pinch_axis: np.ndarray
    approach_axis: np.ndarray


@dataclass
class _PlanningStats:
    ik_solve_calls: int = 0
    collision_edges_checked: int = 0
    collision_samples_checked: int = 0
    primitive_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ik_solve_calls": self.ik_solve_calls,
            "collision_edges_checked": self.collision_edges_checked,
            "collision_samples_checked": self.collision_samples_checked,
            "primitive_counts": dict(self.primitive_counts),
        }


class KinematicCollisionChecker:
    """Robot/environment contact checks on copied kinematic configurations."""

    def __init__(self, env: Any, arm: Arm):
        self.env = env
        self.model = env.model
        self.data = env.data
        self.arm = arm
        self.robot_bodies = self._robot_body_ids()
        # Retain the legacy named-body mechanism exception.  Bread planning
        # uses only explicit robot-geom/bread-geom pairs passed per phase.
        self.mechanism_contact_geoms = set(arm.pads["static"]) | set(arm.pads["moving"])
        self.mechanism_contact_geoms.update(
            geom
            for name in _TIP_REFERENCE_GEOMS
            if (geom := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name))
            >= 0
        )

    def _robot_body_ids(self) -> set[int]:
        base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        if base < 0:
            raise PlanningError("robot_base_missing", {"body": "base"})
        result: set[int] = set()
        for body in range(self.model.nbody):
            cursor = body
            while cursor > 0:
                if cursor == base:
                    result.add(body)
                    break
                cursor = int(self.model.body_parentid[cursor])
        return result

    def _body_name(self, body_id: int) -> str:
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or (
            "world" if body_id == 0 else f"body_{body_id}"
        )

    def contacts(
        self,
        qpos: np.ndarray,
        *,
        allowed_pad_bodies: Iterable[str] = (),
        allowed_contact_pairs: Iterable[tuple[int, int]] = (),
        stage: str | None = None,
        active_bread_target: str | None = None,
    ) -> tuple[dict[str, Any], ...]:
        allowed = set(allowed_pad_bodies)
        exact_allowed = frozenset(
            (int(robot_geom), int(other_geom))
            for robot_geom, other_geom in allowed_contact_pairs
        )
        active_bread_surface_geoms = (
            auxiliary_gripper_bread_contact_geoms(self.model)
            if active_bread_target is not None
            else frozenset()
        )
        saved = (
            self.data.qpos.copy(),
            self.data.qvel.copy(),
            self.data.ctrl.copy(),
        )
        try:
            self.data.qpos[self.arm.qadr] = qpos
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
            result = []
            for contact in self.data.contact:
                if float(contact.dist) >= -COLLISION_DEPTH_TOLERANCE_M:
                    continue
                geom1, geom2 = int(contact.geom1), int(contact.geom2)
                body1 = int(self.model.geom_bodyid[geom1])
                body2 = int(self.model.geom_bodyid[geom2])
                robot1 = body1 in self.robot_bodies
                robot2 = body2 in self.robot_bodies
                if robot1 == robot2:
                    continue
                robot_geom = geom1 if robot1 else geom2
                other_geom = geom2 if robot1 else geom1
                other_body = body2 if robot1 else body1
                surface_observation = None
                if (
                    active_bread_target is not None
                    and robot_geom in active_bread_surface_geoms
                ):
                    surface_observation = classify_active_bread_surface_contact(
                        self.model,
                        self.data,
                        contact,
                        active_bread_target=active_bread_target,
                        require_normal_alignment=False,
                    )
                    if (
                        stage is not None
                        and bread_auxiliary_large_face_contact_allowed(stage)
                        and surface_observation is not None
                        and surface_observation.valid
                    ):
                        continue
                if surface_observation is None:
                    if (robot_geom, other_geom) in exact_allowed:
                        continue
                    if (
                        robot_geom in self.mechanism_contact_geoms
                        and self._body_name(other_body) in allowed
                    ):
                        continue
                row = {
                    "geom1": mujoco.mj_id2name(
                        self.model, mujoco.mjtObj.mjOBJ_GEOM, geom1
                    ),
                    "geom2": mujoco.mj_id2name(
                        self.model, mujoco.mjtObj.mjOBJ_GEOM, geom2
                    ),
                    "depth_m": -float(contact.dist),
                }
                if surface_observation is not None:
                    row.update(surface_observation.to_dict())
                result.append(row)
            return tuple(result)
        finally:
            self.data.qpos[:], self.data.qvel[:], self.data.ctrl[:] = saved
            mujoco.mj_forward(self.model, self.data)

    def edge_is_free(
        self,
        start_q: np.ndarray,
        goal_q: np.ndarray,
        *,
        allowed_pad_bodies: Iterable[str] = (),
        allowed_contact_pairs: Iterable[tuple[int, int]] = (),
        stage: str | None = None,
        active_bread_target: str | None = None,
        stats: _PlanningStats | None = None,
    ) -> bool:
        start = np.asarray(start_q, dtype=float)
        goal = np.asarray(goal_q, dtype=float)
        steps = max(
            1,
            math.ceil(float(np.max(np.abs(goal - start))) / JOINT_COLLISION_STEP_RAD),
        )
        if stats is not None:
            stats.collision_edges_checked += 1
            stats.collision_samples_checked += steps + 1
        return all(
            not self.contacts(
                (1.0 - alpha) * start + alpha * goal,
                allowed_pad_bodies=allowed_pad_bodies,
                allowed_contact_pairs=allowed_contact_pairs,
                stage=stage,
                active_bread_target=active_bread_target,
            )
            for alpha in np.linspace(0.0, 1.0, steps + 1)
        )


def _unit(vector: np.ndarray, field_name: str) -> np.ndarray:
    result = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(result))
    if result.shape != (3,) or not math.isfinite(norm) or norm <= 1e-9:
        raise PlanningError("invalid_task_axis", {"field": field_name})
    return result / norm


def _proper_rotation(rotation: np.ndarray, field_name: str) -> np.ndarray:
    result = np.asarray(rotation, dtype=float)
    if result.shape != (3, 3) or not np.all(np.isfinite(result)):
        raise ValueError(f"{field_name} must be a finite 3x3 matrix")
    if not np.allclose(result.T @ result, np.eye(3), atol=1e-7):
        raise ValueError(f"{field_name} must be orthogonal")
    if not math.isclose(float(np.linalg.det(result)), 1.0, abs_tol=1e-7):
        raise ValueError(f"{field_name} must have determinant +1")
    return result.copy()


def _freeze_bread_attachment(
    *,
    bread_position_m: np.ndarray,
    bread_rotation: np.ndarray,
    site_gripper_position_m: np.ndarray,
    site_gripper_rotation: np.ndarray,
    fixed_pad_position_m: np.ndarray,
    pad_axis_world: np.ndarray,
    approach_axis_world: np.ndarray,
) -> _BreadAttachment:
    """Freeze ``T_GB`` and physical solver references from one source pose."""

    bread_position = np.asarray(bread_position_m, dtype=float)
    site_position = np.asarray(site_gripper_position_m, dtype=float)
    fixed_pad_position = np.asarray(fixed_pad_position_m, dtype=float)
    if any(
        value.shape != (3,) or not np.all(np.isfinite(value))
        for value in (bread_position, site_position, fixed_pad_position)
    ):
        raise ValueError("attachment positions must be finite 3-vectors")
    rotation_world_bread = _proper_rotation(bread_rotation, "bread_rotation")
    rotation_world_gripper = _proper_rotation(
        site_gripper_rotation, "site_gripper_rotation"
    )
    rotation_gripper_world = rotation_world_gripper.T
    return _BreadAttachment(
        rotation_gripper_bread=(rotation_gripper_world @ rotation_world_bread),
        bread_from_site_gripper_m=(
            rotation_gripper_world @ (bread_position - site_position)
        ),
        fixed_pad_from_site_gripper_m=(
            rotation_gripper_world @ (fixed_pad_position - site_position)
        ),
        pad_axis_gripper=(
            rotation_gripper_world
            @ _unit(np.asarray(pad_axis_world, dtype=float), "pad_axis_world")
        ),
        approach_axis_gripper=(
            rotation_gripper_world
            @ _unit(
                np.asarray(approach_axis_world, dtype=float),
                "approach_axis_world",
            )
        ),
    )


def _held_pose_from_site_pose(
    attachment: _BreadAttachment,
    *,
    site_gripper_position_m: np.ndarray,
    site_gripper_rotation: np.ndarray,
) -> _HeldPose:
    """Reconstruct a held bread and fixed-pad reference from a tcp pose."""

    site_position = np.asarray(site_gripper_position_m, dtype=float)
    if site_position.shape != (3,) or not np.all(np.isfinite(site_position)):
        raise ValueError("site_gripper_position_m must be a finite 3-vector")
    rotation_world_gripper = _proper_rotation(
        site_gripper_rotation, "site_gripper_rotation"
    )
    return _HeldPose(
        bread_position_m=(
            site_position
            + rotation_world_gripper @ attachment.bread_from_site_gripper_m
        ),
        bread_rotation=(rotation_world_gripper @ attachment.rotation_gripper_bread),
        site_gripper_position_m=site_position.copy(),
        site_gripper_rotation=rotation_world_gripper,
        fixed_reference_position_m=(
            site_position
            + rotation_world_gripper @ attachment.fixed_pad_from_site_gripper_m
        ),
        pinch_axis=_unit(
            rotation_world_gripper @ attachment.pad_axis_gripper,
            "held_pinch_axis",
        ),
        approach_axis=_unit(
            rotation_world_gripper @ attachment.approach_axis_gripper,
            "held_approach_axis",
        ),
    )


def _held_pose_for_bread_target(
    attachment: _BreadAttachment,
    *,
    bread_position_m: np.ndarray,
    bread_rotation: np.ndarray,
) -> _HeldPose:
    """Solve the tcp pose that realizes an arbitrary target bread pose."""

    target_position = np.asarray(bread_position_m, dtype=float)
    if target_position.shape != (3,) or not np.all(np.isfinite(target_position)):
        raise ValueError("bread_position_m must be a finite 3-vector")
    rotation_world_bread = _proper_rotation(bread_rotation, "bread_rotation")
    rotation_world_gripper = rotation_world_bread @ attachment.rotation_gripper_bread.T
    site_position = (
        target_position - rotation_world_gripper @ attachment.bread_from_site_gripper_m
    )
    return _held_pose_from_site_pose(
        attachment,
        site_gripper_position_m=site_position,
        site_gripper_rotation=rotation_world_gripper,
    )


def _measure_bread_attachment(arm: Arm, bread_body_name: str) -> _BreadAttachment:
    """Measure ``T_GB`` using the tcp site and fixed-pad box4 geom center."""

    bread_body = mujoco.mj_name2id(arm.m, mujoco.mjtObj.mjOBJ_BODY, bread_body_name)
    fixed_pad = mujoco.mj_name2id(
        arm.m, mujoco.mjtObj.mjOBJ_GEOM, _JAW_REFERENCE_GEOMS[0]
    )
    if bread_body < 0 or fixed_pad < 0:
        raise PlanningError(
            "bread_attachment_reference_missing",
            {"bread_body": bread_body_name, "fixed_pad": _JAW_REFERENCE_GEOMS[0]},
        )
    rotation_world_gripper = np.asarray(arm.d.site_xmat[arm.tcp], dtype=float).reshape(
        3, 3
    )
    return _freeze_bread_attachment(
        bread_position_m=np.asarray(arm.d.xpos[bread_body], dtype=float),
        bread_rotation=np.asarray(arm.d.xmat[bread_body], dtype=float).reshape(3, 3),
        site_gripper_position_m=np.asarray(arm.d.site_xpos[arm.tcp], dtype=float),
        site_gripper_rotation=rotation_world_gripper,
        fixed_pad_position_m=np.asarray(arm.d.geom_xpos[fixed_pad], dtype=float),
        pad_axis_world=np.asarray(arm.pad_axis(), dtype=float),
        approach_axis_world=(rotation_world_gripper @ arm.approach_axis_local()),
    )


def _rotation_error_deg(actual: np.ndarray, target: np.ndarray) -> float:
    """Return the shortest SO(3) angle between two proper rotations."""

    relative = _proper_rotation(actual, "actual_rotation").T @ _proper_rotation(
        target, "target_rotation"
    )
    cosine = np.clip((float(np.trace(relative)) - 1.0) / 2.0, -1.0, 1.0)
    return float(math.degrees(math.acos(cosine)))


def _attachment_roundtrip_diagnostics(
    held: _HeldPose,
    *,
    bread_position_m: np.ndarray,
    bread_rotation: np.ndarray,
    fixed_pad_position_m: np.ndarray,
    pad_axis_world: np.ndarray,
    approach_axis_world: np.ndarray,
) -> dict[str, float]:
    """Measure reconstruction residuals for one frozen source attachment."""

    return {
        "bread_position_residual_m": float(
            np.linalg.norm(
                held.bread_position_m - np.asarray(bread_position_m, dtype=float)
            )
        ),
        "bread_rotation_residual_deg": _rotation_error_deg(
            held.bread_rotation, bread_rotation
        ),
        "fixed_reference_residual_m": float(
            np.linalg.norm(
                held.fixed_reference_position_m
                - np.asarray(fixed_pad_position_m, dtype=float)
            )
        ),
        "pinch_axis_score": float(
            np.dot(
                held.pinch_axis,
                _unit(np.asarray(pad_axis_world, dtype=float), "pad_axis_world"),
            )
        ),
        "approach_axis_score": float(
            np.dot(
                held.approach_axis,
                _unit(
                    np.asarray(approach_axis_world, dtype=float),
                    "approach_axis_world",
                ),
            )
        ),
    }


def _measure_bread_attachment_at_q(
    arm: Arm,
    bread_body_name: str,
    qpos: np.ndarray,
) -> tuple[_BreadAttachment, _HeldPose, dict[str, float]]:
    """Freeze and round-trip ``T_GB`` at an exact source-grasp qpos."""

    target_q = np.asarray(qpos, dtype=float)
    if target_q.shape != (6,) or not np.all(np.isfinite(target_q)):
        raise ValueError("qpos must be a finite 6-vector")
    bread_body = mujoco.mj_name2id(arm.m, mujoco.mjtObj.mjOBJ_BODY, bread_body_name)
    fixed_pad = mujoco.mj_name2id(
        arm.m, mujoco.mjtObj.mjOBJ_GEOM, _JAW_REFERENCE_GEOMS[0]
    )
    if bread_body < 0 or fixed_pad < 0:
        raise PlanningError(
            "bread_attachment_reference_missing",
            {"bread_body": bread_body_name, "fixed_pad": _JAW_REFERENCE_GEOMS[0]},
        )
    saved = (arm.d.qpos.copy(), arm.d.qvel.copy(), arm.d.ctrl.copy())
    try:
        arm.d.qpos[arm.qadr] = target_q
        arm.d.qvel[:] = 0.0
        mujoco.mj_forward(arm.m, arm.d)
        attachment = _measure_bread_attachment(arm, bread_body_name)
        site_rotation = np.asarray(arm.d.site_xmat[arm.tcp], dtype=float).reshape(3, 3)
        held = _held_pose_from_site_pose(
            attachment,
            site_gripper_position_m=np.asarray(arm.d.site_xpos[arm.tcp], dtype=float),
            site_gripper_rotation=site_rotation,
        )
        bread_position = np.asarray(arm.d.xpos[bread_body], dtype=float)
        bread_rotation = np.asarray(arm.d.xmat[bread_body], dtype=float).reshape(3, 3)
        fixed_pad_position = np.asarray(arm.d.geom_xpos[fixed_pad], dtype=float)
        pad_axis = np.asarray(arm.pad_axis(), dtype=float)
        approach_axis = site_rotation @ arm.approach_axis_local()
        diagnostics = _attachment_roundtrip_diagnostics(
            held,
            bread_position_m=bread_position,
            bread_rotation=bread_rotation,
            fixed_pad_position_m=fixed_pad_position,
            pad_axis_world=pad_axis,
            approach_axis_world=approach_axis,
        )
        if (
            diagnostics["bread_position_residual_m"] > 1e-8
            or diagnostics["bread_rotation_residual_deg"] > 1e-5
            or diagnostics["fixed_reference_residual_m"] > 1e-8
            or diagnostics["pinch_axis_score"] < 1.0 - 1e-8
            or diagnostics["approach_axis_score"] < 1.0 - 1e-8
        ):
            raise PlanningError("bread_attachment_roundtrip_failed", diagnostics)
        return attachment, held, diagnostics
    finally:
        arm.d.qpos[:], arm.d.qvel[:], arm.d.ctrl[:] = saved
        mujoco.mj_forward(arm.m, arm.d)


def _held_pose_at_q(
    arm: Arm,
    attachment: _BreadAttachment,
    qpos: np.ndarray,
) -> _HeldPose:
    """Predict the rigidly attached bread pose at one robot qpos."""

    target_q = np.asarray(qpos, dtype=float)
    if target_q.shape != (6,) or not np.all(np.isfinite(target_q)):
        raise ValueError("qpos must be a finite 6-vector")
    saved = (arm.d.qpos.copy(), arm.d.qvel.copy(), arm.d.ctrl.copy())
    try:
        arm.d.qpos[arm.qadr] = target_q
        arm.d.qvel[:] = 0.0
        mujoco.mj_forward(arm.m, arm.d)
        return _held_pose_from_site_pose(
            attachment,
            site_gripper_position_m=np.asarray(arm.d.site_xpos[arm.tcp], dtype=float),
            site_gripper_rotation=np.asarray(
                arm.d.site_xmat[arm.tcp], dtype=float
            ).reshape(3, 3),
        )
    finally:
        arm.d.qpos[:], arm.d.qvel[:], arm.d.ctrl[:] = saved
        mujoco.mj_forward(arm.m, arm.d)


def _bread_collision_local_corners() -> tuple[np.ndarray, ...]:
    """Return the eight collision-box corners in the bread body frame."""

    offset = np.array([0.0, 0.0, BREAD_COLLISION_LOCAL_Z_M], dtype=float)
    half = np.array(
        [
            BREAD_COLLISION_HALF_X_M,
            BREAD_COLLISION_HALF_Y_M,
            BREAD_COLLISION_HALF_Z_M,
        ],
        dtype=float,
    )
    return tuple(
        offset + np.array([sx, sy, sz], dtype=float) * half
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    )


def _bread_local_point_world(
    held: _HeldPose,
    local_point_m: np.ndarray,
) -> np.ndarray:
    return held.bread_position_m + held.bread_rotation @ np.asarray(
        local_point_m, dtype=float
    )


def _select_opposite_edge_right_endpoint(
    held: _HeldPose,
    target_rotation: np.ndarray,
    slot_center_m: np.ndarray,
) -> dict[str, Any]:
    """Pick the world-right insertion-end corner of the two opposite long edges.

    Opposite edges are the long (±Y) edges at the insertion end.  Right is the
    end whose long-axis sign points with the slot long axis.  The colliding
    corner is the one farther from the slot center along the slot width.
    """

    target = _proper_rotation(target_rotation, "target_bread_rotation")
    slot_center = np.asarray(slot_center_m, dtype=float)
    long_sign = (
        1.0 if float(np.dot(held.bread_rotation[:, 0], target[:, 0])) >= 0.0 else -1.0
    )
    up_sign = (
        1.0 if float(np.dot(held.bread_rotation[:, 2], target[:, 2])) >= 0.0 else -1.0
    )
    insertion_end_z = -up_sign
    candidates = []
    for local in _bread_collision_local_corners():
        sx = 1.0 if local[0] > 0.0 else -1.0
        sy = 1.0 if local[1] > 0.0 else -1.0
        sz = 1.0 if local[2] - BREAD_COLLISION_LOCAL_Z_M > 0.0 else -1.0
        if sx != long_sign or sz != insertion_end_z:
            continue
        world = _bread_local_point_world(held, local)
        slot_width_offset = float(np.dot(world - slot_center, target[:, 1]))
        candidates.append(
            {
                "local_xyz_m": [float(value) for value in local],
                "world_xyz_m": [float(value) for value in world],
                "thickness_sign": sy,
                "slot_width_offset_m": slot_width_offset,
            }
        )
    if len(candidates) != 2:
        raise PlanningError(
            "opposite_edge_right_endpoint_missing",
            {"candidate_count": len(candidates)},
        )
    selected = max(candidates, key=lambda item: abs(item["slot_width_offset_m"]))
    return {
        "selected": selected,
        "pair": candidates,
        "long_sign": long_sign,
        "up_sign": up_sign,
        "authority": "right_insertion_end_farther_from_slot_width_center",
    }


def _bread_center_for_local_point_target(
    held: _HeldPose,
    local_point_m: np.ndarray,
    world_target_m: np.ndarray,
) -> np.ndarray:
    """Translate the bread so one body-local point sits at ``world_target_m``."""

    current = _bread_local_point_world(held, local_point_m)
    return held.bread_position_m + (np.asarray(world_target_m, dtype=float) - current)


def _require_insertion_orientation(
    actual_rotation: np.ndarray,
    target_rotation: np.ndarray,
    *,
    stage: str,
    max_axis_error_deg: float = MAX_INSERTION_AXIS_ERROR_DEG,
) -> dict[str, Any]:
    """Hard-gate every predicted insertion pose on all three bread axes."""

    metrics = insertion_orientation_metrics(
        actual_rotation,
        target_rotation,
        max_axis_error_deg=max_axis_error_deg,
    )
    if not metrics["orientation_constrained"]:
        raise PlanningError(
            "predicted_bread_insertion_orientation_failed",
            {"stage": stage, **metrics},
        )
    return metrics


def _require_insertion_translation(
    previous_position_m: np.ndarray,
    actual_position_m: np.ndarray,
    expected_position_m: np.ndarray,
    *,
    stage: str,
    max_target_error_m: float = MAX_INSERTION_LATERAL_STEP_M,
) -> dict[str, float]:
    """Hard-gate one predicted bread-origin insertion displacement."""

    previous = np.asarray(previous_position_m, dtype=float)
    actual = np.asarray(actual_position_m, dtype=float)
    expected = np.asarray(expected_position_m, dtype=float)
    if any(
        value.shape != (3,) or not np.all(np.isfinite(value))
        for value in (previous, actual, expected)
    ):
        raise ValueError("insertion positions must be finite 3-vectors")
    if not math.isfinite(max_target_error_m) or max_target_error_m <= 0.0:
        raise ValueError("max_target_error_m must be finite and positive")
    delta = actual - previous
    step_distance = float(np.linalg.norm(delta))
    lateral_step = float(np.linalg.norm(delta[:2]))
    target_lateral_error = float(np.linalg.norm((actual - expected)[:2]))
    target_vertical_error = abs(float(actual[2] - expected[2]))
    metrics = {
        "step_distance_m": step_distance,
        "vertical_step_m": float(delta[2]),
        "lateral_step_m": lateral_step,
        "target_lateral_error_m": target_lateral_error,
        "target_vertical_error_m": target_vertical_error,
    }
    if not (
        float(delta[2]) < -1e-9
        and step_distance <= INSERTION_CARTESIAN_STEP_M + 1e-9
        and lateral_step <= MAX_INSERTION_LATERAL_STEP_M + 1e-9
        and target_lateral_error <= max_target_error_m + 1e-9
        and target_vertical_error <= max_target_error_m + 1e-9
    ):
        raise PlanningError(
            "predicted_bread_insertion_translation_failed",
            {"stage": stage, **metrics},
        )
    return metrics


def _rotation_matrix_to_quaternion_wxyz(rotation: np.ndarray) -> np.ndarray:
    matrix = _proper_rotation(rotation, "rotation")
    quaternion = np.empty(4, dtype=float)
    mujoco.mju_mat2Quat(quaternion, matrix.ravel())
    if quaternion[0] < 0.0:
        quaternion *= -1.0
    return quaternion / np.linalg.norm(quaternion)


def _quaternion_wxyz_to_rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    value = np.asarray(quaternion, dtype=float)
    if value.shape != (4,) or not np.all(np.isfinite(value)):
        raise ValueError("quaternion must be a finite 4-vector")
    norm = float(np.linalg.norm(value))
    if norm <= 1e-12:
        raise ValueError("quaternion must be non-zero")
    matrix = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(matrix, value / norm)
    return matrix.reshape(3, 3)


def _skew_symmetric(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=float)
    if value.shape != (3,) or not np.all(np.isfinite(value)):
        raise ValueError("skew vector must be a finite 3-vector")
    return np.array(
        [
            [0.0, -value[2], value[1]],
            [value[2], 0.0, -value[0]],
            [-value[1], value[0], 0.0],
        ],
        dtype=float,
    )


def _so3_log_vector(rotation: np.ndarray) -> np.ndarray:
    """Return the principal SO(3) logarithm as a finite rotation vector."""

    quaternion = _rotation_matrix_to_quaternion_wxyz(rotation)
    vector = quaternion[1:]
    sine_half = float(np.linalg.norm(vector))
    if sine_half <= 1e-12:
        return 2.0 * vector
    angle = 2.0 * math.atan2(sine_half, float(quaternion[0]))
    return angle * vector / sine_half


def _so3_right_jacobian_inverse(rotation_vector: np.ndarray) -> np.ndarray:
    """Inverse right Jacobian for the principal SO(3) logarithm."""

    vector = np.asarray(rotation_vector, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError("rotation_vector must be a finite 3-vector")
    angle = float(np.linalg.norm(vector))
    cross = _skew_symmetric(vector)
    if angle <= 1e-6:
        coefficient = 1.0 / 12.0 + angle * angle / 720.0
    else:
        coefficient = 1.0 / (angle * angle) - 1.0 / (
            2.0 * angle * math.tan(0.5 * angle)
        )
    result = np.eye(3) + 0.5 * cross + coefficient * (cross @ cross)
    if not np.all(np.isfinite(result)):
        raise PlanningError("held_rotation_jacobian_nonfinite")
    return result


def _so3_target_residual_and_jacobian(
    current_rotation: np.ndarray,
    target_rotation: np.ndarray,
    world_angular_jacobian: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearize ``Log(R_target R_current.T)`` for a world-frame Jacobian."""

    current = _proper_rotation(current_rotation, "current_site_rotation")
    target = _proper_rotation(target_rotation, "target_site_rotation")
    angular_jacobian = np.asarray(world_angular_jacobian, dtype=float)
    if angular_jacobian.shape != (3, 5) or not np.all(np.isfinite(angular_jacobian)):
        raise ValueError("world_angular_jacobian must be a finite 3x5 matrix")
    residual = _so3_log_vector(target @ current.T)
    jacobian = -_so3_right_jacobian_inverse(residual) @ angular_jacobian
    if not np.all(np.isfinite(residual)) or not np.all(np.isfinite(jacobian)):
        raise PlanningError("held_rotation_linearization_nonfinite")
    return residual, jacobian


def _interpolate_rotation(
    start_rotation: np.ndarray,
    goal_rotation: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Shortest-path quaternion slerp returned as a proper rotation matrix."""

    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be finite and within [0, 1]")
    start = _rotation_matrix_to_quaternion_wxyz(start_rotation)
    goal = _rotation_matrix_to_quaternion_wxyz(goal_rotation)
    dot = float(np.dot(start, goal))
    if dot < 0.0:
        goal = -goal
        dot = -dot
    if dot > 0.9995:
        result = start + alpha * (goal - start)
    else:
        angle = math.acos(np.clip(dot, -1.0, 1.0))
        result = (
            math.sin((1.0 - alpha) * angle) * start + math.sin(alpha * angle) * goal
        ) / math.sin(angle)
    return _quaternion_wxyz_to_rotation_matrix(result)


def _qtuple(qpos: np.ndarray) -> tuple[float, float, float, float, float, float]:
    values = tuple(float(value) for value in np.asarray(qpos, dtype=float))
    if len(values) != 6:
        raise PlanningError("invalid_robot_qpos", {"length": len(values)})
    return values  # type: ignore[return-value]


def _jaw_reference_ids(model: mujoco.MjModel) -> tuple[int, int]:
    result = tuple(
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
        for name in _JAW_REFERENCE_GEOMS
    )
    if any(item < 0 for item in result):
        raise PlanningError(
            "jaw_reference_missing", {"geoms": list(_JAW_REFERENCE_GEOMS)}
        )
    return result  # type: ignore[return-value]


def _reference_position(
    arm: Arm,
    reference_ids: tuple[int, int],
    reference: str,
) -> np.ndarray:
    if reference == "fixed_pad":
        return np.asarray(arm.d.geom_xpos[reference_ids[0]], dtype=float)
    if reference == "jaw_midpoint":
        return np.mean([arm.d.geom_xpos[item] for item in reference_ids], axis=0)
    if reference == "closed_tip_midpoint":
        tip_ids = tuple(
            mujoco.mj_name2id(arm.m, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in _TIP_REFERENCE_GEOMS
        )
        if any(item < 0 for item in tip_ids):
            raise PlanningError(
                "tip_reference_missing", {"geoms": list(_TIP_REFERENCE_GEOMS)}
            )
        return np.mean([arm.d.geom_xpos[item] for item in tip_ids], axis=0)
    if reference == "fixed_tip":
        tip = mujoco.mj_name2id(
            arm.m, mujoco.mjtObj.mjOBJ_GEOM, _TIP_REFERENCE_GEOMS[0]
        )
        if tip < 0:
            raise PlanningError(
                "tip_reference_missing", {"geom": _TIP_REFERENCE_GEOMS[0]}
            )
        return np.asarray(arm.d.geom_xpos[tip], dtype=float)
    if reference == "moving_tip":
        tip = mujoco.mj_name2id(
            arm.m, mujoco.mjtObj.mjOBJ_GEOM, _TIP_REFERENCE_GEOMS[1]
        )
        if tip < 0:
            raise PlanningError(
                "tip_reference_missing", {"geom": _TIP_REFERENCE_GEOMS[1]}
            )
        return np.asarray(arm.d.geom_xpos[tip], dtype=float)
    raise ValueError(f"unknown jaw reference {reference!r}")


def _solve_reference_pose(
    arm: Arm,
    target_m: np.ndarray,
    pinch_axis: np.ndarray,
    *,
    grip_pct: float,
    start_q: np.ndarray,
    reference: str,
    approach_axis: np.ndarray | None,
    signed_pinch_axis: bool,
    pinch_axis_score_min: float,
    approach_limit_rad: float | None,
    stats: _PlanningStats,
    preferred_roll: float | None = None,
    validate_constraints: bool = True,
) -> tuple[np.ndarray, dict[str, float], float]:
    """Solve IK for the physical fixed pad or jaw midpoint, not the TCP."""

    target = np.asarray(target_m, dtype=float)
    pinch = _unit(pinch_axis, "pinch_axis")
    approach = None if approach_axis is None else _unit(approach_axis, "approach_axis")
    reference_ids = _jaw_reference_ids(arm.m)
    saved = (arm.d.qpos.copy(), arm.d.qvel.copy(), arm.d.ctrl.copy())
    seed_candidates = (
        np.asarray(start_q, dtype=float),
        np.array([*REST[:5], float(start_q[5])], dtype=float),
        np.array(
            [
                math.atan2(float(target[1]), float(target[0])),
                -0.4,
                0.6,
                0.5,
                float(start_q[4]),
                float(start_q[5]),
            ],
            dtype=float,
        ),
    )
    candidates: list[tuple[float, np.ndarray, dict[str, float], float]] = []
    try:
        for initial_seed in seed_candidates:
            tcp_target = target.copy()
            seed = initial_seed.copy()
            roll = preferred_roll
            for _ in range(IK_REFERENCE_CORRECTION_STEPS):
                stats.ik_solve_calls += 1
                q_arm, _ = arm.solve_ik(
                    tcp_target,
                    seed,
                    roll=float(seed[4]),
                    approach=approach,
                    w_rot=0.08,
                )
                if roll is None:
                    roll, _ = arm.roll_for_axis(
                        pinch,
                        q_arm,
                        signed=signed_pinch_axis,
                    )
                q_arm[4] = np.clip(roll, arm.lo[4], arm.hi[4])
                arm.d.qpos[arm.qadr[:5]] = q_arm
                arm.d.qpos[arm.qadr[5]] = arm.grip_rad(grip_pct)
                mujoco.mj_forward(arm.m, arm.d)
                actual = _reference_position(arm, reference_ids, reference)
                tcp_target += target - actual
                seed = np.array([*q_arm, arm.grip_rad(grip_pct)])

            actual = _reference_position(arm, reference_ids, reference)
            residual = float(np.linalg.norm(actual - target))
            axis_dot = float(np.dot(arm.pad_axis(), pinch))
            axis_score = axis_dot if signed_pinch_axis else abs(axis_dot)
            approach_error = 0.0
            if approach is not None:
                approach_world = (
                    np.asarray(arm.d.site_xmat[arm.tcp], dtype=float).reshape(3, 3)
                    @ arm.approach_axis_local()
                )
                approach_error = float(
                    math.acos(
                        np.clip(float(np.dot(approach_world, approach)), -1.0, 1.0)
                    )
                )
            qpos = np.array([*q_arm, arm.grip_rad(grip_pct)], dtype=float)
            diagnostics = {
                "reference_residual_m": residual,
                "pinch_axis_score": axis_score,
                "approach_error_rad": approach_error,
            }
            score = (
                10.0 * residual
                + max(0.0, pinch_axis_score_min - axis_score)
                + (
                    0.0
                    if approach_limit_rad is None
                    else max(0.0, approach_error - approach_limit_rad)
                )
                + 0.005 * float(np.linalg.norm(qpos[:5] - np.asarray(start_q)[:5]))
            )
            candidates.append((score, qpos, diagnostics, float(roll)))
        _, qpos, diagnostics, roll = min(candidates, key=lambda item: item[0])
        failed = []
        if diagnostics["reference_residual_m"] > IK_POSITION_LIMIT_M:
            failed.append("reference_position")
        if diagnostics["pinch_axis_score"] < pinch_axis_score_min:
            failed.append("pinch_axis")
        if (
            approach_limit_rad is not None
            and diagnostics["approach_error_rad"] > approach_limit_rad
        ):
            failed.append("approach_axis")
        if failed and validate_constraints:
            raise PlanningError(
                "jaw_reference_ik_failed",
                {"constraints": failed, **diagnostics},
            )
        return qpos, diagnostics, roll
    finally:
        arm.d.qpos[:], arm.d.qvel[:], arm.d.ctrl[:] = saved
        mujoco.mj_forward(arm.m, arm.d)


def _normalized_vector_jacobian(
    vector: np.ndarray,
    vector_jacobian: np.ndarray,
) -> np.ndarray:
    """Jacobian of a normalized 3-vector, with fail-closed shape checks."""

    raw = np.asarray(vector, dtype=float)
    jacobian = np.asarray(vector_jacobian, dtype=float)
    if raw.shape != (3,) or jacobian.shape != (3, 5):
        raise ValueError("normalized-vector inputs must have shapes (3,) and (3, 5)")
    norm = float(np.linalg.norm(raw))
    if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(jacobian)):
        raise ValueError("normalized-vector inputs must be finite")
    if norm <= 1e-9:
        raise ValueError("cannot normalize a zero-length vector")
    unit = raw / norm
    return (np.eye(3) - np.outer(unit, unit)) @ jacobian / norm


def _bread_pose_objective_terms(
    position_error: np.ndarray,
    reference_jacobian: np.ndarray,
    pad_axis: np.ndarray,
    pad_axis_jacobian: np.ndarray,
    pinch_axis: np.ndarray,
    approach_axis: np.ndarray,
    approach_axis_jacobian: np.ndarray,
    desired_approach_axis: np.ndarray,
    *,
    pinch_axis_score_min: float = BREAD_PINCH_AXIS_SCORE_MIN,
    approach_limit_rad: float = BREAD_APPROACH_LIMIT_RAD,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Build weighted residual/Jacobian for the bread-only joint pose solver.

    Signed pinch is an equality target.  Approach is a cone inequality and
    contributes only after its angular error exceeds the production limit.
    """

    position = np.asarray(position_error, dtype=float)
    reference_jac = np.asarray(reference_jacobian, dtype=float)
    pad = _unit(np.asarray(pad_axis, dtype=float), "pad_axis")
    pad_jac = np.asarray(pad_axis_jacobian, dtype=float)
    pinch = _unit(np.asarray(pinch_axis, dtype=float), "pinch_axis")
    approach = _unit(np.asarray(approach_axis, dtype=float), "approach_axis")
    approach_jac = np.asarray(approach_axis_jacobian, dtype=float)
    desired_approach = _unit(
        np.asarray(desired_approach_axis, dtype=float),
        "desired_approach_axis",
    )
    if position.shape != (3,) or reference_jac.shape != (3, 5):
        raise ValueError("position inputs must have shapes (3,) and (3, 5)")
    if pad_jac.shape != (3, 5) or approach_jac.shape != (3, 5):
        raise ValueError("axis Jacobians must have shape (3, 5)")
    if not 0.0 < pinch_axis_score_min <= 1.0:
        raise ValueError("pinch_axis_score_min must be in (0, 1]")
    if not 0.0 < approach_limit_rad <= math.pi:
        raise ValueError("approach_limit_rad must be in (0, pi]")
    arrays = (position, reference_jac, pad_jac, approach_jac)
    if not all(np.all(np.isfinite(item)) for item in arrays):
        raise ValueError("bread pose objective inputs must be finite")

    pinch_score = float(np.clip(np.dot(pad, pinch), -1.0, 1.0))
    residual_parts = [BREAD_LM_POSITION_WEIGHT * position]
    jacobian_parts = [-BREAD_LM_POSITION_WEIGHT * reference_jac]
    residual_parts.append(np.array([BREAD_LM_AXIS_WEIGHT * (1.0 - pinch_score)]))
    jacobian_parts.append(-BREAD_LM_AXIS_WEIGHT * (pinch[None, :] @ pad_jac))

    approach_dot = float(np.clip(np.dot(approach, desired_approach), -1.0, 1.0))
    approach_error = float(math.acos(approach_dot))
    if approach_error > approach_limit_rad:
        sine = max(math.sqrt(max(0.0, 1.0 - approach_dot * approach_dot)), 1e-6)
        angle_jacobian = -(desired_approach[None, :] @ approach_jac) / sine
        residual_parts.append(
            np.array([BREAD_LM_APPROACH_WEIGHT * (approach_error - approach_limit_rad)])
        )
        jacobian_parts.append(BREAD_LM_APPROACH_WEIGHT * angle_jacobian)
    return (
        np.concatenate(residual_parts),
        np.vstack(jacobian_parts),
        pinch_score,
        approach_error,
    )


def _bread_pose_lm_step(
    residual: np.ndarray,
    jacobian: np.ndarray,
    *,
    damping: float = BREAD_LM_DAMPING,
) -> np.ndarray:
    """Return one finite bounded five-joint LM step for a residual system."""

    values = np.asarray(residual, dtype=float)
    matrix = np.asarray(jacobian, dtype=float)
    if values.ndim != 1 or matrix.shape != (values.size, 5):
        raise ValueError("LM residual/Jacobian shapes are incompatible")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(matrix)):
        raise ValueError("LM residual/Jacobian must be finite")
    if not math.isfinite(damping) or damping <= 0.0:
        raise ValueError("LM damping must be finite and positive")
    system = matrix.T @ matrix + damping * damping * np.eye(matrix.shape[1])
    step = -np.linalg.solve(system, matrix.T @ values)
    maximum = float(np.max(np.abs(step)))
    if maximum > BREAD_LM_MAX_JOINT_STEP_RAD:
        step *= BREAD_LM_MAX_JOINT_STEP_RAD / maximum
    if not np.all(np.isfinite(step)):
        raise PlanningError("bread_joint_pose_nonfinite_step")
    return step


def _bread_candidate_rank(
    diagnostics: dict[str, float],
    joint_distance: float,
    *,
    pinch_axis_score_min: float = BREAD_PINCH_AXIS_SCORE_MIN,
    approach_limit_rad: float = BREAD_APPROACH_LIMIT_RAD,
    branch_reference_distance: float | None = None,
) -> tuple[float, ...]:
    """Feasible-first lexicographic rank for one bread joint-pose seed."""

    residual = float(diagnostics["reference_residual_m"])
    pinch_score = float(diagnostics["pinch_axis_score"])
    approach_error = float(diagnostics["approach_error_rad"])
    values = (residual, pinch_score, approach_error, joint_distance)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("bread candidate diagnostics must be finite")
    if branch_reference_distance is not None and (
        not math.isfinite(branch_reference_distance) or branch_reference_distance < 0.0
    ):
        raise ValueError("branch_reference_distance must be finite and non-negative")
    if not 0.0 < pinch_axis_score_min <= 1.0:
        raise ValueError("pinch_axis_score_min must be in (0, 1]")
    if not 0.0 < approach_limit_rad <= math.pi:
        raise ValueError("approach_limit_rad must be in (0, pi]")
    violations = (
        max(0.0, residual / IK_POSITION_LIMIT_M - 1.0),
        max(0.0, pinch_axis_score_min - pinch_score)
        / max(1e-9, 1.0 - pinch_axis_score_min),
        max(0.0, approach_error / approach_limit_rad - 1.0),
    )
    violation_count = float(sum(value > 0.0 for value in violations))
    maximum_violation = max(violations)
    rank = (
        violation_count,
        maximum_violation,
        residual,
        -pinch_score,
        approach_error,
        joint_distance,
    )
    if branch_reference_distance is None:
        return rank
    return (*rank[:2], branch_reference_distance, *rank[2:])


def _geom_position_jacobian(
    arm: Arm,
    geom: int,
    jacp: np.ndarray,
    jacr: np.ndarray,
) -> np.ndarray:
    body = int(arm.m.geom_bodyid[geom])
    mujoco.mj_jac(
        arm.m,
        arm.d,
        jacp,
        jacr,
        np.asarray(arm.d.geom_xpos[geom], dtype=float),
        body,
    )
    return jacp[:, arm.dadr[:5]].copy()


def _bread_pose_measurements(
    arm: Arm,
    reference_ids: tuple[int, int],
    reference: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Measure physical reference/pad/approach axes and their 5D Jacobians."""

    jacp = np.zeros((3, arm.m.nv), dtype=float)
    jacr = np.zeros((3, arm.m.nv), dtype=float)
    fixed_position = np.asarray(arm.d.geom_xpos[reference_ids[0]], dtype=float)
    moving_position = np.asarray(arm.d.geom_xpos[reference_ids[1]], dtype=float)
    fixed_jacobian = _geom_position_jacobian(arm, reference_ids[0], jacp, jacr)
    moving_jacobian = _geom_position_jacobian(arm, reference_ids[1], jacp, jacr)
    if reference == "fixed_pad":
        reference_position = fixed_position
        reference_jacobian = fixed_jacobian
    elif reference == "jaw_midpoint":
        reference_position = 0.5 * (fixed_position + moving_position)
        reference_jacobian = 0.5 * (fixed_jacobian + moving_jacobian)
    else:
        raise ValueError("bread solver supports fixed_pad or jaw_midpoint reference")

    def mean_pad_position_and_jacobian(
        geoms: Iterable[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        geom_ids = tuple(int(geom) for geom in geoms)
        if not geom_ids:
            raise PlanningError("bread_pad_group_empty")
        positions = []
        jacobians = []
        for geom in geom_ids:
            positions.append(np.asarray(arm.d.geom_xpos[geom], dtype=float))
            jacobians.append(_geom_position_jacobian(arm, geom, jacp, jacr))
        return np.mean(positions, axis=0), np.mean(jacobians, axis=0)

    static_pad_position, static_pad_jacobian = mean_pad_position_and_jacobian(
        arm.pads["static"]
    )
    moving_pad_position, moving_pad_jacobian = mean_pad_position_and_jacobian(
        arm.pads["moving"]
    )
    pad_vector = moving_pad_position - static_pad_position
    pad_axis = _unit(pad_vector, "pad_axis")
    pad_axis_jacobian = _normalized_vector_jacobian(
        pad_vector,
        moving_pad_jacobian - static_pad_jacobian,
    )

    mujoco.mj_jacSite(arm.m, arm.d, jacp, jacr, arm.tcp)
    rotational_jacobian = jacr[:, arm.dadr[:5]].copy()
    approach_axis = (
        np.asarray(arm.d.site_xmat[arm.tcp], dtype=float).reshape(3, 3)
        @ arm.approach_axis_local()
    )
    approach_axis = _unit(approach_axis, "approach_axis")
    approach_axis_jacobian = np.empty((3, 5), dtype=float)
    for joint in range(5):
        approach_axis_jacobian[:, joint] = np.cross(
            rotational_jacobian[:, joint], approach_axis
        )
    return (
        reference_position.copy(),
        reference_jacobian,
        pad_axis,
        pad_axis_jacobian,
        approach_axis,
        approach_axis_jacobian,
    )


def _held_attachment_bread_offset(attachment: _BreadAttachment) -> np.ndarray:
    if not isinstance(attachment, _BreadAttachment):
        raise TypeError("attachment must be _BreadAttachment")
    offset = np.asarray(
        attachment.bread_from_site_gripper_m - attachment.fixed_pad_from_site_gripper_m,
        dtype=float,
    )
    if offset.shape != (3,) or not np.all(np.isfinite(offset)):
        raise ValueError("attachment bread-to-fixed-pad offset must be finite")
    return offset


def _held_bread_center_position_and_jacobian(
    fixed_reference_position_m: np.ndarray,
    fixed_reference_jacobian: np.ndarray,
    site_rotation: np.ndarray,
    world_angular_jacobian: np.ndarray,
    attachment: _BreadAttachment,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive the held bread center and Jacobian from the same rigid attachment."""

    fixed_position = np.asarray(fixed_reference_position_m, dtype=float)
    fixed_jacobian = np.asarray(fixed_reference_jacobian, dtype=float)
    rotation = _proper_rotation(site_rotation, "site_rotation")
    angular_jacobian = np.asarray(world_angular_jacobian, dtype=float)
    if fixed_position.shape != (3,) or not np.all(np.isfinite(fixed_position)):
        raise ValueError("fixed_reference_position_m must be a finite 3-vector")
    if fixed_jacobian.shape != (3, 5) or not np.all(np.isfinite(fixed_jacobian)):
        raise ValueError("fixed_reference_jacobian must be a finite 3x5 matrix")
    if angular_jacobian.shape != (3, 5) or not np.all(np.isfinite(angular_jacobian)):
        raise ValueError("world_angular_jacobian must be a finite 3x5 matrix")
    world_offset = rotation @ _held_attachment_bread_offset(attachment)
    return (
        fixed_position + world_offset,
        fixed_jacobian - _skew_symmetric(world_offset) @ angular_jacobian,
    )


def _held_reference_pose_measurements(
    arm: Arm,
    reference_ids: tuple[int, int],
    attachment: _BreadAttachment,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Measure same-attachment bread center, fixed pad, rotation, and axes."""

    measured = _bread_pose_measurements(arm, reference_ids, "fixed_pad")
    jacp = np.zeros((3, arm.m.nv), dtype=float)
    jacr = np.zeros((3, arm.m.nv), dtype=float)
    mujoco.mj_jacSite(arm.m, arm.d, jacp, jacr, arm.tcp)
    site_rotation = np.asarray(arm.d.site_xmat[arm.tcp], dtype=float).reshape(3, 3)
    angular_jacobian = jacr[:, arm.dadr[:5]].copy()
    bread_center, bread_center_jacobian = _held_bread_center_position_and_jacobian(
        measured[0],
        measured[1],
        site_rotation,
        angular_jacobian,
        attachment,
    )
    return (
        bread_center,
        bread_center_jacobian,
        measured[0],
        measured[1],
        site_rotation.copy(),
        angular_jacobian,
        measured[2],
        measured[4],
    )


def _held_pose_objective_terms(
    position_error_m: np.ndarray,
    reference_jacobian: np.ndarray,
    current_site_rotation: np.ndarray,
    target_site_rotation: np.ndarray,
    world_angular_jacobian: np.ndarray,
    *,
    center_limit_m: float = HELD_SOLVER_WORKING_CENTER_LIMIT_M,
    rotation_limit_rad: float = HELD_SOLVER_WORKING_ROTATION_LIMIT_RAD,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build fixed-shape bread-center and full-SO(3) excess hinges."""

    position = np.asarray(position_error_m, dtype=float)
    position_jacobian = np.asarray(reference_jacobian, dtype=float)
    if position.shape != (3,) or position_jacobian.shape != (3, 5):
        raise ValueError("held position inputs must have shapes (3,) and (3, 5)")
    if not np.all(np.isfinite(position)) or not np.all(np.isfinite(position_jacobian)):
        raise ValueError("held position inputs must be finite")
    rotation, rotation_jacobian = _so3_target_residual_and_jacobian(
        current_site_rotation,
        target_site_rotation,
        world_angular_jacobian,
    )
    position_error = float(np.linalg.norm(position))
    position_hinge, rotation_hinge = _held_solver_working_violations(
        position_error,
        float(np.linalg.norm(rotation)),
        center_limit_m=center_limit_m,
        rotation_limit_rad=rotation_limit_rad,
    )
    if position_hinge == 0.0:
        position_hinge = 0.0
        position_hinge_jacobian = np.zeros((1, 5), dtype=float)
    else:
        position_hinge_jacobian = (
            -((position[None, :] / position_error) @ position_jacobian) / center_limit_m
        )

    rotation_error = float(np.linalg.norm(rotation))
    if rotation_hinge == 0.0:
        rotation_hinge = 0.0
        rotation_hinge_jacobian = np.zeros((1, 5), dtype=float)
    else:
        rotation_hinge_jacobian = (
            (rotation[None, :] / rotation_error) @ rotation_jacobian
        ) / rotation_limit_rad
    residual = np.array([position_hinge, rotation_hinge])
    jacobian = np.vstack([position_hinge_jacobian, rotation_hinge_jacobian])
    if not np.all(np.isfinite(residual)) or not np.all(np.isfinite(jacobian)):
        raise PlanningError("held_pose_objective_nonfinite")
    return residual, jacobian, rotation_error


def _held_solver_internal_violations(
    center_error_m: float,
    rotation_error_rad: float,
    *,
    center_limit_m: float = HELD_SOLVER_INTERNAL_CENTER_LIMIT_M,
    rotation_limit_rad: float = HELD_SOLVER_INTERNAL_ROTATION_LIMIT_RAD,
) -> tuple[float, float]:
    """Return normalized excess above the solver's inward numerical limits."""

    values = (float(center_error_m), float(rotation_error_rad))
    if not all(math.isfinite(value) and value >= 0.0 for value in values):
        raise ValueError("held solver errors must be finite and non-negative")
    return (
        max(0.0, values[0] / center_limit_m - 1.0),
        max(0.0, values[1] / rotation_limit_rad - 1.0),
    )


def _held_solver_working_violations(
    center_error_m: float,
    rotation_error_rad: float,
    *,
    center_limit_m: float = HELD_SOLVER_WORKING_CENTER_LIMIT_M,
    rotation_limit_rad: float = HELD_SOLVER_WORKING_ROTATION_LIMIT_RAD,
) -> tuple[float, float]:
    """Return normalized excess above the tighter optimization limits."""

    values = (float(center_error_m), float(rotation_error_rad))
    if not all(math.isfinite(value) and value >= 0.0 for value in values):
        raise ValueError("held solver errors must be finite and non-negative")
    return (
        max(0.0, values[0] / center_limit_m - 1.0),
        max(0.0, values[1] / rotation_limit_rad - 1.0),
    )


def _held_candidate_rank(
    diagnostics: dict[str, float | bool],
    joint_distance: float,
    *,
    branch_reference_distance: float | None = None,
    center_limit_m: float = MAX_INSERTION_LATERAL_STEP_M,
    rotation_limit_deg: float = PRESERVED_ORIENTATION_TOLERANCE_DEG,
) -> tuple[float, ...]:
    """Rank held-pose candidates by hard feasibility before continuity cost."""

    position = float(diagnostics["bread_center_residual_m"])
    rotation = float(diagnostics["site_rotation_error_deg"])
    values = (position, rotation, joint_distance)
    if not all(math.isfinite(value) and value >= 0.0 for value in values):
        raise ValueError("held candidate diagnostics must be finite and non-negative")
    if branch_reference_distance is not None and (
        not math.isfinite(branch_reference_distance) or branch_reference_distance < 0.0
    ):
        raise ValueError("branch_reference_distance must be finite and non-negative")
    violations = (
        max(0.0, position / center_limit_m - 1.0),
        max(0.0, rotation / rotation_limit_deg - 1.0),
    )
    rank = (
        float(sum(value > 0.0 for value in violations)),
        max(violations),
        position,
        rotation,
        joint_distance,
    )
    if branch_reference_distance is None:
        return rank
    return (*rank[:2], branch_reference_distance, *rank[2:])


def _held_solver_candidate_rank(
    diagnostics: dict[str, float | bool],
    joint_distance: float,
    *,
    branch_reference_distance: float | None = None,
    center_limit_m: float = MAX_INSERTION_LATERAL_STEP_M,
    rotation_limit_deg: float = PRESERVED_ORIENTATION_TOLERANCE_DEG,
) -> tuple[float, ...]:
    """Prefer working, certificate, public-shell, then invalid candidates."""

    public_rank = _held_candidate_rank(
        diagnostics,
        joint_distance,
        branch_reference_distance=branch_reference_distance,
        center_limit_m=center_limit_m,
        rotation_limit_deg=rotation_limit_deg,
    )
    working_feasible = bool(diagnostics["solver_working_feasible"])
    certificate_feasible = bool(diagnostics["solver_internal_feasible"])
    public_feasible = public_rank[0] == 0.0
    if working_feasible:
        feasibility_tier = 0.0
    elif certificate_feasible:
        feasibility_tier = 1.0
    elif public_feasible:
        feasibility_tier = 2.0
    else:
        feasibility_tier = 3.0
    return (
        feasibility_tier,
        float(diagnostics["solver_working_violation_count"]),
        float(diagnostics["solver_working_maximum_violation"]),
        float(diagnostics["solver_internal_violation_count"]),
        float(diagnostics["solver_internal_maximum_violation"]),
        *public_rank,
    )


def _held_solver_trial_is_acceptable(
    *,
    current_certificate_feasible: bool,
    trial_certificate_feasible: bool,
    trial_working_feasible: bool,
    current_cost: float,
    trial_cost: float,
) -> bool:
    """Accept working entry, certificate crossing, or strict cost descent."""

    costs = (float(current_cost), float(trial_cost))
    if not all(math.isfinite(value) and value >= 0.0 for value in costs):
        raise ValueError("held solver costs must be finite and non-negative")
    return (
        bool(trial_working_feasible)
        or (not current_certificate_feasible and trial_certificate_feasible)
        or (
            trial_cost < current_cost
            and (not current_certificate_feasible or trial_certificate_feasible)
        )
    )


def _held_pose_failure_constraints(
    diagnostics: dict[str, float | bool],
    *,
    center_limit_m: float = MAX_INSERTION_LATERAL_STEP_M,
    rotation_limit_deg: float = PRESERVED_ORIENTATION_TOLERANCE_DEG,
) -> list[str]:
    failed = []
    if diagnostics["bread_center_residual_m"] > center_limit_m:
        failed.append("bread_center_position")
    if diagnostics["site_rotation_error_deg"] > rotation_limit_deg:
        failed.append("site_rotation")
    return failed


def _solve_held_reference_pose(
    arm: Arm,
    target_bread_center_m: np.ndarray,
    target_site_rotation: np.ndarray,
    *,
    attachment: _BreadAttachment,
    grip_pct: float,
    start_q: np.ndarray,
    stats: _PlanningStats,
    branch_reference_q: np.ndarray | None = None,
    center_limit_m: float = MAX_INSERTION_LATERAL_STEP_M,
    rotation_limit_deg: float = PRESERVED_ORIENTATION_TOLERANCE_DEG,
) -> tuple[np.ndarray, dict[str, float | bool]]:
    """Solve same-attachment bread-center position and complete site rotation."""

    target_position = np.asarray(target_bread_center_m, dtype=float)
    if target_position.shape != (3,) or not np.all(np.isfinite(target_position)):
        raise ValueError("target_bread_center_m must be a finite 3-vector")
    target_rotation = _proper_rotation(target_site_rotation, "target_site_rotation")
    if not math.isfinite(center_limit_m) or center_limit_m <= 0.0:
        raise ValueError("center_limit_m must be finite and positive")
    if not math.isfinite(rotation_limit_deg) or not 0.0 < rotation_limit_deg < 180.0:
        raise ValueError("rotation_limit_deg must be finite and in (0, 180)")
    public_rotation_limit_rad = math.radians(rotation_limit_deg)
    internal_center_limit_m = center_limit_m * (1.0 - HELD_SOLVER_INTERNAL_MARGIN_RATIO)
    internal_rotation_limit_rad = public_rotation_limit_rad * (
        1.0 - HELD_SOLVER_INTERNAL_MARGIN_RATIO
    )
    working_center_limit_m = center_limit_m * (1.0 - HELD_SOLVER_WORKING_MARGIN_RATIO)
    working_rotation_limit_rad = public_rotation_limit_rad * (
        1.0 - HELD_SOLVER_WORKING_MARGIN_RATIO
    )
    attachment_offset = _held_attachment_bread_offset(attachment)
    target_fixed_reference = target_position - target_rotation @ attachment_offset
    fixed_reference_derived_bound = center_limit_m + 2.0 * float(
        np.linalg.norm(attachment_offset)
    ) * math.sin(public_rotation_limit_rad / 2.0)
    start = np.asarray(start_q, dtype=float)
    if start.shape != (6,) or not np.all(np.isfinite(start)):
        raise ValueError("start_q must contain six finite joints")
    if not math.isfinite(grip_pct) or not 0.0 <= grip_pct <= 100.0:
        raise ValueError("grip_pct must be finite and within [0, 100]")
    if np.any(start < arm.lo - 1e-9) or np.any(start > arm.hi + 1e-9):
        raise ValueError("start_q lies outside the actuator range")
    branch_reference_arm: np.ndarray | None = None
    if branch_reference_q is not None:
        branch_reference = np.asarray(branch_reference_q, dtype=float)
        if branch_reference.shape not in {(5,), (6,)} or not np.all(
            np.isfinite(branch_reference)
        ):
            raise ValueError(
                "branch_reference_q must contain five or six finite joints"
            )
        branch_reference_arm = branch_reference[:5].copy()
    reference_ids = _jaw_reference_ids(arm.m)
    grip = float(arm.grip_rad(grip_pct))
    if (
        not math.isfinite(grip)
        or grip < float(arm.lo[5]) - 1e-9
        or grip > float(arm.hi[5]) + 1e-9
    ):
        raise ValueError("held gripper target lies outside the actuator range")
    saved = (arm.d.qpos.copy(), arm.d.qvel.copy(), arm.d.ctrl.copy())
    start_arm = start[:5].copy()
    flipped_roll_seed = start_arm.copy()
    flipped_roll_seed[4] = max(
        (float(arm.lo[4]), float(arm.hi[4])),
        key=lambda bound: abs(bound - float(start_arm[4])),
    )
    default_seeds = (
        start_arm,
        flipped_roll_seed,
        np.asarray(REST, dtype=float)[:5],
        np.array(
            [
                math.atan2(float(target_position[1]), float(target_position[0])),
                -0.4,
                0.6,
                0.5,
                float(start_arm[4]),
            ],
            dtype=float,
        ),
    )
    raw_seeds = tuple(
        seed for seed in (branch_reference_arm, *default_seeds) if seed is not None
    )
    seeds: list[np.ndarray] = []
    for raw_seed in raw_seeds:
        seed = np.clip(np.asarray(raw_seed, dtype=float), arm.lo[:5], arm.hi[:5])
        if not any(np.array_equal(seed, existing) for existing in seeds):
            seeds.append(seed)
    candidates: list[tuple[tuple[float, ...], np.ndarray, dict[str, float | bool]]] = []

    try:
        arm.d.qpos[arm.qadr[:5]] = start_arm
        arm.d.qpos[arm.qadr[5]] = grip
        arm.d.qvel[:] = 0.0
        mujoco.mj_forward(arm.m, arm.d)
        initial = _held_reference_pose_measurements(arm, reference_ids, attachment)
        pad_axis_local = initial[4].T @ initial[6]
        approach_axis_local = initial[4].T @ initial[7]
        target_pad_axis = _unit(target_rotation @ pad_axis_local, "target_pad_axis")
        target_approach_axis = _unit(
            target_rotation @ approach_axis_local,
            "target_approach_axis",
        )

        for seed in seeds:
            q = seed.copy()
            initial_cost: float | None = None
            accepted_line_search_steps = 0
            for _ in range(BREAD_LM_MAX_ITERATIONS):
                stats.ik_solve_calls += 1
                arm.d.qpos[arm.qadr[:5]] = q
                arm.d.qpos[arm.qadr[5]] = grip
                mujoco.mj_forward(arm.m, arm.d)
                measured = _held_reference_pose_measurements(
                    arm, reference_ids, attachment
                )
                position_error = target_position - measured[0]
                residual, jacobian, rotation_error = _held_pose_objective_terms(
                    position_error,
                    measured[1],
                    measured[4],
                    target_rotation,
                    measured[5],
                    center_limit_m=working_center_limit_m,
                    rotation_limit_rad=working_rotation_limit_rad,
                )
                current_cost = 0.5 * float(residual @ residual)
                if initial_cost is None:
                    initial_cost = current_cost
                current_working_violations = _held_solver_working_violations(
                    float(np.linalg.norm(position_error)),
                    rotation_error,
                    center_limit_m=working_center_limit_m,
                    rotation_limit_rad=working_rotation_limit_rad,
                )
                current_certificate_violations = _held_solver_internal_violations(
                    float(np.linalg.norm(position_error)),
                    rotation_error,
                    center_limit_m=internal_center_limit_m,
                    rotation_limit_rad=internal_rotation_limit_rad,
                )
                current_certificate_feasible = not any(
                    value > 0.0 for value in current_certificate_violations
                )
                if not any(value > 0.0 for value in current_working_violations):
                    break
                step = _bread_pose_lm_step(residual, jacobian)
                accepted = False
                accepted_working = False
                scale = 1.0
                while scale >= BREAD_LM_MIN_LINE_SEARCH_SCALE:
                    proposal = np.clip(q + scale * step, arm.lo[:5], arm.hi[:5])
                    arm.d.qpos[arm.qadr[:5]] = proposal
                    mujoco.mj_forward(arm.m, arm.d)
                    trial = _held_reference_pose_measurements(
                        arm, reference_ids, attachment
                    )
                    trial_position_error = target_position - trial[0]
                    trial_residual, _, trial_rotation_error = (
                        _held_pose_objective_terms(
                            trial_position_error,
                            trial[1],
                            trial[4],
                            target_rotation,
                            trial[5],
                            center_limit_m=working_center_limit_m,
                            rotation_limit_rad=working_rotation_limit_rad,
                        )
                    )
                    trial_working_violations = _held_solver_working_violations(
                        float(np.linalg.norm(trial_position_error)),
                        trial_rotation_error,
                        center_limit_m=working_center_limit_m,
                        rotation_limit_rad=working_rotation_limit_rad,
                    )
                    trial_working_feasible = not any(
                        value > 0.0 for value in trial_working_violations
                    )
                    trial_certificate_violations = _held_solver_internal_violations(
                        float(np.linalg.norm(trial_position_error)),
                        trial_rotation_error,
                        center_limit_m=internal_center_limit_m,
                        rotation_limit_rad=internal_rotation_limit_rad,
                    )
                    trial_certificate_feasible = not any(
                        value > 0.0 for value in trial_certificate_violations
                    )
                    trial_cost = 0.5 * float(trial_residual @ trial_residual)
                    if _held_solver_trial_is_acceptable(
                        current_certificate_feasible=current_certificate_feasible,
                        trial_certificate_feasible=trial_certificate_feasible,
                        trial_working_feasible=trial_working_feasible,
                        current_cost=current_cost,
                        trial_cost=trial_cost,
                    ):
                        q = proposal
                        accepted = True
                        accepted_working = trial_working_feasible
                        accepted_line_search_steps += 1
                        break
                    scale *= 0.5
                if accepted_working or not accepted:
                    break

            arm.d.qpos[arm.qadr[:5]] = q
            arm.d.qpos[arm.qadr[5]] = grip
            mujoco.mj_forward(arm.m, arm.d)
            measured = _held_reference_pose_measurements(arm, reference_ids, attachment)
            rotation_residual, _ = _so3_target_residual_and_jacobian(
                measured[4],
                target_rotation,
                measured[5],
            )
            position_residual = float(np.linalg.norm(target_position - measured[0]))
            fixed_reference_residual = float(
                np.linalg.norm(target_fixed_reference - measured[2])
            )
            rotation_error_rad = float(np.linalg.norm(rotation_residual))
            internal_violations = _held_solver_internal_violations(
                position_residual,
                rotation_error_rad,
                center_limit_m=internal_center_limit_m,
                rotation_limit_rad=internal_rotation_limit_rad,
            )
            working_violations = _held_solver_working_violations(
                position_residual,
                rotation_error_rad,
                center_limit_m=working_center_limit_m,
                rotation_limit_rad=working_rotation_limit_rad,
            )
            internal_rotation_limit_deg = math.degrees(internal_rotation_limit_rad)
            working_rotation_limit_deg = math.degrees(working_rotation_limit_rad)
            approach_error_rad = float(
                math.acos(
                    np.clip(
                        float(np.dot(measured[7], target_approach_axis)),
                        -1.0,
                        1.0,
                    )
                )
            )
            final_residual, _, _ = _held_pose_objective_terms(
                target_position - measured[0],
                measured[1],
                measured[4],
                target_rotation,
                measured[5],
                center_limit_m=working_center_limit_m,
                rotation_limit_rad=working_rotation_limit_rad,
            )
            diagnostics = {
                "bread_center_residual_m": position_residual,
                "fixed_reference_residual_m": fixed_reference_residual,
                "fixed_reference_derived_bound_m": fixed_reference_derived_bound,
                "site_rotation_error_deg": math.degrees(rotation_error_rad),
                "pad_axis_score": float(np.dot(measured[6], target_pad_axis)),
                "approach_error_rad": approach_error_rad,
                "approach_error_deg": math.degrees(approach_error_rad),
                "joint_distance_rad": float(np.linalg.norm(q - start_arm)),
                "initial_objective_cost": float(initial_cost or 0.0),
                "final_objective_cost": 0.5 * float(final_residual @ final_residual),
                "accepted_line_search_steps": float(accepted_line_search_steps),
                "gripper_qpos_rad": grip,
                "solver_internal_center_limit_m": internal_center_limit_m,
                "solver_internal_rotation_limit_deg": internal_rotation_limit_deg,
                "solver_internal_center_margin_m": (
                    center_limit_m - internal_center_limit_m
                ),
                "solver_internal_rotation_margin_deg": (
                    rotation_limit_deg - internal_rotation_limit_deg
                ),
                "solver_internal_center_clearance_m": (
                    internal_center_limit_m - position_residual
                ),
                "solver_internal_rotation_clearance_deg": (
                    internal_rotation_limit_deg - math.degrees(rotation_error_rad)
                ),
                "solver_internal_feasible": not any(
                    value > 0.0 for value in internal_violations
                ),
                "solver_internal_violation_count": float(
                    sum(value > 0.0 for value in internal_violations)
                ),
                "solver_internal_maximum_violation": max(internal_violations),
                "solver_certificate_center_limit_m": (internal_center_limit_m),
                "solver_certificate_rotation_limit_deg": (internal_rotation_limit_deg),
                "solver_certificate_center_clearance_m": (
                    internal_center_limit_m - position_residual
                ),
                "solver_certificate_rotation_clearance_deg": (
                    internal_rotation_limit_deg - math.degrees(rotation_error_rad)
                ),
                "solver_working_center_limit_m": working_center_limit_m,
                "solver_working_rotation_limit_deg": working_rotation_limit_deg,
                "solver_working_center_clearance_m": (
                    working_center_limit_m - position_residual
                ),
                "solver_working_rotation_clearance_deg": (
                    working_rotation_limit_deg - math.degrees(rotation_error_rad)
                ),
                "solver_working_feasible": not any(
                    value > 0.0 for value in working_violations
                ),
                "solver_working_violation_count": float(
                    sum(value > 0.0 for value in working_violations)
                ),
                "solver_working_maximum_violation": max(working_violations),
            }
            branch_reference_distance = (
                None
                if branch_reference_arm is None
                else float(np.linalg.norm(q - branch_reference_arm))
            )
            if branch_reference_distance is not None:
                diagnostics["branch_reference_distance_rad"] = branch_reference_distance
            rank = _held_solver_candidate_rank(
                diagnostics,
                diagnostics["joint_distance_rad"],
                branch_reference_distance=branch_reference_distance,
                center_limit_m=center_limit_m,
                rotation_limit_deg=rotation_limit_deg,
            )
            candidates.append((rank, np.array([*q, grip]), diagnostics))

        _, qpos, diagnostics = min(candidates, key=lambda item: item[0])
        failed = _held_pose_failure_constraints(
            diagnostics,
            center_limit_m=center_limit_m,
            rotation_limit_deg=rotation_limit_deg,
        )
        if (
            not np.all(np.isfinite(qpos))
            or np.any(qpos < arm.lo - 1e-9)
            or np.any(qpos > arm.hi + 1e-9)
        ):
            failed.append("joint_bounds")
        if not math.isclose(float(qpos[5]), grip, rel_tol=0.0, abs_tol=1e-12):
            failed.append("gripper_qpos")
        if failed:
            raise PlanningError(
                "held_reference_pose_failed",
                {
                    "constraints": failed,
                    "bread_center_position_limit_m": center_limit_m,
                    "rotation_limit_deg": rotation_limit_deg,
                    **diagnostics,
                },
            )
        if not diagnostics["solver_internal_feasible"]:
            raise PlanningError(
                "held_reference_pose_numerical_margin_not_met",
                {
                    "bread_center_position_limit_m": center_limit_m,
                    "rotation_limit_deg": rotation_limit_deg,
                    **diagnostics,
                },
            )
        return qpos, diagnostics
    finally:
        arm.d.qpos[:], arm.d.qvel[:], arm.d.ctrl[:] = saved
        mujoco.mj_forward(arm.m, arm.d)


def _solve_held_long_axis_pose(
    arm: Arm,
    target_bread_center_m: np.ndarray,
    target_long_axis: np.ndarray,
    *,
    attachment: _BreadAttachment,
    grip_pct: float,
    start_q: np.ndarray,
    stats: _PlanningStats,
    branch_reference_q: np.ndarray | None = None,
    center_limit_m: float = MAX_INSERTION_LATERAL_STEP_M,
    long_axis_limit_deg: float = GUIDED_INSERTION_LONG_AXIS_ERROR_DEG,
    target_top_axis: np.ndarray | None = None,
    top_axis_limit_deg: float = HELD_PLACEMENT_TOP_AXIS_LIMIT_DEG,
    target_thickness_axis: np.ndarray | None = None,
    thickness_axis_limit_deg: float = HELD_PLACEMENT_THICKNESS_AXIS_LIMIT_DEG,
    require_thickness_axis: bool = True,
    maximum_joint_distance_rad: float | None = (
        GUIDED_INSERTION_MAXIMUM_JOINT_DISTANCE_RAD
    ),
) -> tuple[np.ndarray, dict[str, float | bool]]:
    """Solve bread center, slot-long-edge, and face/thickness alignment."""

    target_position = np.asarray(target_bread_center_m, dtype=float)
    if target_position.shape != (3,) or not np.all(np.isfinite(target_position)):
        raise ValueError("target_bread_center_m must be a finite 3-vector")
    target_axis = _unit(np.asarray(target_long_axis, dtype=float), "target_long_axis")
    target_axis_xy = target_axis[:2].copy()
    target_axis_xy_norm = float(np.linalg.norm(target_axis_xy))
    if target_axis_xy_norm <= 1e-6:
        raise PlanningError(
            "invalid_task_axis",
            {"field": "target_long_axis_xy", "reason": "projection_degenerate"},
        )
    target_axis_xy /= target_axis_xy_norm
    if not math.isfinite(center_limit_m) or center_limit_m <= 0.0:
        raise ValueError("center_limit_m must be finite and positive")
    if not math.isfinite(long_axis_limit_deg) or not 0.0 < long_axis_limit_deg < 90.0:
        raise ValueError("long_axis_limit_deg must be finite and in (0, 90)")
    top_axis = (
        None
        if target_top_axis is None
        else _unit(np.asarray(target_top_axis, dtype=float), "target_top_axis")
    )
    if not math.isfinite(top_axis_limit_deg) or not 0.0 < top_axis_limit_deg < 90.0:
        raise ValueError("top_axis_limit_deg must be finite and in (0, 90)")
    thickness_axis = (
        None
        if target_thickness_axis is None
        else _unit(
            np.asarray(target_thickness_axis, dtype=float), "target_thickness_axis"
        )
    )
    if (
        not math.isfinite(thickness_axis_limit_deg)
        or not 0.0 < thickness_axis_limit_deg < 90.0
    ):
        raise ValueError("thickness_axis_limit_deg must be finite and in (0, 90)")
    if maximum_joint_distance_rad is not None and (
        not math.isfinite(maximum_joint_distance_rad)
        or maximum_joint_distance_rad <= 0.0
    ):
        raise ValueError("maximum_joint_distance_rad must be positive or None")
    start = np.asarray(start_q, dtype=float)
    if start.shape != (6,) or not np.all(np.isfinite(start)):
        raise ValueError("start_q must contain six finite joints")
    branch = (
        start[:5]
        if branch_reference_q is None
        else np.asarray(branch_reference_q, dtype=float)[:5]
    )
    grip = float(arm.grip_rad(grip_pct))
    reference_ids = _jaw_reference_ids(arm.m)
    saved = (arm.d.qpos.copy(), arm.d.qvel.copy(), arm.d.ctrl.copy())
    flipped_roll_seed = start[:5].copy()
    flipped_roll_seed[4] = max(
        (float(arm.lo[4]), float(arm.hi[4])),
        key=lambda bound: abs(bound - float(start[4])),
    )
    target_bearing = math.atan2(float(target_position[1]), float(target_position[0]))
    raw_seeds = (
        start[:5].copy(),
        branch.copy(),
        flipped_roll_seed,
        np.asarray(REST, dtype=float)[:5],
        np.array([target_bearing, -0.4, 0.6, 0.5, float(start[4])], dtype=float),
        np.array([target_bearing, -0.7, 1.1, 1.2, float(start[4])], dtype=float),
        np.array(
            [target_bearing, -0.7, 1.1, 1.2, float(flipped_roll_seed[4])], dtype=float
        ),
        np.array([target_bearing, -0.2, 0.3, 1.5, float(start[4])], dtype=float),
    )
    seeds: list[np.ndarray] = []
    for raw_seed in raw_seeds:
        seed = np.clip(raw_seed, arm.lo[:5], arm.hi[:5])
        if not any(np.array_equal(seed, existing) for existing in seeds):
            seeds.append(seed)
    candidates: list[tuple[tuple[float, ...], np.ndarray, dict[str, float | bool]]] = []
    axis_scale = math.sin(math.radians(long_axis_limit_deg))
    thickness_scale = math.sin(math.radians(thickness_axis_limit_deg))

    def projected_axis_and_jacobian(
        site_rotation: np.ndarray,
        angular_jacobian: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        bread_long_axis = site_rotation @ attachment.rotation_gripper_bread[:, 0]
        bread_long_jacobian = -_skew_symmetric(bread_long_axis) @ angular_jacobian
        projected = bread_long_axis[:2]
        norm = float(np.linalg.norm(projected))
        if norm <= 1e-6:
            raise PlanningError("held_long_axis_projection_degenerate")
        direction = projected / norm
        normalization = (np.eye(2) - np.outer(direction, direction)) / norm
        return direction, normalization @ bread_long_jacobian[:2]

    def top_axis_and_jacobian(
        site_rotation: np.ndarray,
        angular_jacobian: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        bread_top_axis = site_rotation @ attachment.rotation_gripper_bread[:, 2]
        return (
            bread_top_axis,
            -_skew_symmetric(bread_top_axis) @ angular_jacobian,
        )

    def thickness_residual_and_error(
        site_rotation: np.ndarray,
        angular_jacobian: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if thickness_axis is None:
            return np.zeros(0), np.zeros((0, 5)), 0.0
        bread_thickness = site_rotation @ attachment.rotation_gripper_bread[:, 1]
        thickness_jacobian = -_skew_symmetric(bread_thickness) @ angular_jacobian
        aligned_target = thickness_axis
        if float(np.dot(bread_thickness, aligned_target)) < 0.0:
            aligned_target = -aligned_target
        projector = np.eye(3) - np.outer(aligned_target, aligned_target)
        residual = (projector @ bread_thickness) / thickness_scale
        jacobian = (projector @ thickness_jacobian) / thickness_scale
        angle_deg = math.degrees(
            math.acos(
                np.clip(abs(float(np.dot(bread_thickness, thickness_axis))), 0.0, 1.0)
            )
        )
        return residual, jacobian, angle_deg

    try:
        arm.d.qpos[arm.qadr[:5]] = start[:5]
        arm.d.qpos[arm.qadr[5]] = grip
        arm.d.qvel[:] = 0.0
        mujoco.mj_forward(arm.m, arm.d)
        initial = _held_reference_pose_measurements(arm, reference_ids, attachment)
        initial_axis_xy, _ = projected_axis_and_jacobian(initial[4], initial[5])
        if float(np.dot(initial_axis_xy, target_axis_xy)) < 0.0:
            target_axis_xy = -target_axis_xy
        target_perpendicular_xy = np.array([target_axis_xy[1], -target_axis_xy[0]])

        for raw_seed in seeds:
            q = np.clip(raw_seed, arm.lo[:5], arm.hi[:5])
            accepted_steps = 0
            for _ in range(BREAD_LM_MAX_ITERATIONS):
                stats.ik_solve_calls += 1
                arm.d.qpos[arm.qadr[:5]] = q
                arm.d.qpos[arm.qadr[5]] = grip
                mujoco.mj_forward(arm.m, arm.d)
                measured = _held_reference_pose_measurements(
                    arm, reference_ids, attachment
                )
                current_axis_xy, current_axis_jacobian = projected_axis_and_jacobian(
                    measured[4], measured[5]
                )
                position_error = target_position - measured[0]
                residual_parts = [
                    position_error / center_limit_m,
                    np.array(
                        [
                            float(np.dot(current_axis_xy, target_perpendicular_xy))
                            / axis_scale
                        ]
                    ),
                ]
                jacobian_parts = [
                    -measured[1] / center_limit_m,
                    (target_perpendicular_xy @ current_axis_jacobian)[None, :]
                    / axis_scale,
                ]
                residual = np.concatenate(residual_parts)
                jacobian = np.vstack(jacobian_parts)
                center_error = float(np.linalg.norm(position_error))
                axis_error_deg = math.degrees(
                    math.acos(
                        np.clip(
                            float(np.dot(current_axis_xy, target_axis_xy)), -1.0, 1.0
                        )
                    )
                )
                if (
                    center_error <= center_limit_m
                    and axis_error_deg <= long_axis_limit_deg
                ):
                    break
                step = _bread_pose_lm_step(residual, jacobian)
                cost = 0.5 * float(residual @ residual)
                accepted = False
                scale = 1.0
                while scale >= BREAD_LM_MIN_LINE_SEARCH_SCALE:
                    proposal = np.clip(q + scale * step, arm.lo[:5], arm.hi[:5])
                    arm.d.qpos[arm.qadr[:5]] = proposal
                    mujoco.mj_forward(arm.m, arm.d)
                    trial = _held_reference_pose_measurements(
                        arm, reference_ids, attachment
                    )
                    trial_axis_xy, _ = projected_axis_and_jacobian(trial[4], trial[5])
                    trial_residual = np.concatenate(
                        (
                            (target_position - trial[0]) / center_limit_m,
                            np.array(
                                [
                                    float(
                                        np.dot(trial_axis_xy, target_perpendicular_xy)
                                    )
                                    / axis_scale
                                ]
                            ),
                        )
                    )
                    trial_center = float(np.linalg.norm(target_position - trial[0]))
                    trial_angle = math.degrees(
                        math.acos(
                            np.clip(
                                float(np.dot(trial_axis_xy, target_axis_xy)), -1.0, 1.0
                            )
                        )
                    )
                    trial_feasible = (
                        trial_center <= center_limit_m
                        and trial_angle <= long_axis_limit_deg
                    )
                    trial_cost = 0.5 * float(trial_residual @ trial_residual)
                    if trial_feasible or trial_cost < cost:
                        q = proposal
                        accepted = True
                        accepted_steps += 1
                        break
                    scale *= 0.5
                if not accepted:
                    break

            arm.d.qpos[arm.qadr[:5]] = q
            arm.d.qpos[arm.qadr[5]] = grip
            mujoco.mj_forward(arm.m, arm.d)
            measured = _held_reference_pose_measurements(arm, reference_ids, attachment)
            current_axis_xy, _ = projected_axis_and_jacobian(measured[4], measured[5])
            center_error = float(np.linalg.norm(target_position - measured[0]))
            axis_error_deg = math.degrees(
                math.acos(
                    np.clip(float(np.dot(current_axis_xy, target_axis_xy)), -1.0, 1.0)
                )
            )
            top_error_deg = 0.0
            if top_axis is not None:
                current_top, _ = top_axis_and_jacobian(measured[4], measured[5])
                top_error_deg = math.degrees(
                    math.acos(np.clip(float(np.dot(current_top, top_axis)), -1.0, 1.0))
                )
            _, _, thickness_error_deg = thickness_residual_and_error(
                measured[4], measured[5]
            )
            base_feasible = (
                center_error <= center_limit_m and axis_error_deg <= long_axis_limit_deg
            )
            face_aligned = (
                thickness_axis is None
                or thickness_error_deg <= thickness_axis_limit_deg
            )
            feasible = (
                base_feasible
                and (not require_thickness_axis or face_aligned)
                and top_error_deg <= top_axis_limit_deg
            )
            diagnostics: dict[str, float | bool] = {
                "bread_center_residual_m": center_error,
                "long_axis_error_deg": axis_error_deg,
                "thickness_axis_error_deg": thickness_error_deg,
                "center_limit_m": center_limit_m,
                "long_axis_limit_deg": long_axis_limit_deg,
                "thickness_axis_limit_deg": thickness_axis_limit_deg,
                "top_axis_error_deg": top_error_deg,
                "top_axis_limit_deg": top_axis_limit_deg,
                "accepted_line_search_steps": float(accepted_steps),
                "branch_reference_distance_rad": float(np.linalg.norm(q - branch)),
                "feasible": feasible,
                "center_and_long_axis_feasible": base_feasible,
                "thickness_axis_feasible": face_aligned,
            }
            rank = (
                0.0 if base_feasible else 1.0,
                0.0 if face_aligned else 1.0,
                thickness_error_deg,
                max(0.0, top_error_deg / top_axis_limit_deg - 1.0),
                top_error_deg,
                float(diagnostics["branch_reference_distance_rad"]),
                max(
                    center_error / center_limit_m,
                    axis_error_deg / long_axis_limit_deg,
                ),
            )
            candidates.append((rank, np.array([*q, grip]), diagnostics))

        _, qpos, diagnostics = min(candidates, key=lambda item: item[0])
        if (
            diagnostics["center_and_long_axis_feasible"]
            and thickness_axis is not None
            and not diagnostics["thickness_axis_feasible"]
        ):
            refined_q = qpos[:5].copy()
            for _ in range(BREAD_LM_MAX_ITERATIONS):
                stats.ik_solve_calls += 1
                arm.d.qpos[arm.qadr[:5]] = refined_q
                arm.d.qpos[arm.qadr[5]] = grip
                mujoco.mj_forward(arm.m, arm.d)
                measured = _held_reference_pose_measurements(
                    arm, reference_ids, attachment
                )
                thickness_residual, thickness_jacobian, thickness_error_deg = (
                    thickness_residual_and_error(measured[4], measured[5])
                )
                if thickness_error_deg <= thickness_axis_limit_deg:
                    break
                if not thickness_residual.size:
                    break
                step = _bread_pose_lm_step(thickness_residual, thickness_jacobian)
                accepted = False
                scale = 1.0
                while scale >= BREAD_LM_MIN_LINE_SEARCH_SCALE:
                    proposal = np.clip(refined_q + scale * step, arm.lo[:5], arm.hi[:5])
                    arm.d.qpos[arm.qadr[:5]] = proposal
                    mujoco.mj_forward(arm.m, arm.d)
                    trial = _held_reference_pose_measurements(
                        arm, reference_ids, attachment
                    )
                    trial_center = float(np.linalg.norm(target_position - trial[0]))
                    trial_axis_xy, _ = projected_axis_and_jacobian(trial[4], trial[5])
                    trial_long = math.degrees(
                        math.acos(
                            np.clip(
                                float(np.dot(trial_axis_xy, target_axis_xy)),
                                -1.0,
                                1.0,
                            )
                        )
                    )
                    _, _, trial_thickness = thickness_residual_and_error(
                        trial[4], trial[5]
                    )
                    if (
                        trial_center <= center_limit_m
                        and trial_long <= long_axis_limit_deg
                        and trial_thickness < thickness_error_deg - 1e-6
                    ):
                        refined_q = proposal
                        accepted = True
                        break
                    scale *= 0.5
                if not accepted:
                    break
            arm.d.qpos[arm.qadr[:5]] = refined_q
            arm.d.qpos[arm.qadr[5]] = grip
            mujoco.mj_forward(arm.m, arm.d)
            measured = _held_reference_pose_measurements(arm, reference_ids, attachment)
            current_axis_xy, _ = projected_axis_and_jacobian(measured[4], measured[5])
            center_error = float(np.linalg.norm(target_position - measured[0]))
            axis_error_deg = math.degrees(
                math.acos(
                    np.clip(float(np.dot(current_axis_xy, target_axis_xy)), -1.0, 1.0)
                )
            )
            top_error_deg = 0.0
            if top_axis is not None:
                current_top, _ = top_axis_and_jacobian(measured[4], measured[5])
                top_error_deg = math.degrees(
                    math.acos(np.clip(float(np.dot(current_top, top_axis)), -1.0, 1.0))
                )
            _, _, thickness_error_deg = thickness_residual_and_error(
                measured[4], measured[5]
            )
            face_aligned = thickness_error_deg <= thickness_axis_limit_deg
            diagnostics = {
                **diagnostics,
                "bread_center_residual_m": center_error,
                "long_axis_error_deg": axis_error_deg,
                "thickness_axis_error_deg": thickness_error_deg,
                "top_axis_error_deg": top_error_deg,
                "thickness_axis_feasible": face_aligned,
                "feasible": (
                    center_error <= center_limit_m
                    and axis_error_deg <= long_axis_limit_deg
                    and (not require_thickness_axis or face_aligned)
                    and top_error_deg <= top_axis_limit_deg
                ),
                "thickness_refinement": True,
                "branch_reference_distance_rad": float(
                    np.linalg.norm(refined_q - branch)
                ),
            }
            qpos = np.array([*refined_q, grip], dtype=float)
        if not diagnostics["center_and_long_axis_feasible"]:
            raise PlanningError("held_long_axis_pose_failed", diagnostics)
        if require_thickness_axis and not diagnostics["thickness_axis_feasible"]:
            raise PlanningError("held_thickness_axis_pose_failed", diagnostics)
        if require_thickness_axis and not diagnostics["feasible"]:
            raise PlanningError("held_top_axis_pose_failed", diagnostics)
        if (
            maximum_joint_distance_rad is not None
            and diagnostics["branch_reference_distance_rad"]
            > maximum_joint_distance_rad
        ):
            raise PlanningError(
                "held_long_axis_joint_discontinuity",
                {
                    **diagnostics,
                    "maximum_joint_distance_rad": maximum_joint_distance_rad,
                },
            )
        return qpos, diagnostics
    finally:
        arm.d.qpos[:], arm.d.qvel[:], arm.d.ctrl[:] = saved
        mujoco.mj_forward(arm.m, arm.d)


def _solve_bread_reference_pose(
    arm: Arm,
    target_m: np.ndarray,
    pinch_axis: np.ndarray,
    *,
    grip_pct: float,
    start_q: np.ndarray,
    reference: str,
    approach_axis: np.ndarray,
    stats: _PlanningStats,
    pinch_axis_score_min: float = BREAD_PINCH_AXIS_SCORE_MIN,
    approach_limit_rad: float = BREAD_APPROACH_LIMIT_RAD,
    validate_constraints: bool = True,
    branch_reference_q: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Jointly solve physical reference position and bread grasp orientation."""

    target = np.asarray(target_m, dtype=float)
    pinch = _unit(np.asarray(pinch_axis, dtype=float), "pinch_axis")
    desired_approach = _unit(np.asarray(approach_axis, dtype=float), "approach_axis")
    reference_ids = _jaw_reference_ids(arm.m)
    saved = (arm.d.qpos.copy(), arm.d.qvel.copy(), arm.d.ctrl.copy())
    start_arm = np.asarray(start_q, dtype=float)[:5]
    branch_reference_arm: np.ndarray | None = None
    if branch_reference_q is not None:
        branch_reference = np.asarray(branch_reference_q, dtype=float)
        if branch_reference.shape not in {(5,), (6,)} or not np.all(
            np.isfinite(branch_reference)
        ):
            raise ValueError(
                "branch_reference_q must contain five or six finite joints"
            )
        branch_reference_arm = branch_reference[:5].copy()
    flipped_roll_seed = start_arm.copy()
    flipped_roll_seed[4] = max(
        (float(arm.lo[4]), float(arm.hi[4])),
        key=lambda bound: abs(bound - float(start_arm[4])),
    )
    default_seeds = (
        start_arm,
        flipped_roll_seed,
        np.asarray(REST, dtype=float)[:5],
        np.array(
            [
                math.atan2(float(target[1]), float(target[0])),
                -0.4,
                0.6,
                0.5,
                float(np.asarray(start_q, dtype=float)[4]),
            ],
            dtype=float,
        ),
    )
    seeds = (
        (branch_reference_arm, *default_seeds)
        if branch_reference_arm is not None
        else default_seeds
    )
    candidates: list[tuple[tuple[float, ...], np.ndarray, dict[str, float]]] = []
    grip = arm.grip_rad(grip_pct)
    try:
        for seed in seeds:
            q = np.clip(seed, arm.lo[:5], arm.hi[:5])
            arm.d.qpos[arm.qadr[5]] = grip
            for _ in range(BREAD_LM_MAX_ITERATIONS):
                stats.ik_solve_calls += 1
                arm.d.qpos[arm.qadr[:5]] = q
                mujoco.mj_forward(arm.m, arm.d)
                measured = _bread_pose_measurements(arm, reference_ids, reference)
                residual, jacobian, _, _ = _bread_pose_objective_terms(
                    target - measured[0],
                    measured[1],
                    measured[2],
                    measured[3],
                    pinch,
                    measured[4],
                    measured[5],
                    desired_approach,
                    pinch_axis_score_min=pinch_axis_score_min,
                    approach_limit_rad=approach_limit_rad,
                )
                current_cost = 0.5 * float(residual @ residual)
                step = _bread_pose_lm_step(residual, jacobian)
                accepted = False
                scale = 1.0
                while scale >= BREAD_LM_MIN_LINE_SEARCH_SCALE:
                    proposal = np.clip(q + scale * step, arm.lo[:5], arm.hi[:5])
                    arm.d.qpos[arm.qadr[:5]] = proposal
                    mujoco.mj_forward(arm.m, arm.d)
                    trial = _bread_pose_measurements(arm, reference_ids, reference)
                    trial_residual, _, _, _ = _bread_pose_objective_terms(
                        target - trial[0],
                        trial[1],
                        trial[2],
                        trial[3],
                        pinch,
                        trial[4],
                        trial[5],
                        desired_approach,
                        pinch_axis_score_min=pinch_axis_score_min,
                        approach_limit_rad=approach_limit_rad,
                    )
                    trial_cost = 0.5 * float(trial_residual @ trial_residual)
                    if trial_cost < current_cost - 1e-12:
                        q = proposal
                        accepted = True
                        break
                    scale *= 0.5
                if not accepted or float(np.max(np.abs(scale * step))) < 1e-6:
                    break

            arm.d.qpos[arm.qadr[:5]] = q
            arm.d.qpos[arm.qadr[5]] = grip
            mujoco.mj_forward(arm.m, arm.d)
            measured = _bread_pose_measurements(arm, reference_ids, reference)
            position_residual = float(np.linalg.norm(target - measured[0]))
            pinch_score = float(np.dot(measured[2], pinch))
            approach_error = float(
                math.acos(
                    np.clip(float(np.dot(measured[4], desired_approach)), -1.0, 1.0)
                )
            )
            diagnostics = {
                "reference_residual_m": position_residual,
                "pinch_axis_score": pinch_score,
                "approach_error_rad": approach_error,
            }
            joint_distance = float(
                np.linalg.norm(q - np.asarray(start_q, dtype=float)[:5])
            )
            branch_reference_distance = (
                None
                if branch_reference_arm is None
                else float(np.linalg.norm(q - branch_reference_arm))
            )
            if branch_reference_distance is not None:
                diagnostics["branch_reference_distance_rad"] = branch_reference_distance
            rank = _bread_candidate_rank(
                diagnostics,
                joint_distance,
                pinch_axis_score_min=pinch_axis_score_min,
                approach_limit_rad=approach_limit_rad,
                branch_reference_distance=branch_reference_distance,
            )
            candidates.append((rank, np.array([*q, grip]), diagnostics))
        _, qpos, diagnostics = min(candidates, key=lambda item: item[0])
        failed = []
        if diagnostics["reference_residual_m"] > IK_POSITION_LIMIT_M:
            failed.append("reference_position")
        if diagnostics["pinch_axis_score"] < pinch_axis_score_min:
            failed.append("pinch_axis")
        if diagnostics["approach_error_rad"] > approach_limit_rad:
            failed.append("approach_axis")
        if failed and validate_constraints:
            raise PlanningError(
                "bread_joint_pose_failed",
                {"constraints": failed, **diagnostics},
            )
        return qpos, diagnostics
    finally:
        arm.d.qpos[:], arm.d.qvel[:], arm.d.ctrl[:] = saved
        mujoco.mj_forward(arm.m, arm.d)


def _append_checked_waypoint(
    waypoints: list[JointWaypoint],
    checker: KinematicCollisionChecker,
    *,
    stage: str,
    qpos: np.ndarray,
    reference_target_m: np.ndarray | None,
    motion_axis: np.ndarray | None,
    allowed_pad_bodies: Iterable[str],
    stats: _PlanningStats,
    allowed_contact_pairs: Iterable[tuple[int, int]] = (),
    active_bread_target: str | None = None,
) -> None:
    start = np.asarray(waypoints[-1].qpos_rad, dtype=float)
    goal = np.asarray(qpos, dtype=float)
    allowed = tuple(allowed_pad_bodies)
    exact_allowed = tuple(allowed_contact_pairs)
    if not checker.edge_is_free(
        start,
        goal,
        allowed_pad_bodies=allowed,
        allowed_contact_pairs=exact_allowed,
        stage=stage,
        active_bread_target=active_bread_target,
        stats=stats,
    ):
        raise PlanningError(
            "joint_edge_collision",
            {
                "stage": stage,
                "goal_contacts": list(
                    checker.contacts(
                        goal,
                        allowed_pad_bodies=allowed,
                        allowed_contact_pairs=exact_allowed,
                        stage=stage,
                        active_bread_target=active_bread_target,
                    )
                ),
            },
        )
    waypoints.append(
        JointWaypoint(
            stage=stage,
            qpos_rad=_qtuple(goal),
            reference_target_m=(
                None
                if reference_target_m is None
                else tuple(float(value) for value in reference_target_m)
            ),
            motion_axis=(
                None
                if motion_axis is None
                else tuple(float(value) for value in motion_axis)
            ),
        )
    )


def _append_held_waypoint_for_live_tgb_validation(
    waypoints: list[JointWaypoint],
    *,
    stage: str,
    qpos: np.ndarray,
    reference_target_m: np.ndarray,
    motion_axis: np.ndarray,
) -> None:
    """Append a held waypoint; the complete suffix gets T_GB edge validation."""

    waypoints.append(
        JointWaypoint(
            stage=stage,
            qpos_rad=_qtuple(qpos),
            reference_target_m=tuple(float(value) for value in reference_target_m),
            motion_axis=tuple(float(value) for value in motion_axis),
        )
    )


def _bread_body_name(bread: str) -> str:
    return f"toaster_bread_{bread}"


def _bread_target_body_origin(location: str, *, env: Any) -> np.ndarray:
    mujoco.mj_forward(env.model, env.data)
    if location.startswith("toaster_"):
        side = "left" if location == "toaster_left_slot" else "right"
        site = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_SITE,
            TOASTER_SLOT_REFERENCE_SITE_BY_SIDE[side],
        )
        return np.asarray(env.data.site_xpos[site], dtype=float).copy()
    position = "front" if location == "front_container" else "rear"
    body = mujoco.mj_name2id(
        env.model,
        mujoco.mjtObj.mjOBJ_BODY,
        CONTAINER_BODY_BY_POSITION[position],
    )
    center = np.asarray(env.data.xpos[body], dtype=float).copy()
    center[2] = (
        CONTAINER_FLOOR_TOP_Z_M + BREAD_COLLISION_HALF_Z_M - BREAD_COLLISION_LOCAL_Z_M
    )
    return center


def _target_bread_axes(env: Any, location: str) -> tuple[np.ndarray, np.ndarray]:
    """Return target thickness axis and gripper approach axis in world frame."""

    if location.startswith("toaster_"):
        yaw = float(getattr(env.scene, "toaster_yaw_rad", 0.0))
        thickness = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    else:
        # Both fixed containers are rotated 90 degrees, making their long
        # opening axis parallel to world X and their width parallel to world Y.
        thickness = np.array([0.0, 1.0, 0.0])
    return thickness, np.array([0.0, 0.0, -1.0])


def _target_bread_rotation(env: Any, location: str) -> np.ndarray:
    """Return bread-local X/Y/Z axes for orientation-constrained insertion."""

    thickness, _ = _target_bread_axes(env, location)
    vertical = np.array([0.0, 0.0, 1.0])
    long_axis = _unit(np.cross(thickness, vertical), "target_long_axis")
    return _proper_rotation(
        np.column_stack((long_axis, thickness, vertical)),
        "target_bread_rotation",
    )


_BREAD_AXIS_EQUIVALENT_SIGNS = (
    (1.0, 1.0, 1.0),
    (-1.0, -1.0, 1.0),
    (-1.0, 1.0, -1.0),
    (1.0, -1.0, -1.0),
)


def _select_equivalent_target_bread_rotation(
    attachment: _BreadAttachment,
    canonical_rotation: np.ndarray,
    reference_site_rotation: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Choose the sign-equivalent box orientation requiring least wrist rotation."""

    canonical = _proper_rotation(canonical_rotation, "canonical_bread_rotation")
    reference = _proper_rotation(reference_site_rotation, "reference_site_rotation")
    candidates: list[tuple[float, tuple[float, float, float], np.ndarray]] = []
    for signs in _BREAD_AXIS_EQUIVALENT_SIGNS:
        bread_rotation = canonical @ np.diag(signs)
        site_rotation = bread_rotation @ attachment.rotation_gripper_bread.T
        candidates.append(
            (
                _rotation_distance_rad(reference, site_rotation),
                signs,
                bread_rotation,
            )
        )
    distance, signs, selected = min(candidates, key=lambda item: item[0])
    return selected, {
        "selected_axis_signs": [int(value) for value in signs],
        "selected_site_rotation_distance_rad": float(distance),
        "candidate_site_rotation_distances_rad": [
            {
                "axis_signs": [int(value) for value in candidate_signs],
                "distance_rad": float(candidate_distance),
            }
            for candidate_distance, candidate_signs, _ in candidates
        ],
    }


def _select_transport_target_bread_rotation(
    attachment: _BreadAttachment,
    canonical_rotation: np.ndarray,
    source_rotation: np.ndarray,
    reference_site_rotation: np.ndarray,
    target: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    if target.endswith("_container"):
        return _proper_rotation(source_rotation, "source_bread_rotation"), {
            "policy": "preserve_source_rotation_for_container",
        }
    return _select_equivalent_target_bread_rotation(
        attachment,
        canonical_rotation,
        reference_site_rotation,
    )


def _rotation_distance_rad(
    start_rotation: np.ndarray,
    goal_rotation: np.ndarray,
) -> float:
    relative = _proper_rotation(start_rotation, "start_rotation").T @ _proper_rotation(
        goal_rotation, "goal_rotation"
    )
    cosine = np.clip((float(np.trace(relative)) - 1.0) / 2.0, -1.0, 1.0)
    return float(math.acos(cosine))


def _interpolate_held_pose(
    attachment: _BreadAttachment,
    start: _HeldPose,
    goal: _HeldPose,
    alpha: float,
) -> _HeldPose:
    """Interpolate bread origin and gripper SO(3), then rebuild references."""

    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be finite and within [0, 1]")
    bread_position = (
        1.0 - alpha
    ) * start.bread_position_m + alpha * goal.bread_position_m
    site_rotation = _interpolate_rotation(
        start.site_gripper_rotation,
        goal.site_gripper_rotation,
        alpha,
    )
    site_position = (
        bread_position - site_rotation @ attachment.bread_from_site_gripper_m
    )
    return _held_pose_from_site_pose(
        attachment,
        site_gripper_position_m=site_position,
        site_gripper_rotation=site_rotation,
    )


def _bread_source_candidate(source: str) -> _BreadSourceCandidate:
    try:
        return _BREAD_SOURCE_CANDIDATE_BY_LOCATION[source]
    except (KeyError, TypeError) as error:
        raise PlanningError(
            "unsupported_bread_source",
            {"source": source},
        ) from error


def _bread_source_pregrasp_gripper_pct(source: str) -> float:
    _bread_source_candidate(source)
    if source.startswith("toaster_"):
        return TOASTER_SLOT_PREGRASP_GRIPPER_PCT
    return OPEN_GRIPPER_PCT


def _bread_acquisition_geometry(
    source: str,
    source_center: np.ndarray,
    source_rotation: np.ndarray,
) -> _BreadAcquisitionGeometry:
    """Rebuild the frozen semantic candidate from the current bread pose."""

    candidate = _bread_source_candidate(source)
    center = np.asarray(source_center, dtype=float)
    rotation = _proper_rotation(source_rotation, "source_rotation")
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("source_center must be a finite 3-vector")
    pinch = _unit(
        candidate.fixed_pad_face_sign * rotation[:, 1],
        "source_thickness_axis",
    )
    local_x = _unit(rotation[:, 0], "source_long_axis")
    local_z = _unit(rotation[:, 2], "source_vertical_axis")
    face_approach = _unit(
        math.cos(candidate.approach_phi_rad) * (-local_z)
        + math.sin(candidate.approach_phi_rad) * local_x,
        "source_face_approach_axis",
    )
    fixed_pad_offset = BREAD_COLLISION_HALF_Y_M + (candidate.requested_face_clearance_m)
    endpoint = (
        center
        + rotation
        @ np.array([candidate.local_x_m, 0.0, candidate.local_z_m], dtype=float)
        - fixed_pad_offset * pinch
    )
    face_precontact = endpoint - (GRASP_FACE_PRECONTACT_DISTANCE_M * face_approach)
    far_standoff = endpoint - (GRASP_FAR_STANDOFF_DISTANCE_M * face_approach)
    high = far_standoff.copy()
    high[2] = max(
        MINIMUM_CARRY_REFERENCE_Z_M,
        float(far_standoff[2]) + 0.045,
    )
    return _BreadAcquisitionGeometry(
        endpoint_reference_m=endpoint,
        face_precontact_reference_m=face_precontact,
        far_standoff_reference_m=far_standoff,
        high_reference_m=high,
        pinch_axis=pinch,
        face_approach_axis=face_approach,
    )


def _unit_slerp(start: np.ndarray, goal: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest great-circle interpolation between non-opposing unit axes."""

    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be finite and within [0, 1]")
    first = _unit(np.asarray(start, dtype=float), "start_axis")
    second = _unit(np.asarray(goal, dtype=float), "goal_axis")
    dot = float(np.clip(np.dot(first, second), -1.0, 1.0))
    angle = float(math.acos(dot))
    if angle <= 1e-9:
        return first
    if math.pi - angle <= 1e-9:
        raise PlanningError("opposing_acquisition_frame_axes")
    return _unit(
        math.sin((1.0 - alpha) * angle) / math.sin(angle) * first
        + math.sin(alpha * angle) / math.sin(angle) * second,
        "interpolated_axis",
    )


def _bread_acquisition_targets(
    acquisition: _BreadAcquisitionGeometry,
) -> tuple[_BreadAcquisitionTarget, ...]:
    """Build high/frame/descent/entry targets without solving robot IK."""

    world_down = np.array([0.0, 0.0, -1.0])
    result = [
        _BreadAcquisitionTarget(
            stage="acquisition_high_world_down",
            reference_m=acquisition.high_reference_m.copy(),
            approach_axis=world_down,
            motion_axis=world_down,
            relaxed_constraints=True,
        )
    ]
    frame_angle = float(
        math.acos(
            np.clip(
                float(np.dot(world_down, acquisition.face_approach_axis)),
                -1.0,
                1.0,
            )
        )
    )
    frame_segments = max(
        1,
        math.ceil(frame_angle / GRASP_FRAME_TRANSITION_STEP_RAD),
    )
    for index in range(1, frame_segments + 1):
        approach = _unit_slerp(
            world_down,
            acquisition.face_approach_axis,
            index / frame_segments,
        )
        result.append(
            _BreadAcquisitionTarget(
                stage=f"acquisition_frame_transition_{index}",
                reference_m=acquisition.high_reference_m.copy(),
                approach_axis=approach,
                motion_axis=approach,
                relaxed_constraints=True,
            )
        )

    descent_distance = float(
        acquisition.high_reference_m[2] - acquisition.far_standoff_reference_m[2]
    )
    descent_segments = max(
        1,
        math.ceil(descent_distance / GRASP_DESCENT_CARTESIAN_STEP_M),
    )
    for index in range(1, descent_segments + 1):
        reference = acquisition.high_reference_m.copy()
        reference[2] = (1.0 - index / descent_segments) * acquisition.high_reference_m[
            2
        ] + (index / descent_segments) * acquisition.far_standoff_reference_m[2]
        result.append(
            _BreadAcquisitionTarget(
                stage=f"acquisition_standoff_descend_{index}",
                reference_m=reference,
                approach_axis=acquisition.face_approach_axis,
                motion_axis=world_down,
                relaxed_constraints=True,
            )
        )

    result.append(
        _BreadAcquisitionTarget(
            stage="acquisition_strict_onset",
            reference_m=acquisition.far_standoff_reference_m.copy(),
            approach_axis=acquisition.face_approach_axis,
            motion_axis=acquisition.face_approach_axis,
        )
    )

    face_advance_distance = (
        GRASP_FAR_STANDOFF_DISTANCE_M - GRASP_FACE_PRECONTACT_DISTANCE_M
    )
    advance_segments = max(
        1,
        math.ceil(face_advance_distance / GRASP_FACE_ADVANCE_CARTESIAN_STEP_M),
    )
    for index in range(1, advance_segments + 1):
        result.append(
            _BreadAcquisitionTarget(
                stage=f"acquisition_face_advance_{index}",
                reference_m=(
                    acquisition.far_standoff_reference_m
                    + index
                    / advance_segments
                    * face_advance_distance
                    * acquisition.face_approach_axis
                ),
                approach_axis=acquisition.face_approach_axis,
                motion_axis=acquisition.face_approach_axis,
                pad_axis_edge_required=True,
            )
        )

    entry_segments = round(
        GRASP_FACE_PRECONTACT_DISTANCE_M / GRASP_ENTRY_CARTESIAN_STEP_M
    )
    if entry_segments != 3:
        raise PlanningError(
            "invalid_fixed_grasp_entry_segmentation",
            {"entry_segments": entry_segments},
        )
    for index in range(1, entry_segments + 1):
        stage = "grasp_entry" if index == entry_segments else f"grasp_entry_{index}"
        result.append(
            _BreadAcquisitionTarget(
                stage=stage,
                reference_m=(
                    acquisition.face_precontact_reference_m
                    + index
                    * GRASP_ENTRY_CARTESIAN_STEP_M
                    * acquisition.face_approach_axis
                ),
                approach_axis=acquisition.face_approach_axis,
                motion_axis=acquisition.face_approach_axis,
                active_bread_contact=True,
                pad_axis_edge_required=True,
            )
        )
    return tuple(result)


def _solve_bread_acquisition_target(
    arm: Arm,
    target: _BreadAcquisitionTarget,
    source_pinch: np.ndarray,
    start_q: np.ndarray,
    stats: _PlanningStats,
    *,
    grip_pct: float = OPEN_GRIPPER_PCT,
    branch_reference_q: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    pinch_axis_score_min = (
        BREAD_TRANSIT_PINCH_AXIS_SCORE_MIN
        if target.relaxed_constraints
        else BREAD_PINCH_AXIS_SCORE_MIN
    )
    approach_limit_rad = (
        BREAD_TRANSIT_APPROACH_LIMIT_RAD
        if target.relaxed_constraints
        else BREAD_APPROACH_LIMIT_RAD
    )
    return _solve_bread_reference_pose(
        arm,
        target.reference_m,
        source_pinch,
        grip_pct=grip_pct,
        start_q=start_q,
        reference="fixed_pad",
        approach_axis=target.approach_axis,
        stats=stats,
        pinch_axis_score_min=pinch_axis_score_min,
        approach_limit_rad=approach_limit_rad,
        branch_reference_q=branch_reference_q,
    )


def _solve_bread_strict_suffix_branch(
    arm: Arm,
    targets: tuple[_BreadAcquisitionTarget, ...],
    source_pinch: np.ndarray,
    anchor_q: np.ndarray,
    stats: _PlanningStats,
    *,
    grip_pct: float = OPEN_GRIPPER_PCT,
    include_relaxed_prefix: bool = False,
) -> tuple[
    tuple[_BreadAcquisitionTarget, np.ndarray, dict[str, float]],
    ...,
]:
    """Resolve the live endpoint, then reverse-continue the requested prefix."""

    first_strict = next(
        (
            index
            for index, target in enumerate(targets)
            if not target.relaxed_constraints
        ),
        None,
    )
    if first_strict is None:
        raise PlanningError("bread_strict_suffix_missing")
    strict_targets = targets[first_strict:]
    if (
        any(target.relaxed_constraints for target in strict_targets)
        or strict_targets[0].stage != "acquisition_strict_onset"
        or strict_targets[-1].stage != "grasp_entry"
    ):
        raise PlanningError(
            "invalid_bread_strict_suffix",
            {"stages": [target.stage for target in strict_targets]},
        )

    branch_targets = targets if include_relaxed_prefix else strict_targets
    if include_relaxed_prefix and (
        branch_targets[0].stage != "acquisition_high_world_down"
        or branch_targets[-1].stage != "grasp_entry"
    ):
        raise PlanningError(
            "invalid_bread_full_reverse_path",
            {"stages": [target.stage for target in branch_targets]},
        )

    branch_seed = np.asarray(anchor_q, dtype=float)
    if branch_seed.shape != (6,) or not np.all(np.isfinite(branch_seed)):
        raise ValueError("anchor_q must contain six finite joints")
    solved = []
    for target in reversed(branch_targets):
        target_q, diagnostics = _solve_bread_acquisition_target(
            arm,
            target,
            source_pinch,
            branch_seed,
            stats,
            grip_pct=grip_pct,
            branch_reference_q=branch_seed,
        )
        solved.append((target, target_q, diagnostics))
        branch_seed = target_q
    return tuple(reversed(solved))


def _require_bread_acquisition_pad_axis_along_edge(
    arm: Arm,
    start_q: np.ndarray,
    goal_q: np.ndarray,
    bread_body_name: str,
    *,
    stage: str,
) -> None:
    """Fail closed if a strict face-advance or entry edge loses alignment."""

    start = np.asarray(start_q, dtype=float)
    goal = np.asarray(goal_q, dtype=float)
    if start.shape != (6,) or goal.shape != (6,):
        raise ValueError("bread acquisition edge qpos values must contain six joints")
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(goal)):
        raise ValueError("bread acquisition edge qpos values must be finite")
    if not isinstance(bread_body_name, str) or not bread_body_name:
        raise ValueError("bread_body_name must be non-empty")
    steps = max(
        1,
        math.ceil(
            float(np.max(np.abs(goal - start))) / LIVE_EDGE_MAXIMUM_JOINT_STEP_RAD
        ),
    )
    saved = (arm.d.qpos.copy(), arm.d.qvel.copy(), arm.d.ctrl.copy())
    try:
        for alpha in np.linspace(0.0, 1.0, steps + 1):
            arm.d.qpos[arm.qadr] = (1.0 - alpha) * start + alpha * goal
            arm.d.qvel[:] = 0.0
            mujoco.mj_forward(arm.m, arm.d)
            value = pad_axis_alignment(
                np.asarray(arm.pad_axis(), dtype=float),
                bread_thickness_axis(arm, bread_body_name),
            )
            if value < MINIMUM_PAD_AXIS_ALIGNMENT:
                raise PlanningError(
                    "bread_acquisition_pad_axis_misaligned",
                    {
                        "stage": stage,
                        "alpha": float(alpha),
                        "value": value,
                        "threshold": MINIMUM_PAD_AXIS_ALIGNMENT,
                    },
                )
    finally:
        arm.d.qpos[:], arm.d.qvel[:], arm.d.ctrl[:] = saved
        mujoco.mj_forward(arm.m, arm.d)


def _require_bread_acquisition_pad_axis_edges(
    arm: Arm,
    bread_body_name: str,
    edges: Iterable[tuple[str, np.ndarray, np.ndarray]],
) -> None:
    """Require the hard pad-axis gate on every target that declares it."""

    for stage, start_q, goal_q in edges:
        _require_bread_acquisition_pad_axis_along_edge(
            arm,
            start_q,
            goal_q,
            bread_body_name,
            stage=stage,
        )


def _plan_bread_transfer(
    env: Any,
    arm: Arm,
    checker: KinematicCollisionChecker,
    step: BreadTransfer,
    step_index: int,
    start_q: np.ndarray,
    stats: _PlanningStats,
) -> PrimitivePlan:
    body_name = _bread_body_name(step.bread)
    body = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body < 0:
        raise PlanningError("bread_body_missing", {"body": body_name})
    source_joint = mujoco.mj_name2id(
        env.model,
        mujoco.mjtObj.mjOBJ_JOINT,
        BREAD_FREE_JOINT_BY_ID[step.bread],
    )
    source_qpos_address = int(env.model.jnt_qposadr[source_joint])
    source_center = np.asarray(
        env.data.qpos[source_qpos_address : source_qpos_address + 3], dtype=float
    )
    source_quaternion = np.asarray(
        env.data.qpos[source_qpos_address + 3 : source_qpos_address + 7],
        dtype=float,
    )
    source_rotation_flat = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(source_rotation_flat, source_quaternion)
    source_rotation = source_rotation_flat.reshape(3, 3)
    candidate = _bread_source_candidate(step.source)
    pregrasp_gripper_pct = _bread_source_pregrasp_gripper_pct(step.source)
    branch_anchor = _BREAD_STRICT_SUFFIX_BRANCH_ANCHOR_BY_LOCATION[step.source]
    acquisition = _bread_acquisition_geometry(
        step.source,
        source_center,
        source_rotation,
    )
    source_pinch = acquisition.pinch_axis
    source_approach = acquisition.face_approach_axis
    source_reference = acquisition.endpoint_reference_m
    face_precontact_reference = acquisition.face_precontact_reference_m
    far_standoff_reference = acquisition.far_standoff_reference_m
    high_reference = acquisition.high_reference_m
    world_down = np.array([0.0, 0.0, -1.0])

    target_center = _bread_target_body_origin(step.target, env=env)
    diagnostics: dict[str, Any] = {
        "bread": step.bread,
        "source": step.source,
        "target": step.target,
        "phase": "acquisition",
        "runtime_transport_replan_required": True,
        "grasp_reference": "fixed_pad",
        "source_candidate": {
            "evidence_candidate_id": branch_anchor.candidate_id,
            "local_x_m": candidate.local_x_m,
            "local_z_m": candidate.local_z_m,
            "approach_phi_rad": candidate.approach_phi_rad,
            "requested_face_clearance_m": (candidate.requested_face_clearance_m),
            "fixed_pad_face_sign": candidate.fixed_pad_face_sign,
        },
        "grasp_local_point_m": [
            candidate.local_x_m,
            0.0,
            candidate.local_z_m,
        ],
        "local_pinch_axis": [0.0, 1.0, 0.0],
        "acquisition_path": {
            "high_reference_m": high_reference.tolist(),
            "far_standoff_reference_m": far_standoff_reference.tolist(),
            "face_precontact_reference_m": face_precontact_reference.tolist(),
            "endpoint_reference_m": source_reference.tolist(),
            "world_down_axis": world_down.tolist(),
            "face_approach_axis": source_approach.tolist(),
            "frame_transition_step_rad": GRASP_FRAME_TRANSITION_STEP_RAD,
            "descent_cartesian_step_m": GRASP_DESCENT_CARTESIAN_STEP_M,
            "far_standoff_distance_m": GRASP_FAR_STANDOFF_DISTANCE_M,
            "face_advance_cartesian_step_m": (GRASP_FACE_ADVANCE_CARTESIAN_STEP_M),
            "entry_cartesian_step_m": GRASP_ENTRY_CARTESIAN_STEP_M,
            "pregrasp_gripper_pct": pregrasp_gripper_pct,
        },
        "insertion_cartesian_step_m": INSERTION_CARTESIAN_STEP_M,
        "ik": {},
    }
    waypoints = [JointWaypoint("primitive_start", _qtuple(start_q))]
    acquisition_targets = _bread_acquisition_targets(acquisition)
    branch_policy = _BREAD_BRANCH_POLICY_BY_LOCATION[step.source]
    first_strict = next(
        index
        for index, target in enumerate(acquisition_targets)
        if not target.relaxed_constraints
    )
    if branch_policy == "forward_continuation":
        forward_target_count = len(acquisition_targets)
        reverse_scope = "none"
    elif branch_policy == "strict_suffix_reverse":
        forward_target_count = first_strict
        reverse_scope = "strict_suffix"
    elif branch_policy == "full_path_reverse":
        forward_target_count = 0
        reverse_scope = "full_acquisition_path"
    else:
        raise PlanningError(
            "invalid_bread_branch_policy",
            {"source": step.source, "policy": branch_policy},
        )
    resolved_targets: list[
        tuple[_BreadAcquisitionTarget, np.ndarray, dict[str, float]]
    ] = []
    seed = np.asarray(start_q, dtype=float)
    for target in acquisition_targets[:forward_target_count]:
        target_q, diag = _solve_bread_acquisition_target(
            arm,
            target,
            source_pinch,
            seed,
            stats,
            grip_pct=pregrasp_gripper_pct,
        )
        resolved_targets.append((target, target_q, diag))
        seed = target_q

    reverse_branch = ()
    if reverse_scope != "none":
        reverse_branch = _solve_bread_strict_suffix_branch(
            arm,
            acquisition_targets,
            source_pinch,
            np.asarray(branch_anchor.endpoint_qpos_rad, dtype=float),
            stats,
            grip_pct=pregrasp_gripper_pct,
            include_relaxed_prefix=reverse_scope == "full_acquisition_path",
        )
        resolved_targets.extend(reverse_branch)
    resolved_endpoint_q = resolved_targets[-1][1]
    anchor_used = reverse_scope != "none"
    diagnostics["strict_suffix_branch"] = {
        "implementation": BREAD_STRICT_SUFFIX_BRANCH_IMPLEMENTATION,
        "evidence_artifact": BREAD_STRICT_SUFFIX_BRANCH_EVIDENCE,
        "evidence_candidate_id": branch_anchor.candidate_id,
        "policy_by_source": dict(_BREAD_BRANCH_POLICY_BY_LOCATION),
        "current_policy": branch_policy,
        "reverse_scope": reverse_scope,
        "anchor_role": ("ik_seed_and_rank_reference_only" if anchor_used else "unused"),
        "anchor_commanded": False,
        "live_endpoint_resolved": True,
        "continuation_direction": {
            "forward_continuation": "start_to_endpoint",
            "strict_suffix_reverse": "endpoint_to_strict_onset",
            "full_path_reverse": "endpoint_to_high",
        }[branch_policy],
        "target_specific_reverse_chain": anchor_used,
        "reverse_stage_sequence": [
            target.stage for target, _q, _diag in reverse_branch
        ],
        "anchor_endpoint_qpos_rad": (
            list(branch_anchor.endpoint_qpos_rad) if anchor_used else None
        ),
        "resolved_endpoint_qpos_rad": resolved_endpoint_q.tolist(),
        "resolved_endpoint_anchor_distance_rad": (
            float(
                np.linalg.norm(
                    resolved_endpoint_q[:5]
                    - np.asarray(branch_anchor.endpoint_qpos_rad, dtype=float)[:5]
                )
            )
            if anchor_used
            else None
        ),
    }

    pad_axis_required_edges: list[tuple[str, np.ndarray, np.ndarray]] = []
    for target_index, (target, target_q, diag) in enumerate(resolved_targets):
        diagnostics["ik"][target.stage] = diag
        if target_index == 0 and not checker.edge_is_free(
            np.asarray(start_q, dtype=float),
            target_q,
            stage=target.stage,
            active_bread_target=step.bread,
            stats=stats,
        ):
            safe_q = np.array(
                [*REST[:5], arm.grip_rad(pregrasp_gripper_pct)],
                dtype=float,
            )
            _append_checked_waypoint(
                waypoints,
                checker,
                stage="inter_primitive_safe_transit",
                qpos=safe_q,
                reference_target_m=None,
                motion_axis=None,
                allowed_pad_bodies=(),
                stats=stats,
            )
        if target.pad_axis_edge_required:
            pad_axis_required_edges.append(
                (
                    target.stage,
                    np.asarray(waypoints[-1].qpos_rad, dtype=float),
                    target_q.copy(),
                )
            )
        _append_checked_waypoint(
            waypoints,
            checker,
            stage=target.stage,
            qpos=target_q,
            reference_target_m=target.reference_m,
            motion_axis=target.motion_axis,
            allowed_pad_bodies=(),
            stats=stats,
            allowed_contact_pairs=bread_contact_allowlist(
                env.model,
                stage=target.stage,
                target=step.bread,
            ),
            active_bread_target=step.bread,
        )
    _require_bread_acquisition_pad_axis_edges(
        arm,
        body_name,
        pad_axis_required_edges,
    )
    grasp_q = resolved_endpoint_q
    diagnostics["frame_transition_steps"] = sum(
        target.stage.startswith("acquisition_frame_transition_")
        for target in acquisition_targets
    )
    diagnostics["standoff_descent_steps"] = sum(
        target.stage.startswith("acquisition_standoff_descend_")
        for target in acquisition_targets
    )
    diagnostics["face_advance_steps"] = sum(
        target.stage.startswith("acquisition_face_advance_")
        for target in acquisition_targets
    )
    diagnostics["grasp_entry_steps"] = sum(
        target.stage.startswith("grasp_entry") for target in acquisition_targets
    )
    # This is a phase marker at the final open entry pose.  The executor's
    # contact-controlled dynamic closure is the sole authority for q5; a
    # fictitious fully-closed kinematic edge would reject valid grasps before
    # the moving pad can stop at real contact.
    waypoints.append(
        JointWaypoint(
            stage="grasp_close",
            qpos_rad=_qtuple(grasp_q),
            reference_target_m=tuple(float(value) for value in source_reference),
            motion_axis=tuple(float(value) for value in source_pinch),
        )
    )

    diagnostics["source_thickness_axis"] = source_pinch.tolist()
    return PrimitivePlan(
        step_index=step_index,
        step=step,
        waypoints=tuple(waypoints),
        target_body=body_name,
        target_position_m=tuple(float(value) for value in target_center),
        motion_axis=tuple(float(value) for value in source_approach),
        diagnostics=diagnostics,
    )


def _plan_bread_transport_suffix_from_attachment(
    env: Any,
    arm: Arm,
    checker: KinematicCollisionChecker,
    step: BreadTransfer,
    step_index: int,
    start_q: np.ndarray,
    attachment: _BreadAttachment,
    source_held: _HeldPose,
    source_pinch: np.ndarray,
    measured_grip_pct: float,
    attachment_roundtrip: dict[str, float],
    stats: _PlanningStats,
    *,
    execute_rejected_placement: bool = False,
) -> PrimitivePlan:
    """Plan transport from one measured, quality-approved live grasp."""

    body_name = _bread_body_name(step.bread)
    target_center = _bread_target_body_origin(step.target, env=env)
    canonical_target_rotation = _target_bread_rotation(env, step.target)
    closed_q = np.asarray(start_q, dtype=float).copy()
    waypoints = [JointWaypoint("primitive_start", _qtuple(closed_q))]
    diagnostics: dict[str, Any] = {
        "bread": step.bread,
        "source": step.source,
        "target": step.target,
        "phase": "runtime_transport_suffix",
        "attachment_source": "live_post_acquisition",
        "measured_gripper_qpos_rad": float(closed_q[5]),
        "insertion_cartesian_step_m": INSERTION_CARTESIAN_STEP_M,
        "attachment": {
            "measured_qpos_rad": closed_q.tolist(),
            "rotation_gripper_bread": attachment.rotation_gripper_bread.tolist(),
            "bread_from_site_gripper_m": (
                attachment.bread_from_site_gripper_m.tolist()
            ),
            "fixed_pad_from_site_gripper_m": (
                attachment.fixed_pad_from_site_gripper_m.tolist()
            ),
            "roundtrip": attachment_roundtrip,
        },
        "ik": {},
    }

    clearance_held = source_held
    if step.source.endswith("_container"):
        diagnostics["source_clearance"] = {
            "policy": "direct_vertical_lift_from_live_grasp",
            "delta_m": [0.0, 0.0, 0.0],
            "skipped": True,
        }

    minimum_lift_delta_z = (
        TOASTER_SOURCE_MINIMUM_LIFT_DELTA_Z_M
        if step.source.startswith("toaster_")
        else 0.060
    )
    lift_delta_z = max(
        minimum_lift_delta_z,
        MINIMUM_CARRY_REFERENCE_Z_M
        - float(clearance_held.fixed_reference_position_m[2]),
    )
    lift_held = _held_pose_from_site_pose(
        attachment,
        site_gripper_position_m=(
            clearance_held.site_gripper_position_m + np.array([0.0, 0.0, lift_delta_z])
        ),
        site_gripper_rotation=clearance_held.site_gripper_rotation,
    )
    source_rotation = source_held.bread_rotation.copy()
    target_rotation, target_rotation_selection = (
        _select_transport_target_bread_rotation(
            attachment,
            canonical_target_rotation,
            source_rotation,
            lift_held.site_gripper_rotation,
            step.target,
        )
    )
    diagnostics["canonical_target_bread_rotation"] = target_rotation.tolist()
    target_pinch = target_rotation[:, 1]
    diagnostics["target_bread_rotation_selection"] = target_rotation_selection
    initial_target_rotation_error_deg = math.degrees(
        _rotation_distance_rad(source_rotation, target_rotation)
    )
    runtime_transport_limit_deg = (
        TOASTER_SOURCE_EXTRACTION_WORLD_POSE_LIMIT_DEG
        if step.source.startswith("toaster_")
        else HELD_WORLD_POSE_TRANSPORT_LIMIT_DEG
    )
    diagnostics["world_pose_transport"] = {
        "authority": "grasp_full_so3_then_target_long_and_thickness_axes",
        "source_bread_rotation": source_rotation.tolist(),
        "target_bread_rotation": target_rotation.tolist(),
        "initial_target_rotation_error_deg": initial_target_rotation_error_deg,
        "runtime_transport_limit_deg": runtime_transport_limit_deg,
        "placement_limit_deg": HELD_WORLD_POSE_PLACEMENT_LIMIT_DEG,
        "full_so3_constrained_during_lift_and_descent": True,
        "target_long_axis_limit_deg": GUIDED_INSERTION_LONG_AXIS_ERROR_DEG,
        "target_thickness_axis_limit_deg": HELD_PLACEMENT_THICKNESS_AXIS_LIMIT_DEG,
        "target_top_axis_limit_deg": HELD_PLACEMENT_TOP_AXIS_LIMIT_DEG,
        "phase_contract": (
            "preserve_grasp_rotation_through_lift_then_direct_joint_target_alignment"
        ),
        "carry_stage_target_rotations": {},
    }
    if step.source.endswith("_container"):
        lift_steps = max(
            1,
            math.ceil(lift_delta_z / INSERTION_CARTESIAN_STEP_M),
        )
        lift_q = closed_q
        for lift_index in range(1, lift_steps + 1):
            held = _interpolate_held_pose(
                attachment,
                clearance_held,
                lift_held,
                lift_index / lift_steps,
            )
            stage = f"lift_{lift_index}"
            lift_q, diag = _solve_held_reference_pose(
                arm,
                held.bread_position_m,
                held.site_gripper_rotation,
                attachment=attachment,
                grip_pct=measured_grip_pct,
                start_q=lift_q,
                stats=stats,
                branch_reference_q=lift_q,
                center_limit_m=CONTAINER_SOURCE_LIFT_CENTER_LIMIT_M,
                rotation_limit_deg=HELD_WORLD_POSE_TRANSPORT_LIMIT_DEG,
            )
            diagnostics["ik"][stage] = diag
            _append_held_waypoint_for_live_tgb_validation(
                waypoints,
                stage=stage,
                qpos=lift_q,
                reference_target_m=held.fixed_reference_position_m,
                motion_axis=np.array([0.0, 0.0, 1.0]),
            )
    else:
        lift_steps = 1
        lift_q, diag = _solve_held_reference_pose(
            arm,
            lift_held.bread_position_m,
            lift_held.site_gripper_rotation,
            attachment=attachment,
            grip_pct=measured_grip_pct,
            start_q=closed_q,
            stats=stats,
            branch_reference_q=closed_q,
            center_limit_m=CONTAINER_SOURCE_LIFT_CENTER_LIMIT_M,
            rotation_limit_deg=HELD_WORLD_POSE_TRANSPORT_LIMIT_DEG,
        )
        diagnostics["ik"]["lift"] = diag
        _append_held_waypoint_for_live_tgb_validation(
            waypoints,
            stage="lift",
            qpos=lift_q,
            reference_target_m=lift_held.fixed_reference_position_m,
            motion_axis=np.array([0.0, 0.0, 1.0]),
        )
    diagnostics["world_pose_transport"]["source_alignment_steps"] = 0
    diagnostics["lift_contact_policy"] = {
        "collision_authority": "live_tgb_propagated_edge",
        "generic_static_bread_edge_check": False,
        "allowed_environment_geoms": list(
            _bread_transport_environment_geoms(step, "lift")
        ),
        "maximum_allowed_penetration_m": (MAXIMUM_ATTACHED_ENVIRONMENT_PENETRATION_M),
        "cartesian_steps": lift_steps,
    }

    if step.source.startswith("toaster_"):
        side = step.source.removeprefix("toaster_").removesuffix("_slot")
        outward_sign = -1.0 if side == "left" else 1.0
        departure_delta = (
            outward_sign
            * TOASTER_SOURCE_LATERAL_DEPARTURE_M
            * source_rotation[:, 0]
        )
        departure_held = _held_pose_from_site_pose(
            attachment,
            site_gripper_position_m=(
                lift_held.site_gripper_position_m + departure_delta
            ),
            site_gripper_rotation=lift_held.site_gripper_rotation,
        )
        departure_q, diag = _solve_held_reference_pose(
            arm,
            departure_held.bread_position_m,
            departure_held.site_gripper_rotation,
            attachment=attachment,
            grip_pct=measured_grip_pct,
            start_q=lift_q,
            stats=stats,
            branch_reference_q=lift_q,
            center_limit_m=CONTAINER_SOURCE_LIFT_CENTER_LIMIT_M,
            rotation_limit_deg=HELD_WORLD_POSE_TRANSPORT_LIMIT_DEG,
        )
        diagnostics["ik"]["source_departure"] = diag
        _append_held_waypoint_for_live_tgb_validation(
            waypoints,
            stage="source_departure",
            qpos=departure_q,
            reference_target_m=departure_held.fixed_reference_position_m,
            motion_axis=departure_delta,
        )
        diagnostics["source_departure"] = {
            "policy": "slot_outward_before_transport_rotation",
            "side": side,
            "distance_m": TOASTER_SOURCE_LATERAL_DEPARTURE_M,
            "delta_m": departure_delta.tolist(),
        }
        lift_q = departure_q
        lift_held = departure_held

    target_held = _held_pose_for_bread_target(
        attachment,
        bread_position_m=target_center,
        bread_rotation=target_rotation,
    )
    carry_clearance_m = max(
        INSERTION_CLEARANCE_M + 0.040,
        MINIMUM_CARRY_REFERENCE_Z_M - float(target_held.fixed_reference_position_m[2]),
    )
    carry_goal_held = _held_pose_for_bread_target(
        attachment,
        bread_position_m=(target_center + np.array([0.0, 0.0, carry_clearance_m])),
        bread_rotation=target_rotation,
    )
    diagnostics["target_bread_rotation"] = target_rotation.tolist()
    diagnostics["target_held_pose"] = {
        "bread_position_m": target_held.bread_position_m.tolist(),
        "fixed_reference_position_m": (target_held.fixed_reference_position_m.tolist()),
        "pinch_axis": target_held.pinch_axis.tolist(),
        "approach_axis": target_held.approach_axis.tolist(),
    }
    container_target = step.target.endswith("_container")
    layout_strategy = strategy_for_scene(env.scene)
    diagnostics["strategy_family"] = (
        "slot_to_container" if container_target else "container_to_slot"
    )
    cartesian_escape_transport = bool(
        container_target
        and layout_strategy.slot_to_container.transport
        == "cartesian_escape_then_direct_joint"
    )
    diagnostics["world_pose_transport"]["cartesian_escape_transport"] = (
        cartesian_escape_transport
    )
    if cartesian_escape_transport:
        carry_distance_m = float(
            np.linalg.norm(
                carry_goal_held.site_gripper_position_m
                - lift_held.site_gripper_position_m
            )
        )
        escape_distance_m = min(
            carry_distance_m,
            CARRY_CARTESIAN_ESCAPE_DISTANCE_M,
        )
        escape_alpha = escape_distance_m / carry_distance_m
        escape_segments = max(
            1,
            math.ceil(escape_distance_m / CARRY_CARTESIAN_STEP_M),
        )
        seed = lift_q
        previous_pose = lift_held
        for index in range(1, escape_segments + 1):
            held = _interpolate_held_pose(
                attachment,
                lift_held,
                carry_goal_held,
                escape_alpha * index / escape_segments,
            )
            stage = f"carry_{index}"
            seed, diag = _solve_held_reference_pose(
                arm,
                held.bread_position_m,
                held.site_gripper_rotation,
                attachment=attachment,
                grip_pct=measured_grip_pct,
                start_q=seed,
                stats=stats,
                branch_reference_q=seed,
                center_limit_m=HELD_WORLD_POSE_TRANSPORT_CENTER_LIMIT_M,
                rotation_limit_deg=HELD_WORLD_POSE_TRANSPORT_LIMIT_DEG,
            )
            diagnostics["ik"][stage] = diag
            diagnostics["world_pose_transport"]["carry_stage_target_rotations"][
                stage
            ] = held.bread_rotation.tolist()
            _append_held_waypoint_for_live_tgb_validation(
                waypoints,
                stage=stage,
                qpos=seed,
                reference_target_m=held.fixed_reference_position_m,
                motion_axis=(
                    held.fixed_reference_position_m
                    - previous_pose.fixed_reference_position_m
                ),
            )
            previous_pose = held
        escape_q = seed
        escape_held = previous_pose
        remaining_distance_m = carry_distance_m - escape_distance_m
        continuation_segments = max(
            1,
            math.ceil(remaining_distance_m / CARRY_CARTESIAN_STEP_M),
        )
        solver_seed = escape_q
        for index in range(1, continuation_segments + 1):
            held = _interpolate_held_pose(
                attachment,
                lift_held,
                carry_goal_held,
                escape_alpha
                + (1.0 - escape_alpha) * index / continuation_segments,
            )
            try:
                solver_seed, diag = _solve_held_reference_pose(
                    arm,
                    held.bread_position_m,
                    held.site_gripper_rotation,
                    attachment=attachment,
                    grip_pct=measured_grip_pct,
                    start_q=solver_seed,
                    stats=stats,
                    branch_reference_q=solver_seed,
                    center_limit_m=HELD_WORLD_POSE_TRANSPORT_CENTER_LIMIT_M,
                    rotation_limit_deg=CONTAINER_CARRY_SOLVER_ROTATION_LIMIT_DEG,
                )
            except PlanningError as error:
                raise PlanningError(
                    error.reason,
                    {
                        "stage": "container_endpoint_continuation",
                        "continuation_index": index,
                        **error.details,
                    },
                ) from error
        carry_goal_q = solver_seed
        diagnostics["ik"]["placement_alignment_1"] = diag
        joint_delta = carry_goal_q - escape_q
        direct_segments = max(
            1,
            math.ceil(float(np.max(np.abs(joint_delta[:5]))) / CARRY_AXIS_STEP_RAD),
        )
        previous_pose = escape_held
        for index in range(1, direct_segments + 1):
            qpos = escape_q + (index / direct_segments) * joint_delta
            held = _held_pose_at_q(arm, attachment, qpos)
            stage = (
                "placement_alignment_1"
                if index == direct_segments
                else f"carry_{escape_segments + index}"
            )
            if stage.startswith("carry_"):
                diagnostics["world_pose_transport"]["carry_stage_target_rotations"][
                    stage
                ] = held.bread_rotation.tolist()
            _append_held_waypoint_for_live_tgb_validation(
                waypoints,
                stage=stage,
                qpos=qpos,
                reference_target_m=held.fixed_reference_position_m,
                motion_axis=(
                    held.fixed_reference_position_m
                    - previous_pose.fixed_reference_position_m
                ),
            )
            previous_pose = held
        seed = carry_goal_q
        diagnostics["world_pose_transport"].update(
            {
                "transport_policy": "cartesian_escape_then_direct_joint",
                "direct_joint_transport": True,
                "carry_cartesian_escape_segments": escape_segments,
                "carry_cartesian_escape_distance_m": escape_distance_m,
                "solver_only_cartesian_continuation_segments": (
                    continuation_segments
                ),
                "container_endpoint_solver_rotation_limit_deg": (
                    CONTAINER_CARRY_SOLVER_ROTATION_LIMIT_DEG
                ),
                "maximum_cartesian_step_m": CARRY_CARTESIAN_STEP_M,
                "carry_joint_segments": direct_segments,
                "maximum_joint_step_rad": CARRY_AXIS_STEP_RAD,
                "intermediate_pose_constrained": "cartesian_escape_only",
                "direct_joint_target_clearance_m": carry_clearance_m,
                "placement_alignment_steps": 1,
            }
        )
    else:
        try:
            carry_goal_q, diag = _solve_held_long_axis_pose(
                arm,
                carry_goal_held.bread_position_m,
                target_rotation[:, 0],
                attachment=attachment,
                grip_pct=measured_grip_pct,
                start_q=lift_q,
                stats=stats,
                center_limit_m=GUIDED_INSERTION_CENTER_ERROR_M,
                long_axis_limit_deg=GUIDED_INSERTION_LONG_AXIS_ERROR_DEG,
                target_top_axis=target_rotation[:, 2],
                top_axis_limit_deg=HELD_PLACEMENT_TOP_AXIS_LIMIT_DEG,
                target_thickness_axis=target_rotation[:, 1],
                thickness_axis_limit_deg=HELD_PLACEMENT_THICKNESS_AXIS_LIMIT_DEG,
                require_thickness_axis=not execute_rejected_placement,
                maximum_joint_distance_rad=None,
            )
        except PlanningError as error:
            raise PlanningError(
                error.reason,
                {"stage": "placement_alignment_1", **error.details},
            ) from error
        diagnostics["ik"]["placement_alignment_1"] = diag
        carry_goal_q, direct_roll_diag = _select_direct_wrist_roll_placement_q(
            arm,
            attachment,
            carry_goal_q,
            carry_goal_held.bread_position_m,
            target_rotation,
            require_thickness_axis=not execute_rejected_placement,
        )
        diagnostics["ik"]["placement_alignment_1_direct_wrist_roll"] = (
            direct_roll_diag
        )
        joint_delta = carry_goal_q - lift_q
        segments = max(
            1,
            math.ceil(float(np.max(np.abs(joint_delta[:5]))) / CARRY_AXIS_STEP_RAD),
        )
        previous_pose = lift_held
        for index in range(1, segments + 1):
            alpha = index / segments
            qpos = lift_q + alpha * joint_delta
            held = _held_pose_at_q(arm, attachment, qpos)
            stage = (
                "placement_alignment_1" if index == segments else f"carry_{index}"
            )
            if stage.startswith("carry_"):
                diagnostics["world_pose_transport"]["carry_stage_target_rotations"][
                    stage
                ] = held.bread_rotation.tolist()
            _append_held_waypoint_for_live_tgb_validation(
                waypoints,
                stage=stage,
                qpos=qpos,
                reference_target_m=held.fixed_reference_position_m,
                motion_axis=(
                    held.fixed_reference_position_m
                    - previous_pose.fixed_reference_position_m
                ),
            )
            previous_pose = held
        seed = carry_goal_q
        diagnostics["world_pose_transport"].update(
            {
                "transport_policy": "direct_joint_to_reachable_placement",
                "direct_joint_transport": True,
                "carry_joint_segments": segments,
                "maximum_joint_step_rad": CARRY_AXIS_STEP_RAD,
                "intermediate_pose_constrained": False,
                "direct_joint_target_clearance_m": carry_clearance_m,
                "placement_alignment_steps": 1,
            }
        )

    toaster_slot_target = step.target.startswith("toaster_") and step.target.endswith(
        "_slot"
    )
    if toaster_slot_target:
        release_strategy = layout_strategy.container_to_slot
        predicted_place = _held_pose_at_q(arm, attachment, carry_goal_q)
        leading = _select_opposite_edge_right_endpoint(
            predicted_place,
            target_rotation,
            target_center,
        )
        local_lead = np.asarray(leading["selected"]["local_xyz_m"], dtype=float)
        right_axis = _unit(target_rotation[:, 0], "slot_long_axis")
        release_xy = (
            np.asarray(target_center[:2], dtype=float)
            + release_strategy.leading_point_right_offset_m * right_axis[:2]
        )
        hover_point = np.array(
            [
                float(release_xy[0]),
                float(release_xy[1]),
                float(target_center[2] + INSERTION_CLEARANCE_M),
            ],
            dtype=float,
        )
        inside_point = np.array(
            [
                float(release_xy[0]),
                float(release_xy[1]),
                float(
                    target_center[2] + release_strategy.leading_point_up_offset_m
                ),
            ],
            dtype=float,
        )
        leading["release_right_offset_m"] = (
            release_strategy.leading_point_right_offset_m
        )
        leading["release_up_offset_m"] = release_strategy.leading_point_up_offset_m
        hover_center = _bread_center_for_local_point_target(
            predicted_place,
            local_lead,
            hover_point,
        )
        seed, lead_diag = _solve_held_long_axis_pose(
            arm,
            hover_center,
            target_rotation[:, 0],
            attachment=attachment,
            grip_pct=measured_grip_pct,
            start_q=seed,
            stats=stats,
            branch_reference_q=seed,
            center_limit_m=GUIDED_INSERTION_CENTER_ERROR_M,
            long_axis_limit_deg=GUIDED_INSERTION_LONG_AXIS_ERROR_DEG,
            target_top_axis=target_rotation[:, 2],
            top_axis_limit_deg=HELD_PLACEMENT_TOP_AXIS_LIMIT_DEG,
            target_thickness_axis=target_rotation[:, 1],
            thickness_axis_limit_deg=HELD_PLACEMENT_THICKNESS_AXIS_LIMIT_DEG,
            require_thickness_axis=False,
            maximum_joint_distance_rad=(
                GUIDED_INSERTION_ALIGNMENT_MAXIMUM_JOINT_DISTANCE_RAD
            ),
        )
        diagnostics["ik"]["leading_point_align"] = lead_diag
        lead_held = _held_pose_at_q(arm, attachment, seed)
        realized_hover = _bread_local_point_world(lead_held, local_lead)
        leading["hover_point_m"] = hover_point.tolist()
        leading["inside_point_m"] = inside_point.tolist()
        leading["hover_bread_center_m"] = hover_center.tolist()
        leading["realized_hover_point_m"] = realized_hover.tolist()
        leading["realized_hover_error_m"] = float(
            np.linalg.norm(realized_hover - hover_point)
        )
        _append_held_waypoint_for_live_tgb_validation(
            waypoints,
            stage="leading_point_align",
            qpos=seed,
            reference_target_m=lead_held.fixed_reference_position_m,
            motion_axis=hover_center - predicted_place.bread_position_m,
        )
        insert_steps = max(
            1,
            math.ceil(
                float(hover_point[2] - inside_point[2]) / GUIDED_INSERTION_TARGET_STEP_M
            ),
        )
        for insert_index in range(1, insert_steps + 1):
            alpha = insert_index / insert_steps
            point = (1.0 - alpha) * hover_point + alpha * inside_point
            center = _bread_center_for_local_point_target(
                predicted_place,
                local_lead,
                point,
            )
            seed, insert_diag = _solve_held_long_axis_pose(
                arm,
                center,
                target_rotation[:, 0],
                attachment=attachment,
                grip_pct=measured_grip_pct,
                start_q=seed,
                stats=stats,
                branch_reference_q=seed,
                center_limit_m=GUIDED_INSERTION_CENTER_ERROR_M,
                long_axis_limit_deg=GUIDED_INSERTION_LONG_AXIS_ERROR_DEG,
                target_top_axis=target_rotation[:, 2],
                top_axis_limit_deg=HELD_PLACEMENT_TOP_AXIS_LIMIT_DEG,
                target_thickness_axis=target_rotation[:, 1],
                thickness_axis_limit_deg=HELD_PLACEMENT_THICKNESS_AXIS_LIMIT_DEG,
                require_thickness_axis=False,
            )
            stage = f"leading_point_insert_{insert_index}"
            diagnostics["ik"][stage] = insert_diag
            held = _held_pose_at_q(arm, attachment, seed)
            realized = _bread_local_point_world(held, local_lead)
            insert_diag["realized_leading_point_m"] = realized.tolist()
            insert_diag["leading_point_error_m"] = float(
                np.linalg.norm(realized - point)
            )
            _append_held_waypoint_for_live_tgb_validation(
                waypoints,
                stage=stage,
                qpos=seed,
                reference_target_m=held.fixed_reference_position_m,
                motion_axis=np.array([0.0, 0.0, -1.0]),
            )
        last_lead = _held_pose_at_q(arm, attachment, seed)
        leading["realized_inside_point_m"] = _bread_local_point_world(
            last_lead, local_lead
        ).tolist()
        leading["insert_steps"] = insert_steps
        diagnostics["leading_endpoint"] = leading

    high_carry_gravity_drop = bool(
        step.source.startswith("toaster_")
        and step.target.endswith("_container")
        and layout_strategy.slot_to_container.release_for(step.target)
        == "gravity_drop"
    )
    insertion_hover_held = (
        carry_goal_held
        if high_carry_gravity_drop
        else _held_pose_for_bread_target(
            attachment,
            bread_position_m=(
                target_center + np.array([0.0, 0.0, INSERTION_CLEARANCE_M])
            ),
            bread_rotation=target_rotation,
        )
    )
    diagnostics["guided_insertion"] = {
        "maximum_intermediate_pose_error_deg": (HELD_WORLD_POSE_PLACEMENT_LIMIT_DEG),
        "final_released_pose_error_deg": HELD_WORLD_POSE_PLACEMENT_LIMIT_DEG,
        "purpose": "allow_calibrated_slot_and_container_mechanical_guidance",
    }
    container_target = step.target.endswith("_container")
    clearance_alignment_steps = 0
    hover_descent_steps = (
        0
        if toaster_slot_target or high_carry_gravity_drop
        else max(
            1,
            math.ceil(
                float(
                    np.linalg.norm(
                        carry_goal_held.bread_position_m
                        - insertion_hover_held.bread_position_m
                    )
                )
                / INSERTION_CARTESIAN_STEP_M
            ),
        )
    )
    for descent_index in range(1, hover_descent_steps + 1):
        held = _interpolate_held_pose(
            attachment,
            carry_goal_held,
            insertion_hover_held,
            descent_index / hover_descent_steps,
        )
        seed, diag = _solve_held_long_axis_pose(
            arm,
            held.bread_position_m,
            target_rotation[:, 0],
            attachment=attachment,
            grip_pct=measured_grip_pct,
            start_q=seed,
            stats=stats,
            branch_reference_q=seed,
            center_limit_m=GUIDED_INSERTION_CENTER_ERROR_M,
            long_axis_limit_deg=GUIDED_INSERTION_LONG_AXIS_ERROR_DEG,
            target_top_axis=target_rotation[:, 2],
            top_axis_limit_deg=HELD_PLACEMENT_TOP_AXIS_LIMIT_DEG,
            target_thickness_axis=target_rotation[:, 1],
            thickness_axis_limit_deg=HELD_PLACEMENT_THICKNESS_AXIS_LIMIT_DEG,
            require_thickness_axis=not execute_rejected_placement,
            maximum_joint_distance_rad=(
                GUIDED_INSERTION_ALIGNMENT_MAXIMUM_JOINT_DISTANCE_RAD
            ),
        )
        stage = f"insertion_approach_{descent_index}"
        diagnostics["ik"][stage] = diag
        _append_held_waypoint_for_live_tgb_validation(
            waypoints,
            stage=stage,
            qpos=seed,
            reference_target_m=held.fixed_reference_position_m,
            motion_axis=np.array([0.0, 0.0, -1.0]),
        )
    prealignment_q = seed
    hover_q = seed
    alignment_steps = 0
    previous_alignment_pose = _held_pose_at_q(arm, attachment, prealignment_q)
    for alignment_index in range(1, alignment_steps + 1):
        alpha = alignment_index / alignment_steps
        alignment_q = prealignment_q + alpha * (hover_q - prealignment_q)
        alignment_pose = _held_pose_at_q(arm, attachment, alignment_q)
        _append_held_waypoint_for_live_tgb_validation(
            waypoints,
            stage=(
                f"insertion_alignment_{clearance_alignment_steps + alignment_index}"
            ),
            qpos=alignment_q,
            reference_target_m=alignment_pose.fixed_reference_position_m,
            motion_axis=(
                alignment_pose.fixed_reference_position_m
                - previous_alignment_pose.fixed_reference_position_m
            ),
        )
        previous_alignment_pose = alignment_pose
    diagnostics["insertion_alignment"] = {
        "timing": (
            "clearance_and_immediately_before_insertion_hover"
            if container_target
            else "immediately_before_insertion_hover"
        ),
        "joint_space_interpolation": True,
        "clearance_steps": clearance_alignment_steps,
        "hover_steps": alignment_steps,
        "steps": clearance_alignment_steps + alignment_steps,
        "maximum_joint_step_rad": CARRY_AXIS_STEP_RAD,
        "maximum_total_joint_distance_rad": (
            GUIDED_INSERTION_ALIGNMENT_MAXIMUM_JOINT_DISTANCE_RAD
        ),
    }
    predicted_hover = _held_pose_at_q(arm, attachment, hover_q)
    diagnostics["ik"]["insertion_hover"] = diag
    if not toaster_slot_target and not high_carry_gravity_drop:
        _append_held_waypoint_for_live_tgb_validation(
            waypoints,
            stage="insertion_hover",
            qpos=hover_q,
            reference_target_m=insertion_hover_held.fixed_reference_position_m,
            motion_axis=np.array([0.0, 0.0, -1.0]),
        )

    gravity_drop_from_hover = bool(
        (not container_target and not toaster_slot_target)
        or high_carry_gravity_drop
    )
    guided_insertion_distance_m = (
        0.0
        if gravity_drop_from_hover
        else INSERTION_CLEARANCE_M - GUIDED_INSERTION_RELEASE_CLEARANCE_M
    )
    insertion_steps = (
        0
        if gravity_drop_from_hover or toaster_slot_target
        else max(
            1,
            math.ceil(guided_insertion_distance_m / GUIDED_INSERTION_TARGET_STEP_M),
        )
    )
    seed = hover_q
    insertion_path_q = [hover_q.copy()]
    previous_predicted_position = predicted_hover.bread_position_m
    release_reference_position = insertion_hover_held.fixed_reference_position_m
    contact_boundary: dict[str, Any] | None = None
    for index in range(1, insertion_steps + 1):
        alpha = index / insertion_steps
        held = _held_pose_for_bread_target(
            attachment,
            bread_position_m=(
                target_center
                + np.array(
                    [
                        0.0,
                        0.0,
                        INSERTION_CLEARANCE_M - alpha * guided_insertion_distance_m,
                    ]
                )
            ),
            bread_rotation=target_rotation,
        )
        qpos, diag = _solve_held_long_axis_pose(
            arm,
            held.bread_position_m,
            target_rotation[:, 0],
            attachment=attachment,
            grip_pct=measured_grip_pct,
            start_q=seed,
            stats=stats,
            branch_reference_q=seed,
            center_limit_m=GUIDED_INSERTION_CENTER_ERROR_M,
            long_axis_limit_deg=GUIDED_INSERTION_LONG_AXIS_ERROR_DEG,
            target_top_axis=target_rotation[:, 2],
            top_axis_limit_deg=HELD_PLACEMENT_TOP_AXIS_LIMIT_DEG,
            target_thickness_axis=target_rotation[:, 1],
            thickness_axis_limit_deg=HELD_PLACEMENT_THICKNESS_AXIS_LIMIT_DEG,
            require_thickness_axis=not execute_rejected_placement,
        )
        predicted = _held_pose_at_q(arm, attachment, qpos)
        diag["predicted_bread_translation"] = _require_insertion_translation(
            previous_predicted_position,
            predicted.bread_position_m,
            held.bread_position_m,
            stage=f"insertion_{index}",
            max_target_error_m=GUIDED_INSERTION_CENTER_ERROR_M,
        )
        edge_contacts = unexpected_robot_contacts_along_edge(
            env.model,
            env.data,
            arm.qadr,
            seed,
            qpos,
            stage=f"bread_insertion_{index}",
            target=step.bread,
            active_bread_target=step.bread,
            attached_body_name=body_name,
            attached_allowed_environment_geom_names=(
                _bread_transport_environment_geoms(step, f"insertion_{index}")
            ),
        )
        if edge_contacts:
            guidance_geoms = set(
                _bread_transport_environment_geoms(step, f"insertion_{index}")
            )
            contact_boundary_rows = [
                row
                for row in edge_contacts
                if row.get("contact_kind")
                == "attached_body_allowed_environment_excessive_penetration"
                and row.get("other_geom") in guidance_geoms
            ]
            if len(contact_boundary_rows) != len(edge_contacts):
                raise PlanningError(
                    "live_held_edge_collision",
                    {"stage": f"insertion_{index}", "contacts": list(edge_contacts)},
                )
            contact_boundary = {
                "first_blocked_stage": f"insertion_{index}",
                "contacts": contact_boundary_rows,
                "behavior": "release_from_previous_hard_collision_free_waypoint",
            }
            break
        diagnostics["ik"][f"insertion_{index}"] = diag
        _append_held_waypoint_for_live_tgb_validation(
            waypoints,
            stage=f"insertion_{index}",
            qpos=qpos,
            reference_target_m=held.fixed_reference_position_m,
            motion_axis=np.array([0.0, 0.0, -1.0]),
        )
        seed = qpos
        insertion_path_q.append(qpos.copy())
        previous_predicted_position = predicted.bread_position_m
        release_reference_position = held.fixed_reference_position_m

    gravity_retreat_q: list[np.ndarray] = []
    guided_retreat_q: list[np.ndarray] = []
    if gravity_drop_from_hover:
        reference_ids = _jaw_reference_ids(arm.m)
        if high_carry_gravity_drop:
            release_q = hover_q.copy()
            release_q[5] = arm.grip_rad(OPEN_GRIPPER_PCT)
            opening_compensation = "fixed_arm_pose_high_carry_drop"
        else:
            saved = (arm.d.qpos.copy(), arm.d.qvel.copy(), arm.d.ctrl.copy())
            try:
                arm.d.qpos[arm.qadr] = hover_q
                arm.d.qvel[:] = 0.0
                mujoco.mj_forward(arm.m, arm.d)
                release_midpoint_target = _reference_position(
                    arm,
                    reference_ids,
                    "jaw_midpoint",
                ).copy()
            finally:
                arm.d.qpos[:], arm.d.qvel[:], arm.d.ctrl[:] = saved
                mujoco.mj_forward(arm.m, arm.d)
            release_q, release_diag = _solve_bread_reference_pose(
                arm,
                release_midpoint_target,
                target_pinch,
                grip_pct=OPEN_GRIPPER_PCT,
                start_q=hover_q,
                reference="jaw_midpoint",
                approach_axis=predicted_hover.approach_axis,
                stats=stats,
                branch_reference_q=hover_q,
                pinch_axis_score_min=BREAD_TRANSIT_PINCH_AXIS_SCORE_MIN,
                approach_limit_rad=BREAD_TRANSIT_APPROACH_LIMIT_RAD,
            )
            if (
                release_diag["reference_residual_m"]
                > GRAVITY_RELEASE_JAW_MIDPOINT_ERROR_M
            ):
                raise PlanningError(
                    "gravity_release_midpoint_pose_failed",
                    {
                        "reference_residual_m": release_diag["reference_residual_m"],
                        "limit_m": GRAVITY_RELEASE_JAW_MIDPOINT_ERROR_M,
                    },
                )
            diagnostics["ik"]["gravity_release_centered_open"] = release_diag
            opening_compensation = "preserve_live_closed_jaw_midpoint"
        saved = (arm.d.qpos.copy(), arm.d.qvel.copy(), arm.d.ctrl.copy())
        try:
            arm.d.qpos[arm.qadr] = release_q
            arm.d.qvel[:] = 0.0
            mujoco.mj_forward(arm.m, arm.d)
            release_midpoint_target = _reference_position(
                arm,
                reference_ids,
                "jaw_midpoint",
            ).copy()
        finally:
            arm.d.qpos[:], arm.d.qvel[:], arm.d.ctrl[:] = saved
            mujoco.mj_forward(arm.m, arm.d)
        retreat_seed = release_q
        for retreat_index in range(1, 6):
            retreat_target = release_midpoint_target + np.array(
                [0.0, 0.0, retreat_index * INSERTION_CARTESIAN_STEP_M]
            )
            retreat_seed, retreat_diag = _solve_bread_reference_pose(
                arm,
                retreat_target,
                target_pinch,
                grip_pct=OPEN_GRIPPER_PCT,
                start_q=retreat_seed,
                reference="jaw_midpoint",
                approach_axis=predicted_hover.approach_axis,
                stats=stats,
                branch_reference_q=retreat_seed,
                pinch_axis_score_min=BREAD_TRANSIT_PINCH_AXIS_SCORE_MIN,
                approach_limit_rad=BREAD_TRANSIT_APPROACH_LIMIT_RAD,
            )
            if (
                retreat_diag["reference_residual_m"]
                > GRAVITY_RELEASE_JAW_MIDPOINT_ERROR_M
            ):
                raise PlanningError(
                    "gravity_release_retreat_pose_failed",
                    {
                        "stage": f"retreat_{retreat_index}",
                        "reference_residual_m": retreat_diag["reference_residual_m"],
                        "limit_m": GRAVITY_RELEASE_JAW_MIDPOINT_ERROR_M,
                    },
                )
            diagnostics["ik"][f"retreat_{retreat_index}"] = retreat_diag
            gravity_retreat_q.append(retreat_seed.copy())
        diagnostics["gravity_release"] = {
            "opening_compensation": opening_compensation,
            "release_midpoint_target_m": release_midpoint_target.tolist(),
            "retreat_step_m": INSERTION_CARTESIAN_STEP_M,
            "retreat_steps": len(gravity_retreat_q),
        }
    else:
        release_q = seed.copy()
        release_q[5] = arm.grip_rad(OPEN_GRIPPER_PCT)
        if container_target:
            release_held = _held_pose_at_q(arm, attachment, seed)
            fixed_pad_side = float(
                np.dot(
                    release_held.fixed_reference_position_m
                    - release_held.bread_position_m,
                    target_pinch,
                )
            )
            if abs(fixed_pad_side) <= 1e-9:
                raise PlanningError("guided_release_fixed_pad_side_undefined")
            detach_axis = math.copysign(1.0, fixed_pad_side) * target_pinch
            detach_target = (
                release_held.fixed_reference_position_m
                + GUIDED_RELEASE_FIXED_PAD_DETACH_M * detach_axis
            )
            retreat_seed, detach_diag = _solve_bread_reference_pose(
                arm,
                detach_target,
                target_pinch,
                grip_pct=OPEN_GRIPPER_PCT,
                start_q=release_q,
                reference="fixed_pad",
                approach_axis=release_held.approach_axis,
                stats=stats,
                branch_reference_q=release_q,
                pinch_axis_score_min=BREAD_TRANSIT_PINCH_AXIS_SCORE_MIN,
                approach_limit_rad=BREAD_TRANSIT_APPROACH_LIMIT_RAD,
            )
            diagnostics["ik"]["guided_release_fixed_pad_detach"] = detach_diag
            guided_retreat_q.append(retreat_seed.copy())
            vertical_retreat_steps = max(
                1,
                math.ceil(guided_insertion_distance_m / INSERTION_CARTESIAN_STEP_M),
            )
            for retreat_index in range(1, vertical_retreat_steps + 1):
                retreat_target = detach_target + np.array(
                    [0.0, 0.0, retreat_index * INSERTION_CARTESIAN_STEP_M]
                )
                retreat_seed, retreat_diag = _solve_bread_reference_pose(
                    arm,
                    retreat_target,
                    target_pinch,
                    grip_pct=OPEN_GRIPPER_PCT,
                    start_q=retreat_seed,
                    reference="fixed_pad",
                    approach_axis=release_held.approach_axis,
                    stats=stats,
                    branch_reference_q=retreat_seed,
                    pinch_axis_score_min=BREAD_TRANSIT_PINCH_AXIS_SCORE_MIN,
                    approach_limit_rad=BREAD_TRANSIT_APPROACH_LIMIT_RAD,
                )
                diagnostics["ik"][f"guided_retreat_{retreat_index}"] = retreat_diag
                guided_retreat_q.append(retreat_seed.copy())
            diagnostics["guided_release_retreat"] = {
                "fixed_pad_detach_m": GUIDED_RELEASE_FIXED_PAD_DETACH_M,
                "fixed_pad_detach_axis": detach_axis.tolist(),
                "vertical_step_m": INSERTION_CARTESIAN_STEP_M,
                "vertical_steps": vertical_retreat_steps,
            }
    _append_held_waypoint_for_live_tgb_validation(
        waypoints,
        stage="release",
        qpos=release_q,
        reference_target_m=release_reference_position,
        motion_axis=np.array([0.0, 0.0, -1.0]),
    )
    retreat_path_q = insertion_path_q[:-1]
    if gravity_drop_from_hover:
        retreat_path_q = gravity_retreat_q
    elif guided_retreat_q:
        retreat_path_q = guided_retreat_q
    for retreat_index, path_q in enumerate(
        retreat_path_q if gravity_drop_from_hover else reversed(retreat_path_q),
        start=1,
    ):
        retreat_q = path_q.copy()
        retreat_q[5] = arm.grip_rad(OPEN_GRIPPER_PCT)
        waypoints.append(
            JointWaypoint(
                stage=f"retreat_{retreat_index}",
                qpos_rad=_qtuple(retreat_q),
                reference_target_m=None,
                motion_axis=(0.0, 0.0, 1.0),
            )
        )
    diagnostics["retreat_collision_authority"] = (
        "reverse_guided_path_post_release_actual_state_live_edge_preflight"
    )
    diagnostics["insertion_steps"] = insertion_steps
    diagnostics["toaster_release_policy"] = (
        "gravity_drop_from_aligned_hover"
        if gravity_drop_from_hover
        else "guided_cartesian_insertion"
    )
    diagnostics["high_carry_gravity_drop"] = high_carry_gravity_drop
    diagnostics["guided_contact_boundary"] = contact_boundary
    diagnostics["guided_insertion_release_clearance_m"] = (
        GUIDED_INSERTION_RELEASE_CLEARANCE_M
    )
    diagnostics["source_thickness_axis"] = source_pinch.tolist()
    diagnostics["transport_pinch_axis_score_min"] = BREAD_TRANSPORT_PINCH_AXIS_SCORE_MIN
    diagnostics["lift_pinch_axis_score_min"] = BREAD_LIFT_PINCH_AXIS_SCORE_MIN
    diagnostics["target_thickness_axis"] = target_pinch.tolist()
    placement_face_infeasible = bool(
        not gravity_drop_from_hover
        and any(
            isinstance(item, dict) and item.get("thickness_axis_feasible") is False
            for item in diagnostics.get("ik", {}).values()
        )
    )
    placement_face_failed = bool(placement_face_infeasible and not container_target)
    diagnostics["execute_rejected_placement"] = bool(execute_rejected_placement)
    diagnostics["placement_face_alignment_infeasible"] = placement_face_infeasible
    diagnostics["placement_orientation_required"] = not container_target
    diagnostics["placement_face_alignment_failed"] = bool(placement_face_failed)
    if placement_face_failed:
        diagnostics["placement_face_alignment_failure_reason"] = (
            "held_thickness_axis_pose_failed"
        )
    return PrimitivePlan(
        step_index=step_index,
        step=step,
        waypoints=tuple(waypoints),
        target_body=body_name,
        target_position_m=tuple(float(value) for value in target_center),
        motion_axis=(0.0, 0.0, -1.0),
        diagnostics=diagnostics,
    )


def _bread_transport_environment_geoms(
    step: BreadTransfer,
    stage: str,
) -> tuple[str, ...]:
    """Mirror the executor's exact held-bread support policy for planning."""

    normalized = stage.lower().replace("-", "_").removeprefix("bread_")
    if normalized in {"source_clearance", "lift"} or (
        normalized.startswith("lift_") and normalized.removeprefix("lift_").isdecimal()
    ):
        location = step.source
        if location.startswith("toaster_") and location.endswith("_slot"):
            side = location.removeprefix("toaster_").removesuffix("_slot")
            return toaster_slot_collision_geom_names(side)
        position = location.removesuffix("_container")
        side = CONTAINER_BODY_BY_POSITION[position].removeprefix("toaster_bread_box_")
        return bread_box_collision_geom_names(side)
    if (
        normalized == "insertion_hover"
        or normalized.startswith("insertion_")
        or normalized.startswith("leading_point_")
        or normalized == "release"
    ):
        location = step.target
        if location.startswith("toaster_") and location.endswith("_slot"):
            side = location.removeprefix("toaster_").removesuffix("_slot")
            return toaster_slot_collision_geom_names(side)
        position = location.removesuffix("_container")
        side = CONTAINER_BODY_BY_POSITION[position].removeprefix("toaster_bread_box_")
        return bread_box_collision_geom_names(side)
    return ()


def _held_world_pose_error_deg(
    held: _HeldPose,
    target_bread_rotation: np.ndarray,
) -> float:
    return math.degrees(
        _rotation_distance_rad(held.bread_rotation, target_bread_rotation)
    )


def _select_direct_wrist_roll_placement_q(
    arm: Arm,
    attachment: _BreadAttachment,
    base_q: np.ndarray,
    target_bread_center_m: np.ndarray,
    target_bread_rotation: np.ndarray,
    *,
    require_thickness_axis: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select a direct q4 command that keeps placement geometry visually valid."""

    base = np.asarray(base_q, dtype=float)
    target_center = np.asarray(target_bread_center_m, dtype=float)
    target_rotation = _proper_rotation(target_bread_rotation, "target_bread_rotation")
    if base.shape != (6,) or target_center.shape != (3,):
        raise ValueError("direct wrist-roll inputs have invalid shapes")
    target_long_xy = _unit(
        np.array([target_rotation[0, 0], target_rotation[1, 0], 0.0]),
        "target_long_axis_xy",
    )[:2]
    target_top = target_rotation[:, 2]
    target_thickness = target_rotation[:, 1]
    raw_rolls = (float(base[4]), *np.linspace(float(arm.lo[4]), float(arm.hi[4]), 81))
    rows: list[tuple[tuple[float, ...], np.ndarray, dict[str, float | bool]]] = []
    for raw_roll in raw_rolls:
        qpos = base.copy()
        qpos[4] = float(raw_roll)
        held = _held_pose_at_q(arm, attachment, qpos)
        long_xy = held.bread_rotation[:2, 0]
        long_xy /= np.linalg.norm(long_xy)
        long_error_deg = math.degrees(
            math.acos(np.clip(abs(float(np.dot(long_xy, target_long_xy))), -1.0, 1.0))
        )
        thickness_error_deg = math.degrees(
            math.acos(
                np.clip(
                    abs(float(np.dot(held.bread_rotation[:, 1], target_thickness))),
                    0.0,
                    1.0,
                )
            )
        )
        top_error_deg = math.degrees(
            math.acos(
                np.clip(
                    float(np.dot(held.bread_rotation[:, 2], target_top)),
                    -1.0,
                    1.0,
                )
            )
        )
        center_error_m = float(np.linalg.norm(held.bread_position_m - target_center))
        feasible = (
            center_error_m <= IK_POSITION_LIMIT_M
            and long_error_deg <= GUIDED_INSERTION_LONG_AXIS_ERROR_DEG
            and (
                not require_thickness_axis
                or thickness_error_deg <= HELD_PLACEMENT_THICKNESS_AXIS_LIMIT_DEG
            )
            and top_error_deg <= HELD_PLACEMENT_TOP_AXIS_LIMIT_DEG
        )
        diagnostics: dict[str, float | bool] = {
            "wrist_roll_rad": float(raw_roll),
            "center_error_m": center_error_m,
            "long_axis_error_deg": long_error_deg,
            "thickness_axis_error_deg": thickness_error_deg,
            "top_axis_error_deg": top_error_deg,
            "feasible": feasible,
        }
        rank = (
            0.0 if feasible else 1.0,
            float(
                sum(
                    (
                        center_error_m > IK_POSITION_LIMIT_M,
                        long_error_deg > GUIDED_INSERTION_LONG_AXIS_ERROR_DEG,
                        thickness_error_deg > HELD_PLACEMENT_THICKNESS_AXIS_LIMIT_DEG,
                        top_error_deg > HELD_PLACEMENT_TOP_AXIS_LIMIT_DEG,
                    )
                )
            ),
            thickness_error_deg,
            max(
                center_error_m / IK_POSITION_LIMIT_M,
                long_error_deg / GUIDED_INSERTION_LONG_AXIS_ERROR_DEG,
                thickness_error_deg / HELD_PLACEMENT_THICKNESS_AXIS_LIMIT_DEG,
            ),
            top_error_deg,
            abs(float(raw_roll) - float(base[4])),
        )
        rows.append((rank, qpos, diagnostics))
    _, selected_q, selected = min(rows, key=lambda item: item[0])
    if not selected["feasible"]:
        raise PlanningError(
            "direct_wrist_roll_placement_failed",
            {"stage": "placement_alignment_1", **selected},
        )
    return selected_q, {
        "implementation": "bounded_direct_wrist_roll_scan_v1",
        "sample_count": len(rows),
        "center_limit_m": IK_POSITION_LIMIT_M,
        "long_axis_limit_deg": GUIDED_INSERTION_LONG_AXIS_ERROR_DEG,
        "thickness_axis_limit_deg": HELD_PLACEMENT_THICKNESS_AXIS_LIMIT_DEG,
        "top_axis_limit_deg": HELD_PLACEMENT_TOP_AXIS_LIMIT_DEG,
        **selected,
    }


def _validate_live_bread_transport_edges(
    env: Any,
    arm: Arm,
    plan: PrimitivePlan,
    attachment: _BreadAttachment,
    *,
    raise_on_failure: bool = True,
) -> None:
    """Propagate live ``T_GB`` while checking collisions and full-pose drift."""

    body_name = _bread_body_name(plan.step.bread)
    pose_contract = plan.diagnostics["world_pose_transport"]
    source_rotation = np.asarray(pose_contract["source_bread_rotation"], dtype=float)
    target_rotation = np.asarray(pose_contract["target_bread_rotation"], dtype=float)
    transport_limit_deg = float(pose_contract["runtime_transport_limit_deg"])
    placement_limit_deg = float(pose_contract["placement_limit_deg"])
    maximum_pose_error_deg = 0.0
    evidence_failures: list[dict[str, Any]] = []
    previous = np.asarray(plan.waypoints[0].qpos_rad, dtype=float)
    for waypoint in plan.waypoints[1:]:
        goal = np.asarray(waypoint.qpos_rad, dtype=float)
        held = (
            waypoint.stage in {"source_clearance", "lift", "source_departure"}
            or (
                waypoint.stage.startswith("lift_")
                and waypoint.stage.removeprefix("lift_").isdecimal()
            )
            or waypoint.stage.startswith("carry_")
            or waypoint.stage.startswith("placement_alignment_")
            or waypoint.stage.startswith("leading_point_")
            or waypoint.stage == "insertion_hover"
            or waypoint.stage.startswith("insertion_")
            or waypoint.stage == "release"
        )
        if held:
            contacts = unexpected_robot_contacts_along_edge(
                env.model,
                env.data,
                arm.qadr,
                previous,
                goal,
                stage=f"bread_{waypoint.stage}",
                target=plan.step.bread,
                active_bread_target=plan.step.bread,
                attached_body_name=body_name,
                attached_allowed_environment_geom_names=(
                    _bread_transport_environment_geoms(plan.step, waypoint.stage)
                ),
            )
            if contacts:
                details = {
                    "stage": waypoint.stage,
                    "contacts": list(contacts),
                    "reference_target_m": waypoint.reference_target_m,
                    "ik": plan.diagnostics.get("ik", {}).get(waypoint.stage),
                }
                if raise_on_failure:
                    raise PlanningError("live_held_edge_collision", details)
                evidence_failures.append(
                    {"reason": "live_held_edge_collision", **details}
                )
            if not waypoint.stage.startswith(("carry_", "placement_alignment_")):
                source_stage = (
                    waypoint.stage == "source_clearance"
                    or waypoint.stage == "lift"
                    or waypoint.stage == "source_departure"
                    or (
                        waypoint.stage.startswith("lift_")
                        and waypoint.stage.removeprefix("lift_").isdecimal()
                    )
                )
                expected_rotation = source_rotation if source_stage else target_rotation
                limit_deg = transport_limit_deg if source_stage else placement_limit_deg
                steps = max(
                    1,
                    math.ceil(
                        float(np.max(np.abs(goal - previous)))
                        / LIVE_EDGE_MAXIMUM_JOINT_STEP_RAD
                    ),
                )
                for alpha in np.linspace(0.0, 1.0, steps + 1):
                    sample = (1.0 - alpha) * previous + alpha * goal
                    pose_error_deg = _held_world_pose_error_deg(
                        _held_pose_at_q(arm, attachment, sample),
                        expected_rotation,
                    )
                    maximum_pose_error_deg = max(
                        maximum_pose_error_deg,
                        pose_error_deg,
                    )
                    if pose_error_deg > limit_deg:
                        details = {
                            "stage": waypoint.stage,
                            "alpha": float(alpha),
                            "value_deg": pose_error_deg,
                            "limit_deg": limit_deg,
                        }
                        if raise_on_failure:
                            raise PlanningError("held_world_pose_drift", details)
                        evidence_failures.append(
                            {"reason": "held_world_pose_drift", **details}
                        )
                        break
        previous = goal
    pose_contract["maximum_planned_edge_error_deg"] = maximum_pose_error_deg
    if evidence_failures:
        plan.diagnostics["evidence_preflight_failures"] = evidence_failures


def plan_bread_grasp_seating(
    env: Any,
    step: BreadTransfer,
    step_index: int,
    start_q: np.ndarray,
) -> PrimitivePlan:
    """Plan the frozen front-source fixed-pad seat from the live entry state."""

    if not isinstance(step, BreadTransfer):
        raise TypeError("bread grasp seating requires BreadTransfer")
    if step.source not in BREAD_GRASP_SEATING_OFFSET_BY_SOURCE:
        raise ValueError("bread grasp seating is not enabled for this source")
    if step_index < 0:
        raise ValueError("step_index must be non-negative")
    start = np.asarray(start_q, dtype=float)
    if start.shape != (6,) or not np.all(np.isfinite(start)):
        raise ValueError("start_q must contain six finite joint values")

    arm = Arm(env.model, env.data)
    measured_q = arm.qpos()
    if not np.allclose(start, measured_q, rtol=0.0, atol=1e-9):
        raise PlanningError(
            "stale_bread_grasp_seating_start",
            {
                "requested_qpos_rad": start.tolist(),
                "measured_qpos_rad": measured_q.tolist(),
            },
        )
    saved = (arm.d.qpos.copy(), arm.d.qvel.copy(), arm.d.ctrl.copy())
    body_name = _bread_body_name(step.bread)
    body = mujoco.mj_name2id(arm.m, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body < 0:
        raise PlanningError("bread_body_missing", {"body": body_name})
    stats = _PlanningStats()

    def pad_mean(side: str) -> np.ndarray:
        return np.mean(
            [np.asarray(arm.d.geom_xpos[geom], dtype=float) for geom in arm.pads[side]],
            axis=0,
        )

    try:
        source_rotation = np.asarray(arm.d.xmat[body], dtype=float).reshape(3, 3)
        acquisition = _bread_acquisition_geometry(
            step.source,
            np.asarray(arm.d.xpos[body], dtype=float),
            source_rotation,
        )
        source_pinch = bread_thickness_axis(arm, body_name)
        live_pad_axis = _unit(np.asarray(arm.pad_axis(), dtype=float), "live_pad_axis")
        signed_start_alignment = float(np.dot(live_pad_axis, source_pinch))
        if signed_start_alignment < BREAD_PINCH_AXIS_SCORE_MIN:
            raise PlanningError(
                "bread_grasp_seating_start_axis_misaligned",
                {
                    "value": signed_start_alignment,
                    "threshold": BREAD_PINCH_AXIS_SCORE_MIN,
                },
            )
        fixed_reference_start = _bread_pose_measurements(
            arm,
            _jaw_reference_ids(arm.m),
            "fixed_pad",
        )[0]
        static_pad_start = pad_mean("static")
        moving_pad_start = pad_mean("moving")
        offset = BREAD_GRASP_SEATING_OFFSET_BY_SOURCE[step.source]
        reference_target = fixed_reference_start + offset * live_pad_axis
        target = _BreadAcquisitionTarget(
            stage="grasp_seating",
            reference_m=reference_target,
            approach_axis=acquisition.face_approach_axis,
            motion_axis=live_pad_axis,
            active_bread_contact=True,
            pad_axis_edge_required=True,
        )
        seating_q, solver_diagnostics = _solve_bread_acquisition_target(
            arm,
            target,
            source_pinch,
            start,
            stats,
            branch_reference_q=start,
        )
        open_q5 = float(arm.grip_rad(OPEN_GRIPPER_PCT))
        if not math.isclose(float(seating_q[5]), open_q5, rel_tol=0.0, abs_tol=1e-12):
            raise PlanningError(
                "bread_grasp_seating_gripper_not_open",
                {"value": float(seating_q[5]), "expected": open_q5},
            )

        arm.d.qpos[arm.qadr] = seating_q
        arm.d.qvel[:] = 0.0
        mujoco.mj_forward(arm.m, arm.d)
        fixed_reference_goal = _bread_pose_measurements(
            arm,
            _jaw_reference_ids(arm.m),
            "fixed_pad",
        )[0]
        static_pad_goal = pad_mean("static")
        moving_pad_goal = pad_mean("moving")
        realized_pad_axis = _unit(
            np.asarray(arm.pad_axis(), dtype=float),
            "realized_pad_axis",
        )
        realized_bread_axis = bread_thickness_axis(arm, body_name)
        residual = float(np.linalg.norm(fixed_reference_goal - reference_target))
        static_projection = float(
            np.dot(static_pad_goal - static_pad_start, source_pinch)
        )
        moving_projection = float(
            np.dot(moving_pad_goal - moving_pad_start, source_pinch)
        )
        realization = {
            "fixed_reference_start_m": fixed_reference_start.tolist(),
            "fixed_reference_target_m": reference_target.tolist(),
            "fixed_reference_goal_m": fixed_reference_goal.tolist(),
            "fixed_reference_target_residual_m": residual,
            "fixed_reference_target_residual_limit_m": (
                BREAD_GRASP_SEATING_REALIZATION_LIMIT_M
            ),
            "static_pad_mean_delta_along_preseat_bread_y_m": static_projection,
            "moving_pad_mean_delta_along_preseat_bread_y_m": moving_projection,
            "positive_direction_required_for_both_pad_means": True,
            "realized_pad_axis_alignment": pad_axis_alignment(
                realized_pad_axis,
                realized_bread_axis,
            ),
        }
        if residual > BREAD_GRASP_SEATING_REALIZATION_LIMIT_M:
            raise PlanningError("bread_grasp_seating_realization_failed", realization)
        if static_projection <= 0.0 or moving_projection <= 0.0:
            raise PlanningError("bread_grasp_seating_wrong_direction", realization)

        arm.d.qpos[:], arm.d.qvel[:], arm.d.ctrl[:] = saved
        mujoco.mj_forward(arm.m, arm.d)
        checker = KinematicCollisionChecker(env, arm)
        checked_waypoints = [JointWaypoint("primitive_start", _qtuple(start))]
        _append_checked_waypoint(
            checked_waypoints,
            checker,
            stage="grasp_seating",
            qpos=seating_q,
            reference_target_m=reference_target,
            motion_axis=live_pad_axis,
            allowed_pad_bodies=(),
            stats=stats,
            allowed_contact_pairs=bread_contact_allowlist(
                env.model,
                stage="grasp_seating",
                target=step.bread,
            ),
            active_bread_target=step.bread,
        )
        _require_bread_acquisition_pad_axis_along_edge(
            arm,
            start,
            seating_q,
            body_name,
            stage="grasp_seating",
        )
        return PrimitivePlan(
            step_index=step_index,
            step=step,
            waypoints=tuple(checked_waypoints),
            target_body=body_name,
            target_position_m=tuple(
                float(value)
                for value in _bread_target_body_origin(step.target, env=env)
            ),
            motion_axis=tuple(float(value) for value in live_pad_axis),
            diagnostics={
                "implementation": BREAD_GRASP_SEATING_IMPLEMENTATION,
                "source": step.source,
                "offset_m": offset,
                "target_frame": "live_measured_fixed_pad_plus_static_to_moving_axis",
                "signed_start_pad_axis_alignment": signed_start_alignment,
                "solver": solver_diagnostics,
                "realization": realization,
                "q5_open_expected_rad": open_q5,
                "q5_open_realized_rad": float(seating_q[5]),
                "planning_metrics": stats.to_dict(),
            },
        )
    finally:
        arm.d.qpos[:], arm.d.qvel[:], arm.d.ctrl[:] = saved
        mujoco.mj_forward(arm.m, arm.d)


def plan_bread_transport_suffix(
    env: Any,
    step: BreadTransfer,
    step_index: int,
    start_q: np.ndarray,
    *,
    held_grip_rad: float | None = None,
    execute_rejected_placement: bool = False,
) -> PrimitivePlan:
    """Replan lift through retreat from a quality-approved live grasp.

    The attachment is frozen only here, after dynamic closure and hold.  The
    measured robot qpos defines the suffix start while the live gripper control
    value is preserved through lift, carry, and insertion.
    """

    if not isinstance(step, BreadTransfer):
        raise TypeError("bread transport suffix requires BreadTransfer")
    if step_index < 0:
        raise ValueError("step_index must be non-negative")
    start = np.asarray(start_q, dtype=float)
    if start.shape != (6,) or not np.all(np.isfinite(start)):
        raise ValueError("start_q must contain six finite joint values")
    arm = Arm(env.model, env.data)
    measured = arm.qpos()
    if not np.allclose(start, measured, rtol=0.0, atol=1e-9):
        raise PlanningError(
            "stale_bread_transport_start",
            {
                "requested_qpos_rad": start.tolist(),
                "measured_qpos_rad": measured.tolist(),
            },
        )
    live_grip = float(env.data.ctrl[arm.aids[5]])
    if held_grip_rad is None:
        held_grip_rad = live_grip
    if not math.isfinite(held_grip_rad):
        raise ValueError("held_grip_rad must be finite")
    if not math.isclose(held_grip_rad, live_grip, rel_tol=0.0, abs_tol=1e-9):
        raise PlanningError(
            "stale_bread_transport_grip",
            {"requested_grip_rad": held_grip_rad, "live_ctrl_rad": live_grip},
        )
    if held_grip_rad < arm.lo[5] - 1e-9 or held_grip_rad > arm.hi[5] + 1e-9:
        raise ValueError("held_grip_rad lies outside the gripper actuator range")
    held_grip_rad = float(np.clip(held_grip_rad, arm.lo[5], arm.hi[5]))
    grip_range = float(arm.hi[5] - arm.lo[5])
    if grip_range <= 0.0:
        raise PlanningError("invalid_gripper_actuator_range")
    measured_grip_pct = 100.0 * (float(start[5]) - float(arm.lo[5])) / grip_range

    checker = KinematicCollisionChecker(env, arm)
    initial_contacts = checker.contacts(
        start,
        allowed_contact_pairs=bread_contact_allowlist(
            env.model,
            stage="grasp_close",
            target=step.bread,
        ),
        stage="grasp_close",
        active_bread_target=step.bread,
    )
    if initial_contacts:
        raise PlanningError(
            "invalid_live_grasp_contact",
            {"contacts": list(initial_contacts)},
        )
    body_name = _bread_body_name(step.bread)
    attachment, source_held, attachment_roundtrip = _measure_bread_attachment_at_q(
        arm,
        body_name,
        start,
    )
    source_pinch = _unit(
        source_held.bread_rotation[:, 1],
        "live_source_thickness_axis",
    )
    stats = _PlanningStats()
    started = perf_counter()
    plan = _plan_bread_transport_suffix_from_attachment(
        env,
        arm,
        checker,
        step,
        step_index,
        start,
        attachment,
        source_held,
        source_pinch,
        measured_grip_pct,
        attachment_roundtrip,
        stats,
        execute_rejected_placement=execute_rejected_placement,
    )
    _validate_live_bread_transport_edges(
        env,
        arm,
        plan,
        attachment,
        raise_on_failure=not execute_rejected_placement,
    )
    plan.diagnostics["held_grip_command_rad"] = held_grip_rad
    plan.diagnostics["planning_metrics"] = {
        **stats.to_dict(),
        "elapsed_s": perf_counter() - started,
        "live_attachment_propagated": True,
        "released_retreat_runtime_revalidation_required": True,
    }
    return plan


def _geom_surface_point(
    env: Any,
    geom_name: str,
    outward_axis: np.ndarray,
) -> tuple[int, np.ndarray]:
    geom = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name))
    if geom < 0:
        raise PlanningError("target_geom_missing", {"geom": geom_name})
    axis = _unit(outward_axis, "surface_axis")
    rotation = np.asarray(env.data.geom_xmat[geom], dtype=float).reshape(3, 3)
    extent = float(
        np.dot(np.abs(rotation.T @ axis), np.asarray(env.model.geom_size[geom]))
    )
    return geom, np.asarray(env.data.geom_xpos[geom]) + extent * axis


def _plan_mechanism_motion(
    env: Any,
    arm: Arm,
    checker: KinematicCollisionChecker,
    *,
    step: PrimitiveStep,
    step_index: int,
    start_q: np.ndarray,
    target_body: str,
    contact_m: np.ndarray,
    motion_axis: np.ndarray,
    stroke_m: float,
    precontact_distance_m: float,
    stats: _PlanningStats,
    jaw_reference: str = "jaw_midpoint",
    pinch_axis: np.ndarray | None = None,
    signed_pinch_axis: bool = False,
    approach_axis: np.ndarray | None = None,
    approach_limit_rad: float | None = None,
    collision_check: bool = False,
    lock_roll: bool = True,
) -> PrimitivePlan:
    axis = _unit(motion_axis, "mechanism_motion_axis")
    precontact = contact_m - precontact_distance_m * axis
    stroke = contact_m + stroke_m * axis
    diagnostics: dict[str, Any] = {
        "jaw_reference": jaw_reference,
        "closed_gripper": True,
        "ik": {},
    }
    waypoints = [JointWaypoint("primitive_start", _qtuple(start_q))]
    seed = np.asarray(start_q, dtype=float)
    roll: float | None = None
    for stage, target, allowed in (
        ("mechanism_precontact", precontact, ()),
        ("mechanism_contact", contact_m, (target_body,)),
        ("mechanism_stroke", stroke, (target_body,)),
        ("mechanism_retreat", precontact, (target_body,)),
    ):
        qpos, diag, roll = _solve_reference_pose(
            arm,
            target,
            (np.array([1.0, 0.0, 0.0]) if pinch_axis is None else pinch_axis),
            grip_pct=CLOSED_GRIPPER_PCT,
            start_q=seed,
            reference=jaw_reference,
            # The commanded Cartesian segment, rather than wrist attitude,
            # defines the front-impact/up/down mechanism motion.
            approach_axis=approach_axis,
            signed_pinch_axis=signed_pinch_axis,
            pinch_axis_score_min=MECHANISM_PINCH_AXIS_SCORE_MIN,
            approach_limit_rad=approach_limit_rad,
            preferred_roll=roll if lock_roll else None,
            stats=stats,
            validate_constraints=collision_check,
        )
        diag["dynamic_revalidation_required"] = not collision_check
        diagnostics["ik"][stage] = diag
        # Mechanism contact is state-dependent (the slider/button itself moves
        # after the first contact).  Preserve the exact jaw-reference IK in the
        # stable plan interface and let the executor revalidate each short
        # Cartesian segment against the live geometry before commanding it.
        if collision_check:
            if stage == "mechanism_precontact" and not checker.edge_is_free(
                np.asarray(waypoints[-1].qpos_rad), qpos, stats=stats
            ):
                safe_q = np.array(
                    [-0.6, -0.7, 0.7, 0.5, 1.0, arm.grip_rad(0.0)],
                    dtype=float,
                )
                _append_checked_waypoint(
                    waypoints,
                    checker,
                    stage="mechanism_safe_transit",
                    qpos=safe_q,
                    reference_target_m=None,
                    motion_axis=None,
                    allowed_pad_bodies=(),
                    stats=stats,
                )
            _append_checked_waypoint(
                waypoints,
                checker,
                stage=stage,
                qpos=qpos,
                reference_target_m=target,
                motion_axis=axis,
                allowed_pad_bodies=allowed,
                stats=stats,
            )
        else:
            waypoints.append(
                JointWaypoint(
                    stage=stage,
                    qpos_rad=_qtuple(qpos),
                    reference_target_m=tuple(float(value) for value in target),
                    motion_axis=tuple(float(value) for value in axis),
                )
            )
        seed = qpos
    return PrimitivePlan(
        step_index=step_index,
        step=step,
        waypoints=tuple(waypoints),
        target_body=target_body,
        target_position_m=tuple(float(value) for value in contact_m),
        motion_axis=tuple(float(value) for value in axis),
        diagnostics=diagnostics,
    )


def _plan_switch_press(
    env: Any,
    arm: Arm,
    checker: KinematicCollisionChecker,
    step: PressSwitch,
    step_index: int,
    start_q: np.ndarray,
    stats: _PlanningStats,
) -> PrimitivePlan:
    strategy = strategy_for_scene(env.scene).button
    _, face = _geom_surface_point(
        env, SWITCH_GEOM_BY_COLOR[step.color], np.array([0.0, -1.0, 0.0])
    )
    # Put the physical jaw midpoint just outside the face before the +Y stroke.
    contact = face - np.array([0.0, strategy.face_offset_m, 0.0])
    plan = _plan_mechanism_motion(
        env,
        arm,
        checker,
        step=step,
        step_index=step_index,
        start_q=start_q,
        target_body=SWITCH_BODY_BY_COLOR[step.color],
        contact_m=contact,
        motion_axis=np.array([0.0, 1.0, 0.0]),
        stroke_m=strategy.press_travel_m,
        precontact_distance_m=strategy.precontact_distance_m,
        stats=stats,
    )
    plan.diagnostics["switch_color"] = step.color
    plan.diagnostics["layout_strategy"] = "button_front_face_stroke"
    return plan


def _plan_slider_motion(
    env: Any,
    arm: Arm,
    checker: KinematicCollisionChecker,
    step: MoveSlider,
    step_index: int,
    start_q: np.ndarray,
    stats: _PlanningStats,
) -> PrimitivePlan:
    down = step.direction == "down"
    strategy = strategy_for_scene(env.scene).slider
    if not down:
        # Enter below the handle through the open front-left corridor, lift at
        # a fixed handle-relative XY, then detach horizontally before lowering.
        # Lowering at the contact XY would pull the compliant handle off its
        # upper stop.
        handle_geom = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "toaster_slider_handle_collision",
        )
        handle_center = np.asarray(env.data.geom_xpos[handle_geom], dtype=float)
        fixed_roll = strategy.up_fixed_wrist_roll_rad
        yaw = float(getattr(env.scene, "toaster_yaw_rad", 0.0))
        cosine = math.cos(yaw)
        sine = math.sin(yaw)

        def handle_relative_xy(local_xy: tuple[float, float]) -> np.ndarray:
            return handle_center[:2] + np.array(
                [
                    cosine * local_xy[0] - sine * local_xy[1],
                    sine * local_xy[0] + cosine * local_xy[1],
                ],
                dtype=float,
            )

        contact_xy = handle_relative_xy(SLIDER_UP_HANDLE_CONTACT_LOCAL_XY_M)
        safe_transit_xy = handle_relative_xy(SLIDER_UP_SAFE_TRANSIT_LOCAL_XY_M)
        safe_approach_xy = handle_relative_xy(SLIDER_UP_SAFE_APPROACH_LOCAL_XY_M)
        detach_xy = handle_relative_xy(SLIDER_UP_DETACH_LOCAL_XY_M)
        stroke_heights = np.linspace(
            SLIDER_UP_STROKE_START_Z_M,
            SLIDER_UP_STROKE_END_Z_M,
            SLIDER_UP_STROKE_COUNT,
        )
        targets = (
            ("mechanism_safe_transit", np.array([*safe_transit_xy, 0.130])),
            ("mechanism_safe_approach", np.array([*safe_approach_xy, 0.080])),
            ("mechanism_precontact", np.array([*contact_xy, 0.040])),
            *(
                (f"mechanism_stroke_{index}", np.array([*contact_xy, height]))
                for index, height in enumerate(stroke_heights, start=1)
            ),
            (
                "mechanism_detach",
                np.array([*detach_xy, SLIDER_UP_STROKE_END_Z_M]),
            ),
            ("mechanism_retreat", np.array([*detach_xy, 0.070])),
            ("mechanism_safe_exit", np.array([*safe_approach_xy, 0.080])),
            ("mechanism_exit_transit", np.array([*safe_transit_xy, 0.130])),
        )
        waypoints = [JointWaypoint("primitive_start", _qtuple(start_q))]
        diagnostics: dict[str, Any] = {
            "jaw_reference": "fixed_tip",
            "closed_gripper": True,
            "slider_direction": "up",
            "handle_center_m": handle_center.tolist(),
            "under_handle_xy_m": contact_xy.tolist(),
            "fixed_wrist_roll_rad": fixed_roll,
            "detach_direction": "front_left_then_down",
            "ik": {},
        }
        seed = np.asarray(start_q, dtype=float)
        for stage, target in targets:
            qpos, diag, _ = _solve_reference_pose(
                arm,
                target,
                np.array([1.0, 0.0, 0.0]),
                grip_pct=CLOSED_GRIPPER_PCT,
                start_q=seed,
                reference="fixed_tip",
                approach_axis=None,
                signed_pinch_axis=False,
                pinch_axis_score_min=0.0,
                approach_limit_rad=None,
                stats=stats,
                preferred_roll=fixed_roll,
                validate_constraints=False,
            )
            diagnostics["ik"][stage] = diag
            waypoints.append(
                JointWaypoint(
                    stage=stage,
                    qpos_rad=_qtuple(qpos),
                    reference_target_m=tuple(float(value) for value in target),
                    motion_axis=(
                        (0.0, 0.0, 1.0)
                        if stage.startswith("mechanism_stroke")
                        else None
                    ),
                )
            )
            seed = qpos
        return PrimitivePlan(
            step_index=step_index,
            step=step,
            waypoints=tuple(waypoints),
            target_body="toaster_slider",
            target_position_m=tuple(
                float(value) for value in np.array([*contact_xy, 0.040], dtype=float)
            ),
            motion_axis=(0.0, 0.0, 1.0),
            diagnostics=diagnostics,
        )

    axis = np.array([0.0, 0.0, -1.0 if step.direction == "down" else 1.0])
    _, surface = _geom_surface_point(
        env,
        "toaster_slider_handle_collision",
        -axis,
    )
    handle_geom = mujoco.mj_name2id(
        env.model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "toaster_slider_handle_collision",
    )
    handle_center = np.asarray(env.data.geom_xpos[handle_geom], dtype=float)
    outer_tangent_offset = strategy.down_outer_tangent_offset_m
    # Work on the outermost left edge so the wrist, camera, and jaw backs stay
    # entirely outside the toaster shell.  The down stroke uses the outermost
    # tangent of the closed fingertip; 8 mm clears the generated top-cover
    # surface while retaining contact with the handle edge.
    surface[0] = (
        handle_center[0]
        - float(env.model.geom_size[handle_geom, 0])
        + (outer_tangent_offset if down else 0.003)
    )
    surface -= 0.0005 * axis
    plan = _plan_mechanism_motion(
        env,
        arm,
        checker,
        step=step,
        step_index=step_index,
        start_q=start_q,
        target_body="toaster_slider",
        contact_m=surface,
        motion_axis=axis,
        stroke_m=SLIDER_STROKE_M,
        precontact_distance_m=(SLIDER_CONTACT_CLEARANCE_M if down else 0.015),
        stats=stats,
        jaw_reference="fixed_tip",
        pinch_axis=np.array([0.0, 1.0, 0.0]),
        signed_pinch_axis=True,
        approach_axis=np.array([0.0, 0.0, -1.0]),
        approach_limit_rad=BREAD_APPROACH_LIMIT_RAD,
        collision_check=True,
        lock_roll=False,
    )
    plan.diagnostics["slider_direction"] = step.direction
    plan.diagnostics["outer_tangent_offset_m"] = outer_tangent_offset
    return plan


def _plan_primitive(
    env: Any,
    arm: Arm,
    checker: KinematicCollisionChecker,
    step: PrimitiveStep,
    step_index: int,
    start_q: np.ndarray,
    stats: _PlanningStats,
) -> PrimitivePlan:
    stats.primitive_counts[step.kind] = stats.primitive_counts.get(step.kind, 0) + 1
    if isinstance(step, BreadTransfer):
        return _plan_bread_transfer(env, arm, checker, step, step_index, start_q, stats)
    if isinstance(step, PressSwitch):
        return _plan_switch_press(env, arm, checker, step, step_index, start_q, stats)
    if isinstance(step, MoveSlider):
        return _plan_slider_motion(env, arm, checker, step, step_index, start_q, stats)
    raise TypeError(f"unsupported toaster primitive {type(step).__name__}")


def _return_home_template(start_q: np.ndarray) -> tuple[JointWaypoint, ...]:
    """Build the sole home suffix without claiming scene collision safety."""

    result: list[JointWaypoint] = []
    current = np.asarray(start_q, dtype=float)
    home = np.asarray(ROBOT_INITIAL_QPOS_RAD, dtype=float)
    if not math.isclose(float(current[5]), float(home[5]), abs_tol=1e-9):
        closed = current.copy()
        closed[5] = home[5]
        result.append(JointWaypoint("post_task_close", _qtuple(closed)))
    result.append(JointWaypoint("return_home", _qtuple(home)))
    return tuple(result)


def _return_home_clearance_template(
    arm: Arm,
    start_q: np.ndarray,
    stats: _PlanningStats,
    *,
    direct_path_failure: str,
) -> tuple[JointWaypoint, ...]:
    reference_ids = _jaw_reference_ids(arm.m)
    saved = (arm.d.qpos.copy(), arm.d.qvel.copy(), arm.d.ctrl.copy())
    try:
        arm.d.qpos[arm.qadr] = start_q
        arm.d.qvel[:] = 0.0
        mujoco.mj_forward(arm.m, arm.d)
        reference_position, _, pinch_axis, _, approach_axis, _ = (
            _bread_pose_measurements(arm, reference_ids, "jaw_midpoint")
        )
    finally:
        arm.d.qpos[:], arm.d.qvel[:], arm.d.ctrl[:] = saved
        mujoco.mj_forward(arm.m, arm.d)
    clearance_q, clearance_diag = _solve_bread_reference_pose(
        arm,
        reference_position + np.array([0.0, 0.0, RETURN_HOME_CLEARANCE_LIFT_M]),
        pinch_axis,
        grip_pct=OPEN_GRIPPER_PCT,
        start_q=start_q,
        reference="jaw_midpoint",
        approach_axis=approach_axis,
        stats=stats,
        branch_reference_q=start_q,
        pinch_axis_score_min=BREAD_TRANSIT_PINCH_AXIS_SCORE_MIN,
        approach_limit_rad=BREAD_TRANSIT_APPROACH_LIMIT_RAD,
    )
    if clearance_diag["reference_residual_m"] > GRAVITY_RELEASE_JAW_MIDPOINT_ERROR_M:
        raise PlanningError(
            "post_task_clearance_pose_failed",
            {
                "reference_residual_m": clearance_diag["reference_residual_m"],
                "limit_m": GRAVITY_RELEASE_JAW_MIDPOINT_ERROR_M,
                "direct_path_failure": direct_path_failure,
            },
        )
    home = np.asarray(ROBOT_INITIAL_QPOS_RAD, dtype=float)
    closed_clearance_q = clearance_q.copy()
    closed_clearance_q[5] = home[5]
    return (
        JointWaypoint("post_task_clearance", _qtuple(clearance_q)),
        JointWaypoint("post_task_close", _qtuple(closed_clearance_q)),
        JointWaypoint("return_home", _qtuple(home)),
    )


def _plan_return_home(
    checker: KinematicCollisionChecker,
    arm: Arm,
    start_q: np.ndarray,
    stats: _PlanningStats,
) -> tuple[JointWaypoint, ...]:
    result = _return_home_template(start_q)
    current = np.asarray(start_q, dtype=float)
    blocked_reason: str | None = None
    for waypoint in result:
        target = np.asarray(waypoint.qpos_rad, dtype=float)
        if not checker.edge_is_free(current, target, stats=stats):
            blocked_reason = (
                "post_task_close_edge_collision"
                if waypoint.stage == "post_task_close"
                else "return_home_edge_collision"
            )
            break
        current = target
    if blocked_reason is None:
        return result

    fallback = _return_home_clearance_template(
        arm,
        np.asarray(start_q, dtype=float),
        stats,
        direct_path_failure=blocked_reason,
    )
    current = np.asarray(start_q, dtype=float)
    for waypoint in fallback:
        target = np.asarray(waypoint.qpos_rad, dtype=float)
        if not checker.edge_is_free(current, target, stats=stats):
            raise PlanningError(
                f"{waypoint.stage}_edge_collision",
                {"direct_path_failure": blocked_reason},
            )
        current = target
    return fallback


def _joint_path_length(waypoints: Iterable[JointWaypoint]) -> float:
    values = [np.asarray(item.qpos_rad, dtype=float) for item in waypoints]
    return sum(
        float(np.linalg.norm(second - first)) for first, second in pairwise(values)
    )


def _planning_context(
    env: Any,
    start_q: np.ndarray,
) -> tuple[Arm, KinematicCollisionChecker]:
    start = np.asarray(start_q, dtype=float)
    if start.shape != (6,) or not np.all(np.isfinite(start)):
        raise ValueError("start_q must contain six finite joint values")
    arm = Arm(env.model, env.data)
    if np.any(start < arm.lo - MEASURED_ACTUATOR_LIMIT_TOLERANCE_RAD) or np.any(
        start > arm.hi + MEASURED_ACTUATOR_LIMIT_TOLERANCE_RAD
    ):
        raise ValueError("start_q lies outside the SO101 actuator ranges")
    # Passive dynamics can leave the measured joint a few microradians beyond
    # an actuator's command range.  Preserve the measured start everywhere it
    # is controllable and clip only that physically insignificant overshoot for
    # kinematic collision queries.
    np.clip(start, arm.lo, arm.hi, out=start)
    checker = KinematicCollisionChecker(env, arm)
    initial_contacts = checker.contacts(start)
    if initial_contacts:
        raise PlanningError(
            "initial_robot_contact", {"contacts": list(initial_contacts)}
        )
    return arm, checker


def plan_primitive(
    env: Any,
    step: PrimitiveStep,
    step_index: int,
    start_q: np.ndarray,
) -> PrimitivePlan:
    """Plan one primitive from the measured post-previous-step arm state."""

    start = np.asarray(start_q, dtype=float)
    arm, checker = _planning_context(env, start)
    return _plan_primitive(
        env,
        arm,
        checker,
        step,
        step_index,
        start,
        _PlanningStats(),
    )


def plan_return_home(
    env: Any,
    start_q: np.ndarray,
) -> tuple[JointWaypoint, ...]:
    """Plan the sole home suffix against the current post-task scene state."""

    start = np.asarray(start_q, dtype=float)
    arm, checker = _planning_context(env, start)
    return _plan_return_home(checker, arm, start, _PlanningStats())


def _runtime_replan_placeholder(
    env: Any,
    step: BreadTransfer,
    step_index: int,
    start_q: np.ndarray,
) -> PrimitivePlan:
    """Represent a later bread step whose source scene is not nominal yet."""

    return PrimitivePlan(
        step_index=step_index,
        step=step,
        waypoints=(JointWaypoint("primitive_start", _qtuple(start_q)),),
        target_body=_bread_body_name(step.bread),
        target_position_m=tuple(
            float(value) for value in _bread_target_body_origin(step.target, env=env)
        ),
        motion_axis=(0.0, 0.0, -1.0),
        diagnostics={
            "bread": step.bread,
            "source": step.source,
            "target": step.target,
            "phase": "runtime_acquisition_replan_pending",
            "reason": "previous_bread_release_changes_live_scene",
        },
    )


def plan_task(env: Any, spec: TaskSpec, start_q: np.ndarray) -> TaskPlan:
    """Plan all primitives continuously and append exactly one home suffix."""

    if not isinstance(spec, TaskSpec):
        raise TypeError("spec must be a toaster TaskSpec")
    start = np.asarray(start_q, dtype=float)
    if start.shape != (6,) or not np.all(np.isfinite(start)):
        raise ValueError("start_q must contain six finite joint values")
    started = perf_counter()
    arm, checker = _planning_context(env, start)

    stats = _PlanningStats()
    primitives: list[PrimitivePlan] = []
    current = start.copy()
    for step_index, step in enumerate(spec.steps):
        if isinstance(step, BreadTransfer) and any(
            isinstance(previous, BreadTransfer) for previous in spec.steps[:step_index]
        ):
            primitive = _runtime_replan_placeholder(env, step, step_index, current)
        else:
            primitive = _plan_primitive(
                env,
                arm,
                checker,
                step,
                step_index,
                current,
                stats,
            )
        if not np.allclose(primitive.start_qpos_rad, current, atol=1e-9):
            raise PlanningError(
                "discontinuous_primitive_start", {"step_index": step_index}
            )
        primitives.append(primitive)
        current = np.asarray(primitive.final_qpos_rad, dtype=float)

    # The nominal multi-primitive plan does not simulate released-object state.
    # Keep the home suffix in the serialized contract, but collision-check it
    # only from the measured final scene in ``plan_return_home`` at execution.
    final_waypoints = _return_home_template(current)
    all_waypoints = [
        JointWaypoint("task_start", _qtuple(start)),
        *(waypoint for primitive in primitives for waypoint in primitive.waypoints[1:]),
        *final_waypoints,
    ]
    metrics = stats.to_dict()
    metrics["elapsed_s"] = perf_counter() - started
    metrics["primitive_count"] = len(primitives)
    metrics["runtime_replan_placeholder_count"] = sum(
        item.diagnostics.get("phase") == "runtime_acquisition_replan_pending"
        for item in primitives
    )
    metrics["home_suffix_count"] = 1
    metrics["final_waypoints_runtime_revalidation_required"] = True
    return TaskPlan(
        task_id=spec.task_id,
        instruction=spec.instruction,
        initial_profile=spec.initial_profile,
        start_qpos_rad=_qtuple(start),
        primitive_plans=tuple(primitives),
        final_waypoints=final_waypoints,
        total_joint_path_length=_joint_path_length(all_waypoints),
        planning_metrics=metrics,
    )


__all__ = [
    "BREAD_GRASP_SEATING_IMPLEMENTATION",
    "BREAD_GRASP_SEATING_OFFSET_BY_SOURCE",
    "BREAD_GRASP_SEATING_REALIZATION_LIMIT_M",
    "BREAD_PINCH_AXIS_SCORE_MIN",
    "INSERTION_CARTESIAN_STEP_M",
    "JointWaypoint",
    "KinematicCollisionChecker",
    "PlanningError",
    "PrimitivePlan",
    "TaskPlan",
    "plan_bread_grasp_seating",
    "plan_bread_transport_suffix",
    "plan_primitive",
    "plan_return_home",
    "plan_task",
]
