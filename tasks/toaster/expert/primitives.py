"""Physical executors for the three toaster expert primitives.

The functions in this module never reset the scene and never return the robot
home.  They consume the previous primitive's measured arm state; task-level
lifecycle handling lives in :mod:`tasks.toaster.expert.execution`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

from tasks.assets.toaster.model import (
    bread_box_collision_geom_names,
    toaster_slot_collision_geom_names,
)
from tasks.common.arm import Arm
from tasks.toaster.catalog import BreadTransfer, MoveSlider, PressSwitch
from tasks.toaster.expert.models import JointWaypoint, PlanningError, PrimitivePlan
from tasks.toaster.expert.planning import (
    HELD_WORLD_POSE_PLACEMENT_LIMIT_DEG,
    bread_grasp_seating_offset,
    plan_bread_grasp_seating,
    plan_bread_transport_suffix,
)
from tasks.toaster.expert.quality import (
    MINIMUM_CONTACT_NORMAL_ALIGNMENT,
    MINIMUM_INITIAL_CONTACT_FORCE_N,
    acquisition_failure_reason,
    bread_auxiliary_large_face_contact_allowed,
    bread_contact_pad_sides,
    bread_entry_pad_axis_gate_required,
    bread_thickness_axis,
    intended_pad_geoms,
    observe_acquisition,
    unexpected_robot_contacts_along_edge,
)
from tasks.toaster.instance import BREAD_GEOM_BY_ID, CONTAINER_BODY_BY_POSITION
from tasks.toaster.strategy import strategy_for_scene
from tasks.toaster.success import (
    bread_stability_metrics,
    capture_task_state,
    evaluate_step,
    insertion_path_metrics,
)

if TYPE_CHECKING:
    from tasks.toaster.environment import ToasterEnv

MAX_JOINT_DELTA_PER_FRAME_RAD = 0.020
MINIMUM_TRANSIT_FRAMES = 30
MINIMUM_CARTESIAN_FRAMES = 14
SETTLE_FRAMES = 12
GUIDED_RELEASE_GRIP_PCTS = (20.0, 40.0, 60.0)
GUIDED_RELEASE_HOLD_FRAMES = 10


class LiveEdgeCollisionError(RuntimeError):
    """Raised before commanding an edge that violates the live contact gate."""

    def __init__(self, stage: str, contacts: tuple[dict[str, Any], ...]):
        super().__init__("live_edge_collision")
        self.stage = stage
        self.contacts = contacts


def _entry_pad_axis_failure(monitor: Any) -> dict[str, Any] | None:
    callback = getattr(monitor, "bread_entry_pad_axis_failure", None)
    if callback is None:
        return None
    failure = callback()
    return None if failure is None else dict(failure)


def _entry_pad_axis_summary(monitor: Any) -> dict[str, Any] | None:
    callback = getattr(monitor, "bread_entry_pad_axis_summary", None)
    if callback is None:
        return None
    return dict(callback())


def _bread_runtime_gate_failure(
    monitor: Any,
    unexpected_contact_baseline: int,
    *,
    unexpected_contact_reason: str,
) -> tuple[str, dict[str, Any]] | None:
    axis_failure = _entry_pad_axis_failure(monitor)
    all_unexpected = tuple(getattr(monitor, "unexpected_contacts", ()))
    new_unexpected = all_unexpected[unexpected_contact_baseline:]
    if axis_failure is None and not new_unexpected:
        return None
    diagnostics = {
        "entry_pad_axis_failure": axis_failure,
        "unexpected_contacts": [dict(row) for row in new_unexpected],
    }
    if axis_failure is not None:
        return str(axis_failure["reason"]), diagnostics
    return unexpected_contact_reason, diagnostics


def _preclose_gate_failure(
    monitor: Any,
    unexpected_contact_baseline: int,
) -> tuple[str, dict[str, Any]] | None:
    return _bread_runtime_gate_failure(
        monitor,
        unexpected_contact_baseline,
        unexpected_contact_reason="unexpected_robot_contact_before_close",
    )


@dataclass(frozen=True)
class PrimitiveExecutionResult:
    step_index: int
    kind: str
    success: bool
    failure_reason: str | None
    stage_results: tuple[dict[str, Any], ...]
    quality: dict[str, Any]
    evaluation: dict[str, Any]
    terminal_qpos_rad: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _even_frames(value: int, hold: int) -> int:
    return max(hold, math.ceil(value / hold) * hold)


def _motion_frames(arm: Arm, target: np.ndarray, *, cartesian: bool) -> int:
    maximum_delta = float(
        np.max(np.abs(np.asarray(target, dtype=float) - arm.d.ctrl[arm.aids]))
    )
    minimum = MINIMUM_CARTESIAN_FRAMES if cartesian else MINIMUM_TRANSIT_FRAMES
    requested = max(minimum, math.ceil(maximum_delta / MAX_JOINT_DELTA_PER_FRAME_RAD))
    return _even_frames(requested, arm.action_hold_frames)


def _stage_name(plan: PrimitivePlan, waypoint: JointWaypoint) -> str:
    if isinstance(plan.step, BreadTransfer):
        return f"bread_{waypoint.stage}"
    if isinstance(plan.step, PressSwitch):
        return f"press_switch_{waypoint.stage}"
    if isinstance(plan.step, MoveSlider):
        return f"slider_{plan.step.direction}_{waypoint.stage}"
    raise TypeError(f"unsupported toaster primitive {type(plan.step).__name__}")


def _stage_target(plan: PrimitivePlan, waypoint: JointWaypoint) -> str | None:
    no_contact_stages = {
        "primitive_start",
        "pregrasp",
        "mechanism_safe_transit",
        "mechanism_safe_approach",
        "mechanism_safe_exit",
        "mechanism_exit_transit",
    }
    if waypoint.stage in no_contact_stages:
        return None
    if waypoint.stage == "mechanism_precontact" and not (
        isinstance(plan.step, MoveSlider) and plan.step.direction == "up"
    ):
        return None
    if isinstance(plan.step, BreadTransfer):
        if waypoint.stage.startswith("retreat_"):
            return plan.step.bread
        return (
            plan.step.bread
            if (
                bread_contact_pad_sides(waypoint.stage)
                or bread_auxiliary_large_face_contact_allowed(waypoint.stage)
            )
            else None
        )
    if isinstance(plan.step, PressSwitch):
        return plan.step.color
    if isinstance(plan.step, MoveSlider):
        return "slider"
    return None


def _set_stage(monitor: Any, plan: PrimitivePlan, waypoint: JointWaypoint) -> None:
    setter = getattr(monitor, "set_stage", None)
    if setter is not None:
        setter(
            _stage_name(plan, waypoint),
            target=_stage_target(plan, waypoint),
            step_index=plan.step_index,
        )


def _attached_body_name(
    plan: PrimitivePlan,
    waypoint: JointWaypoint,
) -> str | None:
    if not isinstance(plan.step, BreadTransfer):
        return None
    held_stage = (
        waypoint.stage in {"source_clearance", "lift", "source_departure"}
        or (
            waypoint.stage.startswith("lift_")
            and waypoint.stage.removeprefix("lift_").isdecimal()
        )
        or waypoint.stage.startswith("carry_")
        or waypoint.stage == "insertion_hover"
        or waypoint.stage.startswith("insertion_")
    )
    if not held_stage:
        return None
    return f"toaster_bread_{plan.step.bread}"


def _bread_source_environment_geom_names(location: str) -> tuple[str, ...]:
    """Exact contacts that may retain one tilted source pose before lift."""

    if location.startswith("toaster_") and location.endswith("_slot"):
        side = location.removeprefix("toaster_").removesuffix("_slot")
        return toaster_slot_collision_geom_names(side)
    if location.endswith("_container"):
        position = location.removesuffix("_container")
        side = CONTAINER_BODY_BY_POSITION[position].removeprefix("toaster_bread_box_")
        return bread_box_collision_geom_names(side)
    raise ValueError(f"unsupported bread location {location!r}")


def _bread_target_guidance_geom_names(location: str) -> tuple[str, ...]:
    """Exact printed guides that may steer a held slice into its target."""

    if location.startswith("toaster_") and location.endswith("_slot"):
        side = location.removeprefix("toaster_").removesuffix("_slot")
        return toaster_slot_collision_geom_names(side)
    if location.endswith("_container"):
        position = location.removesuffix("_container")
        side = CONTAINER_BODY_BY_POSITION[position].removeprefix("toaster_bread_box_")
        return bread_box_collision_geom_names(side)
    raise ValueError(f"unsupported bread location {location!r}")


def bread_environment_geom_names_for_stage(
    step: BreadTransfer,
    stage: str,
    *,
    completed_breads: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Return the exact held-bread environment allowlist for one stage.

    Lift may still touch the source pose's calibrated supports.  Once clear,
    carry permits no environment contact.  Hover, insertion, and intentional
    release permits the destination's calibrated printed guides and, for a
    container target, bread from earlier successful steps.  These contacts
    model the real printed-part guidance and packed-container geometry; the
    shared attached-contact depth limit remains fail-closed.
    """

    if not isinstance(step, BreadTransfer):
        raise TypeError("bread environment allowlist requires BreadTransfer")
    if not isinstance(stage, str) or not stage:
        raise ValueError("stage must be a non-empty string")
    normalized = stage.lower().replace("-", "_")
    if normalized.startswith("bread_"):
        normalized = normalized.removeprefix("bread_")
    if normalized in {"source_clearance", "lift"} or (
        normalized.startswith("lift_") and normalized.removeprefix("lift_").isdecimal()
    ):
        return _bread_source_environment_geom_names(step.source)
    if normalized.startswith("carry_"):
        return ()
    if normalized == "insertion_hover" or normalized.startswith("insertion_"):
        return _bread_target_guidance_geom_names(step.target)
    if normalized == "release":
        guidance_geoms = _bread_target_guidance_geom_names(step.target)
        if not step.target.endswith("_container"):
            return guidance_geoms
        connected_container_geoms = tuple(
            geom
            for position in CONTAINER_BODY_BY_POSITION
            if f"{position}_container" != step.target
            for geom in _bread_target_guidance_geom_names(f"{position}_container")
        )
        completed_geoms = tuple(
            BREAD_GEOM_BY_ID[bread] for bread in completed_breads if bread != step.bread
        )
        return tuple(
            dict.fromkeys(
                (*guidance_geoms, *connected_container_geoms, *completed_geoms)
            )
        )
    return ()


def _attached_allowed_environment_geom_names(
    plan: PrimitivePlan,
    waypoint: JointWaypoint,
    monitor: Any | None = None,
) -> tuple[str, ...]:
    if _attached_body_name(plan, waypoint) is None:
        return ()
    if not isinstance(plan.step, BreadTransfer):
        raise TypeError("only BreadTransfer may attach a bread body")
    return bread_environment_geom_names_for_stage(
        plan.step,
        waypoint.stage,
        completed_breads=tuple(getattr(monitor, "completed_breads", ())),
    )


def _guided_insertion_contact_boundary(
    plan: PrimitivePlan,
    waypoint: JointWaypoint,
    contacts: tuple[dict[str, Any], ...],
) -> bool:
    """Treat the target's printed guide as a mechanical insertion stop."""

    suffix = waypoint.stage.removeprefix("insertion_")
    if not suffix.isdigit() or not contacts:
        return False
    guidance_geoms = set(_attached_allowed_environment_geom_names(plan, waypoint))
    return all(
        row.get("contact_kind")
        == "attached_body_allowed_environment_excessive_penetration"
        and row.get("other_geom") in guidance_geoms
        for row in contacts
    )


def _evidence_source_extraction_scrape(
    plan: PrimitivePlan,
    waypoint: JointWaypoint,
    contacts: tuple[dict[str, Any], ...],
) -> bool:
    """Keep recording through calibrated source-guide scrape after a rejected suffix."""

    if not plan.diagnostics.get("execute_rejected_placement"):
        return False
    stage = waypoint.stage
    continue_stage = (
        stage in {"source_clearance", "lift"}
        or (stage.startswith("lift_") and stage.removeprefix("lift_").isdecimal())
        or stage.startswith("carry_")
        or stage.startswith("placement_alignment_")
        or stage.startswith("leading_point_")
    )
    return bool(continue_stage and contacts)


def _move_waypoint(
    arm: Arm,
    monitor: Any,
    plan: PrimitivePlan,
    waypoint: JointWaypoint,
    *,
    grip_override: float | None = None,
) -> dict[str, Any]:
    _set_stage(monitor, plan, waypoint)
    kinematic_target = np.asarray(waypoint.qpos_rad, dtype=float).copy()
    contacts = unexpected_robot_contacts_along_edge(
        arm.m,
        arm.d,
        arm.qadr,
        arm.qpos(),
        kinematic_target,
        stage=_stage_name(plan, waypoint),
        target=_stage_target(plan, waypoint),
        attached_body_name=_attached_body_name(plan, waypoint),
        attached_allowed_environment_geom_names=(
            _attached_allowed_environment_geom_names(plan, waypoint, monitor)
        ),
        ignore_initial_active_bread_contact_when_opening=(
            waypoint.stage == "release"
            and float(kinematic_target[5]) > float(arm.qpos()[5])
        ),
    )
    if contacts and not _evidence_source_extraction_scrape(plan, waypoint, contacts):
        raise LiveEdgeCollisionError(_stage_name(plan, waypoint), contacts)
    command_target = kinematic_target.copy()
    if grip_override is not None:
        command_target[5] = grip_override
    cartesian = waypoint.reference_target_m is not None and waypoint.stage not in {
        "pregrasp",
        "mechanism_precontact",
    }
    frames = _motion_frames(arm, command_target, cartesian=cartesian)
    if isinstance(plan.step, MoveSlider) and plan.step.direction == "up":
        if waypoint.stage == "mechanism_precontact":
            frames = _even_frames(300, arm.action_hold_frames)
        elif waypoint.stage.startswith("mechanism_stroke") or waypoint.stage in {
            "mechanism_detach",
            "mechanism_retreat",
        }:
            frames = _even_frames(30, arm.action_hold_frames)
    arm.move_ctrl(command_target, frames=frames)
    return {
        "stage": _stage_name(plan, waypoint),
        "frames": frames,
        "kinematic_target_qpos_rad": kinematic_target.tolist(),
        "command_target_rad": command_target.tolist(),
        "target_qpos_rad": command_target.tolist(),
        "measured_qpos_rad": arm.qpos().tolist(),
        "maximum_qpos_error_rad": float(
            max(
                np.max(np.abs(arm.qpos()[:5] - kinematic_target[:5])),
                abs(float(arm.qpos()[5] - command_target[5])),
            )
        ),
    }


def _bread_pose(env: ToasterEnv, bread: str) -> tuple[list[float], list[list[float]]]:
    body = int(
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, f"toaster_bread_{bread}")
    )
    rotation = np.asarray(env.data.xmat[body], dtype=float).reshape(3, 3)
    return env.data.xpos[body].astype(float).tolist(), rotation.tolist()


def _live_verify_bread_target_pose(
    env: ToasterEnv,
    arm: Arm,
    monitor: Any,
    plan: PrimitivePlan,
    *,
    held_grip: float,
) -> tuple[list[dict[str, Any]], float, float]:
    """Verify the live held slice has the complete target world rotation."""

    target_rotation = np.asarray(plan.diagnostics["target_bread_rotation"], dtype=float)
    _, live_rotation = _bread_pose(env, plan.step.bread)
    relative = target_rotation.T @ np.asarray(live_rotation, dtype=float)
    initial_error = math.degrees(
        math.acos(np.clip((float(np.trace(relative)) - 1.0) / 2.0, -1.0, 1.0))
    )
    if initial_error <= HELD_WORLD_POSE_PLACEMENT_LIMIT_DEG:
        return [], 0.0, initial_error
    raise RuntimeError(f"live_target_pose_alignment_failed:{initial_error:.6f}deg")


def execute_bread_transfer(
    env: ToasterEnv,
    arm: Arm,
    plan: PrimitivePlan,
    monitor: Any,
) -> PrimitiveExecutionResult:
    if not isinstance(plan.step, BreadTransfer):
        raise TypeError("execute_bread_transfer requires BreadTransfer")
    step = plan.step
    layout_strategy = strategy_for_scene(env.scene)
    source_strategy = layout_strategy.bread_source(step.source)
    transfer_strategy = layout_strategy.bread_transfer(step.source)
    body_name = f"toaster_bread_{step.bread}"
    initial_state = capture_task_state(env)
    stage_results: list[dict[str, Any]] = []
    quality: dict[str, Any] = {}
    insertion_positions: list[list[float]] = []
    insertion_rotations: list[list[list[float]]] = []
    insertion_trace_active = False
    held_grip: float | None = None
    failure_reason: str | None = None
    active_plan = plan
    waypoints = list(plan.waypoints[1:])
    planned_release = next(
        (item for item in waypoints if item.stage == "release"),
        None,
    )
    release_completed_at_guidance_boundary = False

    activate = getattr(monitor, "activate_bread", None)
    if activate is not None:
        activate(step)
    unexpected_contact_baseline = len(
        tuple(getattr(monitor, "unexpected_contacts", ()))
    )
    begin_entry_gate = getattr(monitor, "begin_bread_entry_pad_axis_gate", None)
    if begin_entry_gate is not None:
        begin_entry_gate(arm, body_name)

    for waypoint_index, waypoint in enumerate(waypoints):
        if release_completed_at_guidance_boundary and (
            waypoint.stage.startswith("insertion_") or waypoint.stage == "release"
        ):
            continue
        if waypoint.stage != "grasp_close" and bread_entry_pad_axis_gate_required(
            waypoint.stage
        ):
            # Enter the monitored stage before its boundary check.  Otherwise
            # the first gated sample still belongs to the preceding stage and
            # a newly latched failure would be noticed only after commanding
            # this edge.  In particular, face_advance_1 samples the actual
            # strict-onset endpoint without gating its incoming relaxed edge.
            _set_stage(monitor, active_plan, waypoint)
            gate_failure = _preclose_gate_failure(
                monitor,
                unexpected_contact_baseline,
            )
            if gate_failure is not None:
                failure_reason, diagnostics = gate_failure
                quality["preclose_gate_failure"] = diagnostics
                stage_results.append(
                    {
                        "stage": _stage_name(active_plan, waypoint),
                        "move_skipped": True,
                        "preclose_gate_failure": diagnostics,
                    }
                )
                break
        if waypoint.stage == "grasp_close":
            # Keep this check in the preceding entry stage.  ``grasp_close``
            # becomes active only after the entry latch has passed, so its
            # samples and unexpected contacts have an unambiguous baseline.
            gate_failure = _preclose_gate_failure(
                monitor,
                unexpected_contact_baseline,
            )
            if gate_failure is not None:
                failure_reason, diagnostics = gate_failure
                quality["preclose_gate_failure"] = diagnostics
                stage_results.append(
                    {
                        "stage": _stage_name(active_plan, waypoint),
                        "dynamic_close_skipped": True,
                        "preclose_gate_failure": diagnostics,
                    }
                )
                break
            if bread_grasp_seating_offset(env, step.source) is not None:
                try:
                    seating_plan = plan_bread_grasp_seating(
                        env,
                        step,
                        plan.step_index,
                        arm.qpos(),
                    )
                    seating_waypoint = seating_plan.waypoints[-1]
                    seating_result = _move_waypoint(
                        arm,
                        monitor,
                        seating_plan,
                        seating_waypoint,
                    )
                except (PlanningError, RuntimeError, ValueError) as error:
                    if isinstance(error, PlanningError):
                        details = error.to_dict()
                    elif isinstance(error, LiveEdgeCollisionError):
                        details = {
                            "success": False,
                            "reason": "live_edge_collision",
                            "details": {
                                "stage": error.stage,
                                "contacts": list(error.contacts),
                            },
                        }
                    else:
                        details = {
                            "success": False,
                            "reason": type(error).__name__,
                            "details": {},
                        }
                    failure_reason = f"bread_grasp_seating_failed:{details['reason']}"
                    quality["grasp_seating"] = {
                        "success": False,
                        "planning": details,
                    }
                    stage_results.append(
                        {
                            "stage": "bread_grasp_seating",
                            "grasp_seating_failed": True,
                            "details": details,
                        }
                    )
                    break
                quality["grasp_seating"] = {
                    "success": True,
                    "planning": seating_plan.diagnostics,
                    "execution": seating_result,
                }
                stage_results.append(seating_result)
                gate_failure = _preclose_gate_failure(
                    monitor,
                    unexpected_contact_baseline,
                )
                if gate_failure is not None:
                    failure_reason, diagnostics = gate_failure
                    quality["grasp_seating"]["postmove_gate_failure"] = diagnostics
                    stage_results[-1]["preclose_gate_failure"] = diagnostics
                    break
            if failure_reason is not None:
                break
            close_unexpected_contact_baseline = len(
                tuple(getattr(monitor, "unexpected_contacts", ()))
            )
            _set_stage(monitor, active_plan, waypoint)
            close_boundary_gate_failure = _bread_runtime_gate_failure(
                monitor,
                close_unexpected_contact_baseline,
                unexpected_contact_reason=("unexpected_robot_contact_during_close"),
            )
            if close_boundary_gate_failure is not None:
                failure_reason, diagnostics = close_boundary_gate_failure
                quality["close_boundary_gate_failure"] = diagnostics
                stage_results.append(
                    {
                        "stage": _stage_name(active_plan, waypoint),
                        "dynamic_close_skipped": True,
                        "close_boundary_gate_failure": diagnostics,
                    }
                )
                break
            axis = bread_thickness_axis(arm, body_name)
            pads = intended_pad_geoms(env.model)
            contacted = arm.close_until_contact(
                [body_name],
                min_pct=1.0,
                start_pct=source_strategy.pregrasp_gripper_pct,
                squeeze_pct=source_strategy.grasp_squeeze_pct,
                max_frames=80,
                static_contact_geoms=pads["static"],
                moving_contact_geoms=pads["moving"],
                pinch_axis=axis,
                minimum_contact_force_n=MINIMUM_INITIAL_CONTACT_FORCE_N,
                minimum_normal_alignment=MINIMUM_CONTACT_NORMAL_ALIGNMENT,
            )
            arm.step_frames(_even_frames(20, arm.action_hold_frames))
            close_gate_failure = _bread_runtime_gate_failure(
                monitor,
                close_unexpected_contact_baseline,
                unexpected_contact_reason=("unexpected_robot_contact_during_close"),
            )
            if close_gate_failure is not None:
                failure_reason, diagnostics = close_gate_failure
                quality["close_gate_failure"] = diagnostics
                stage_results.append(
                    {
                        "stage": _stage_name(active_plan, waypoint),
                        "contact_close_succeeded": contacted,
                        "measured_qpos_rad": arm.qpos().tolist(),
                        "close_gate_failure": diagnostics,
                    }
                )
                break
            held_grip = float(env.data.ctrl[arm.aids[5]])
            observation = observe_acquisition(
                arm,
                body_name,
                contact_close_succeeded=contacted,
                maximum_penetration_m=float(
                    getattr(monitor, "active_bread_maximum_penetration_m", 0.0)
                ),
            )
            quality["acquisition"] = asdict(observation)
            failure_reason = acquisition_failure_reason(observation)
            quality["acquisition_failure"] = failure_reason
            stage_results.append(
                {
                    "stage": _stage_name(active_plan, waypoint),
                    "contact_close_succeeded": contacted,
                    "measured_qpos_rad": arm.qpos().tolist(),
                }
            )
            if failure_reason is not None:
                break
            begin_retention = getattr(monitor, "begin_retention", None)
            if begin_retention is not None:
                begin_retention(arm, body_name, observation)
            suffix_start = arm.qpos()
            try:
                suffix = plan_bread_transport_suffix(
                    env,
                    step,
                    plan.step_index,
                    suffix_start,
                    held_grip_rad=held_grip,
                    execute_rejected_placement=True,
                )
            except (PlanningError, RuntimeError, ValueError) as error:
                details = (
                    error.to_dict()
                    if isinstance(error, PlanningError)
                    else {
                        "success": False,
                        "reason": type(error).__name__,
                        "details": {},
                    }
                )
                quality["runtime_transport_replan"] = details
                failure_reason = f"runtime_transport_replan_failed:{details['reason']}"
                break
            if not np.allclose(
                suffix.start_qpos_rad,
                suffix_start,
                rtol=0.0,
                atol=1e-9,
            ):
                quality["runtime_transport_replan"] = {
                    "success": False,
                    "reason": "discontinuous_suffix_start",
                    "details": {},
                }
                failure_reason = (
                    "runtime_transport_replan_failed:discontinuous_suffix_start"
                )
                break
            quality["runtime_transport_replan"] = {
                "success": not suffix.diagnostics.get(
                    "placement_face_alignment_failed"
                ),
                "start_qpos_rad": suffix_start.tolist(),
                "held_grip_rad": held_grip,
                "diagnostics": suffix.diagnostics,
            }
            if suffix.diagnostics.get("placement_face_alignment_failed"):
                quality["runtime_transport_replan"]["reason"] = suffix.diagnostics.get(
                    "placement_face_alignment_failure_reason",
                    "held_thickness_axis_pose_failed",
                )
            begin_world_pose_gate = getattr(
                monitor,
                "begin_world_pose_gate",
                None,
            )
            if begin_world_pose_gate is not None:
                begin_world_pose_gate(
                    body_name,
                    suffix.diagnostics["world_pose_transport"],
                )
            active_plan = suffix
            planned_release = next(
                (item for item in suffix.waypoints if item.stage == "release"),
                None,
            )
            waypoints.extend(suffix.waypoints[1:])
            continue

        if waypoint.stage == "release" and held_grip is not None:
            try:
                alignment_results, wrist_offset, final_error = (
                    _live_verify_bread_target_pose(
                        env,
                        arm,
                        monitor,
                        active_plan,
                        held_grip=float(held_grip),
                    )
                )
            except (LiveEdgeCollisionError, RuntimeError, ValueError) as error:
                failure_reason = "pre_release_world_pose_alignment_failed"
                quality["pre_release_world_pose_alignment"] = {
                    "success": False,
                    "reason": str(error),
                }
                break
            stage_results.extend(alignment_results)
            quality["pre_release_world_pose_alignment"] = {
                "success": True,
                "wrist_offset_rad": wrist_offset,
                "final_error_deg": final_error,
                "step_count": len(alignment_results),
            }
            if (
                active_plan.diagnostics.get("toaster_release_policy")
                == "gravity_drop_from_aligned_hover"
            ):
                end_world_pose_gate = getattr(
                    monitor,
                    "end_world_pose_gate",
                    None,
                )
                if end_world_pose_gate is not None:
                    end_world_pose_gate()
            if (
                active_plan.diagnostics.get("toaster_release_policy")
                != "gravity_drop_from_aligned_hover"
            ):
                current = arm.qpos()
                waypoint = JointWaypoint(
                    stage="release",
                    qpos_rad=tuple(
                        float(value) for value in [*current[:5], waypoint.qpos_rad[5]]
                    ),
                    reference_target_m=waypoint.reference_target_m,
                    motion_axis=waypoint.motion_axis,
                )
            end_insertion = getattr(monitor, "end_insertion_trace", None)
            if end_insertion is not None and (
                insertion_trace_active or not insertion_positions
            ):
                insertion_positions, insertion_rotations = end_insertion()
                insertion_trace_active = False

        try:
            if waypoint.stage == "release":
                release_results: list[dict[str, Any]] = []
                release_start = arm.qpos()
                release_goal = np.asarray(waypoint.qpos_rad, dtype=float)
                for grip_pct in GUIDED_RELEASE_GRIP_PCTS:
                    target = arm.qpos()
                    target_grip = arm.grip_rad(grip_pct)
                    if (
                        active_plan.diagnostics.get("toaster_release_policy")
                        == "gravity_drop_from_aligned_hover"
                    ):
                        denominator = release_goal[5] - release_start[5]
                        if abs(denominator) <= 1e-9:
                            raise RuntimeError("gravity_release_grip_range_invalid")
                        alpha = float(
                            np.clip(
                                (target_grip - release_start[5]) / denominator,
                                0.0,
                                1.0,
                            )
                        )
                        target[:5] = (1.0 - alpha) * release_start[
                            :5
                        ] + alpha * release_goal[:5]
                    target[5] = target_grip
                    release_waypoint = JointWaypoint(
                        stage="release",
                        qpos_rad=tuple(float(value) for value in target),
                        reference_target_m=waypoint.reference_target_m,
                        motion_axis=waypoint.motion_axis,
                    )
                    release_result = _move_waypoint(
                        arm,
                        monitor,
                        active_plan,
                        release_waypoint,
                    )
                    release_result["guided_release_grip_pct"] = grip_pct
                    release_results.append(release_result)
                    arm.step_frames(
                        _even_frames(
                            GUIDED_RELEASE_HOLD_FRAMES,
                            arm.action_hold_frames,
                        )
                    )
                stage_results.extend(release_results[:-1])
                result = release_results[-1]
            else:
                result = _move_waypoint(
                    arm,
                    monitor,
                    active_plan,
                    waypoint,
                    grip_override=held_grip if held_grip is not None else None,
                )
        except LiveEdgeCollisionError as error:
            if (
                held_grip is not None
                and planned_release is not None
                and _guided_insertion_contact_boundary(
                    active_plan,
                    waypoint,
                    error.contacts,
                )
            ):
                boundary = {
                    "stage": error.stage,
                    "guided_contact_boundary": True,
                    "behavior": "release_at_current_actual_pose",
                    "contacts": list(error.contacts),
                }
                quality["guided_contact_boundary_runtime"] = boundary
                stage_results.append(boundary)
                end_insertion = getattr(monitor, "end_insertion_trace", None)
                if insertion_trace_active and end_insertion is not None:
                    insertion_positions, insertion_rotations = end_insertion()
                    insertion_trace_active = False
                release_q = arm.qpos()
                release_q[5] = float(planned_release.qpos_rad[5])
                waypoint = JointWaypoint(
                    stage="release",
                    qpos_rad=tuple(float(value) for value in release_q),
                )
                try:
                    result = _move_waypoint(
                        arm,
                        monitor,
                        active_plan,
                        waypoint,
                    )
                except LiveEdgeCollisionError as release_error:
                    stage_results.append(
                        {
                            "stage": release_error.stage,
                            "live_edge_collision": True,
                            "contacts": list(release_error.contacts),
                        }
                    )
                    failure_reason = "live_edge_collision"
                    break
                release_completed_at_guidance_boundary = True
            else:
                stage_results.append(
                    {
                        "stage": error.stage,
                        "live_edge_collision": True,
                        "contacts": list(error.contacts),
                    }
                )
                failure_reason = "live_edge_collision"
                break
        stage_results.append(result)
        world_pose_failure = getattr(
            monitor,
            "world_pose_failure",
            lambda: None,
        )()
        if held_grip is not None and world_pose_failure is not None:
            failure_reason = "held_world_pose_drift"
            quality["world_pose_gate"] = {
                "success": False,
                **world_pose_failure,
            }
            break
        if waypoint.stage == "grasp_entry":
            # The compact SO101 servo model trails short joint-space moves by
            # several milliradians.  Hold the face-aligned entry pose before
            # closure so contact comes from the two planar pads, not impact.
            arm.step_frames(_even_frames(20, arm.action_hold_frames))
        if held_grip is None:
            # Every acquisition move is fail-fast, including contact-free
            # high/frame/standoff/onset waypoints.  The monitor records
            # contacts during servo execution; do not continue toward the
            # bread after this primitive has added an unexpected contact.
            gate_failure = _preclose_gate_failure(
                monitor,
                unexpected_contact_baseline,
            )
            if gate_failure is not None:
                failure_reason, diagnostics = gate_failure
                quality["preclose_gate_failure"] = diagnostics
                result["preclose_gate_failure"] = diagnostics
                break
        if waypoint.stage == "insertion_hover":
            try:
                alignment_results, wrist_offset, final_error = (
                    _live_verify_bread_target_pose(
                        env,
                        arm,
                        monitor,
                        active_plan,
                        held_grip=float(held_grip),
                    )
                )
                stage_results.extend(alignment_results)
                quality["live_world_pose_alignment"] = {
                    "success": True,
                    "wrist_offset_rad": wrist_offset,
                    "final_error_deg": final_error,
                    "step_count": len(alignment_results),
                }
            except (LiveEdgeCollisionError, RuntimeError, ValueError) as error:
                failure_reason = "live_world_pose_alignment_failed"
                quality["live_world_pose_alignment"] = {
                    "success": False,
                    "reason": str(error),
                }
                break
            begin_insertion = getattr(monitor, "begin_insertion_trace", None)
            if begin_insertion is not None:
                begin_insertion(body_name)
                insertion_trace_active = True
            else:
                position, rotation = _bread_pose(env, step.bread)
                insertion_positions.append(position)
                insertion_rotations.append(rotation)
        elif waypoint.stage.startswith("insertion_") and not hasattr(
            monitor, "begin_insertion_trace"
        ):
            position, rotation = _bread_pose(env, step.bread)
            insertion_positions.append(position)
            insertion_rotations.append(rotation)
        if waypoint.stage == "release":
            end_retention = getattr(monitor, "end_retention", None)
            if end_retention is not None:
                retention = end_retention()
                quality["retention"] = retention
                if retention["failure_reason"] is not None:
                    failure_reason = f"retention_{retention['failure_reason']}"
            held_grip = None
            arm.step_frames(
                _even_frames(
                    transfer_strategy.release_settle_frames,
                    arm.action_hold_frames,
                )
            )
            end_insertion = getattr(monitor, "end_insertion_trace", None)
            if end_insertion is not None and (
                insertion_trace_active or not insertion_positions
            ):
                insertion_positions, insertion_rotations = end_insertion()
                insertion_trace_active = False

    if failure_reason is not None and held_grip is not None:
        end_retention = getattr(monitor, "end_retention", None)
        if end_retention is not None:
            quality.setdefault("retention", end_retention())
        end_insertion = getattr(monitor, "end_insertion_trace", None)
        if insertion_trace_active and end_insertion is not None:
            insertion_positions, insertion_rotations = end_insertion()
            insertion_trace_active = False

    gravity_drop_release = (
        active_plan.diagnostics.get("toaster_release_policy")
        == "gravity_drop_from_aligned_hover"
    )
    if len(insertion_positions) >= 2:
        path = insertion_path_metrics(
            insertion_positions,
            insertion_rotations,
            max_intermediate_axis_error_deg=HELD_WORLD_POSE_PLACEMENT_LIMIT_DEG,
            long_axis_only=False,
        )
        path["sample_count"] = len(insertion_positions)
        path["contract_enforced"] = not gravity_drop_release
        if step.target.endswith("_container"):
            path["orientation_required"] = False
            path["orientation_authority"] = (
                "post_release_container_containment_and_stability"
            )
            path["success"] = bool(
                path.get("downward", path["success"])
                and path.get("step_limited", path["success"])
                and path.get("vertical", path["success"])
            )
        if gravity_drop_release:
            path["placement_authority"] = "post_release_physical_target_evaluation"
        quality["insertion_path"] = path
        if failure_reason is None and not path["success"] and not gravity_drop_release:
            failure_reason = "invalid_insertion_path"
    elif failure_reason is None:
        quality["insertion_path"] = {
            "success": False,
            "sample_count": 0,
            "contract_enforced": not gravity_drop_release,
        }
        if not gravity_drop_release:
            failure_reason = "missing_insertion_path"

    replan = quality.get("runtime_transport_replan")
    if failure_reason is None and isinstance(replan, dict) and replan.get("reason"):
        failure_reason = f"runtime_transport_replan_failed:{replan['reason']}"

    settle_frames = _even_frames(
        transfer_strategy.post_retreat_settle_frames,
        arm.action_hold_frames,
    )
    release_diagnostics = active_plan.diagnostics.get("container_release", {})
    slider_was_raised = bool(
        isinstance(release_diagnostics, dict)
        and release_diagnostics.get("slider_was_raised") is True
    )
    adaptive_settle_enabled = bool(
        not transfer_strategy.adaptive_settle_after_slider_raise_only
        or slider_was_raised
    )
    configured_settle_max_frames = (
        transfer_strategy.post_retreat_settle_max_frames
        if adaptive_settle_enabled
        else transfer_strategy.post_retreat_settle_frames
    )
    required_stable_checks = (
        transfer_strategy.post_retreat_stable_checks
        if adaptive_settle_enabled
        else 1
    )
    settle_max_frames = _even_frames(
        configured_settle_max_frames,
        arm.action_hold_frames,
    )
    if settle_max_frames < settle_frames:
        raise RuntimeError("post-retreat settle maximum is below its minimum")
    arm.step_frames(settle_frames)
    evaluation = evaluate_step(env, step, initial_state=initial_state)
    adaptive_settle = settle_max_frames > settle_frames
    non_target_stability = (
        {
            bread: bread_stability_metrics(env, bread)
            for bread in BREAD_GEOM_BY_ID
            if bread != step.bread
        }
        if adaptive_settle
        else {}
    )
    all_bread_stable = bool(
        evaluation.get("stable") is True
        and (
            not adaptive_settle
            or all(item["stable"] for item in non_target_stability.values())
        )
    )
    consecutive_stable_checks = int(all_bread_stable)
    settle_samples = [
        {
            "frames": settle_frames,
            "stable": evaluation.get("stable"),
            "speed_m_s": evaluation.get("speed_m_s"),
            "angular_speed_rad_s": evaluation.get("angular_speed_rad_s"),
            "non_target_bread_stability": non_target_stability,
            "all_bread_stable": all_bread_stable,
            "consecutive_stable_checks": consecutive_stable_checks,
        }
    ]
    settle_poll_frames = _even_frames(10, arm.action_hold_frames)
    while (
        failure_reason is None
        and step.target.endswith("_container")
        and consecutive_stable_checks
        < required_stable_checks
        and settle_frames < settle_max_frames
    ):
        frames = min(settle_poll_frames, settle_max_frames - settle_frames)
        arm.step_frames(frames)
        settle_frames += frames
        evaluation = evaluate_step(env, step, initial_state=initial_state)
        non_target_stability = {
            bread: bread_stability_metrics(env, bread)
            for bread in BREAD_GEOM_BY_ID
            if bread != step.bread
        }
        all_bread_stable = bool(
            evaluation.get("stable") is True
            and all(item["stable"] for item in non_target_stability.values())
        )
        consecutive_stable_checks = (
            consecutive_stable_checks + 1 if all_bread_stable else 0
        )
        settle_samples.append(
            {
                "frames": settle_frames,
                "stable": evaluation.get("stable"),
                "speed_m_s": evaluation.get("speed_m_s"),
                "angular_speed_rad_s": evaluation.get("angular_speed_rad_s"),
                "non_target_bread_stability": non_target_stability,
                "all_bread_stable": all_bread_stable,
                "consecutive_stable_checks": consecutive_stable_checks,
            }
        )
    quality["post_retreat_settle"] = {
        "minimum_frames": transfer_strategy.post_retreat_settle_frames,
        "maximum_frames": configured_settle_max_frames,
        "actual_frames": settle_frames,
        "required_stable_checks": required_stable_checks,
        "consecutive_stable_checks": consecutive_stable_checks,
        "adaptive_after_slider_raise_only": (
            transfer_strategy.adaptive_settle_after_slider_raise_only
        ),
        "slider_was_raised": slider_was_raised,
        "samples": settle_samples,
    }
    if (
        failure_reason is None
        and adaptive_settle
        and step.target.endswith("_container")
        and consecutive_stable_checks
        < required_stable_checks
    ):
        failure_reason = "bread_settle_not_sustained"
    if failure_reason is None and not evaluation["success"]:
        failure_reason = "bread_target_not_satisfied"
    if getattr(monitor, "pre_release_loss", False) and failure_reason is None:
        failure_reason = "bread_lost_before_release"
    entry_pad_axis_summary = _entry_pad_axis_summary(monitor)
    if entry_pad_axis_summary is not None:
        quality["entry_pad_axis_gate"] = entry_pad_axis_summary
    world_pose_summary = getattr(monitor, "world_pose_summary", None)
    if world_pose_summary is not None:
        quality["world_pose_gate"] = world_pose_summary()
    deactivate = getattr(monitor, "deactivate_bread", None)
    if deactivate is not None:
        deactivate()
    return PrimitiveExecutionResult(
        step_index=plan.step_index,
        kind=step.kind,
        success=failure_reason is None,
        failure_reason=failure_reason,
        stage_results=tuple(stage_results),
        quality=quality,
        evaluation=evaluation,
        terminal_qpos_rad=tuple(float(value) for value in arm.qpos()),
    )


def execute_mechanism_motion(
    env: ToasterEnv,
    arm: Arm,
    plan: PrimitivePlan,
    monitor: Any,
) -> PrimitiveExecutionResult:
    if not isinstance(plan.step, (PressSwitch, MoveSlider)):
        raise TypeError("execute_mechanism_motion requires a mechanism step")
    initial_state = capture_task_state(env)
    waypoints = list(plan.waypoints[1:])
    stage_results = []
    failure_reason: str | None = None
    for waypoint in waypoints:
        try:
            stage_results.append(_move_waypoint(arm, monitor, plan, waypoint))
        except LiveEdgeCollisionError as error:
            stage_results.append(
                {
                    "stage": error.stage,
                    "live_edge_collision": True,
                    "contacts": list(error.contacts),
                }
            )
            failure_reason = "live_edge_collision"
            break
    arm.step_frames(_even_frames(SETTLE_FRAMES, arm.action_hold_frames))
    evaluation = evaluate_step(env, plan.step, initial_state=initial_state)
    if failure_reason is None and not evaluation["success"]:
        failure_reason = "mechanism_transition_failed"
    return PrimitiveExecutionResult(
        step_index=plan.step_index,
        kind=plan.step.kind,
        success=failure_reason is None,
        failure_reason=failure_reason,
        stage_results=tuple(stage_results),
        quality={},
        evaluation=evaluation,
        terminal_qpos_rad=tuple(float(value) for value in arm.qpos()),
    )


def execute_primitive(
    env: ToasterEnv,
    arm: Arm,
    plan: PrimitivePlan,
    monitor: Any,
) -> PrimitiveExecutionResult:
    if isinstance(plan.step, BreadTransfer):
        return execute_bread_transfer(env, arm, plan, monitor)
    return execute_mechanism_motion(env, arm, plan, monitor)


__all__ = [
    "LiveEdgeCollisionError",
    "PrimitiveExecutionResult",
    "execute_bread_transfer",
    "execute_mechanism_motion",
    "execute_primitive",
]
