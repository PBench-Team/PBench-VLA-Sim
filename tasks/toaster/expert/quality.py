"""Task-local grasp retention and intended-contact criteria for toaster."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

from tasks.toaster.instance import (
    BREAD_GEOM_BY_ID,
    SLIDER_JOINT_NAME,
    SWITCH_GEOM_BY_COLOR,
)

if TYPE_CHECKING:
    from tasks.common.arm import Arm

MINIMUM_INITIAL_CONTACT_FORCE_N = 0.5
MINIMUM_ACQUISITION_FORCE_N = 3.0
MINIMUM_TRANSPORT_FORCE_N = 2.9
MINIMUM_CONTACT_NORMAL_ALIGNMENT = 0.8
MINIMUM_PAD_AXIS_ALIGNMENT = 0.9
MINIMUM_TRANSPORT_PAD_AXIS_ALIGNMENT = 0.70
MAXIMUM_GRIPPER_PENETRATION_M = 0.005
MAXIMUM_ATTACHED_ENVIRONMENT_PENETRATION_M = 0.005
MAXIMUM_SOURCE_EXTRACTION_ENVIRONMENT_PENETRATION_M = 0.006
# Printed guides may touch and steer a held slice up to the existing global
# bread penetration limit; hard walls remain collision checked.
MAXIMUM_GUIDED_INSERTION_ENVIRONMENT_PENETRATION_M = 0.005
BREAD_LARGE_FACE_SLAB_HALF_WIDTH_M = 0.003
BREAD_LARGE_FACE_INSET_MARGIN_M = 0.001
BREAD_INTENDED_PAD_FACE_INSET_MARGIN_M = 0.00025
_BREAD_FACE_NUMERIC_TOLERANCE = 1e-12
# MuJoCo's contact point on a triangulated/box edge varies by a few tens of
# microns across adjacent time steps.  Apply this only to contact location,
# never to the 5 mm penetration or force/alignment safety limits.
_BREAD_CONTACT_POSITION_TOLERANCE_M = 7.5e-5
PRE_RELEASE_LOSS_GAP_FRAMES = 3
UNEXPECTED_CONTACT_DEPTH_TOLERANCE_M = 1e-5
LIVE_EDGE_MAXIMUM_JOINT_STEP_RAD = 0.01

INTENDED_STATIC_PAD_GEOMS = (
    "fixed_jaw_box4",
    "fixed_jaw_box5",
    "fixed_jaw_box6",
    "fixed_jaw_box7",
)
INTENDED_MOVING_PAD_GEOMS = (
    "moving_jaw_box2",
    "moving_jaw_box3",
)
_INTENDED_PAD_GEOM_NAMES = frozenset(
    (*INTENDED_STATIC_PAD_GEOMS, *INTENDED_MOVING_PAD_GEOMS)
)

_BREAD_BOTH_PAD_STAGES = frozenset(
    {
        "grasp_close",
        "source_clearance",
        "lift",
        "source_departure",
        "insertion_hover",
        "release",
    }
)
_BREAD_AUXILIARY_LARGE_FACE_STAGES = frozenset(
    {
        "grasp_entry",
        "grasp_seating",
        "grasp_close",
        "source_clearance",
        "lift",
        "source_departure",
        "insertion_hover",
        "release",
        "retreat",
    }
)
_BREAD_ENTRY_PAD_AXIS_STAGES = frozenset(
    {
        "grasp_entry_1",
        "grasp_entry_2",
        "grasp_entry",
        "grasp_seating",
        "grasp_close",
    }
)
_SWITCH_CONTACT_STAGE_TOKENS = frozenset({"press", "strike", "switch"})
_SLIDER_CONTACT_STAGE_TOKENS = frozenset({"slider", "push", "pull", "move"})


@dataclass(frozen=True)
class AcquisitionObservation:
    """Measurements immediately after contact-controlled face closure."""

    contact_close_succeeded: bool
    fixed_contact_valid: bool
    moving_contact_valid: bool
    fixed_force_n: float
    moving_force_n: float
    fixed_normal_alignment: float
    moving_normal_alignment: float
    maximum_penetration_m: float
    # Default preserves compatibility with the older desk/tic-tac-toe quality
    # observation constructor while toaster callers record this stricter axis.
    pad_axis_alignment: float = 1.0
    opposing_normal_alignment: float = 1.0

    @property
    def valid(self) -> bool:
        return acquisition_failure_reason(self) is None


@dataclass(frozen=True)
class BreadLargeFaceObservation:
    """Geometry-only classification of one contact on a bread collision box."""

    local_contact_point_m: tuple[float, float, float]
    signed_face: int
    local_outward_normal: tuple[float, float, float]
    signed_normal_alignment: float
    normal_alignment: float
    face_plane_error_m: float
    in_face_slab: bool
    x_clearance_m: float
    z_clearance_m: float
    inside_face_inset: bool
    penetration_m: float
    valid: bool
    failure_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bread_local_contact_point_m": list(self.local_contact_point_m),
            "bread_signed_face": self.signed_face,
            "bread_signed_face_name": "+Y" if self.signed_face > 0 else "-Y",
            "bread_local_outward_normal": list(self.local_outward_normal),
            "bread_signed_normal_alignment": self.signed_normal_alignment,
            "bread_normal_alignment": self.normal_alignment,
            "bread_face_plane_error_m": self.face_plane_error_m,
            "bread_in_face_slab": self.in_face_slab,
            "bread_face_x_clearance_m": self.x_clearance_m,
            "bread_face_z_clearance_m": self.z_clearance_m,
            "bread_inside_face_inset": self.inside_face_inset,
            "bread_contact_penetration_m": self.penetration_m,
            "bread_large_face_valid": self.valid,
            "bread_large_face_failure_reason": self.failure_reason,
        }


@dataclass
class PreReleaseContactTracker:
    """Reject a real detach while tolerating one or two noisy frames."""

    loss_gap_frames: int = PRE_RELEASE_LOSS_GAP_FRAMES
    current_gap_frames: int = 0
    maximum_gap_frames: int = 0
    pre_release_loss: bool = False
    failure_stage: str | None = None

    def __post_init__(self) -> None:
        if self.loss_gap_frames < 1:
            raise ValueError("loss_gap_frames must be positive")

    def observe(self, *, has_robot_contact: bool, stage: str) -> None:
        if has_robot_contact:
            self.current_gap_frames = 0
            return
        self.current_gap_frames += 1
        self.maximum_gap_frames = max(self.maximum_gap_frames, self.current_gap_frames)
        if (
            not self.pre_release_loss
            and self.current_gap_frames >= self.loss_gap_frames
        ):
            self.pre_release_loss = True
            self.failure_stage = stage


@dataclass
class RetentionQualityTracker:
    """Debounce transient pad-quality noise while locking physical violations."""

    loss_gap_frames: int = PRE_RELEASE_LOSS_GAP_FRAMES
    minimum_pad_axis_threshold: float = MINIMUM_TRANSPORT_PAD_AXIS_ALIGNMENT
    checked_frames: int = 0
    valid_frames: int = 0
    current_invalid_frames: int = 0
    maximum_invalid_frames: int = 0
    failure_reason: str | None = None
    failure_stage: str | None = None
    minimum_fixed_force_n: float | None = None
    minimum_moving_force_n: float | None = None
    minimum_fixed_normal_alignment: float | None = None
    minimum_moving_normal_alignment: float | None = None
    minimum_pad_axis_alignment: float | None = None
    minimum_opposing_normal_alignment: float | None = None
    maximum_penetration_m: float = 0.0
    _pending_reason: str | None = None

    def __post_init__(self) -> None:
        if self.loss_gap_frames < 1:
            raise ValueError("loss_gap_frames must be positive")
        if not 0.0 < self.minimum_pad_axis_threshold <= 1.0:
            raise ValueError("minimum_pad_axis_threshold must be in (0, 1]")

    @staticmethod
    def _minimum(current: float | None, value: float) -> float:
        return value if current is None else min(current, value)

    def observe(self, observation: AcquisitionObservation, *, stage: str) -> None:
        self.checked_frames += 1
        self.minimum_fixed_force_n = self._minimum(
            self.minimum_fixed_force_n, observation.fixed_force_n
        )
        self.minimum_moving_force_n = self._minimum(
            self.minimum_moving_force_n, observation.moving_force_n
        )
        self.minimum_fixed_normal_alignment = self._minimum(
            self.minimum_fixed_normal_alignment,
            observation.fixed_normal_alignment,
        )
        self.minimum_moving_normal_alignment = self._minimum(
            self.minimum_moving_normal_alignment,
            observation.moving_normal_alignment,
        )
        self.minimum_pad_axis_alignment = self._minimum(
            self.minimum_pad_axis_alignment, observation.pad_axis_alignment
        )
        self.minimum_opposing_normal_alignment = self._minimum(
            self.minimum_opposing_normal_alignment,
            observation.opposing_normal_alignment,
        )
        self.maximum_penetration_m = max(
            self.maximum_penetration_m, observation.maximum_penetration_m
        )

        reason = acquisition_failure_reason(
            observation,
            minimum_pad_axis_alignment=self.minimum_pad_axis_threshold,
            minimum_force_n=MINIMUM_TRANSPORT_FORCE_N,
        )
        if observation.maximum_penetration_m > MAXIMUM_GRIPPER_PENETRATION_M:
            if self.failure_reason is None:
                self.failure_reason = "excessive_penetration"
                self.failure_stage = stage
            return
        if reason is None:
            self.valid_frames += 1
            self.current_invalid_frames = 0
            self._pending_reason = None
            return

        self.current_invalid_frames += 1
        self.maximum_invalid_frames = max(
            self.maximum_invalid_frames, self.current_invalid_frames
        )
        if self._pending_reason is None:
            self._pending_reason = reason
        if (
            self.failure_reason is None
            and self.current_invalid_frames >= self.loss_gap_frames
        ):
            self.failure_reason = self._pending_reason
            self.failure_stage = stage

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.failure_reason is None,
            "checked_frames": self.checked_frames,
            "valid_frames": self.valid_frames,
            "current_invalid_frames": self.current_invalid_frames,
            "maximum_invalid_frames": self.maximum_invalid_frames,
            "failure_reason": self.failure_reason,
            "failure_stage": self.failure_stage,
            "minimum_fixed_force_n": self.minimum_fixed_force_n,
            "minimum_moving_force_n": self.minimum_moving_force_n,
            "minimum_fixed_normal_alignment": (self.minimum_fixed_normal_alignment),
            "minimum_moving_normal_alignment": (self.minimum_moving_normal_alignment),
            "minimum_pad_axis_alignment": self.minimum_pad_axis_alignment,
            "minimum_pad_axis_threshold": self.minimum_pad_axis_threshold,
            "minimum_opposing_normal_alignment": (
                self.minimum_opposing_normal_alignment
            ),
            "maximum_penetration_m": self.maximum_penetration_m,
            "loss_gap_frames": self.loss_gap_frames,
        }


@dataclass
class BreadEntryPadAxisTracker:
    """Latch the first live pad-axis violation during face entry."""

    threshold: float = MINIMUM_PAD_AXIS_ALIGNMENT
    sample_count: int = 0
    minimum_value: float | None = None
    failure_reason: str | None = None
    failure_stage: str | None = None
    failure_value: float | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.threshold) or not 0.0 < self.threshold <= 1.0:
            raise ValueError("threshold must be finite and in (0, 1]")

    def observe(self, value: float, *, stage: str) -> None:
        alignment = float(value)
        if not np.isfinite(alignment) or not 0.0 <= alignment <= 1.0 + 1e-12:
            raise ValueError("pad-axis alignment must be finite and in [0, 1]")
        alignment = min(alignment, 1.0)
        self.sample_count += 1
        self.minimum_value = (
            alignment
            if self.minimum_value is None
            else min(self.minimum_value, alignment)
        )
        if self.failure_reason is None and alignment < self.threshold:
            self.failure_reason = "entry_pad_axis_misaligned"
            self.failure_stage = stage
            self.failure_value = alignment

    def fail_unavailable(self, *, stage: str) -> None:
        if self.failure_reason is None:
            self.failure_reason = "entry_pad_axis_unavailable"
            self.failure_stage = stage
            self.failure_value = None

    def failure(self) -> dict[str, Any] | None:
        if self.failure_reason is None:
            return None
        return {
            "reason": self.failure_reason,
            "stage": self.failure_stage,
            "value": self.failure_value,
            "threshold": self.threshold,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.failure_reason is None,
            "sample_count": self.sample_count,
            "minimum_value": self.minimum_value,
            "threshold": self.threshold,
            "failure_reason": self.failure_reason,
            "failure_stage": self.failure_stage,
            "failure_value": self.failure_value,
        }


def _named_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    item_id = int(mujoco.mj_name2id(model, kind, name))
    if item_id < 0:
        raise KeyError(f"MuJoCo object {name!r} is missing")
    return item_id


def intended_pad_geoms(model: mujoco.MjModel) -> dict[str, frozenset[int]]:
    """Return only the flat pad geoms permitted to acquire bread."""

    result: dict[str, frozenset[int]] = {}
    for side, names in {
        "static": INTENDED_STATIC_PAD_GEOMS,
        "moving": INTENDED_MOVING_PAD_GEOMS,
    }.items():
        ids = tuple(
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
            for name in names
        )
        if any(geom < 0 for geom in ids):
            missing = [name for name, geom in zip(names, ids, strict=True) if geom < 0]
            raise RuntimeError(f"missing intended {side} gripper geoms: {missing}")
        result[side] = frozenset(ids)
    return result


def auxiliary_gripper_bread_contact_geoms(
    model: mujoco.MjModel,
) -> frozenset[int]:
    """Gripper geoms eligible for active-bread surface classification.

    Specified planar pads are intentionally included.  Exact pair metadata
    identifies their stage/side but never bypasses the local large-face gate.
    """

    return _collision_geoms_for_bodies(
        model,
        _descendant_body_ids(model, "gripper"),
    )


def _unit_axis(axis: Sequence[float] | np.ndarray, field_name: str) -> np.ndarray:
    result = np.asarray(axis, dtype=float)
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{field_name} must be a finite 3-vector")
    norm = float(np.linalg.norm(result))
    if norm <= 1e-12:
        raise ValueError(f"{field_name} must be non-zero")
    return result / norm


def classify_bread_large_face_contact(
    local_contact_point_m: Sequence[float] | np.ndarray,
    local_outward_normal: Sequence[float] | np.ndarray,
    bread_half_extents_m: Sequence[float] | np.ndarray,
    *,
    penetration_m: float,
    face_slab_half_width_m: float = BREAD_LARGE_FACE_SLAB_HALF_WIDTH_M,
    face_inset_margin_m: float = BREAD_LARGE_FACE_INSET_MARGIN_M,
    minimum_normal_alignment: float = MINIMUM_CONTACT_NORMAL_ALIGNMENT,
    maximum_penetration_m: float = MAXIMUM_GRIPPER_PENETRATION_M,
    require_normal_alignment: bool = True,
) -> BreadLargeFaceObservation:
    """Classify a contact against the interior of a bread ``local +/-Y`` face.

    The point and outward normal must already be expressed in the bread
    collision geom frame.  An inset in local X rejects ambiguous contacts at
    the narrow side edges.  Local Z is diagnostic only: contact at the bread's
    top or bottom edge is permitted because it is part of the intended grasp
    closure.  ``require_normal_alignment=False`` is reserved for auxiliary
    gripper contact, where the normal of a sharp top/bottom edge is ambiguous.

    Specified-pad force and alignment remain separate acquisition/retention
    gates.  This geometric classifier is used only for auxiliary robot contact
    with the active bread during explicitly contact-bearing phases.
    """

    point = np.asarray(local_contact_point_m, dtype=float)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError("local_contact_point_m must be a finite 3-vector")
    normal = _unit_axis(local_outward_normal, "local_outward_normal")
    half_extents = np.asarray(bread_half_extents_m, dtype=float)
    if (
        half_extents.shape != (3,)
        or not np.all(np.isfinite(half_extents))
        or np.any(half_extents <= 0.0)
    ):
        raise ValueError("bread_half_extents_m must contain three positive values")
    if not np.isfinite(penetration_m) or penetration_m < 0.0:
        raise ValueError("penetration_m must be finite and non-negative")
    if (
        not np.isfinite(face_slab_half_width_m)
        or face_slab_half_width_m < 0.0
        or face_slab_half_width_m >= float(half_extents[1])
    ):
        raise ValueError(
            "face_slab_half_width_m must be finite, non-negative, and "
            "smaller than bread half-Y"
        )
    if (
        not np.isfinite(face_inset_margin_m)
        or face_inset_margin_m < 0.0
        or face_inset_margin_m >= float(half_extents[0])
    ):
        raise ValueError(
            "face_inset_margin_m must be finite, non-negative, and smaller "
            "than the local X half extent"
        )
    if (
        not np.isfinite(minimum_normal_alignment)
        or not 0.0 <= minimum_normal_alignment <= 1.0
    ):
        raise ValueError("minimum_normal_alignment must be in [0, 1]")
    if not np.isfinite(maximum_penetration_m) or maximum_penetration_m < 0.0:
        raise ValueError("maximum_penetration_m must be finite and non-negative")
    if not isinstance(require_normal_alignment, bool):
        raise TypeError("require_normal_alignment must be a bool")

    signed_face = 1 if float(point[1]) >= 0.0 else -1
    signed_normal_alignment = signed_face * float(normal[1])
    normal_alignment = abs(float(normal[1]))
    face_plane_error_m = abs(abs(float(point[1])) - float(half_extents[1]))
    in_face_slab = (
        face_plane_error_m
        <= face_slab_half_width_m + _BREAD_CONTACT_POSITION_TOLERANCE_M
    )
    x_clearance_m = float(half_extents[0]) - abs(float(point[0]))
    z_clearance_m = float(half_extents[2]) - abs(float(point[2]))
    inside_face_inset = (
        x_clearance_m + _BREAD_CONTACT_POSITION_TOLERANCE_M >= face_inset_margin_m
    )

    failure_reason: str | None = None
    if penetration_m > maximum_penetration_m + _BREAD_FACE_NUMERIC_TOLERANCE:
        failure_reason = "excessive_penetration"
    elif not in_face_slab:
        failure_reason = "outside_large_face_slab"
    elif not inside_face_inset:
        failure_reason = "outside_large_face_interior"
    elif require_normal_alignment and (
        signed_normal_alignment + _BREAD_FACE_NUMERIC_TOLERANCE
        < minimum_normal_alignment
    ):
        failure_reason = "large_face_normal_misaligned"

    return BreadLargeFaceObservation(
        local_contact_point_m=tuple(float(value) for value in point),
        signed_face=signed_face,
        local_outward_normal=tuple(float(value) for value in normal),
        signed_normal_alignment=signed_normal_alignment,
        normal_alignment=normal_alignment,
        face_plane_error_m=face_plane_error_m,
        in_face_slab=in_face_slab,
        x_clearance_m=x_clearance_m,
        z_clearance_m=z_clearance_m,
        inside_face_inset=inside_face_inset,
        penetration_m=float(penetration_m),
        valid=failure_reason is None,
        failure_reason=failure_reason,
    )


def pad_axis_alignment(
    pad_axis: Sequence[float] | np.ndarray,
    bread_thickness_axis: Sequence[float] | np.ndarray,
) -> float:
    """Return sign-invariant alignment of closure and bread thickness axes."""

    pad = _unit_axis(pad_axis, "pad_axis")
    thickness = _unit_axis(bread_thickness_axis, "bread_thickness_axis")
    return abs(float(np.dot(pad, thickness)))


def opposing_contact_alignment(
    fixed_normal: Sequence[float] | np.ndarray,
    moving_normal: Sequence[float] | np.ndarray,
    bread_thickness_axis: Sequence[float] | np.ndarray,
) -> float:
    """Score whether two bread-surface normals oppose along local thickness."""

    fixed = _unit_axis(fixed_normal, "fixed_normal")
    moving = _unit_axis(moving_normal, "moving_normal")
    thickness = _unit_axis(bread_thickness_axis, "bread_thickness_axis")
    fixed_signed = float(np.dot(fixed, thickness))
    moving_signed = float(np.dot(moving, thickness))
    if fixed_signed * moving_signed >= 0.0:
        return 0.0
    return min(abs(fixed_signed), abs(moving_signed))


def bread_thickness_axis(arm: Arm, body_name: str) -> np.ndarray:
    body = _named_id(arm.m, mujoco.mjtObj.mjOBJ_BODY, body_name)
    rotation = np.asarray(arm.d.xmat[body], dtype=float).reshape(3, 3)
    return rotation[:, 1].copy()


def observe_acquisition(
    arm: Arm,
    body_name: str,
    pinch_axis: Sequence[float] | np.ndarray | None = None,
    *,
    contact_close_succeeded: bool,
    maximum_penetration_m: float,
) -> AcquisitionObservation:
    """Measure opposing, force-bearing pad contacts on both large bread faces.

    Force and normal metrics for one pad side always come from the same
    contact.  A specified-pad pair is not enough by itself: its contact point
    and outward normal must also pass the active bread collision geom's local
    ``+/-Y`` large-face classifier.
    """

    if not np.isfinite(maximum_penetration_m) or maximum_penetration_m < 0.0:
        raise ValueError("maximum_penetration_m must be finite and non-negative")
    axis = _unit_axis(
        bread_thickness_axis(arm, body_name) if pinch_axis is None else pinch_axis,
        "bread_thickness_axis",
    )
    target_geoms = arm.body_geoms(body_name)
    pads = intended_pad_geoms(arm.m)
    contact_found = {"static": False, "moving": False}
    force_n = {"static": 0.0, "moving": 0.0}
    alignment = {"static": 0.0, "moving": 0.0}
    signed_alignment = {"static": 0.0, "moving": 0.0}
    contact_force = np.zeros(6)
    for index in range(arm.d.ncon):
        contact = arm.d.contact[index]
        pair = {int(contact.geom1), int(contact.geom2)}
        if not pair & target_geoms:
            continue
        side = next((name for name, geoms in pads.items() if pair & geoms), None)
        if side is None:
            continue
        surface = classify_active_bread_surface_contact(
            arm.m,
            arm.d,
            contact,
            active_bread_target=body_name,
        )
        if surface is None or not surface.valid:
            continue
        mujoco.mj_contactForce(arm.m, arm.d, index, contact_force)
        normal_force = abs(float(contact_force[0]))
        signed = surface.signed_face * surface.signed_normal_alignment
        normal_alignment = surface.signed_normal_alignment
        contact_found[side] = True
        if normal_force > force_n[side] or (
            normal_force == force_n[side] and normal_alignment > alignment[side]
        ):
            force_n[side] = normal_force
            alignment[side] = normal_alignment
            signed_alignment[side] = signed
    return AcquisitionObservation(
        contact_close_succeeded=bool(contact_close_succeeded),
        fixed_contact_valid=bool(
            contact_found["static"]
            and force_n["static"] >= MINIMUM_ACQUISITION_FORCE_N
            and alignment["static"] >= MINIMUM_CONTACT_NORMAL_ALIGNMENT
        ),
        moving_contact_valid=bool(
            contact_found["moving"]
            and force_n["moving"] >= MINIMUM_ACQUISITION_FORCE_N
            and alignment["moving"] >= MINIMUM_CONTACT_NORMAL_ALIGNMENT
        ),
        fixed_force_n=force_n["static"],
        moving_force_n=force_n["moving"],
        fixed_normal_alignment=alignment["static"],
        moving_normal_alignment=alignment["moving"],
        pad_axis_alignment=pad_axis_alignment(arm.pad_axis(), axis),
        maximum_penetration_m=float(maximum_penetration_m),
        opposing_normal_alignment=(
            min(abs(signed_alignment["static"]), abs(signed_alignment["moving"]))
            if signed_alignment["static"] * signed_alignment["moving"] < 0.0
            else 0.0
        ),
    )


def acquisition_failure_reason(
    observation: AcquisitionObservation,
    *,
    minimum_pad_axis_alignment: float = MINIMUM_PAD_AXIS_ALIGNMENT,
    minimum_force_n: float = MINIMUM_ACQUISITION_FORCE_N,
) -> str | None:
    """Return a stable reject code for invalid grasp acquisition."""

    if not 0.0 < minimum_pad_axis_alignment <= 1.0:
        raise ValueError("minimum_pad_axis_alignment must be in (0, 1]")
    if not np.isfinite(minimum_force_n) or minimum_force_n <= 0.0:
        raise ValueError("minimum_force_n must be finite and positive")

    if (
        not observation.contact_close_succeeded
        or observation.fixed_force_n < minimum_force_n
        or observation.moving_force_n < minimum_force_n
    ):
        return "no_opposing_pad_contact"
    if (
        observation.fixed_normal_alignment < MINIMUM_CONTACT_NORMAL_ALIGNMENT
        or observation.moving_normal_alignment < MINIMUM_CONTACT_NORMAL_ALIGNMENT
    ):
        return "non_face_contact"
    if observation.opposing_normal_alignment < MINIMUM_CONTACT_NORMAL_ALIGNMENT:
        return "non_antipodal_face_contact"
    if observation.pad_axis_alignment < minimum_pad_axis_alignment:
        return "misaligned_pad_axis"
    if observation.maximum_penetration_m > MAXIMUM_GRIPPER_PENETRATION_M:
        return "excessive_penetration"
    return None


def _descendant_body_ids(model: mujoco.MjModel, root_name: str) -> set[int]:
    root = _named_id(model, mujoco.mjtObj.mjOBJ_BODY, root_name)
    result: set[int] = set()
    for body in range(model.nbody):
        cursor = body
        while cursor > 0:
            if cursor == root:
                result.add(body)
                break
            cursor = int(model.body_parentid[cursor])
    return result


def _collision_geoms_for_bodies(
    model: mujoco.MjModel, bodies: set[int]
) -> frozenset[int]:
    return frozenset(
        geom
        for geom in range(model.ngeom)
        if int(model.geom_bodyid[geom]) in bodies and model.geom_contype[geom] != 0
    )


def _stage_has_token(stage: str, tokens: frozenset[str]) -> bool:
    normalized = stage.lower().replace("-", "_")
    return any(token in normalized for token in tokens)


def bread_contact_pad_sides(stage: str) -> frozenset[str]:
    """Return the exact intended pad sides permitted in one bread phase."""

    normalized = stage.lower().replace("-", "_")
    if normalized.startswith("bread_"):
        normalized = normalized.removeprefix("bread_")
    if normalized in {"grasp_entry", "grasp_seating"}:
        return frozenset({"static"})
    if (
        normalized in _BREAD_BOTH_PAD_STAGES
        or (
            normalized.startswith("lift_")
            and normalized.removeprefix("lift_").isdecimal()
        )
        or (
            normalized.startswith("carry_")
            and normalized.removeprefix("carry_").isdecimal()
        )
        or (
            normalized.startswith("placement_alignment_")
            and normalized.removeprefix("placement_alignment_").isdecimal()
        )
        or (
            normalized.startswith("insertion_")
            and normalized.removeprefix("insertion_").isdecimal()
        )
        or (
            normalized.startswith("insertion_approach_")
            and normalized.removeprefix("insertion_approach_").isdecimal()
        )
        or (
            normalized.startswith("insertion_alignment_")
            and normalized.removeprefix("insertion_alignment_").isdecimal()
        )
        or normalized == "leading_point_align"
        or (
            normalized.startswith("leading_point_insert_")
            and normalized.removeprefix("leading_point_insert_").isdecimal()
        )
        or (
            normalized.startswith("retreat_")
            and normalized.removeprefix("retreat_").isdecimal()
        )
    ):
        return frozenset({"static", "moving"})
    return frozenset()


def bread_entry_pad_axis_gate_required(stage: str) -> bool:
    """Whether live pad-axis alignment is mandatory for this acquisition frame.

    The strict-onset waypoint is deliberately excluded.  The executor changes
    to a destination waypoint's stage before commanding its edge, so enabling
    the gate at ``acquisition_strict_onset`` would incorrectly judge the
    preceding relaxed edge.  Enabling it at the first numbered face advance
    samples the already-reached strict-onset endpoint, then every control frame
    through face advance, final entry, dynamic closure, and its post-close
    hold.
    """

    normalized = stage.lower().replace("-", "_")
    if normalized.startswith("bread_"):
        normalized = normalized.removeprefix("bread_")
    if normalized in _BREAD_ENTRY_PAD_AXIS_STAGES:
        return True
    prefix = "acquisition_face_advance_"
    return normalized.startswith(prefix) and normalized.removeprefix(prefix).isdecimal()


def bread_auxiliary_large_face_contact_allowed(stage: str) -> bool:
    """Whether a phase may tolerate validated auxiliary active-bread contact.

    Numbered and final grasp-entry stages may use this classifier because the
    physical gripper can meet a valid large face before the nominal endpoint.
    Numbered entry stages still receive no exact-pad fast-path pairs: every
    contact there must pass this per-contact surface check.
    """

    normalized = stage.lower().replace("-", "_")
    if normalized.startswith("bread_"):
        normalized = normalized.removeprefix("bread_")
    return bool(
        normalized in _BREAD_AUXILIARY_LARGE_FACE_STAGES
        or (
            normalized.startswith("lift_")
            and normalized.removeprefix("lift_").isdecimal()
        )
        or (
            normalized.startswith("acquisition_face_advance_")
            and normalized.removeprefix("acquisition_face_advance_").isdecimal()
        )
        or (
            normalized.startswith("grasp_entry_")
            and normalized.removeprefix("grasp_entry_").isdecimal()
        )
        or (
            normalized.startswith("carry_")
            and normalized.removeprefix("carry_").isdecimal()
        )
        or (
            normalized.startswith("placement_alignment_")
            and normalized.removeprefix("placement_alignment_").isdecimal()
        )
        or (
            normalized.startswith("insertion_")
            and normalized.removeprefix("insertion_").isdecimal()
        )
        or (
            normalized.startswith("insertion_approach_")
            and normalized.removeprefix("insertion_approach_").isdecimal()
        )
        or (
            normalized.startswith("insertion_alignment_")
            and normalized.removeprefix("insertion_alignment_").isdecimal()
        )
        or normalized == "leading_point_align"
        or (
            normalized.startswith("leading_point_insert_")
            and normalized.removeprefix("leading_point_insert_").isdecimal()
        )
        or (
            normalized.startswith("retreat_")
            and normalized.removeprefix("retreat_").isdecimal()
        )
    )


def _bread_collision_geom_for_target(
    model: mujoco.MjModel,
    target: str | None,
) -> int | None:
    if target is None:
        return None
    bread_geom_name: str | None = None
    if target in BREAD_GEOM_BY_ID:
        bread_geom_name = BREAD_GEOM_BY_ID[target]
    elif target.startswith("toaster_bread_"):
        candidate = (
            f"{target}_collision" if not target.endswith("_collision") else target
        )
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, candidate) >= 0:
            bread_geom_name = candidate
    if bread_geom_name is None:
        return None
    return _named_id(model, mujoco.mjtObj.mjOBJ_GEOM, bread_geom_name)


def bread_contact_allowlist(
    model: mujoco.MjModel,
    *,
    stage: str,
    target: str | None,
) -> frozenset[tuple[int, int]]:
    """Return exact ``(intended pad geom, active bread geom)`` pairs."""

    sides = bread_contact_pad_sides(stage)
    if not sides or target is None:
        return frozenset()
    target_geom = _bread_collision_geom_for_target(model, target)
    if target_geom is None:
        return frozenset()
    pad_groups = intended_pad_geoms(model)
    return frozenset(
        (robot_geom, target_geom) for side in sides for robot_geom in pad_groups[side]
    )


def intended_contact_allowlist(
    model: mujoco.MjModel,
    *,
    stage: str,
    target: str | None,
) -> frozenset[tuple[int, int]]:
    """Return ``(robot_geom, target_geom)`` pairs allowed for this stage.

    Bread pairs returned here are designated pad/stage metadata only: even an
    exact pair must pass the per-contact local large-face gate in
    :func:`unexpected_robot_contacts`.  Numbered entry has no designated pairs,
    but every gripper contact can still pass through that same surface gate.
    Pregrasp, transit, and retreat permit no bread contact.
    Closed-gripper switch/slider operations may use any collision geom in the
    gripper subtree, but only against the requested mechanism geom.
    """

    if target is None:
        return frozenset()
    if bread_allowed := bread_contact_allowlist(model, stage=stage, target=target):
        return bread_allowed

    switch_geom_name: str | None = None
    if target in SWITCH_GEOM_BY_COLOR:
        switch_geom_name = SWITCH_GEOM_BY_COLOR[target]
    elif target in SWITCH_GEOM_BY_COLOR.values():
        switch_geom_name = target
    if switch_geom_name is not None and _stage_has_token(
        stage, _SWITCH_CONTACT_STAGE_TOKENS
    ):
        target_geom = _named_id(model, mujoco.mjtObj.mjOBJ_GEOM, switch_geom_name)
        gripper_geoms = _collision_geoms_for_bodies(
            model, _descendant_body_ids(model, "gripper")
        )
        return frozenset((robot_geom, target_geom) for robot_geom in gripper_geoms)

    if target in {
        "slider",
        SLIDER_JOINT_NAME,
        "toaster_slider_handle_collision",
    } and _stage_has_token(stage, _SLIDER_CONTACT_STAGE_TOKENS):
        target_geom = _named_id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "toaster_slider_handle_collision"
        )
        gripper_geoms = _collision_geoms_for_bodies(
            model, _descendant_body_ids(model, "gripper")
        )
        return frozenset((robot_geom, target_geom) for robot_geom in gripper_geoms)
    return frozenset()


def classify_active_bread_surface_contact(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    contact: Any,
    *,
    active_bread_target: str | None,
    require_normal_alignment: bool = True,
) -> BreadLargeFaceObservation | None:
    """Classify one contact with the active bread collision geom.

    ``None`` means the contact is not with the requested active bread.  Stage
    authorization remains a separate check so rejected early-phase contacts
    can still carry complete surface diagnostics.
    """

    bread_geom = _bread_collision_geom_for_target(model, active_bread_target)
    if bread_geom is None or bread_geom not in {
        int(contact.geom1),
        int(contact.geom2),
    }:
        return None

    rotation = np.asarray(data.geom_xmat[bread_geom], dtype=float).reshape(3, 3)
    position = np.asarray(data.geom_xpos[bread_geom], dtype=float)
    world_contact_point = np.asarray(contact.pos, dtype=float)
    local_contact_point = rotation.T @ (world_contact_point - position)

    world_contact_normal = _unit_axis(
        np.asarray(contact.frame[:3], dtype=float),
        "contact_normal",
    )
    # MuJoCo's contact normal points from geom1 toward geom2.  Express it from
    # the bread toward the robot independent of contact geom ordering.
    bread_is_geom1 = int(contact.geom1) == bread_geom
    world_outward_normal = (
        world_contact_normal if bread_is_geom1 else -world_contact_normal
    )
    local_outward_normal = rotation.T @ world_outward_normal
    bread_half_extents = np.asarray(model.geom_size[bread_geom, :3], dtype=float)
    robot_geom = int(contact.geom2) if bread_is_geom1 else int(contact.geom1)
    try:
        robot_geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, robot_geom)
    except (TypeError, ValueError):
        robot_geom_name = None
    face_inset_margin_m = (
        BREAD_INTENDED_PAD_FACE_INSET_MARGIN_M
        if robot_geom_name in _INTENDED_PAD_GEOM_NAMES
        else BREAD_LARGE_FACE_INSET_MARGIN_M
    )
    return classify_bread_large_face_contact(
        local_contact_point,
        local_outward_normal,
        bread_half_extents,
        penetration_m=max(0.0, -float(contact.dist)),
        face_inset_margin_m=face_inset_margin_m,
        require_normal_alignment=require_normal_alignment,
    )


def unexpected_robot_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    stage: str,
    target: str | None,
    active_bread_target: str | None = None,
    depth_tolerance_m: float = UNEXPECTED_CONTACT_DEPTH_TOLERANCE_M,
) -> tuple[dict[str, Any], ...]:
    """Report penetrating robot/environment contacts outside the allowlist."""

    if not np.isfinite(depth_tolerance_m) or depth_tolerance_m < 0.0:
        raise ValueError("depth_tolerance_m must be finite and non-negative")
    allowed = intended_contact_allowlist(model, stage=stage, target=target)
    robot_bodies = _descendant_body_ids(model, "base")
    auxiliary_gripper_geoms = auxiliary_gripper_bread_contact_geoms(model)
    active_bread_geom = _bread_collision_geom_for_target(
        model,
        active_bread_target or target,
    )
    contacts: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for index in range(data.ncon):
        contact = data.contact[index]
        if float(contact.dist) >= -depth_tolerance_m:
            continue
        geom1, geom2 = int(contact.geom1), int(contact.geom2)
        body1, body2 = int(model.geom_bodyid[geom1]), int(model.geom_bodyid[geom2])
        robot1, robot2 = body1 in robot_bodies, body2 in robot_bodies
        if robot1 == robot2:
            continue
        robot_geom, other_geom = (geom1, geom2) if robot1 else (geom2, geom1)
        robot_geom_name = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, robot_geom)
            or f"geom_{robot_geom}"
        )
        other_geom_name = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_geom)
            or f"geom_{other_geom}"
        )
        is_active_bread_contact = (
            active_bread_geom is not None and other_geom == active_bread_geom
        )
        surface_observation = (
            classify_active_bread_surface_contact(
                model,
                data,
                contact,
                active_bread_target=(active_bread_target or target),
                require_normal_alignment=False,
            )
            if robot_geom in auxiliary_gripper_geoms
            else None
        )
        auxiliary_stage_allowed = bread_auxiliary_large_face_contact_allowed(stage)
        if (
            auxiliary_stage_allowed
            and surface_observation is not None
            and surface_observation.valid
        ):
            continue
        # Exact bread pad pairs are phase/side metadata, not a geometry bypass.
        # Non-bread mechanisms retain their ordinary exact-pair exemption.
        if (
            not is_active_bread_contact
            and surface_observation is None
            and (robot_geom, other_geom) in allowed
        ):
            continue
        key = (robot_geom, other_geom)
        if key in seen:
            continue
        seen.add(key)
        row = {
            "stage": stage,
            "target": target,
            "robot_geom": robot_geom_name,
            "other_geom": other_geom_name,
            "geom_ids": [robot_geom, other_geom],
            "depth_m": -float(contact.dist),
        }
        if surface_observation is not None:
            row.update(surface_observation.to_dict())
            row["bread_auxiliary_stage_allowed"] = auxiliary_stage_allowed
            row["bread_auxiliary_contact_failure_reason"] = (
                surface_observation.failure_reason
                if auxiliary_stage_allowed
                else "stage_disallows_auxiliary_bread_contact"
            )
        contacts.append(row)
    return tuple(contacts)


def _copy_live_data_for_edge(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> mujoco.MjData:
    """Copy all live solver state before speculative kinematic checks."""

    try:
        scratch = mujoco.MjData(model)
        mujoco.mj_copyData(scratch, model, data)
    except Exception as error:
        raise RuntimeError("live_edge_scratch_copy_failed") from error
    return scratch


def _unexpected_attached_body_environment_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    attached_body: int,
    allowed_environment_geoms: frozenset[int],
    stage: str,
    target: str | None,
    depth_tolerance_m: float = UNEXPECTED_CONTACT_DEPTH_TOLERANCE_M,
) -> tuple[dict[str, Any], ...]:
    """Reject held-body contacts except exact task-declared support geoms."""

    if not np.isfinite(depth_tolerance_m) or depth_tolerance_m < 0.0:
        raise ValueError("depth_tolerance_m must be finite and non-negative")
    attached_bodies: set[int] = set()
    for body in range(model.nbody):
        cursor = body
        while cursor > 0:
            if cursor == attached_body:
                attached_bodies.add(body)
                break
            cursor = int(model.body_parentid[cursor])
    attached_bodies.add(attached_body)
    attached_geoms = frozenset(
        geom
        for geom in range(model.ngeom)
        if int(model.geom_bodyid[geom]) in attached_bodies
    )
    robot_bodies = _descendant_body_ids(model, "base")
    robot_geoms = frozenset(
        geom
        for geom in range(model.ngeom)
        if int(model.geom_bodyid[geom]) in robot_bodies
    )
    invalid_allowed = allowed_environment_geoms & (attached_geoms | robot_geoms)
    if invalid_allowed:
        raise ValueError("attached-body allowlist must contain only environment geoms")

    contacts: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for index in range(data.ncon):
        contact = data.contact[index]
        if float(contact.dist) >= -depth_tolerance_m:
            continue
        geom1, geom2 = int(contact.geom1), int(contact.geom2)
        attached1, attached2 = geom1 in attached_geoms, geom2 in attached_geoms
        if attached1 == attached2:
            continue
        attached_geom, other_geom = (geom1, geom2) if attached1 else (geom2, geom1)
        if other_geom in robot_geoms:
            continue
        depth_m = -float(contact.dist)
        allowed_environment_contact = other_geom in allowed_environment_geoms
        normalized_stage = stage.lower().replace("-", "_").removeprefix("bread_")
        source_extraction_stage = normalized_stage in {"source_clearance", "lift"} or (
            normalized_stage.startswith("lift_")
            and normalized_stage.removeprefix("lift_").isdecimal()
        )
        maximum_allowed_penetration_m = (
            MAXIMUM_SOURCE_EXTRACTION_ENVIRONMENT_PENETRATION_M
            if source_extraction_stage
            else (
                MAXIMUM_GUIDED_INSERTION_ENVIRONMENT_PENETRATION_M
                if normalized_stage.startswith("insertion_")
                or normalized_stage.startswith("leading_point_")
                or normalized_stage == "release"
                else MAXIMUM_ATTACHED_ENVIRONMENT_PENETRATION_M
            )
        )
        if allowed_environment_contact and depth_m <= maximum_allowed_penetration_m:
            continue
        key = (attached_geom, other_geom)
        if key in seen:
            continue
        seen.add(key)
        row = {
            "contact_kind": (
                "attached_body_allowed_environment_excessive_penetration"
                if allowed_environment_contact
                else "attached_body_environment"
            ),
            "stage": stage,
            "target": target,
            "attached_geom": mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_GEOM, attached_geom
            )
            or f"geom_{attached_geom}",
            "other_geom": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_geom)
            or f"geom_{other_geom}",
            "geom_ids": [attached_geom, other_geom],
            "depth_m": depth_m,
        }
        if allowed_environment_contact:
            row.update(
                {
                    "allowed_environment_contact": True,
                    "maximum_allowed_penetration_m": (maximum_allowed_penetration_m),
                }
            )
        contacts.append(row)
    return tuple(contacts)


def unexpected_attached_body_environment_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    attached_body_name: str,
    allowed_environment_geom_names: Sequence[str] = (),
    stage: str,
    target: str | None,
) -> tuple[dict[str, Any], ...]:
    """Report live held-body contacts outside an exact environment allowlist.

    Robot contacts are deliberately ignored here: grasp/contact quality and
    robot/environment safety are checked independently.  This gate only asks
    whether the retained bread is penetrating an undeclared scene geom.
    """

    if not isinstance(attached_body_name, str) or not attached_body_name:
        raise ValueError("attached_body_name must be a non-empty string")
    if isinstance(allowed_environment_geom_names, (str, bytes)):
        raise TypeError("allowed_environment_geom_names must be a sequence of names")
    attached_body = _named_id(model, mujoco.mjtObj.mjOBJ_BODY, attached_body_name)
    allowed_environment_geoms = frozenset(
        _named_id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in allowed_environment_geom_names
    )
    return _unexpected_attached_body_environment_contacts(
        model,
        data,
        attached_body=attached_body,
        allowed_environment_geoms=allowed_environment_geoms,
        stage=stage,
        target=target,
    )


def unexpected_robot_contacts_along_edge(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot_qpos_addresses: Sequence[int] | np.ndarray,
    start_qpos: Sequence[float] | np.ndarray,
    goal_qpos: Sequence[float] | np.ndarray,
    *,
    stage: str,
    target: str | None,
    active_bread_target: str | None = None,
    attached_body_name: str | None = None,
    attached_allowed_environment_geom_names: Sequence[str] = (),
    ignore_initial_active_bread_contact_when_opening: bool = False,
    maximum_joint_step_rad: float = LIVE_EDGE_MAXIMUM_JOINT_STEP_RAD,
) -> tuple[dict[str, Any], ...]:
    """Check a commanded joint edge against the current live task state.

    When a free body is rigidly retained by the gripper, its transform relative
    to ``gripperframe`` is frozen at the live edge start and propagated through
    every kinematic sample.  This avoids treating held bread as a stationary
    obstacle while the robot moves around it.
    """

    addresses = np.asarray(robot_qpos_addresses, dtype=int)
    start = np.asarray(start_qpos, dtype=float)
    goal = np.asarray(goal_qpos, dtype=float)
    if addresses.shape != (6,) or start.shape != (6,) or goal.shape != (6,):
        raise ValueError("robot edge inputs must contain six values")
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(goal)):
        raise ValueError("robot edge endpoints must be finite")
    if not np.isfinite(maximum_joint_step_rad) or maximum_joint_step_rad <= 0.0:
        raise ValueError("maximum_joint_step_rad must be finite and positive")
    steps = max(
        1,
        int(np.ceil(float(np.max(np.abs(goal - start))) / maximum_joint_step_rad)),
    )
    if isinstance(attached_allowed_environment_geom_names, (str, bytes)):
        raise TypeError(
            "attached_allowed_environment_geom_names must be a sequence of names"
        )
    if attached_body_name is None and attached_allowed_environment_geom_names:
        raise ValueError("attached-body support geoms require an attached body")
    scratch = _copy_live_data_for_edge(model, data)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    separating_active_bread_contacts: dict[
        tuple[str, str, str, str], dict[str, Any]
    ] = {}
    attached: tuple[int, int, np.ndarray, np.ndarray] | None = None
    allowed_environment_geoms: frozenset[int] = frozenset()
    if attached_body_name is not None:
        body = _named_id(model, mujoco.mjtObj.mjOBJ_BODY, attached_body_name)
        if int(model.body_jntnum[body]) != 1:
            raise ValueError("attached body must have exactly one free joint")
        joint = int(model.body_jntadr[body])
        if int(model.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError("attached body joint must be free")
        joint_qpos_address = int(model.jnt_qposadr[joint])
        gripperframe = _named_id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        allowed_environment_geoms = frozenset(
            _named_id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in attached_allowed_environment_geom_names
        )
        mujoco.mj_forward(model, scratch)
        gripper_rotation = np.asarray(
            scratch.site_xmat[gripperframe], dtype=float
        ).reshape(3, 3)
        gripper_position = np.asarray(scratch.site_xpos[gripperframe], dtype=float)
        body_rotation = np.asarray(scratch.xmat[body], dtype=float).reshape(3, 3)
        body_position = np.asarray(scratch.xpos[body], dtype=float)
        gripper_to_body_position = gripper_rotation.T @ (
            body_position - gripper_position
        )
        gripper_to_body_rotation = gripper_rotation.T @ body_rotation
        attached = (
            body,
            joint_qpos_address,
            gripper_to_body_position,
            gripper_to_body_rotation,
        )

    for sample_index, alpha in enumerate(np.linspace(0.0, 1.0, steps + 1)):
        scratch.qpos[addresses] = (1.0 - alpha) * start + alpha * goal
        scratch.qvel[:] = 0.0
        mujoco.mj_forward(model, scratch)
        if attached is not None:
            body, joint_qpos_address, offset, relative_rotation = attached
            gripper_rotation = np.asarray(
                scratch.site_xmat[gripperframe], dtype=float
            ).reshape(3, 3)
            gripper_position = np.asarray(scratch.site_xpos[gripperframe], dtype=float)
            body_position = gripper_position + gripper_rotation @ offset
            body_rotation = gripper_rotation @ relative_rotation
            body_quaternion = np.empty(4, dtype=float)
            mujoco.mju_mat2Quat(body_quaternion, body_rotation.ravel())
            scratch.qpos[joint_qpos_address : joint_qpos_address + 3] = body_position
            scratch.qpos[joint_qpos_address + 3 : joint_qpos_address + 7] = (
                body_quaternion
            )
            mujoco.mj_forward(model, scratch)
        sample_rows = list(
            unexpected_robot_contacts(
                model,
                scratch,
                stage=stage,
                target=target,
                active_bread_target=active_bread_target,
            )
        )
        if attached is not None:
            sample_rows.extend(
                _unexpected_attached_body_environment_contacts(
                    model,
                    scratch,
                    attached_body=attached[0],
                    allowed_environment_geoms=allowed_environment_geoms,
                    stage=stage,
                    target=target,
                )
            )
        for row in sample_rows:
            contact_kind = str(row.get("contact_kind", "robot_environment"))
            moving_geom = str(
                row.get("robot_geom", row.get("attached_geom", "unknown"))
            )
            key = (str(row["stage"]), contact_kind, moving_geom, row["other_geom"])
            if (
                ignore_initial_active_bread_contact_when_opening
                and "bread_auxiliary_contact_failure_reason" in row
            ):
                previous = separating_active_bread_contacts.get(key)
                depth_m = float(row["depth_m"])
                if sample_index == 0:
                    separating_active_bread_contacts[key] = {
                        "depth_m": depth_m,
                        "sample_index": sample_index,
                        "row": row,
                    }
                    continue
                if (
                    previous is not None
                    and sample_index == int(previous["sample_index"]) + 1
                    and depth_m <= float(previous["depth_m"]) + 1e-12
                ):
                    separating_active_bread_contacts[key] = {
                        "depth_m": depth_m,
                        "sample_index": sample_index,
                        "row": row,
                    }
                    continue
                separating_active_bread_contacts.pop(key, None)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    **row,
                    "edge_sample_index": sample_index,
                    "edge_sample_count": steps + 1,
                    "edge_alpha": float(alpha),
                }
            )
    for key, contact in separating_active_bread_contacts.items():
        if int(contact["sample_index"]) != steps or key in seen:
            continue
        row = contact["row"]
        rows.append(
            {
                **row,
                "edge_sample_index": steps,
                "edge_sample_count": steps + 1,
                "edge_alpha": 1.0,
                "release_separation_failure": "contact_persisted_to_edge_goal",
            }
        )
    return tuple(rows)


__all__ = [
    "BREAD_INTENDED_PAD_FACE_INSET_MARGIN_M",
    "BREAD_LARGE_FACE_INSET_MARGIN_M",
    "BREAD_LARGE_FACE_SLAB_HALF_WIDTH_M",
    "INTENDED_MOVING_PAD_GEOMS",
    "INTENDED_STATIC_PAD_GEOMS",
    "LIVE_EDGE_MAXIMUM_JOINT_STEP_RAD",
    "MAXIMUM_ATTACHED_ENVIRONMENT_PENETRATION_M",
    "MAXIMUM_GRIPPER_PENETRATION_M",
    "MAXIMUM_GUIDED_INSERTION_ENVIRONMENT_PENETRATION_M",
    "MAXIMUM_SOURCE_EXTRACTION_ENVIRONMENT_PENETRATION_M",
    "MINIMUM_ACQUISITION_FORCE_N",
    "MINIMUM_CONTACT_NORMAL_ALIGNMENT",
    "MINIMUM_INITIAL_CONTACT_FORCE_N",
    "MINIMUM_PAD_AXIS_ALIGNMENT",
    "MINIMUM_TRANSPORT_FORCE_N",
    "MINIMUM_TRANSPORT_PAD_AXIS_ALIGNMENT",
    "PRE_RELEASE_LOSS_GAP_FRAMES",
    "UNEXPECTED_CONTACT_DEPTH_TOLERANCE_M",
    "AcquisitionObservation",
    "BreadEntryPadAxisTracker",
    "BreadLargeFaceObservation",
    "PreReleaseContactTracker",
    "RetentionQualityTracker",
    "acquisition_failure_reason",
    "auxiliary_gripper_bread_contact_geoms",
    "bread_auxiliary_large_face_contact_allowed",
    "bread_contact_allowlist",
    "bread_contact_pad_sides",
    "bread_entry_pad_axis_gate_required",
    "bread_thickness_axis",
    "classify_active_bread_surface_contact",
    "classify_bread_large_face_contact",
    "intended_contact_allowlist",
    "intended_pad_geoms",
    "observe_acquisition",
    "opposing_contact_alignment",
    "pad_axis_alignment",
    "unexpected_attached_body_environment_contacts",
    "unexpected_robot_contacts",
    "unexpected_robot_contacts_along_edge",
]
