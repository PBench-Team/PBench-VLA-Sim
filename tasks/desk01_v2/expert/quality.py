"""Acquisition and retention criteria for the DESK01 v2 grasp expert."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from tasks.common.cadence import frames

if TYPE_CHECKING:
    from tasks.common.arm import Arm

MINIMUM_INITIAL_CONTACT_FORCE_N = 0.5
MINIMUM_ACQUISITION_FORCE_N = 3.0
MINIMUM_CONTACT_NORMAL_ALIGNMENT = 0.8
MAXIMUM_GRIPPER_PENETRATION_M = 0.005
PRE_RELEASE_LOSS_GAP_FRAMES = frames(0.06)

# 平面夹爪面加指尖内侧球：半扭矩夹爪下物块常被指尖球分担大半夹持力，法向仍沿夹持轴。
# 指尖球在最下端、比平面夹爪面向内凸 0.65 mm：贴着物块侧面下探时会擦到侧面（允许），
# 但也可能落在物块顶面上沿（不允许，见 INTENDED_TIP_GEOMS 的用法）。
INTENDED_TIP_GEOMS = (
    "fixed_jaw_sph_tip1",
    "fixed_jaw_sph_tip2",
    "fixed_jaw_sph_tip3",
    "moving_jaw_sph_tip1",
    "moving_jaw_sph_tip2",
    "moving_jaw_sph_tip3",
)
INTENDED_STATIC_PAD_GEOMS = (
    "fixed_jaw_box4",
    "fixed_jaw_box5",
    "fixed_jaw_box6",
    "fixed_jaw_box7",
    "fixed_jaw_sph_tip1",
    "fixed_jaw_sph_tip2",
    "fixed_jaw_sph_tip3",
)
INTENDED_MOVING_PAD_GEOMS = (
    "moving_jaw_box2",
    "moving_jaw_box3",
    "moving_jaw_sph_tip1",
    "moving_jaw_sph_tip2",
    "moving_jaw_sph_tip3",
)


@dataclass(frozen=True)
class AcquisitionObservation:
    """Measurements made immediately after contact-controlled closure."""

    contact_close_succeeded: bool
    fixed_contact_valid: bool
    moving_contact_valid: bool
    fixed_force_n: float
    moving_force_n: float
    fixed_normal_alignment: float
    moving_normal_alignment: float
    maximum_penetration_m: float


@dataclass
class PreReleaseContactTracker:
    """Detect a real detach while tolerating one or two noisy contact frames."""

    loss_gap_frames: int = PRE_RELEASE_LOSS_GAP_FRAMES
    current_gap_frames: int = 0
    maximum_gap_frames: int = 0
    pre_release_loss: bool = False
    failure_stage: str | None = None

    def observe(self, *, has_robot_contact: bool, stage: str) -> None:
        if has_robot_contact:
            self.current_gap_frames = 0
            return
        self.current_gap_frames += 1
        self.maximum_gap_frames = max(
            self.maximum_gap_frames,
            self.current_gap_frames,
        )
        if (
            not self.pre_release_loss
            and self.current_gap_frames >= self.loss_gap_frames
        ):
            self.pre_release_loss = True
            self.failure_stage = stage


def intended_pad_geoms(
    model: mujoco.MjModel,
) -> dict[str, frozenset[int]]:
    """Return the planar jaw geoms that may establish pinch acquisition."""

    groups = {
        "static": INTENDED_STATIC_PAD_GEOMS,
        "moving": INTENDED_MOVING_PAD_GEOMS,
    }
    result: dict[str, frozenset[int]] = {}
    for side, names in groups.items():
        ids = tuple(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in names
        )
        if any(geom < 0 for geom in ids):
            missing = [name for name, geom in zip(names, ids, strict=True) if geom < 0]
            raise RuntimeError(f"missing intended {side} gripper geoms: {missing}")
        result[side] = frozenset(ids)
    return result


def observe_acquisition(
    arm: Arm,
    body_name: str,
    pinch_axis: tuple[float, ...] | np.ndarray,
    *,
    contact_close_succeeded: bool,
    maximum_penetration_m: float,
) -> AcquisitionObservation:
    """Measure force-bearing contacts on the intended planar jaw surfaces."""

    target_geoms = arm.body_geoms(body_name)
    pads = intended_pad_geoms(arm.m)
    axis = np.asarray(pinch_axis, dtype=float)
    axis /= np.linalg.norm(axis)
    valid = {"static": False, "moving": False}
    force_n = {"static": 0.0, "moving": 0.0}
    alignment = {"static": 0.0, "moving": 0.0}
    contact_force = np.zeros(6)
    for index in range(arm.d.ncon):
        contact = arm.d.contact[index]
        pair = {int(contact.geom1), int(contact.geom2)}
        if not pair & target_geoms:
            continue
        side = next(
            (name for name, geoms in pads.items() if pair & geoms),
            None,
        )
        if side is None:
            continue
        mujoco.mj_contactForce(arm.m, arm.d, index, contact_force)
        normal_alignment = abs(float(np.dot(np.asarray(contact.frame[:3]), axis)))
        alignment[side] = max(alignment[side], normal_alignment)
        if normal_alignment >= MINIMUM_CONTACT_NORMAL_ALIGNMENT:
            force_n[side] += abs(float(contact_force[0]))
    # 按每侧对齐接触的合力判定：夹爪力矩上限 1.47 N·m 下夹持力常分摊到多个接触点，
    # 单点最大值会把稳固夹持误判为失败。
    for side in valid:
        valid[side] = force_n[side] >= MINIMUM_ACQUISITION_FORCE_N
    return AcquisitionObservation(
        contact_close_succeeded=contact_close_succeeded,
        fixed_contact_valid=valid["static"],
        moving_contact_valid=valid["moving"],
        fixed_force_n=force_n["static"],
        moving_force_n=force_n["moving"],
        fixed_normal_alignment=alignment["static"],
        moving_normal_alignment=alignment["moving"],
        maximum_penetration_m=maximum_penetration_m,
    )


def acquisition_failure_reason(
    observation: AcquisitionObservation,
) -> str | None:
    """Return the acquisition failure, independent of later motion."""

    if (
        not observation.contact_close_succeeded
        or not observation.fixed_contact_valid
        or not observation.moving_contact_valid
    ):
        return "no_opposing_pad_contact"
    if observation.maximum_penetration_m > MAXIMUM_GRIPPER_PENETRATION_M:
        return "excessive_penetration"
    return None


__all__ = [
    "AcquisitionObservation",
    "INTENDED_MOVING_PAD_GEOMS",
    "INTENDED_STATIC_PAD_GEOMS",
    "MAXIMUM_GRIPPER_PENETRATION_M",
    "MINIMUM_ACQUISITION_FORCE_N",
    "MINIMUM_CONTACT_NORMAL_ALIGNMENT",
    "MINIMUM_INITIAL_CONTACT_FORCE_N",
    "PRE_RELEASE_LOSS_GAP_FRAMES",
    "PreReleaseContactTracker",
    "acquisition_failure_reason",
    "intended_pad_geoms",
    "observe_acquisition",
]
