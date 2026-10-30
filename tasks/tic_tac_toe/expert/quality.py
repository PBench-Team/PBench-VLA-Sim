"""Task-local acquisition criteria for the tic-tac-toe cube."""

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
RECOVERABLE_PRODUCTION_CANDIDATE_FAILURES = frozenset({"pre_release_loss"})

INTENDED_STATIC_PAD_GEOMS = (
    "fixed_jaw_box4",
    "fixed_jaw_box5",
    "fixed_jaw_box6",
    "fixed_jaw_box7",
)
INTENDED_MOVING_PAD_GEOMS = ("moving_jaw_box2", "moving_jaw_box3")


@dataclass(frozen=True)
class AcquisitionObservation:
    contact_close_succeeded: bool
    fixed_contact_valid: bool
    moving_contact_valid: bool
    fixed_force_n: float
    moving_force_n: float
    fixed_normal_alignment: float
    moving_normal_alignment: float
    maximum_penetration_m: float


def _pad_geoms(model: mujoco.MjModel) -> dict[str, frozenset[int]]:
    result = {}
    for side, names in {
        "static": INTENDED_STATIC_PAD_GEOMS,
        "moving": INTENDED_MOVING_PAD_GEOMS,
    }.items():
        geoms = tuple(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in names
        )
        if any(geom < 0 for geom in geoms):
            raise RuntimeError(f"missing intended {side} gripper geoms")
        result[side] = frozenset(geoms)
    return result


def observe_acquisition(
    arm: Arm,
    body_name: str,
    pinch_axis: np.ndarray,
    *,
    contact_close_succeeded: bool,
    maximum_penetration_m: float,
) -> AcquisitionObservation:
    target_geoms = arm.body_geoms(body_name)
    pads = _pad_geoms(arm.m)
    axis = np.asarray(pinch_axis, dtype=float)
    axis /= np.linalg.norm(axis)
    valid = {"static": False, "moving": False}
    force = {"static": 0.0, "moving": 0.0}
    alignment = {"static": 0.0, "moving": 0.0}
    contact_force = np.zeros(6)
    for index in range(arm.d.ncon):
        contact = arm.d.contact[index]
        pair = {int(contact.geom1), int(contact.geom2)}
        if not pair & target_geoms:
            continue
        side = next((name for name, geoms in pads.items() if pair & geoms), None)
        if side is None:
            continue
        mujoco.mj_contactForce(arm.m, arm.d, index, contact_force)
        normal_force = abs(float(contact_force[0]))
        normal_alignment = abs(float(np.dot(np.asarray(contact.frame[:3]), axis)))
        force[side] = max(force[side], normal_force)
        alignment[side] = max(alignment[side], normal_alignment)
        valid[side] |= bool(
            normal_force >= MINIMUM_ACQUISITION_FORCE_N
            and normal_alignment >= MINIMUM_CONTACT_NORMAL_ALIGNMENT
        )
    return AcquisitionObservation(
        contact_close_succeeded=contact_close_succeeded,
        fixed_contact_valid=valid["static"],
        moving_contact_valid=valid["moving"],
        fixed_force_n=force["static"],
        moving_force_n=force["moving"],
        fixed_normal_alignment=alignment["static"],
        moving_normal_alignment=alignment["moving"],
        maximum_penetration_m=maximum_penetration_m,
    )


def acquisition_failure_reason(observation: AcquisitionObservation) -> str | None:
    if (
        not observation.contact_close_succeeded
        or not observation.fixed_contact_valid
        or not observation.moving_contact_valid
    ):
        return "no_opposing_pad_contact"
    if observation.maximum_penetration_m > MAXIMUM_GRIPPER_PENETRATION_M:
        return "excessive_penetration"
    return None


def is_recoverable_candidate_failure(
    failures: list[str],
    *,
    state_success: bool,
) -> bool:
    return bool(
        state_success
        and failures
        and set(failures) <= RECOVERABLE_PRODUCTION_CANDIDATE_FAILURES
    )


__all__ = [
    "AcquisitionObservation",
    "MAXIMUM_GRIPPER_PENETRATION_M",
    "MINIMUM_ACQUISITION_FORCE_N",
    "MINIMUM_CONTACT_NORMAL_ALIGNMENT",
    "MINIMUM_INITIAL_CONTACT_FORCE_N",
    "PRE_RELEASE_LOSS_GAP_FRAMES",
    "RECOVERABLE_PRODUCTION_CANDIDATE_FAILURES",
    "acquisition_failure_reason",
    "is_recoverable_candidate_failure",
    "observe_acquisition",
]
