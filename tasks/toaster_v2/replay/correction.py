"""Local corrections measured in the simulator, on top of the real-clip warp.

The warp removes one offset per anchor: where the real object was, against where
the simulated one is.  Two things it structurally cannot express are what the
last S2 cells fail on.

* **A placement cannot be corrected on its own.**  A clip's bias is one vector
  per *object*, shared by every anchor that touches it, and an anchor carries no
  height at all - ``implied_object_xy`` solves x and y from the pinched slice and
  leaves z to the bias.  On layout0 ``task0`` the first slice seats and the
  second stops 16 mm high in the same toaster; no single toaster bias moves one
  without moving the other.
* **A press has no anchor at all** in the six clips that also carry bread,
  because the exporter can only locate an object where the jaws pinned it.  Its
  warp is whatever the neighbouring grasp interpolates to, and the real-to-
  simulated tool mapping is only good to about 5 mm - enough that on layout0
  ``task7`` the gripper jams against the toaster body and never touches the
  button, while the same button in the same layout is pressed cleanly by
  ``task3``.

A correction is a knot of its own, at the frame the step engages, held flat over
the same plateau an anchor gets and faded to zero outside it.  It is summed onto
the anchor schedule, so an empty correction reproduces the open-loop trajectory
exactly - a step that already succeeds is never given one, and cannot regress.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from tasks.assets.toaster.model import (
    ROCKER_LEVER_ARM_M,
    ToasterScene,
    bread_box_collision_geom_names,
    toaster_slot_collision_geom_names,
)
from tasks.common.cadence import frames
from tasks.toaster_v2.catalog import (
    TOASTER_SLOTS,
    BreadTransfer,
    MoveSlider,
    PressSwitch,
    TaskSpec,
)
from tasks.toaster_v2.instance import (
    BREAD_FREE_JOINT_BY_ID,
    BREAD_GEOM_BY_ID,
    ROCKER_JOINT_NAME,
    SLIDER_GEOM_NAME,
    SLIDER_JOINT_NAME,
    SWITCH_BODY_BY_COLOR,
    SWITCH_GEOM_BY_COLOR,
    SWITCH_JOINT_BY_COLOR,
    TOASTER_SLOT_REFERENCE_SITE_BY_SIDE,
    seated_bread_pose,
)
from tasks.toaster_v2.replay.clips import RealClip
from tasks.toaster_v2.replay.retarget import (
    CONTROL_HZ,
    MOVING_PADS,
    PLATEAU_LEAD_FRAMES,
    SLOT_APPROACH_OPEN_LEAD_FRAMES,
    SLOT_APPROACH_OPEN_RAD,
    STATIC_PADS,
)
from tasks.toaster_v2.success import (
    BLACK_ENDPOINT_MAX_RAD,
    container_bounds,
    SLIDER_DOWN_MAX_M,
    SLIDER_UP_MIN_M,
    WHITE_ENDPOINT_MIN_RAD,
)

# Grasp-then-release for a missed pick is two passes; a press that has to find
# the button and then finish the stroke is a third.
MAX_CORRECTION_PASSES = 3
# A correction has to stay a correction: past this the trajectory is no longer
# the operator's, and the arm is being aimed somewhere it was never driven.
# Slot picks keep a per-axis cap so a 40 mm Y miss does not shrink a 35 mm
# height close.  Container picks keep the Euclidean cap: 50 mm of z on
# layout3 task9 ep267 ejected a slice that 40 mm Euclidean had seated.
MAX_LOCAL_SHIFT_M = 0.040
MAX_SLOT_AXIS_M = 0.050
# A slice further than this from the tool point at its own release frame is not
# in the jaws any more, so the miss happened upstream and moving the release
# only drops it somewhere else.  The jaw pads span 25 mm either side of the
# point, and a gripped slice measures within 20 mm of it.
HELD_SLICE_RADIUS_M = 0.060
# Tighter than ``HELD_SLICE_RADIUS_M``: the pads actually closed on the slice.
# A mid-carry drop starts from a pinch this close and then opens; a missed pick
# is tens of millimetres off at the grasp and is the one grasp-follow can help.
PINCHED_SLICE_RADIUS_M = 0.025
# Every release opens that gap; only a drop opens it and holds it open: 0.2 s,
# measured, releases run 0 to 3 frames early.
MIN_ESCAPE_FRAMES = frames(0.2)
# A graze that never settled in the pads opens the gap ~0.3 s after the grasp
# (layout0 task3).  A mid-carry drop of a real pick opens it around 2 s
# (layout4 task3).  Only the latter gets a dual grasp+release knot.
MIN_CARRY_HOLD_FRAMES = frames(0.8)
# Slot-to-box misses loiter next to a slice that never left the toaster, then
# trip carry_drops at 60 mm.  Dual knots are only for bread that actually
# travelled away from the source seat (layout1 task4 ep308, 150 mm).
SOURCE_LEAVE_XY_M = 0.030
# Slot empty-grasps that still miss after the wide 3D plateau: height this
# large on a 25-frame lead dives beside the slot instead of into it.  XY
# stays on the wide hold; z is replayed on the tight bump.  Passing clips
# never earn this; it is a failed-clip retry, not a cap raise.
SLOT_LATE_Z_MIN_M = 0.010
# Both mechanism endpoints are hard stops, so a little past is free.  A press
# that already touched still spends the first millimetres on contact compliance,
# so the overshoot is the button's own travel, not a token 2 mm.
MECHANISM_OVERSHOOT_M = 0.008
# Below this a joint counts as never having moved, and the step is located by
# where the tool came closest to the control instead.
MECHANISM_MOTION_EPSILON = 1e-4
SLIDER_BODY_NAME = "toaster_slider"
MECHANISM_BODY_NAMES = (*SWITCH_BODY_BY_COLOR.values(), SLIDER_BODY_NAME)
# The hand is the only part of the arm the task ever asks to touch anything.
HAND_BODY_NAMES = ("gripper", "moving_jaw_so101_v1")
# A slice this far above its seat's floor has not arrived yet: a contact up
# there is the rim or a wall, not the seat taking the weight.  Same line the
# success criterion draws, and the same one 3.7.3 splits impacts on.
RIM_HEIGHT_M = 0.010

# Which collision set each seat owns.  The two slots share one asset, so a
# contact belongs to whichever mouth it is nearest - the same rule the success
# criterion uses, and the slots are 84 mm apart.
SEAT_GEOM_NAMES = {
    "toaster_left_slot": toaster_slot_collision_geom_names("left"),
    "toaster_right_slot": toaster_slot_collision_geom_names("right"),
    "front_container": bread_box_collision_geom_names("left"),
    "rear_container": bread_box_collision_geom_names("right"),
}

MECHANISM_JOINT_BY_KIND = {
    "press_switch": ROCKER_JOINT_NAME,
    "move_slider": SLIDER_JOINT_NAME,
}


@dataclass(frozen=True)
class StepCorrection:
    """One step's measured shift, and the frame it is held flat across."""

    step_index: int
    kind: str
    frame: int
    shift_m: np.ndarray
    reason: str
    secondary_frame: int | None = None
    secondary_shift_m: np.ndarray | None = None
    late_z: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "step_index": self.step_index,
            "kind": self.kind,
            "frame": self.frame,
            "shift_mm": np.round(self.shift_m * 1000.0, 2).tolist(),
            "reason": self.reason,
        }
        if self.secondary_frame is not None and self.secondary_shift_m is not None:
            payload["secondary_frame"] = self.secondary_frame
            payload["secondary_shift_mm"] = np.round(
                self.secondary_shift_m * 1000.0, 2
            ).tolist()
        if self.late_z:
            payload["late_z"] = True
        return payload


def correction_knots(
    corrections: Mapping[int, StepCorrection],
) -> dict[int, np.ndarray]:
    """The per-frame shifts one correction set puts into the warp schedule."""

    knots: dict[int, np.ndarray] = {}
    for entry in corrections.values():
        pairs = [(entry.frame, entry.shift_m)]
        if entry.secondary_frame is not None and entry.secondary_shift_m is not None:
            pairs.append((entry.secondary_frame, entry.secondary_shift_m))
        for frame, shift in pairs:
            knots[frame] = knots.get(frame, np.zeros(3)) + np.asarray(shift, dtype=float)
    return knots


@dataclass(frozen=True)
class StepPhase:
    """One catalog step's span in the clip, and the frame its correction lands on."""

    step_index: int
    key_frame: int
    first_frame: int
    last_frame: int
    grasp_frame: int | None = None


def _robot_geom_ids(model: mujoco.MjModel) -> set[int]:
    base = _named_id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    ids: set[int] = set()
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        while body > 0:
            if body == base:
                ids.add(geom)
                break
            body = int(model.body_parentid[body])
    return ids


def _named_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    item = int(mujoco.mj_name2id(model, kind, name))
    if item < 0:
        raise KeyError(f"MuJoCo object {name!r} is missing")
    return item


def _mechanism_names(step: PressSwitch | MoveSlider) -> tuple[str, str, str, float]:
    """Collision geom, body, joint, and the sign that actuates ``step``."""

    if isinstance(step, PressSwitch):
        return (
            SWITCH_GEOM_BY_COLOR[step.color],
            SWITCH_BODY_BY_COLOR[step.color],
            SWITCH_JOINT_BY_COLOR[step.color],
            # Pressing white swings the rocker up and its own slide with it;
            # pressing black returns both to zero.  Either way the fingers push
            # away from the robot.
            1.0 if step.color == "white" else -1.0,
        )
    return (
        SLIDER_GEOM_NAME,
        SLIDER_BODY_NAME,
        SLIDER_JOINT_NAME,
        1.0 if step.direction == "up" else -1.0,
    )


def mechanism_push_axis(
    model: mujoco.MjModel, data: mujoco.MjData, step: PressSwitch | MoveSlider
) -> np.ndarray:
    """Unit world direction the tool has to travel to finish ``step``."""

    _, body, joint, sign = _mechanism_names(step)
    mujoco.mj_forward(model, data)
    joint_id = _named_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
    body_id = _named_id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    axis = data.xmat[body_id].reshape(3, 3) @ np.asarray(model.jnt_axis[joint_id])
    return sign * axis / float(np.linalg.norm(axis))


def grasp_disturbances(
    spec: TaskSpec, clip: RealClip, trace: ReplayTrace
) -> dict[str, dict[str, float]]:
    """How much each slice was shoved around before the jaws had hold of it.

    A clean pick closes on a slice that has not moved.  One that bumps the slice
    first, waits for it to settle somewhere else and then takes it reads very
    differently on video, and it starts the transfer from a pose the operator
    never had.
    """

    pairs = transfer_anchor_pairs(clip)
    out: dict[str, dict[str, float]] = {}
    transfer = 0
    for step in spec.steps:
        if not isinstance(step, BreadTransfer):
            continue
        grasp = clip.anchors[pairs[transfer][0]].frame
        transfer += 1
        index = trace.control_index(grasp)
        start = trace.bread_center_m[step.bread][0]
        moved = float(np.linalg.norm(trace.bread_center_at(step.bread, grasp) - start))
        out[f"{step.bread}@{step.source}"] = {
            "moved_mm": round(moved * 1000.0, 1),
            "hand_n": round(max(trace.hand_hit[step.bread][: index + 1], default=0.0), 2),
        }
    return out


def seat_floor_heights(
    model: mujoco.MjModel, data: mujoco.MjData
) -> dict[str, float]:
    """World height of each seat's own floor, which impacts are measured from."""

    mujoco.mj_forward(model, data)
    heights = {
        f"{position}_container": float(
            container_bounds(model, data, position)["bottom_z"]
        )
        for position in ("front", "rear")
    }
    for side, site_name in TOASTER_SLOT_REFERENCE_SITE_BY_SIDE.items():
        site = _named_id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        heights[f"toaster_{side}_slot"] = float(data.site_xpos[site][2])
    return heights


def seat_impacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: TaskSpec,
    clip: RealClip,
    trace: ReplayTrace,
) -> dict[str, dict[str, float]]:
    """The hardest each slice hit its own destination before it was let go.

    A placement that lines up over the mouth and drops in touches nothing on the
    way; one that catches the rim first shows up here, and the height says which
    it was - a rim is tens of millimetres above the seat floor, a slice that has
    already reached the bottom is on it.

    ``peak_n`` alone is not enough to tell the two apart, because a slice that
    catches the rim *and then* drops to the floor reports only the floor: the
    landing is the harder of the two.  layout3 ``task1`` reads 31 N at 3 mm -
    a clean bottom landing - while the video shows it hit the rim at 16 N on the
    way in.  ``rim_n`` is therefore measured on its own, over contacts above
    ``RIM_HEIGHT_M`` only, and ``stray_n`` covers the seat next door: on layout3
    ``task9`` the slice bound for the rear pocket scrapes the front pocket's rim
    at 16 N without ever touching its own seat early.
    """

    floors = seat_floor_heights(model, data)
    pairs = transfer_anchor_pairs(clip)
    impacts: dict[str, dict[str, float]] = {}
    transfer = 0
    for step in spec.steps:
        if not isinstance(step, BreadTransfer):
            continue
        grasp, release = (clip.anchors[i].frame for i in pairs[transfer])
        transfer += 1
        window = trace.seat_hit[step.bread][
            trace.control_index(grasp) : trace.control_index(release) + 1
        ]
        peak = (0.0, 0.0)
        rim = (0.0, 0.0)
        stray = (0.0, "", 0.0)
        for hits in window:
            # A slice still settled in its source seat leans on the divider it
            # shares with the pocket next door, which is 30 N of resting contact
            # attributed to a seat this transfer is not aiming at.  Only what it
            # touches once it is clear of the source counts as a stray hit.
            resting = step.source in hits
            for seat, (force, height) in hits.items():
                above = height - floors[seat]
                if seat != step.target:
                    if not resting and force > stray[0]:
                        stray = (force, seat, above)
                    continue
                if force > peak[0]:
                    peak = (force, above)
                if above > RIM_HEIGHT_M and force > rim[0]:
                    rim = (force, above)
        impacts[f"{step.bread}->{step.target}"] = {
            "peak_n": round(peak[0], 2),
            "height_mm": round(peak[1] * 1000.0, 1) if peak[0] > 0.0 else 0.0,
            "rim_n": round(rim[0], 2),
            "rim_height_mm": round(rim[1] * 1000.0, 1) if rim[0] > 0.0 else 0.0,
            "stray_n": round(stray[0], 2),
            "stray_seat": stray[1],
            "stray_height_mm": round(stray[2] * 1000.0, 1) if stray[0] > 0.0 else 0.0,
        }
    return impacts


def arm_collisions(trace: ReplayTrace) -> dict[str, dict[str, float]]:
    """Where the arm - other than the hand - ran into the scene.

    The jaws are meant to reach into a slot and the fixed jaw rests on the table
    at home, so the hand is excluded.  Nothing else on the arm is ever asked to
    touch anything, and when it does the video shows it: on layout0 ``task7``
    the wrist camera bracket is jammed against the toaster body at 63 N for a
    hundred frames during the white press, then into the front bread box at
    110 N through the slider stroke.  No terminal state says so - the task still
    finishes - which is why this is measured rather than inferred.
    """

    return {
        f"{arm_geom}->{scene_body}": {
            "peak_n": round(peak, 2),
            "frame": int(frame),
            "frames": int(count),
        }
        for (arm_geom, scene_body), (peak, frame, count) in sorted(
            trace.body_hit.items(), key=lambda item: -item[1][0]
        )
    }


def _transfer_windows(
    spec: TaskSpec, clip: RealClip, trace: ReplayTrace
) -> list[tuple[BreadTransfer, int, int]]:
    """Each transfer's span: from where the last one let go, to its own release."""

    pairs = transfer_anchor_pairs(clip)
    windows: list[tuple[BreadTransfer, int, int]] = []
    start = 0
    transfer = 0
    for step in spec.steps:
        if not isinstance(step, BreadTransfer):
            continue
        release = clip.anchors[pairs[transfer][1]].frame
        transfer += 1
        last = min(trace.control_index(release), len(trace.tool_m) - 1)
        windows.append((step, min(start, last), last))
        start = last
    return windows


def bystander_contacts(
    spec: TaskSpec, clip: RealClip, trace: ReplayTrace
) -> dict[str, dict[str, float]]:
    """What the hand did to the slice it was *not* reaching for.

    ``grasp_disturbance`` only watches the slice being picked up, so a jaw that
    swings wide and knocks the other slice on its way past reads as clean: on
    layout2 ``task0`` the moving jaw hits the rear slice at 13 N while opening
    to 58 mm for the front one, and the rear slice moves 1.4 mm - far too little
    to show anywhere else, and plainly visible on video.

    The window opens where the previous transfer let go, not at this one's
    grasp: the knock happens on the way *in*, before the jaws close.  Distance
    is measured across that window too, so a slice this step never touched does
    not inherit the 240 mm the step before carried it.
    """

    out: dict[str, dict[str, float]] = {}
    for step, first, last in _transfer_windows(spec, clip, trace):
        for bread in trace.bread_bodies:
            if bread == step.bread:
                continue
            force = max(trace.hand_hit[bread][first : last + 1], default=0.0)
            if force <= 0.0:
                continue
            centers = trace.bread_center_m[bread]
            moved = float(np.linalg.norm(centers[last] - centers[first]))
            out[f"{bread}@{step.bread}->{step.target}"] = {
                "peak_n": round(force, 2),
                "moved_mm": round(moved * 1000.0, 1),
                "frame_window": [first, last],
            }
    return out


def carry_drops(
    spec: TaskSpec, clip: RealClip, trace: ReplayTrace
) -> dict[str, dict[str, float]]:
    """Did the slice stay in the jaws all the way from the pick to the release.

    A slice that squirts out of the pads mid-carry and happens to land in the
    right seat passes every terminal check, and its ``seat_impact`` reads like a
    controlled placement onto the floor.  layout1 ``task1`` does exactly that:
    the slice leaves the tool point at 12 cm, falls, clips the rim and lands on
    the bottom at 28 N, and the report calls it a placement.  ``fall_mm`` is how
    far it dropped after it got away.

    Every placement separates from the tool at the release, so the gap alone
    says nothing; a drop is a gap that opens and *stays* open before the release
    frame.  ``MIN_ESCAPE_FRAMES`` is what separates the two - measured, the
    releases run 0 to 3 frames early and the one real drop runs 85.
    """

    pairs = transfer_anchor_pairs(clip)
    out: dict[str, dict[str, float]] = {}
    transfer = 0
    for step in spec.steps:
        if not isinstance(step, BreadTransfer):
            continue
        grasp, release = (clip.anchors[i].frame for i in pairs[transfer])
        transfer += 1
        first = trace.control_index(grasp)
        last = min(trace.control_index(release), len(trace.bread_center_m[step.bread]) - 1)
        centers = trace.bread_center_m[step.bread]
        loose = [
            index
            for index in range(first, last + 1)
            if float(np.linalg.norm(centers[index] - trace.tool_m[index]))
            > HELD_SLICE_RADIUS_M
        ]
        if len(loose) < MIN_ESCAPE_FRAMES or last - loose[0] < MIN_ESCAPE_FRAMES:
            continue
        escaped = loose[0]
        after = centers[escaped : last + 1]
        out[f"{step.bread}->{step.target}"] = {
            "frame": escaped,
            "released_frame": last,
            "frames_early": last - escaped,
            "fall_mm": round((centers[escaped][2] - min(c[2] for c in after)) * 1000.0, 1),
            "gap_mm": round(
                float(np.linalg.norm(centers[escaped] - trace.tool_m[escaped])) * 1000.0,
                1,
            ),
        }
    return out


def mechanism_label(step: PressSwitch | MoveSlider) -> str:
    """How the replay names one mechanism step, in reports and calibration."""

    return f"{step.kind}:{getattr(step, 'color', None) or step.direction}"


def mechanism_bias_knots(
    spec: TaskSpec, clip: RealClip, phases: Sequence[StepPhase]
) -> dict[int, np.ndarray]:
    """Put the clip's mechanism calibration on each mechanism step's own frame.

    Unlike a measured correction this is not earned by failing: it is part of the
    clip, the way the two object biases are, and it is applied whether the step
    would have passed or not.  A clip that carries none reproduces the open-loop
    trajectory exactly.
    """

    if not clip.mechanism_bias_m:
        return {}
    knots: dict[int, np.ndarray] = {}
    for phase in phases:
        step = spec.steps[phase.step_index]
        if not isinstance(step, (PressSwitch, MoveSlider)):
            continue
        shift = clip.mechanism_bias_m.get(mechanism_label(step))
        if shift is None:
            continue
        knots[phase.key_frame] = knots.get(phase.key_frame, np.zeros(3)) + np.asarray(
            shift, dtype=float
        )
    return knots


def mechanism_drives(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: TaskSpec,
    clip: RealClip,
    trace: ReplayTrace,
) -> dict[str, float]:
    """One drive share per mechanism step, keyed by what the step operates."""

    phases = {phase.step_index: phase for phase in resolve_phases(clip, spec, trace)}
    drives: dict[str, float] = {}
    for index, step in enumerate(spec.steps):
        if not isinstance(step, (PressSwitch, MoveSlider)):
            continue
        _, body, _, _ = _mechanism_names(step)
        axis = mechanism_push_axis(model, data, step)
        drives[mechanism_label(step)] = round(
            trace.mechanism_drive(body, axis, phases[index]), 3
        )
    return drives


def transfer_anchor_pairs(clip: RealClip) -> list[tuple[int, int]]:
    """The (grasp, release) anchor indices of each transfer, in clip order."""

    grasps = [i for i, a in enumerate(clip.anchors) if a.kind == "grasp"]
    releases = [i for i, a in enumerate(clip.anchors) if a.kind == "release"]
    if len(grasps) != len(releases):
        raise ValueError(
            f"clip ep{clip.episode:06d} has {len(grasps)} grasps and "
            f"{len(releases)} releases"
        )
    return list(zip(grasps, releases))


class ReplayTrace:
    """What the simulator did during one replay, sampled per control frame."""

    def __init__(self, model: mujoco.MjModel, clip: RealClip, offset: int) -> None:
        self.fps = clip.fps
        self.offset = offset
        self.bread_bodies = {
            bread: int(
                model.jnt_bodyid[_named_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)]
            )
            for bread, joint in BREAD_FREE_JOINT_BY_ID.items()
        }
        self.mechanism_adr = {
            name: int(
                model.jnt_qposadr[_named_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
            )
            for name in (ROCKER_JOINT_NAME, SLIDER_JOINT_NAME)
        }
        self.pads = [
            _named_id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in STATIC_PADS + MOVING_PADS
        ]
        self.controls = {
            name: _named_id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in (*SWITCH_GEOM_BY_COLOR.values(), SLIDER_GEOM_NAME)
        }
        self.bread_center_m: dict[str, list[np.ndarray]] = {
            bread: [] for bread in self.bread_bodies
        }
        self.mechanism_qpos: dict[str, list[float]] = {
            name: [] for name in self.mechanism_adr
        }
        self.control_gap_m: dict[str, list[float]] = {name: [] for name in self.controls}
        self.control_touched: dict[str, list[bool]] = {name: [] for name in self.controls}
        self.mechanism_bodies = {
            name: _named_id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in MECHANISM_BODY_NAMES
        }
        self.hand_force_n: dict[str, list[np.ndarray]] = {
            name: [] for name in self.mechanism_bodies
        }
        self.seat_geoms = {
            seat: frozenset(
                geom
                for geom in (
                    int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
                    for name in names
                )
                if geom >= 0
            )
            for seat, names in SEAT_GEOM_NAMES.items()
        }
        # Per frame and slice: the hardest push *each* seat gave it, and where.
        # Keyed by seat rather than reduced to one peak: a slice that catches
        # the rim on the way in and then lands on the floor reports both, and a
        # graze on the seat next door does not hide behind either.
        self.seat_hit: dict[str, list[dict[str, tuple[float, float]]]] = {
            bread: [] for bread in self.bread_bodies
        }
        # Per frame and slice: the hardest the hand pushed it, jaws or knuckles.
        self.hand_hit: dict[str, list[float]] = {
            bread: [] for bread in self.bread_bodies
        }
        self.robot_geoms = _robot_geom_ids(model)
        # The two bodies that are allowed to touch the scene: reaching into a
        # slot puts the jaws against the guide, and the fixed jaw rests on the
        # table at the home pose.  Anything else on the arm - the wrist camera
        # bracket above all - has no business touching the scene at all.
        self.hand_bodies = {
            _named_id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in HAND_BODY_NAMES
        }
        self.bread_geom_ids = {
            _named_id(model, mujoco.mjtObj.mjOBJ_GEOM, geom): bread
            for bread, geom in BREAD_GEOM_BY_ID.items()
        }
        # (arm geom, scene body) -> [peak force, frame of the peak, frames touching]
        self.body_hit: dict[tuple[str, str], list[float]] = {}
        self.tool_m: list[np.ndarray] = []
        self._model = model

    def sample(self, data: mujoco.MjData) -> None:
        for bread, body in self.bread_bodies.items():
            self.bread_center_m[bread].append(np.asarray(data.xpos[body]).copy())
        for name, address in self.mechanism_adr.items():
            self.mechanism_qpos[name].append(float(data.qpos[address]))
        tool = 0.5 * (
            np.mean([data.geom_xpos[g] for g in self.pads[:2]], axis=0)
            + np.mean([data.geom_xpos[g] for g in self.pads[2:]], axis=0)
        )
        self.tool_m.append(tool)
        touching = set()
        pushed = {name: np.zeros(3) for name in self.mechanism_bodies}
        struck: dict[str, dict[str, tuple[float, float]]] = {
            bread: {} for bread in self.bread_bodies
        }
        handled = {bread: 0.0 for bread in self.bread_bodies}
        frame = len(self.tool_m) - 1
        wrench = np.zeros(6)
        for index in range(data.ncon):
            contact = data.contact[index]
            pair = (int(contact.geom1), int(contact.geom2))
            bodies = (
                int(self._model.geom_bodyid[pair[0]]),
                int(self._model.geom_bodyid[pair[1]]),
            )
            for bread, body in self.bread_bodies.items():
                if body not in bodies:
                    continue
                other = pair[1] if bodies[0] == body else pair[0]
                seat = next(
                    (s for s, geoms in self.seat_geoms.items() if other in geoms), None
                )
                if seat is None and other not in self.robot_geoms:
                    continue
                mujoco.mj_contactForce(self._model, data, index, wrench)
                size = float(np.linalg.norm(wrench[:3]))
                if seat is None:
                    handled[bread] = max(handled[bread], size)
                elif size > struck[bread].get(seat, (0.0, 0.0))[0]:
                    struck[bread][seat] = (size, float(contact.pos[2]))
            if pair[0] in self.robot_geoms:
                touching.add(pair[1])
            elif pair[1] in self.robot_geoms:
                touching.add(pair[0])
            else:
                continue
            arm_geom = pair[0] if pair[0] in self.robot_geoms else pair[1]
            other = pair[1] if pair[0] in self.robot_geoms else pair[0]
            body = int(self._model.geom_bodyid[other])
            if (
                int(self._model.geom_bodyid[arm_geom]) not in self.hand_bodies
                and other not in self.bread_geom_ids
                and other not in self.robot_geoms
            ):
                mujoco.mj_contactForce(self._model, data, index, wrench)
                size = float(np.linalg.norm(wrench[:3]))
                key = (
                    mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, arm_geom)
                    or f"geom{arm_geom}",
                    mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, body)
                    or f"body{body}",
                )
                entry = self.body_hit.setdefault(key, [0.0, -1.0, 0.0])
                if size > entry[0]:
                    entry[0], entry[1] = size, float(frame)
                entry[2] += 1.0
            name = next(
                (n for n, b in self.mechanism_bodies.items() if b == body), None
            )
            if name is None:
                continue
            mujoco.mj_contactForce(self._model, data, index, wrench)
            # mj_contactForce reports the force on geom2; the mechanism is
            # whichever of the pair is not the hand.
            force = np.asarray(contact.frame).reshape(3, 3).T @ wrench[:3]
            pushed[name] += force if pair[1] == other else -force
        for name, force in pushed.items():
            self.hand_force_n[name].append(force)
        for bread, hit in struck.items():
            self.seat_hit[bread].append(hit)
        for bread, size in handled.items():
            self.hand_hit[bread].append(size)
        for name, geom in self.controls.items():
            self.control_gap_m[name].append(
                float(np.linalg.norm(tool - data.geom_xpos[geom]))
            )
            self.control_touched[name].append(geom in touching)

    def __len__(self) -> int:
        return len(self.mechanism_qpos[ROCKER_JOINT_NAME])

    def control_index(self, clip_frame: int) -> int:
        control = self.offset + int(round(clip_frame * CONTROL_HZ / self.fps))
        return int(np.clip(control, 0, len(self) - 1))

    def clip_frame(self, control_index: int) -> int:
        return int(round((control_index - self.offset) * self.fps / CONTROL_HZ))

    def bread_center_at(self, bread: str, clip_frame: int) -> np.ndarray:
        return self.bread_center_m[bread][self.control_index(clip_frame)]

    def tool_at(self, clip_frame: int) -> np.ndarray:
        return self.tool_m[self.control_index(clip_frame)]

    def control_reached(self, geom_name: str, phase: StepPhase) -> bool:
        """Did any part of the arm touch that control during the step?"""

        return any(
            self.control_touched[geom_name][
                self.control_index(phase.first_frame) : self.control_index(
                    phase.last_frame
                )
                + 1
            ]
        )

    def mechanism_drive(
        self, body: str, axis: np.ndarray, phase: StepPhase
    ) -> float:
        """How much of the hand's push on one mechanism went along its travel.

        A control is meant to be driven the way it moves.  A hand that instead
        leans into it and lets friction carry it still reaches the endpoint, but
        it is grinding, not pushing, and it is not what the operator did: the
        share below is 0.74 to 0.95 wherever the replay looks right and 0.11 to
        0.62 on the two strokes that read as wedged on video.
        """

        window = self.hand_force_n[body][
            self.control_index(phase.first_frame) : self.control_index(
                phase.last_frame
            )
            + 1
        ]
        total = sum(float(np.linalg.norm(force)) for force in window)
        if total <= 0.0:
            return 0.0
        along = sum(max(0.0, float(force @ axis)) for force in window)
        return along / total

    def mechanism_span(self, joint: str, phase: StepPhase) -> tuple[float, float]:
        """Lowest and highest value one joint reached during a step."""

        values = self.mechanism_qpos[joint][
            self.control_index(phase.first_frame) : self.control_index(phase.last_frame)
            + 1
        ]
        return (min(values), max(values)) if values else (0.0, 0.0)


def resolve_phases(
    clip: RealClip, spec: TaskSpec, trace: ReplayTrace
) -> tuple[StepPhase, ...]:
    """Where each catalog step happens in the clip, read off one replay.

    A transfer is bracketed by its own anchors.  A mechanism step is not
    anchored at all in a clip that also carries bread, so it is located by what
    it did: the frame its own joint moved fastest, or - if the joint never moved
    - the frame the tool came closest to that control.  Both are read from the
    simulator, which is the only place the step is observable.
    """

    spans: list[tuple[int, int]] = []
    lower, pending = 0, transfer_anchor_pairs(clip)
    for step in spec.steps:
        if isinstance(step, BreadTransfer):
            grasp, release = pending.pop(0)
            spans.append((clip.anchors[grasp].frame, clip.anchors[release].frame))
            lower = clip.anchors[release].frame + 1
            continue
        upper = (
            clip.anchors[pending[0][0]].frame - PLATEAU_LEAD_FRAMES
            if pending
            else clip.frame_count
        )
        if upper - lower < 1:
            raise ValueError(
                f"clip ep{clip.episode:06d} leaves no room for {spec.task_id} "
                f"step {step.kind!r} between frames {lower} and {upper}"
            )
        spans.append((lower, upper))

    phases: list[StepPhase] = []
    for index, (step, (low, high)) in enumerate(zip(spec.steps, spans)):
        if isinstance(step, BreadTransfer):
            phases.append(
                StepPhase(
                    step_index=index,
                    key_frame=high,
                    first_frame=max(low - PLATEAU_LEAD_FRAMES, 0),
                    last_frame=high,
                    grasp_frame=low,
                )
            )
            continue
        first, last = trace.control_index(low), trace.control_index(high)
        joint = MECHANISM_JOINT_BY_KIND[step.kind]
        motion = np.abs(np.diff(np.asarray(trace.mechanism_qpos[joint][first : last + 1])))
        if motion.size and motion.max() > MECHANISM_MOTION_EPSILON:
            hit = int(np.argmax(motion))
        else:
            geom, _, _, _ = _mechanism_names(step)
            hit = int(np.argmin(np.asarray(trace.control_gap_m[geom][first : last + 1])))
        phases.append(
            StepPhase(
                step_index=index,
                key_frame=int(np.clip(trace.clip_frame(first + hit), low, high)),
                first_frame=low,
                last_frame=high,
            )
        )
    return tuple(phases)


def lock_mechanism_frames(
    phases: Sequence[StepPhase], locked: Sequence[StepPhase]
) -> tuple[StepPhase, ...]:
    """Keep mechanism corrections on the frames the clip calibration used.

    Re-resolving after a seed warp moves the white-press key frame earlier
    (layout0 task6: 131 -> 93).  A tight bump there pulls the hand off the
    button and the rocker falls from 0.138 rad to zero.
    """

    key_by_step = {
        phase.step_index: phase.key_frame
        for phase in locked
        if phase.grasp_frame is None
    }
    return tuple(
        phase
        if phase.grasp_frame is not None or phase.step_index not in key_by_step
        else replace(phase, key_frame=key_by_step[phase.step_index])
        for phase in phases
    )


def _limit_transfer_shift(
    shift: np.ndarray, source: str | None = None
) -> np.ndarray:
    """Limit a bread-transfer knot without mixing slot height into XY scale."""

    value = np.asarray(shift, dtype=float)
    if source in TOASTER_SLOTS:
        return np.clip(value, -MAX_SLOT_AXIS_M, MAX_SLOT_AXIS_M)
    norm = float(np.linalg.norm(value))
    if norm > MAX_LOCAL_SHIFT_M:
        value = value * (MAX_LOCAL_SHIFT_M / norm)
    return value


def _release_shift(
    seated: np.ndarray, actual: np.ndarray, *, target: str
) -> np.ndarray:
    """Horizontal miss, plus a downward insert only into a toaster slot.

    XY-only left hovering slices (3-5 mm off, 30-40 mm high) marked as almost
    placed.  The same z dive into a container slams the rim, so boxes stay
    planar.  Lifting a slice that already fell below the seat would snatch it
    off the table, so z only ever pushes down.
    """

    shift = np.array(
        [seated[0] - actual[0], seated[1] - actual[1], 0.0], dtype=float
    )
    drop = float(seated[2] - actual[2])
    if target in TOASTER_SLOTS and drop < 0.0:
        shift[2] = drop
    return shift


def _bread_left_source(
    scene: ToasterScene,
    step: BreadTransfer,
    trace: ReplayTrace,
    drop_control_frame: int,
) -> bool:
    """Whether the slice had left its source seat when the gap opened."""

    source = np.asarray(seated_bread_pose(scene, step.source).position_m)
    centers = trace.bread_center_m[step.bread]
    index = int(np.clip(drop_control_frame, 0, len(centers) - 1))
    bread = np.asarray(centers[index], dtype=float)
    return float(np.linalg.norm(bread[:2] - source[:2])) >= SOURCE_LEAVE_XY_M


def slot_empty_grasp_windows(
    spec: TaskSpec,
    clip: RealClip,
    trace: ReplayTrace,
    step_results: Sequence[Mapping[str, Any]],
) -> tuple[tuple[int, int, float], ...]:
    """Approach-open windows for slot picks that never pinched the slice.

    A 30-50 mm height close at the grasp still hits the top of a slice sitting
    in the toaster if the pads are already shut.  Extra opening is earned the
    same way a correction is: only a failed slot transfer whose jaws missed
    gets one, and it starts after the previous release so the first carry
    stays closed.  Container picks are left alone - a wider jaw there knocks
    the pocket next door.
    """

    pairs = transfer_anchor_pairs(clip)
    windows: list[tuple[int, int, float]] = []
    transfer = 0
    previous_release = 0
    for index, step in enumerate(spec.steps):
        if not isinstance(step, BreadTransfer):
            continue
        grasp, release = (clip.anchors[i].frame for i in pairs[transfer])
        transfer += 1
        failed = index < len(step_results) and not bool(step_results[index]["success"])
        if failed and step.source in TOASTER_SLOTS:
            bread = trace.bread_center_at(step.bread, grasp)
            tool = trace.tool_at(grasp)
            pinch = float(np.linalg.norm(bread - tool))
            if pinch > PINCHED_SLICE_RADIUS_M:
                start = max(grasp - SLOT_APPROACH_OPEN_LEAD_FRAMES, previous_release)
                windows.append((start, grasp, SLOT_APPROACH_OPEN_RAD))
        previous_release = release + 1
    return tuple(windows)


def slot_late_z_corrections(
    spec: TaskSpec,
    corrections: Mapping[int, StepCorrection],
) -> dict[int, StepCorrection] | None:
    """Replay slot-source height closes on the tight bump; XY stays wide.

    The measured vector is unchanged.  A 25-frame z plateau next to a 20 mm
    Y miss drives the pads into the toaster housing; holding XY from 0.8 s
    out and diving only on the 8+12 bump is the opposite of the reverted
    early-dive.  Container picks and planar knots are left alone.
    """

    updated = dict(corrections)
    changed = False
    for index, entry in corrections.items():
        if entry.late_z or entry.kind != "bread_transfer":
            continue
        if index >= len(spec.steps):
            continue
        step = spec.steps[index]
        if not isinstance(step, BreadTransfer) or step.source not in TOASTER_SLOTS:
            continue
        if abs(float(entry.shift_m[2])) < SLOT_LATE_Z_MIN_M:
            continue
        updated[index] = replace(entry, late_z=True)
        changed = True
    return updated if changed else None


def _placement_shift(
    scene: ToasterScene,
    step: BreadTransfer,
    phase: StepPhase,
    trace: ReplayTrace,
) -> tuple[np.ndarray, str, float, int]:
    """Correct the pick if the slice was never held, otherwise the release.

    A slice that is not in the jaws at the release frame was missed upstream:
    moving the release only drops it somewhere else.  Follow the live slice at
    the grasp instead — that is the pocket the other transfer already shoved.
    When the jaws did hold it, only the horizontal miss at release is closed.
    """

    seated = np.asarray(seated_bread_pose(scene, step.target).position_m)
    actual = trace.bread_center_at(step.bread, phase.key_frame)
    release_shift = _release_shift(seated, actual, target=step.target)
    distance = float(np.linalg.norm(release_shift))
    held = float(np.linalg.norm(actual - trace.tool_at(phase.key_frame)))
    if held > HELD_SLICE_RADIUS_M:
        grasp_frame = phase.grasp_frame if phase.grasp_frame is not None else phase.first_frame
        bread = trace.bread_center_at(step.bread, grasp_frame)
        tool = trace.tool_at(grasp_frame)
        pinch = float(np.linalg.norm(bread - tool))
        over = float(np.linalg.norm((bread - tool)[:2]))
        # A slice the pads already closed on in 3D, then lost mid-carry, is a
        # squeeze problem.  XY-close on a container used to hide leftover
        # approach height that layout4 needed; on a slot it hides the 35 mm
        # height miss that leaves the bread in the toaster.
        xy_pinched = over <= 0.010 and step.source not in TOASTER_SLOTS
        if pinch <= PINCHED_SLICE_RADIUS_M or xy_pinched:
            return (
                np.zeros(3),
                (
                    f"slice {held * 1000.0:.0f} mm from the jaws at release, "
                    f"dropped after a {pinch * 1000.0:.1f} mm pinch"
                ),
                pinch,
                grasp_frame,
            )
        # Slot and container misses are the same geometry: the tool is above
        # the slice.  Zeroing z on slots left the pads 30-45 mm high and the
        # bread in the toaster.
        shift = np.array(
            [bread[0] - tool[0], bread[1] - tool[1], bread[2] - tool[2]]
        )
        miss = float(np.linalg.norm(shift))
        return (
            shift,
            (
                f"slice {held * 1000.0:.0f} mm from the jaws at release, "
                f"grasp followed it {miss * 1000.0:.1f} mm"
            ),
            miss,
            grasp_frame,
        )
    planar = float(np.linalg.norm(release_shift[:2]))
    reason = f"release moved {planar * 1000.0:.1f} mm over the seat"
    if release_shift[2] < 0.0:
        reason = f"{reason}, inserted {-release_shift[2] * 1000.0:.1f} mm"
    return release_shift, reason, distance, phase.key_frame,


def _mechanism_shift(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    step: PressSwitch | MoveSlider,
    phase: StepPhase,
    trace: ReplayTrace,
    bias_m: np.ndarray | None = None,
) -> tuple[np.ndarray, str, float]:
    """Push on by the travel the mechanism still owes, if the arm reached it.

    Depth is the only miss a push can answer, and a press that stalled part-way
    is exactly that.  A press that never touched the control is not short of
    depth - it is somewhere else - and pushing it harder only drives the gripper
    further into whatever it is already jammed against.
    """

    joint = MECHANISM_JOINT_BY_KIND[step.kind]
    low, high = trace.mechanism_span(joint, phase)
    if isinstance(step, PressSwitch):
        reached = high if step.color == "white" else low
        owed = (
            max(
                WHITE_ENDPOINT_MIN_RAD - high
                if step.color == "white"
                else low - BLACK_ENDPOINT_MAX_RAD,
                0.0,
            )
            * ROCKER_LEVER_ARM_M
        )
        note = f"rocker reached {reached:.3f} rad"
    else:
        reached = high if step.direction == "up" else low
        owed = max(
            SLIDER_UP_MIN_M - high if step.direction == "up" else low - SLIDER_DOWN_MAX_M,
            0.0,
        )
        note = f"slider reached {reached:.4f} m"
    geom, _, _, _ = _mechanism_names(step)
    tool = trace.tool_at(phase.key_frame)
    target = np.asarray(
        data.geom_xpos[_named_id(model, mujoco.mjtObj.mjOBJ_GEOM, geom)]
    )
    aim = target - tool
    if owed <= 0.0:
        if trace.control_reached(geom, phase) and (
            (isinstance(step, PressSwitch) and step.color == "white")
            or isinstance(step, MoveSlider)
        ):
            # The stroke reached the band and then settled short of it.
            owed = MECHANISM_OVERSHOOT_M
            note = f"{note}, latch did not hold"
        else:
            return np.zeros(3), f"{note}, endpoint touched but not held", 0.0
    if not trace.control_reached(geom, phase):
        # The hand never arrived.  Aiming at the control (including height)
        # is what the per-clip mechanism bias used to do; pushing along the
        # panel normal into a jam above the button makes it worse.
        miss = float(np.linalg.norm(aim))
        shift = aim.copy()
        norm = float(np.linalg.norm(shift))
        if norm > MAX_LOCAL_SHIFT_M:
            shift = shift * (MAX_LOCAL_SHIFT_M / norm)
        return shift, f"{note}, aimed {miss * 1000.0:.1f} mm at the control", owed
    travel = min(owed + MECHANISM_OVERSHOOT_M, MAX_LOCAL_SHIFT_M)
    axis = mechanism_push_axis(model, data, step)
    shift = axis * travel
    # A contact with almost no travel-aligned force is a graze on the housing.
    # Close the remaining height gap so the next pass actually depresses it.
    # The extra z lives on the tight measured bump, not the clip seed, so it
    # does not occupy the slider stroke on layout0 task6.
    z_gap = float(np.clip(aim[2], -0.012, 0.012))
    if abs(z_gap) > 0.002:
        shift = shift + np.array([0.0, 0.0, z_gap])
    norm = float(np.linalg.norm(shift))
    if norm > MAX_LOCAL_SHIFT_M:
        shift = shift * (MAX_LOCAL_SHIFT_M / norm)
    return shift, f"{note}, pushed on {travel * 1000.0:.1f} mm", owed


def local_corrections(
    spec: TaskSpec,
    scene: ToasterScene,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    phases: Sequence[StepPhase],
    trace: ReplayTrace,
    step_results: Sequence[Mapping[str, Any]],
    corrections: Mapping[int, StepCorrection],
    clip: RealClip | None = None,
) -> tuple[dict[int, StepCorrection], list[dict[str, Any]], dict[int, float]]:
    """Extend ``corrections`` with a shift for every step that missed.

    Also returns how far, in metres, each step was from finishing, so one pass
    can be compared against another step by step and a correction that made its
    own step worse can be thrown away.

    Corrections are held per *step*, not per frame: a step's engagement frame is
    re-read from every pass, and keying by frame would leave the previous pass's
    knot behind at the frame it happened to pick.  A step that succeeded keeps
    whatever correction it already had, so a pass can only turn a failure into a
    success; nothing already working is moved.
    """

    updated = dict(corrections)
    residuals: dict[int, float] = {}
    drops = {} if clip is None else carry_drops(spec, clip, trace)
    for phase in phases:
        secondary_frame: int | None = None
        secondary_shift: np.ndarray | None = None
        step = spec.steps[phase.step_index]
        if bool(step_results[phase.step_index]["success"]):
            residuals[phase.step_index] = 0.0
            continue
        if isinstance(step, BreadTransfer):
            drop = drops.get(f"{step.bread}->{step.target}")
            grasp_frame = (
                phase.grasp_frame if phase.grasp_frame is not None else phase.first_frame
            )
            if (
                drop is not None
                and int(drop["frame"]) - trace.control_index(grasp_frame)
                >= MIN_CARRY_HOLD_FRAMES
                and _bread_left_source(scene, step, trace, int(drop["frame"]))
            ):
                # Held, then lost mid-carry after leaving the source.  Slot
                # picks that never left the toaster are missed picks, not this;
                # they go through ``_placement_shift`` so the 35 mm height gap
                # is closed.  A z dive into a slot that already yielded the
                # slice is how the second bread flicks out of the pads.
                bread = trace.bread_center_at(step.bread, grasp_frame)
                tool = trace.tool_at(grasp_frame)
                shift = np.array([bread[0] - tool[0], bread[1] - tool[1], 0.0])
                if step.source not in TOASTER_SLOTS:
                    # Full 3D onto a container slice.  Capping z at 12 mm left
                    # layout4 11 mm above the bread and the pads never closed.
                    shift[2] = bread[2] - tool[2]
                shift = _limit_transfer_shift(shift, step.source)
                miss = float(np.linalg.norm(shift))
                seated = np.asarray(seated_bread_pose(scene, step.target).position_m)
                actual_r = trace.bread_center_at(step.bread, phase.key_frame)
                release_shift = _limit_transfer_shift(
                    _release_shift(seated, actual_r, target=step.target),
                    step.source,
                )
                reason = (
                    f"slice dropped {int(drop['frames_early'])} frames early, "
                    f"grasp recentered {miss * 1000.0:.1f} mm"
                )
                frame = grasp_frame
                secondary_frame = phase.key_frame
                secondary_shift = release_shift
            else:
                shift, reason, miss, frame = _placement_shift(scene, step, phase, trace)
        else:
            bias = None if clip is None else clip.mechanism_bias_m.get(mechanism_label(step))
            shift, reason, miss = _mechanism_shift(
                model, data, step, phase, trace, bias_m=bias
            )
            frame = phase.key_frame
        residuals[phase.step_index] = miss
        if not np.any(shift) and (
            secondary_shift is None or not np.any(secondary_shift)
        ):
            continue
        if not np.any(shift) and secondary_shift is not None:
            shift = secondary_shift
            frame = secondary_frame if secondary_frame is not None else frame
            secondary_frame = None
            secondary_shift = None
        previous = updated.get(phase.step_index)
        # A transfer may correct the grasp on one pass and the release on the
        # next.  Those knots belong on different frames; stacking the release
        # onto the pick yanks the slice out of the pocket instead of seating it.
        if previous is not None and previous.frame == frame:
            # Mechanism depth stacks; a transfer re-measure at the same grasp
            # replaces, or three leftover height closes overshoot the slice.
            total = (
                shift if previous.kind == "bread_transfer" else previous.shift_m + shift
            )
            use_frame = previous.frame
        else:
            total = shift
            use_frame = frame
        if isinstance(step, BreadTransfer):
            total = _limit_transfer_shift(total, step.source)
        else:
            norm = float(np.linalg.norm(total))
            if norm > MAX_LOCAL_SHIFT_M:
                total = total * (MAX_LOCAL_SHIFT_M / norm)
        if isinstance(step, BreadTransfer) and secondary_shift is not None:
            secondary_shift = _limit_transfer_shift(secondary_shift, step.source)
        updated[phase.step_index] = StepCorrection(
            step_index=phase.step_index,
            kind=step.kind,
            frame=use_frame,
            shift_m=total,
            reason=reason,
            secondary_frame=secondary_frame,
            secondary_shift_m=secondary_shift,
        )
    return updated, [entry.to_dict() for entry in updated.values()], residuals


__all__ = [
    "MAX_CORRECTION_PASSES",
    "MAX_LOCAL_SHIFT_M",
    "MAX_SLOT_AXIS_M",
    "MECHANISM_JOINT_BY_KIND",
    "RIM_HEIGHT_M",
    "SLOT_LATE_Z_MIN_M",
    "SOURCE_LEAVE_XY_M",
    "_limit_transfer_shift",
    "ReplayTrace",
    "StepCorrection",
    "StepPhase",
    "arm_collisions",
    "bystander_contacts",
    "carry_drops",
    "correction_knots",
    "local_corrections",
    "lock_mechanism_frames",
    "mechanism_push_axis",
    "resolve_phases",
    "slot_empty_grasp_windows",
    "slot_late_z_corrections",
    "transfer_anchor_pairs",
]
