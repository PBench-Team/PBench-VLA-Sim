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

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from tasks.assets.toaster.model import (
    ROCKER_LEVER_ARM_M,
    ToasterScene,
    bread_box_collision_geom_names,
    toaster_slot_collision_geom_names,
)
from tasks.toaster.catalog import BreadTransfer, MoveSlider, PressSwitch, TaskSpec
from tasks.toaster.instance import (
    BREAD_FREE_JOINT_BY_ID,
    ROCKER_JOINT_NAME,
    SLIDER_GEOM_NAME,
    SLIDER_JOINT_NAME,
    SWITCH_BODY_BY_COLOR,
    SWITCH_GEOM_BY_COLOR,
    SWITCH_JOINT_BY_COLOR,
    TOASTER_SLOT_REFERENCE_SITE_BY_SIDE,
    seated_bread_pose,
)
from tasks.toaster.replay.clips import RealClip
from tasks.toaster.replay.retarget import (
    CONTROL_HZ,
    MOVING_PADS,
    PLATEAU_LEAD_FRAMES,
    STATIC_PADS,
)
from tasks.toaster.success import (
    BLACK_ENDPOINT_MAX_RAD,
    container_bounds,
    SLIDER_DOWN_MAX_M,
    SLIDER_UP_MIN_M,
    WHITE_ENDPOINT_MIN_RAD,
)

# A placement is a rigid shift of a gripped slice and converges in one step; the
# second pass is for a press, which has to find the button before it can push it.
MAX_CORRECTION_PASSES = 2
# A correction has to stay a correction: past this the trajectory is no longer
# the operator's, and the arm is being aimed somewhere it was never driven.
MAX_LOCAL_SHIFT_M = 0.040
# A slice further than this from the tool point at its own release frame is not
# in the jaws any more, so the miss happened upstream and moving the release
# only drops it somewhere else.  The jaw pads span 25 mm either side of the
# point, and a gripped slice measures within 20 mm of it.
HELD_SLICE_RADIUS_M = 0.060
# Both mechanism endpoints are hard stops, so a little past is free.
MECHANISM_OVERSHOOT_M = 0.002
# Below this a joint counts as never having moved, and the step is located by
# where the tool came closest to the control instead.
MECHANISM_MOTION_EPSILON = 1e-4
SLIDER_BODY_NAME = "toaster_slider"
MECHANISM_BODY_NAMES = (*SWITCH_BODY_BY_COLOR.values(), SLIDER_BODY_NAME)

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "kind": self.kind,
            "frame": self.frame,
            "shift_mm": np.round(self.shift_m * 1000.0, 2).tolist(),
            "reason": self.reason,
        }


def correction_knots(
    corrections: Mapping[int, StepCorrection],
) -> dict[int, np.ndarray]:
    """The per-frame shifts one correction set puts into the warp schedule."""

    knots: dict[int, np.ndarray] = {}
    for entry in corrections.values():
        knots[entry.frame] = knots.get(entry.frame, np.zeros(3)) + entry.shift_m
    return knots


@dataclass(frozen=True)
class StepPhase:
    """One catalog step's span in the clip, and the frame its correction lands on."""

    step_index: int
    key_frame: int
    first_frame: int
    last_frame: int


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
        hits = [hit for hit in window if hit[1] == step.target]
        peak = max(hits, default=(0.0, step.target, 0.0))
        impacts[f"{step.bread}->{step.target}"] = {
            "peak_n": round(peak[0], 2),
            "height_mm": round((peak[2] - floors[step.target]) * 1000.0, 1)
            if peak[0] > 0.0
            else 0.0,
        }
    return impacts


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
        # Per frame and slice: the hardest push any seat gave it, and where.
        self.seat_hit: dict[str, list[tuple[float, str, float]]] = {
            bread: [] for bread in self.bread_bodies
        }
        # Per frame and slice: the hardest the hand pushed it, jaws or knuckles.
        self.hand_hit: dict[str, list[float]] = {
            bread: [] for bread in self.bread_bodies
        }
        self.robot_geoms = _robot_geom_ids(model)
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
        struck = {bread: (0.0, "", 0.0) for bread in self.bread_bodies}
        handled = {bread: 0.0 for bread in self.bread_bodies}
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
                elif size > struck[bread][0]:
                    struck[bread] = (size, seat, float(contact.pos[2]))
            if pair[0] in self.robot_geoms:
                touching.add(pair[1])
            elif pair[1] in self.robot_geoms:
                touching.add(pair[0])
            else:
                continue
            other = pair[1] if pair[0] in self.robot_geoms else pair[0]
            body = int(self._model.geom_bodyid[other])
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


def _placement_shift(
    scene: ToasterScene,
    step: BreadTransfer,
    phase: StepPhase,
    trace: ReplayTrace,
) -> tuple[np.ndarray, str, float]:
    """Move the release over the seat, and let gravity do the rest.

    Only the horizontal miss is corrected.  How high above the seat the operator
    let go is the operator's, and the drop finishes on its own once the slice is
    over the mouth; driving the release down to the seated height instead pushes
    the slice into the seat floor while the jaws still hold it.  Measured on
    layout0 ``task0``: the slice is 27 mm along the slot's long axis and 30 mm
    above the seated pose at release, and every candidate that also closes the
    30 mm fails while the horizontal ones seat it.
    """

    seated = np.asarray(seated_bread_pose(scene, step.target).position_m)
    actual = trace.bread_center_at(step.bread, phase.key_frame)
    shift = np.array([seated[0] - actual[0], seated[1] - actual[1], 0.0])
    distance = float(np.linalg.norm(shift))
    held = float(np.linalg.norm(actual - trace.tool_at(phase.key_frame)))
    if held > HELD_SLICE_RADIUS_M:
        return (
            np.zeros(3),
            f"slice {held * 1000.0:.0f} mm from the jaws at release",
            distance,
        )
    return shift, f"release moved {distance * 1000.0:.1f} mm over the seat", distance


def _mechanism_shift(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    step: PressSwitch | MoveSlider,
    phase: StepPhase,
    trace: ReplayTrace,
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
    if owed <= 0.0:
        return np.zeros(3), f"{note}, endpoint touched but not held", 0.0
    geom, _, _, _ = _mechanism_names(step)
    if not trace.control_reached(geom, phase):
        # Nothing here is a depth problem.  On layout0 task7 the moving jaw jams
        # on the toaster body 35 mm above the button, so the pressing finger
        # never arrives, and 8 mm more push along the panel normal takes the
        # rocker down from 0.038 rad to 0.019 rather than up.
        return np.zeros(3), f"{note}, the arm never touched the control", owed
    travel = min(owed + MECHANISM_OVERSHOOT_M, MAX_LOCAL_SHIFT_M)
    axis = mechanism_push_axis(model, data, step)
    return axis * travel, f"{note}, pushed on {travel * 1000.0:.1f} mm", owed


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
    for phase in phases:
        step = spec.steps[phase.step_index]
        if bool(step_results[phase.step_index]["success"]):
            residuals[phase.step_index] = 0.0
            continue
        if isinstance(step, BreadTransfer):
            shift, reason, miss = _placement_shift(scene, step, phase, trace)
        else:
            shift, reason, miss = _mechanism_shift(model, data, step, phase, trace)
        residuals[phase.step_index] = miss
        if not np.any(shift):
            continue
        previous = updated.get(phase.step_index)
        total = shift if previous is None else previous.shift_m + shift
        norm = float(np.linalg.norm(total))
        if norm > MAX_LOCAL_SHIFT_M:
            total = total * (MAX_LOCAL_SHIFT_M / norm)
        updated[phase.step_index] = StepCorrection(
            step_index=phase.step_index,
            kind=step.kind,
            frame=phase.key_frame,
            shift_m=total,
            reason=reason,
        )
    return updated, [entry.to_dict() for entry in updated.values()], residuals


__all__ = [
    "MAX_CORRECTION_PASSES",
    "MAX_LOCAL_SHIFT_M",
    "MECHANISM_JOINT_BY_KIND",
    "ReplayTrace",
    "StepCorrection",
    "StepPhase",
    "correction_knots",
    "local_corrections",
    "mechanism_push_axis",
    "resolve_phases",
    "transfer_anchor_pairs",
]
