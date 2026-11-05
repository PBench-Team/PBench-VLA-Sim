"""Per-tick record of a toaster replay, and the arm-collision diagnostic.

``ReplayTrace.sample(data)`` is called once per control tick.  It keeps the
bread centres, the rocker/slider joints, the jaw-pad midpoint, which controls
the arm touched, the hand's push on each mechanism, every seat's hardest push
on each slice, the hand's hardest push on each slice, and every contact between
a non-hand arm geom and the scene (``body_hit``).
"""

from __future__ import annotations

import mujoco
import numpy as np

from tasks.assets.toaster.model import (
    bread_box_collision_geom_names,
    toaster_slot_collision_geom_names,
)
from tasks.common.cadence import BASE_CONTROL_HZ
from tasks.common.tool_ik import MOVING_PADS, STATIC_PADS
from tasks.toaster_v2.catalog import MoveSlider, PressSwitch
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
)
from tasks.toaster_v2.success import container_bounds

SLIDER_BODY_NAME = "toaster_slider"
MECHANISM_BODY_NAMES = (*SWITCH_BODY_BY_COLOR.values(), SLIDER_BODY_NAME)
# The hand is the only part of the arm the task ever asks to touch anything.
HAND_BODY_NAMES = ("gripper", "moving_jaw_so101_v1")
# A slice this far above its seat's floor has not arrived yet: a contact up
# there is the rim or a wall, not the seat taking the weight.  Same line the
# success criterion draws.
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


def seat_floor_heights(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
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


class ReplayTrace:
    """What the simulator did during one replay, sampled per control frame."""

    def __init__(
        self, model: mujoco.MjModel, offset: int = 0, fps: float = BASE_CONTROL_HZ
    ) -> None:
        """``offset`` is the control tick of clip frame 0 (the lead-in length)."""

        self.fps = float(fps)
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
        self.control_gap_m: dict[str, list[float]] = {
            name: [] for name in self.controls
        }
        self.control_touched: dict[str, list[bool]] = {
            name: [] for name in self.controls
        }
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
            _named_id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in HAND_BODY_NAMES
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
        control = self.offset + round(clip_frame * BASE_CONTROL_HZ / self.fps)
        return int(np.clip(control, 0, len(self) - 1))

    def clip_frame(self, control_index: int) -> int:
        return round((control_index - self.offset) * self.fps / BASE_CONTROL_HZ)

    def bread_center_at(self, bread: str, clip_frame: int) -> np.ndarray:
        return self.bread_center_m[bread][self.control_index(clip_frame)]

    def tool_at(self, clip_frame: int) -> np.ndarray:
        return self.tool_m[self.control_index(clip_frame)]


__all__ = [
    "HAND_BODY_NAMES",
    "SEAT_GEOM_NAMES",
    "ReplayTrace",
    "arm_collisions",
    "mechanism_push_axis",
    "seat_floor_heights",
]
