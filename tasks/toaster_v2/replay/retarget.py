"""Retarget a real toaster_v21 clip onto a frozen numbered layout.

Furniture poses do not follow the clip.  The five layouts are the scene.  The
arm is warped onto those poses so every episode of a layout aims at the same
toaster and container::

    p' = p + d(t)
    d(t) = (sim_center - clip_object_xy) + layout_residual
    R' = Rz(dtheta) @ R
    dtheta = azimuth(p') - azimuth(p)

``clip_object_xy`` is a trajectory retarget onto the frozen scene, not a new
scene.  Per-clip toaster/container bias is not applied; the millimetre leftover
that used to live there is one shared residual per layout.  Slice offsets still
move a grasp onto a jittered bread.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Sequence

import mujoco
import numpy as np

from tasks.assets.toaster.model import ToasterScene
from tasks.common.arm import JOINTS, SUBSTEPS
from tasks.toaster_v2.layout import object_residual_m
from tasks.toaster_v2.replay.clips import RealClip

if TYPE_CHECKING:
    from tasks.toaster_v2.catalog import TaskSpec
    from tasks.toaster_v2.instance import ToasterInstance

ARM_JOINTS = JOINTS[:5]
# Only box4/box5 face box2/box3.  box6/box7 sit higher on the fixed finger with
# no moving counterpart, so averaging them in lifts the tool point 8 mm and puts
# every measured grasp above the bread's top edge.
STATIC_PADS = ("fixed_jaw_box4", "fixed_jaw_box5")
MOVING_PADS = ("moving_jaw_box2", "moving_jaw_box3")
CONTROL_HZ = 1000.0 / SUBSTEPS
ROT_SCALE_M = 0.05          # one radian of wrist error counts as 50 mm
JOINT_SCALE_M = 0.05        # and so does one radian of drift off the seed
MAX_STEP_RAD = 0.15         # keep Gauss-Newton away from wrist singularities
PLATEAU_LEAD_FRAMES = 25    # hold the offset flat from ~0.8 s before an anchor
PLATEAU_TRAIL_FRAMES = 12
# A correction is held flat across its whole step, not just the instant it was
# measured at, and rides in and out on its own ramp so it touches nothing else.
# Neighbouring knots split the gap at the midpoint: a white-press bump that
# still occupies the slider stroke is how layout0 task6 latches the rocker and
# then leaves the lever down.
CORRECTION_PLATEAU_FRAMES = 25
CORRECTION_RAMP_FRAMES = 25
# Extra close, only while the jaw is already gripping.  A rigid 11 mm slice
# commanded to its own thickness carries no pad force; layout0's two-transfer
# clip bakes 0.06 rad of that squeeze into grip_bias, layout4's does not, and
# the second slice there leaves the pads mid-carry.
CARRY_SQUEEZE_RAD = 0.06
# Extra jaw opening on the way into a missed toaster-slot pick.  The clip
# already closes ~10 frames before the grasp; a 30-50 mm height correction then
# punches the slice's top instead of sliding the pads down around it.  Zeroed
# at the grasp so carry still uses the closed command (and any squeeze).
SLOT_APPROACH_OPEN_RAD = 0.20
SLOT_APPROACH_OPEN_LEAD_FRAMES = 25
SLOT_APPROACH_OPEN_FADE_FRAMES = 8
# The simulated toaster slot holds a slice at +20 deg; the container seats it
# against its own printed wedge instead, at +39.1 deg in the front pocket and
# +35.4 deg in the rear (ACTION_SPEC 1.2.1).  The real toaster slot leans its
# slices at about +49 deg: the 20 deg slot seat was picked to make the
# simulated grasp easy, never measured.  The clips record that angle per anchor
# but the warp deliberately does not correct it: turning the tool about the
# bread's long axis asks a 5-DoF arm for a tool yaw it cannot produce, and
# measured 0.4-1.0 rad of unreachable wrist residual against 0.05 rad without.
# The residual seat difference is absorbed by the slot placement gate instead.
# Evidence: artifacts/tasks/toaster/202608261620_real_retarget/release_tilt.py.
REAL_SLOT_SEAT_TILT_DEG = 49.0


def object_centers_m(scene: ToasterScene) -> dict[str, np.ndarray]:
    """Where the simulated scene puts the two objects the clips are anchored to."""

    return {
        "toaster": np.array([*scene.toaster_center_xy_m, 0.0]),
        "container": np.array([*scene.bread_box_center_m[:2], 0.0]),
    }


def _smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _interpolate(frames: int, points: Sequence[tuple[int, np.ndarray]]) -> np.ndarray:
    """Smoothstep through ordered knots, holding the end values outside them."""

    times: list[int] = []
    for index, (time, _) in enumerate(points):
        times.append(time if index == 0 else max(time, times[-1] + 1))

    out = np.zeros((frames, 3))
    for index in range(len(points) - 1):
        start, end = times[index], times[index + 1]
        low, high = max(start, 0), min(end, frames - 1)
        if high < low:
            continue
        blend = _smoothstep((np.arange(low, high + 1) - start) / max(end - start, 1))
        out[low : high + 1] = (
            points[index][1] + blend[:, None] * (points[index + 1][1] - points[index][1])
        )
    out[: max(times[0], 0)] = points[0][1]
    if times[-1] < frames - 1:
        out[times[-1] :] = points[-1][1]
    return out


def anchor_schedule(
    clip: RealClip,
    scene: ToasterScene,
    slice_offsets: Mapping[int, np.ndarray] | None = None,
) -> np.ndarray:
    """Warp the tool onto the frozen layout, plus one shared residual.

    ``sim_center - clip_object_xy`` aims this episode at the numbered pose.
    ``layout_residual`` is the millimetre leftover that used to be a per-clip
    furniture bias; it is the same for every clip of the layout.  Per-clip
    ``bias_m`` is ignored.  ``slice_offsets`` still moves a grasp onto a bread
    that was seated off the nominal pose.

    Zero knots at the clip ends are omitted when a contact plateau already
    covers frame 0 or the last frame, so a stitched window does not ramp the
    tool off the seat it is already touching.
    """

    centers = object_centers_m(scene)
    residual = object_residual_m(clip.layout)
    knots: list[tuple[int, np.ndarray]] = []
    for index, anchor in enumerate(clip.anchors):
        warp = (
            centers[anchor.owner]
            - np.array([*anchor.object_xy_m, 0.0])
            + residual[anchor.owner]
        )
        if slice_offsets is not None:
            warp = warp + np.asarray(slice_offsets.get(index, 0.0), dtype=float)
        knots.append((anchor.frame - PLATEAU_LEAD_FRAMES, warp))
        knots.append((anchor.frame + PLATEAU_TRAIL_FRAMES, warp))
    if not knots:
        return np.zeros((clip.frame_count, 3))
    # Whole clips leave and return to rest, so the warp fades to zero at both
    # ends.  A stitched contact window starts at the approach plateau and ends
    # on a release (plus a short retreat): fading from zero there aims the
    # first and last contact at the unwarped rest instead of the frozen seat.
    points: list[tuple[int, np.ndarray]] = []
    if knots[0][0] > 0:
        points.append((0, np.zeros(3)))
    points.extend(knots)
    if knots[-1][0] < clip.frame_count - 1:
        points.append((clip.frame_count - 1, np.zeros(3)))
    return _interpolate(clip.frame_count, points)


def grasp_slice_offsets(
    clip: RealClip,
    spec: "TaskSpec",
    scene: ToasterScene,
    instance: "ToasterInstance | None",
) -> dict[int, np.ndarray]:
    """How far each grasped slice sits from the seat the clip aimed at.

    Only grasps move.  A release is aimed at a seat, and a seat does not drift
    off its own owner, so a jittered slice must not drag the placement with it -
    the point of the placement is to put the slice back where the seat is.
    """

    from tasks.toaster_v2.catalog import BreadTransfer
    from tasks.toaster_v2.instance import seated_bread_pose
    from tasks.toaster_v2.replay.correction import transfer_anchor_pairs

    if instance is None:
        return {}
    transfers = [step for step in spec.steps if isinstance(step, BreadTransfer)]
    pairs = transfer_anchor_pairs(clip)
    offsets: dict[int, np.ndarray] = {}
    for step, (grasp_index, _) in zip(transfers, pairs):
        pose = instance.bread_poses.get(step.bread)
        if pose is None:
            continue
        seated = np.asarray(
            seated_bread_pose(scene, step.source).position_m, dtype=float
        )
        shift = np.asarray(pose.position_m, dtype=float) - seated
        if np.any(shift):
            offsets[grasp_index] = shift
    return offsets


def _bump_schedule(
    frames: int,
    corrections: Mapping[int, np.ndarray],
    plateau: int,
    ramp: int,
) -> np.ndarray:
    """One local bump per knot: zero, up, flat, back to zero."""

    out = np.zeros((frames, 3))
    for frame, value in corrections.items():
        shift = np.asarray(value, dtype=float)
        if not np.any(shift):
            continue
        out += _interpolate(
            frames,
            [
                (frame - plateau - ramp, np.zeros(3)),
                (frame - plateau, shift),
                (frame + plateau, shift),
                (frame + plateau + ramp, np.zeros(3)),
            ],
        )
    return out


def correction_schedule(
    frames: int, corrections: Mapping[int, np.ndarray]
) -> np.ndarray:
    """Clip mechanism calibration: a full-width bump that is part of the clip.

    Measured local corrections use ``tight_correction_schedule`` so a white
    press does not occupy the slider stroke after it.
    """

    return _bump_schedule(
        frames, corrections, CORRECTION_PLATEAU_FRAMES, CORRECTION_RAMP_FRAMES
    )


def tight_correction_schedule(
    frames: int, corrections: Mapping[int, np.ndarray]
) -> np.ndarray:
    """Shorter bump for simulator-measured corrections.

    A full 25+25 press knot on layout0 task6 still occupies the slider
    approach; 8+12 dies about 0.7 s before a typical slider key frame.
    """

    return _bump_schedule(frames, corrections, 8, 12)


def approach_open_schedule(
    frames: int,
    windows: Sequence[tuple[int, int, float]],
    *,
    fade: int = SLOT_APPROACH_OPEN_FADE_FRAMES,
) -> np.ndarray:
    """Per-frame extra jaw opening: full on ``[start, grasp - fade)``, 0 at grasp.

    ``windows`` are ``(start_frame, grasp_frame, extra_rad)``.  Start is already
    clipped to the previous release so a second-slot pick cannot open the pads
    during the first carry.
    """

    out = np.zeros(frames, dtype=float)
    for start, grasp, extra in windows:
        extra = float(extra)
        if extra <= 0.0:
            continue
        low = int(np.clip(start, 0, frames - 1))
        end = int(np.clip(grasp, 0, frames))
        if end <= low:
            continue
        fade_start = max(end - max(int(fade), 1), low)
        if fade_start > low:
            out[low:fade_start] += extra
        span = end - fade_start
        if span > 0:
            blend = _smoothstep((np.arange(span) + 1) / span)
            out[fade_start:end] += extra * (1.0 - blend)
    return out


def warp_schedule(
    clip: RealClip,
    scene: ToasterScene,
    corrections: Mapping[int, np.ndarray] | None = None,
    slice_offsets: Mapping[int, np.ndarray] | None = None,
    seeds: Mapping[int, np.ndarray] | None = None,
) -> np.ndarray:
    """Per-frame tool shift: shared layout residual plus local corrections.

    Whole clips fade to zero at both ends so the arm leaves and returns to
    rest.  Contact windows that already cover those ends keep the plateau
    instead.  ``seeds`` are the clip's own mechanism calibration and keep a
    full plateau.  ``corrections`` are measured in the simulator after the
    layout is frozen and use a tight plateau so they do not occupy the next
    step - see ``replay.correction``.
    """

    schedule = anchor_schedule(clip, scene, slice_offsets)
    if seeds:
        schedule = schedule + correction_schedule(clip.frame_count, seeds)
    if corrections:
        schedule = schedule + tight_correction_schedule(clip.frame_count, corrections)
    return schedule


def _rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(
        quaternion, np.ascontiguousarray(target @ current.T).reshape(9)
    )
    velocity = np.empty(3)
    mujoco.mju_quat2Vel(velocity, quaternion, 1.0)
    return velocity


class ToolRetargeter:
    """Solve the five arm joints for a shifted copy of a real tool pose."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model, self.data = model, data
        joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINTS
        ]
        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in joint_ids])
        self.dof_adr = np.array([model.jnt_dofadr[j] for j in joint_ids[:5]])
        self.limits = model.jnt_range[joint_ids]
        self.body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self.pads = {
            name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in STATIC_PADS + MOVING_PADS
        }
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.base_xy = model.body_pos[base][:2].copy()

    def _pose(self, q6: np.ndarray) -> None:
        """Put the arm at ``q6``; the caller owns what the Jacobian is built on.

        ``mj_jac`` reads ``cdof`` and ``subtree_com``, and ``mj_kinematics`` does
        not touch either, so the Jacobian here is the one left by the last full
        step of whatever ran before - the solve is exact in position (0.15 mm)
        but the *path* it takes there depends on that state.  Two consequences,
        both measured:

        * the caller must reset before solving, or a second replay in the same
          process aims somewhere slightly different and lands a placed slice
          75 mm away;
        * adding ``mj_comPos`` here is the real fix and is deliberately *not*
          done in this change.  Every clip's millimetre bias was scanned against
          this solve, and swapping in the exact Jacobian takes S2 from 29/30 to
          23/30 until they are rescanned - the same coupling that made the
          continuity fix drop 25/30 to 16/30 before its own rescan.
        """

        self.data.qpos[self.qpos_adr] = q6
        mujoco.mj_kinematics(self.model, self.data)

    def tool_pose(self, q6: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Jaw-pad midpoint, gripper orientation, and the midpoint in body frame."""

        self._pose(q6)
        static = np.mean([self.data.geom_xpos[self.pads[n]] for n in STATIC_PADS], axis=0)
        moving = np.mean([self.data.geom_xpos[self.pads[n]] for n in MOVING_PADS], axis=0)
        rotation = self.data.xmat[self.body].reshape(3, 3).copy()
        midpoint = 0.5 * (static + moving)
        local = rotation.T @ (midpoint - self.data.xpos[self.body])
        return midpoint, rotation, local

    def _residual(
        self,
        q6: np.ndarray,
        goal_p: np.ndarray,
        goal_r: np.ndarray,
        local: np.ndarray,
        seed: np.ndarray,
        weight: float,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        self._pose(q6)
        rotation = self.data.xmat[self.body].reshape(3, 3)
        point = self.data.xpos[self.body] + rotation @ local
        position_error = goal_p - point
        wrist_error = _rotation_error(goal_r, rotation)
        return (
            np.concatenate(
                [
                    position_error,
                    ROT_SCALE_M * wrist_error,
                    weight * (seed[:5] - q6[:5]),
                ]
            ),
            point,
            float(np.linalg.norm(position_error)),
            float(np.linalg.norm(wrist_error)),
        )

    def solve(
        self,
        q6: np.ndarray,
        warp: np.ndarray,
        *,
        seed: np.ndarray | None = None,
        iterations: int = 30,
    ) -> tuple[np.ndarray, float, float]:
        """Levenberg-Marquardt onto the warped pose; never worse than the seed.

        Without ``seed`` every frame is solved from its own reference pose, and
        neighbouring frames settle on different branches of an over-determined
        6-D task.  That shows up as tremor the real arm never had: 1.4x to 3.9x
        the reference's per-frame second difference, and up to 7x through the
        slow contact phases the operator spent the most time in.  Seeding from
        the previous frame and paying for drift off that seed holds one branch
        for the whole clip - the injected tremor falls to 1.0x and the worst
        tracking error falls with it (24 mm to 4 mm on layout2 task5).
        """

        midpoint, rotation, local = self.tool_pose(q6)
        goal_p = midpoint + warp
        azimuth = np.arctan2(goal_p[1] - self.base_xy[1], goal_p[0] - self.base_xy[0])
        azimuth -= np.arctan2(
            midpoint[1] - self.base_xy[1], midpoint[0] - self.base_xy[0]
        )
        cos, sin = np.cos(azimuth), np.sin(azimuth)
        goal_r = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]) @ rotation

        if seed is None:
            # The first frame has nothing to stay continuous with, so it is
            # solved free of the seed term.
            seed = q6.copy()
            seed[0] = np.clip(seed[0] + azimuth, self.limits[0, 0], self.limits[0, 1])
            weight = 0.0
        else:
            # The jaw is never solved for, so the seed keeps the real command.
            seed = np.concatenate([np.clip(seed[:5], *self.limits[:5].T), q6[5:]])
            weight = JOINT_SCALE_M
        q = seed.copy()
        error, point, position_error, wrist_error = self._residual(
            q, goal_p, goal_r, local, seed, weight
        )
        cost = float(error @ error)
        best = (cost, q.copy(), position_error, wrist_error)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        damping = 1e-4
        for _ in range(iterations):
            if best[2] < 1e-5 and best[3] < 1e-4:
                break
            mujoco.mj_jac(self.model, self.data, jacp, jacr, point, self.body)
            jacobian = np.vstack(
                [
                    jacp[:, self.dof_adr],
                    ROT_SCALE_M * jacr[:, self.dof_adr],
                    weight * np.eye(5),
                ]
            )
            step = np.linalg.solve(
                jacobian.T @ jacobian + damping * np.eye(5), jacobian.T @ error
            )
            norm = float(np.linalg.norm(step))
            if norm > MAX_STEP_RAD:
                step *= MAX_STEP_RAD / norm
            trial = q.copy()
            trial[:5] = np.clip(q[:5] + step, self.limits[:5, 0], self.limits[:5, 1])
            candidate = self._residual(trial, goal_p, goal_r, local, seed, weight)
            trial_cost = float(candidate[0] @ candidate[0])
            if trial_cost < cost:
                q, error, point = trial, candidate[0], candidate[1]
                cost, position_error, wrist_error = trial_cost, candidate[2], candidate[3]
                damping = max(damping * 0.4, 1e-7)
                if cost < best[0]:
                    best = (cost, q.copy(), position_error, wrist_error)
            else:
                damping *= 6.0
                if damping > 1e3:
                    break
                self._residual(q, goal_p, goal_r, local, seed, weight)
        return best[1], best[2], best[3]


def resample(traj: np.ndarray, fps_in: float, fps_out: float) -> np.ndarray:
    times_in = np.arange(traj.shape[0]) / fps_in
    times_out = np.arange(0.0, times_in[-1] + 1e-9, 1.0 / fps_out)
    return np.stack(
        [np.interp(times_out, times_in, traj[:, j]) for j in range(traj.shape[1])],
        axis=1,
    )


def retarget_clip(
    clip: RealClip,
    scene: ToasterScene,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    corrections: Mapping[int, np.ndarray] | None = None,
    slice_offsets: Mapping[int, np.ndarray] | None = None,
    grip_squeeze_rad: float = 0.0,
    seeds: Mapping[int, np.ndarray] | None = None,
    grip_approach_open: Sequence[tuple[int, int, float]] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Return control-rate joint targets plus the worst residual of the solve."""

    solver = ToolRetargeter(model, data)
    # The real servos fold further than the MuJoCo model allows (shoulder_lift
    # reaches -1.87 rad against a -1.75 rad limit).  Clamp the reference pose so
    # the retarget aims at something the simulated arm can actually hold.
    reference = np.clip(clip.joints_rad, solver.limits[:, 0], solver.limits[:, 1])
    warps = warp_schedule(clip, scene, corrections, slice_offsets, seeds=seeds)
    solved = np.empty_like(reference)
    worst_position = worst_wrist = 0.0
    previous: np.ndarray | None = None
    for index, (q6, warp) in enumerate(zip(reference, warps)):
        # Carry the last solve forward by the reference's own joint increment,
        # so each frame starts on the branch the previous one ended on.
        seed = None if previous is None else previous + (q6 - reference[index - 1])
        solved[index], position_error, wrist_error = solver.solve(q6, warp, seed=seed)
        previous = solved[index]
        worst_position = max(worst_position, position_error)
        worst_wrist = max(worst_wrist, wrist_error)
    # A rigid 11 mm bread held by a position-controlled jaw commanded to exactly
    # its own thickness carries almost no normal force and pivots out of the
    # pads.  Closing further past the real command restores the squeeze the real
    # compliant bread produced; the open end of the stroke barely moves.
    # Uniform extra close, the same way a clip's grip_bias is applied: a step
    # only on already-closed frames slaps the slice out of the pads (layout4
    # task3 fell through the table at 0.06 rad of that discontinuity).
    extra_open = (
        approach_open_schedule(solved.shape[0], grip_approach_open)
        if grip_approach_open
        else 0.0
    )
    solved[:, 5] = np.clip(
        solved[:, 5] - clip.grip_bias_rad - float(grip_squeeze_rad) + extra_open,
        solver.limits[5, 0],
        solver.limits[5, 1],
    )
    targets = resample(solved, clip.fps, CONTROL_HZ)
    diagnostics = {
        "worst_position_error_mm": worst_position * 1000.0,
        "worst_wrist_error_mrad": worst_wrist * 1000.0,
        "max_shift_mm": float(np.abs(warps).max() * 1000.0),
    }
    return targets, diagnostics


__all__ = [
    "ARM_JOINTS",
    "CARRY_SQUEEZE_RAD",
    "CONTROL_HZ",
    "PLATEAU_LEAD_FRAMES",
    "PLATEAU_TRAIL_FRAMES",
    "SLOT_APPROACH_OPEN_FADE_FRAMES",
    "SLOT_APPROACH_OPEN_LEAD_FRAMES",
    "SLOT_APPROACH_OPEN_RAD",
    "approach_open_schedule",
    "JOINT_SCALE_M",
    "REAL_SLOT_SEAT_TILT_DEG",
    "ToolRetargeter",
    "anchor_schedule",
    "grasp_slice_offsets",
    "correction_schedule",
    "tight_correction_schedule",
    "object_centers_m",
    "resample",
    "retarget_clip",
    "warp_schedule",
]
