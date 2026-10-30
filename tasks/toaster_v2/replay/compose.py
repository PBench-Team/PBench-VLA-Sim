"""Stitch primitive segments into one clip: contact from mothers, ramps between.

A segment is still a view.  This copies the contact joints (approach plateau
through release, plus a short original retreat) and fills the remaining gap
with the same joint-space ramp the replay uses to leave home.  It is not a
collision-free transit planner.

Return-to-home is not part of a stitched sub-trajectory.  Mother clips often
end by driving back to rest; last mechanism windows used to span to that clip
end, and ``home`` / ``linked_home`` used to detour through
``ROBOT_INITIAL_QPOS_RAD`` between groups.  Both concatenated a rest visit
into the middle of the same task.  Replay already ramps home around the
finished clip, so this module drops trailing rest and uses a direct joint
ramp at every group boundary.  ``native`` additionally retains the mother's
pre-contact approach, preserves adjacent same-mother steps, and rejects rest
visits instead of admitting a task-internal homing detour.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.toaster_v2.catalog import BreadTransfer, get_task
from tasks.toaster_v2.replay.clips import Anchor, RealClip
from tasks.toaster_v2.replay.segments import PLATEAU_LEAD_FRAMES, Segment

# Slowest joint 0.02 rad per clip frame; same pacing as the home ramps.
MAX_JOINT_DELTA_PER_FRAME_RAD = 0.02
GRIP_JOINT = 5
STITCH_EPISODE_BASE = 1_000_000
# Same length as ``retarget.PLATEAU_TRAIL_FRAMES``.  Copied so this module
# does not import MuJoCo.  Covers the warp trail after release and lifts the
# pads off the placed slice before the joint-space bridge.
RETREAT_FRAMES = 12
# Arm max-norm below this is a rest visit.  Real clips settle around 0.23 rad
# of ``ROBOT_INITIAL_QPOS_RAD``; 0.35 still ignores workspace motion.
HOME_RETURN_DIST_RAD = 0.35
BRIDGE_DIRECT = "direct"
BRIDGE_HOME = "home"
BRIDGE_LINKED_DIRECT = "linked_direct"
BRIDGE_LINKED_HOME = "linked_home"
BRIDGE_NATIVE = "native"
# Preserve one second of the mother's approach before the contact plateau.
NATIVE_APPROACH_SECONDS = 1.0
BRIDGE_MODES = (
    BRIDGE_DIRECT,
    BRIDGE_HOME,
    BRIDGE_LINKED_DIRECT,
    BRIDGE_LINKED_HOME,
    BRIDGE_NATIVE,
)


def _linked_pair(previous: Segment, current: Segment) -> bool:
    return (
        previous.layout_id == current.layout_id
        and previous.source_task == current.source_task
        and previous.episode == current.episode
        and current.step_index == previous.step_index + 1
    )


def joint_ramp(
    start: np.ndarray,
    end: np.ndarray,
    max_delta_rad: float = MAX_JOINT_DELTA_PER_FRAME_RAD,
) -> np.ndarray:
    """Smooth joint-space bridge, paced by the slowest joint.

    The first row is after ``start``; the last row is ``end``.  Identical poses
    yield a single copy of ``end``.  ``max_delta_rad`` is per row: clip frames
    here, control ticks in the replay's home ramps.
    """

    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    span = float(np.max(np.abs(end - start)))
    frames = max(int(np.ceil(span / max_delta_rad)), 1)
    blend = np.linspace(0.0, 1.0, frames + 1)[1:]
    blend = blend * blend * (3.0 - 2.0 * blend)
    return start + blend[:, None] * (end - start)


def stitch_episode(
    segments: Sequence[Segment], *, bridge: str = BRIDGE_DIRECT
) -> int:
    """Synthetic episode id that cannot collide with toaster_v21 (0-429)."""

    if not segments:
        raise ValueError("stitching needs at least one segment")
    if bridge not in BRIDGE_MODES:
        raise ValueError(f"unknown stitch bridge {bridge!r}")
    layout_id = int(segments[0].layout_id)
    if bridge == BRIDGE_DIRECT and len(segments) == 2:
        return (
            STITCH_EPISODE_BASE
            + layout_id * 100_000
            + int(segments[0].episode) * 1000
            + int(segments[1].episode)
        )
    payload = bridge + "|" + "|".join(
        f"{segment.source_task}:{segment.episode}:{segment.step_index}"
        for segment in segments
    )
    digest = int(
        hashlib.sha1(f"{layout_id}|{payload}".encode("utf-8")).hexdigest()[:8],
        16,
    )
    return 3_000_000 + (digest % 700_000_000)


def _arm_home_dist(joints: np.ndarray) -> np.ndarray:
    home = np.asarray(ROBOT_INITIAL_QPOS_RAD[:GRIP_JOINT], dtype=float)
    arm = np.asarray(joints[..., :GRIP_JOINT], dtype=float)
    return np.max(np.abs(arm - home), axis=-1)


def _trim_return_home(clip: RealClip, first: int, end: int) -> int:
    """Drop trailing frames that have already driven back to rest.

    Last mechanism steps split the remainder of the mother clip, so
    ``segment.last_frame`` is often the clip end and includes the original
    homing.  Keep a short retreat after the last workspace pose; replay adds
    the episode-level return home.
    """

    first = int(first)
    end = int(end)
    if end <= first:
        return end
    dist = _arm_home_dist(clip.joints_rad[first : end + 1])
    away = np.where(dist > HOME_RETURN_DIST_RAD)[0]
    if away.size == 0:
        return first
    cut = first + int(away[-1]) + RETREAT_FRAMES
    return min(end, max(cut, first))


def retreat_last_frame(clip: RealClip, segment: Segment) -> int:
    """Last mother-clip frame copied after this contact window.

    Stops before the next grasp's approach plateau on the same clip, and at
    the clip end.  A window that already sits against the next approach
    copies no extra frames.  Trailing return-to-home on the mother clip is
    not copied.
    """

    last = int(segment.last_frame)
    end = min(last + RETREAT_FRAMES, clip.frame_count - 1)
    later = [
        int(anchor.frame) - PLATEAU_LEAD_FRAMES
        for anchor in clip.anchors
        if anchor.kind == "grasp" and int(anchor.frame) > last
    ]
    if later:
        end = min(end, max(min(later) - 1, last))
    return _trim_return_home(clip, int(segment.first_frame), end)


def _copy_joints(clip: RealClip, first: int, last: int) -> np.ndarray:
    if last < first:
        raise ValueError(
            f"clip ep{clip.episode:06d} joint window {first}..{last} is empty"
        )
    if last >= clip.frame_count:
        raise ValueError(
            f"clip ep{clip.episode:06d} is {clip.frame_count} frames, "
            f"window ends at {last}"
        )
    chunk = np.asarray(clip.joints_rad[first : last + 1], dtype=float).copy()
    chunk[:, GRIP_JOINT] -= float(clip.grip_bias_rad)
    return chunk


def native_first_frame(clip: RealClip, segment: Segment) -> int:
    """Keep the original approach without borrowing a preceding contact or home.

    A ramp straight to the plateau can reach the bread from the side while
    closing the jaws.  Retain the mother's approach instead; never cross its
    previous release/retreat or a rest visit.  Mechanism windows already
    include their approach and must not borrow another primitive, but a
    one-step mother clip is its own episode: its single window opens on the
    rest pose it started from, and copying that into the middle of a task
    concatenates a return home.  Drop those leading rest frames and keep the
    stroke; replay ramps into it like any other group.
    """

    first = int(segment.first_frame)
    if segment.grasp_frame is None:
        last = min(int(segment.last_frame), clip.frame_count - 1)
        away = np.flatnonzero(
            _arm_home_dist(clip.joints_rad[first : last + 1]) > HOME_RETURN_DIST_RAD
        )
        return first if not away.size else first + int(away[0])
    if segment.step_index > 0 and not isinstance(
        get_task(segment.source_task).steps[segment.step_index - 1], BreadTransfer
    ):
        return first
    releases = [
        int(anchor.frame) + RETREAT_FRAMES + 1
        for anchor in clip.anchors
        if anchor.kind == "release" and int(anchor.frame) < first
    ]
    lower = min(first, max(releases, default=0))
    start = max(lower, first - int(round(clip.fps * NATIVE_APPROACH_SECONDS)))
    visits = np.flatnonzero(
        _arm_home_dist(clip.joints_rad[start:first]) <= HOME_RETURN_DIST_RAD
    )
    if visits.size:
        start += int(visits[-1]) + 1
    return start


def _contact_anchors(clip: RealClip, segment: Segment) -> tuple[Anchor, ...]:
    first = int(segment.first_frame)
    last = min(int(segment.last_frame), clip.frame_count - 1)
    if segment.grasp_frame is None:
        return tuple(
            anchor
            for anchor in clip.anchors
            if first <= int(anchor.frame) <= last
        )
    wanted = {last, int(segment.grasp_frame)}
    found = tuple(
        anchor
        for anchor in clip.anchors
        if int(anchor.frame) in wanted and first <= int(anchor.frame) <= last
    )
    if not any(
        anchor.kind == "grasp" and int(anchor.frame) == int(segment.grasp_frame)
        for anchor in found
    ):
        raise ValueError(
            f"clip ep{clip.episode:06d} has no grasp at frame {segment.grasp_frame}"
        )
    if not any(
        anchor.kind == "release" and int(anchor.frame) == int(segment.last_frame)
        for anchor in found
    ):
        raise ValueError(
            f"clip ep{clip.episode:06d} has no release at frame {segment.last_frame}"
        )
    return found


def stitch_clip(
    segments: Sequence[Segment],
    clips: Sequence[RealClip],
    *,
    task_id: str,
    bridge: str = BRIDGE_DIRECT,
) -> RealClip:
    """Contact joints and a short original retreat, joint-space ramp in between."""

    if len(segments) != len(clips):
        raise ValueError("each segment needs its mother clip")
    if len(segments) < 1:
        raise ValueError("stitching needs at least one segment")
    if bridge not in BRIDGE_MODES:
        raise ValueError(f"unknown stitch bridge {bridge!r}")
    layout_id = int(segments[0].layout_id)
    fps = int(clips[0].fps)
    for segment, clip in zip(segments, clips):
        if int(segment.layout_id) != layout_id:
            raise ValueError("stitched segments must share a layout")
        if int(clip.layout) != layout_id or int(clip.episode) != int(segment.episode):
            raise ValueError(
                f"clip ep{clip.episode:06d} layout {clip.layout} does not match "
                f"segment ep{segment.episode:06d} layout {segment.layout_id}"
            )
        if int(clip.fps) != fps:
            raise ValueError("stitched clips must share fps")

    linked = bridge in (BRIDGE_LINKED_DIRECT, BRIDGE_LINKED_HOME, BRIDGE_NATIVE)
    groups: list[list[tuple[Segment, RealClip]]] = []
    for segment, clip in zip(segments, clips):
        if linked and groups and _linked_pair(groups[-1][-1][0], segment):
            groups[-1].append((segment, clip))
        else:
            groups.append([(segment, clip)])

    pieces: list[np.ndarray] = []
    anchors: list[Anchor] = []
    for index, group in enumerate(groups):
        first_segment, clip = group[0]
        last_segment = group[-1][0]
        first = (
            native_first_frame(clip, first_segment)
            if bridge == BRIDGE_NATIVE
            else int(first_segment.first_frame)
        )
        last = retreat_last_frame(clip, last_segment)
        if bridge == BRIDGE_NATIVE:
            # Do not append the old trimmer's extra frames inside the rest
            # region.  Never silently truncate a contact anchor.
            dist = _arm_home_dist(clip.joints_rad[first:last + 1])
            away = np.flatnonzero(dist > HOME_RETURN_DIST_RAD)
            if not away.size:
                raise ValueError("native segment contains only a rest pose")
            last = first + int(away[-1])
            contacts = [a.frame for s, _ in group for a in _contact_anchors(clip, s)]
            if contacts and last < max(contacts):
                raise ValueError("native home trimming would remove a contact")
        chunk = _copy_joints(clip, first, last)
        if index > 0:
            # ``home`` / ``linked_home`` used to ramp through rest here.
            # That concatenated a return-home into the middle of the task.
            ramp = joint_ramp(pieces[-1][-1], chunk[0])
            if len(ramp) > 1:
                pieces.append(ramp[:-1])
        dest_start = int(sum(len(piece) for piece in pieces))
        for segment, _clip in group:
            for anchor in _contact_anchors(clip, segment):
                anchors.append(
                    Anchor(
                        frame=dest_start + (int(anchor.frame) - first),
                        owner=anchor.owner,
                        object_xy_m=anchor.object_xy_m,
                        kind=anchor.kind,
                    )
                )
        pieces.append(chunk)

    joints = np.vstack(pieces)
    if bridge == BRIDGE_NATIVE and np.any(
        _arm_home_dist(joints) <= HOME_RETURN_DIST_RAD
    ):
        raise ValueError("native trajectory crosses rest; choose another mother transition")
    return RealClip(
        episode=stitch_episode(segments, bridge=bridge),
        layout=layout_id,
        task=task_id,
        fps=fps,
        anchors=tuple(anchors),
        joints_rad=joints,
        bias_m={owner: np.zeros(3, dtype=float) for owner in ("toaster", "container")},
        mechanism_bias_m={},
        grip_bias_rad=0.0,
    )


__all__ = [
    "BRIDGE_DIRECT",
    "BRIDGE_HOME",
    "BRIDGE_LINKED_DIRECT",
    "BRIDGE_LINKED_HOME",
    "BRIDGE_MODES",
    "BRIDGE_NATIVE",
    "GRIP_JOINT",
    "HOME_RETURN_DIST_RAD",
    "MAX_JOINT_DELTA_PER_FRAME_RAD",
    "RETREAT_FRAMES",
    "STITCH_EPISODE_BASE",
    "joint_ramp",
    "native_first_frame",
    "retreat_last_frame",
    "stitch_clip",
    "stitch_episode",
]
