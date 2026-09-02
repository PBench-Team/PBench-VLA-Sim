"""Stitch primitive segments into one clip: contact from mothers, ramps between.

A segment is still a view.  This copies the contact joints (approach plateau
through release, plus a short original retreat) and fills the remaining gap
with the same joint-space ramp the replay uses to leave home.  It is not a
collision-free transit planner.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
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
BRIDGE_DIRECT = "direct"
BRIDGE_HOME = "home"
BRIDGE_LINKED_DIRECT = "linked_direct"
BRIDGE_LINKED_HOME = "linked_home"
BRIDGE_MODES = (
    BRIDGE_DIRECT,
    BRIDGE_HOME,
    BRIDGE_LINKED_DIRECT,
    BRIDGE_LINKED_HOME,
)


def _bridge_base(bridge: str) -> str:
    if bridge == BRIDGE_LINKED_DIRECT:
        return BRIDGE_DIRECT
    if bridge == BRIDGE_LINKED_HOME:
        return BRIDGE_HOME
    return bridge


def _linked_pair(previous: Segment, current: Segment) -> bool:
    return (
        previous.layout_id == current.layout_id
        and previous.source_task == current.source_task
        and previous.episode == current.episode
        and current.step_index == previous.step_index + 1
    )


def joint_ramp(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Smooth joint-space bridge, paced by the slowest joint.

    The first row is after ``start``; the last row is ``end``.  Identical poses
    yield a single copy of ``end``.
    """

    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    span = float(np.max(np.abs(end - start)))
    frames = max(int(np.ceil(span / MAX_JOINT_DELTA_PER_FRAME_RAD)), 1)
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


def retreat_last_frame(clip: RealClip, segment: Segment) -> int:
    """Last mother-clip frame copied after this contact window.

    Stops before the next grasp's approach plateau on the same clip, and at
    the clip end.  A window that already sits against the next approach
    copies no extra frames.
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
    return end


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

    linked = bridge in (BRIDGE_LINKED_DIRECT, BRIDGE_LINKED_HOME)
    groups: list[list[tuple[Segment, RealClip]]] = []
    for segment, clip in zip(segments, clips):
        if linked and groups and _linked_pair(groups[-1][-1][0], segment):
            groups[-1].append((segment, clip))
        else:
            groups.append([(segment, clip)])

    pieces: list[np.ndarray] = []
    anchors: list[Anchor] = []
    base_bridge = _bridge_base(bridge)
    for index, group in enumerate(groups):
        first_segment, clip = group[0]
        last_segment = group[-1][0]
        first = int(first_segment.first_frame)
        chunk = _copy_joints(clip, first, retreat_last_frame(clip, last_segment))
        if index > 0:
            if base_bridge == BRIDGE_HOME:
                pieces.append(
                    joint_ramp(pieces[-1][-1], np.asarray(ROBOT_INITIAL_QPOS_RAD))
                )
                ramp = joint_ramp(np.asarray(ROBOT_INITIAL_QPOS_RAD), chunk[0])
            else:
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
    "GRIP_JOINT",
    "MAX_JOINT_DELTA_PER_FRAME_RAD",
    "RETREAT_FRAMES",
    "STITCH_EPISODE_BASE",
    "joint_ramp",
    "retreat_last_frame",
    "stitch_clip",
    "stitch_episode",
]
