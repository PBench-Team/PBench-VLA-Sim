"""Deterministic millimetre-scale variants of successful real clips."""

from __future__ import annotations

import hashlib

from tasks.toaster_v2.replay.clips import Anchor, RealClip

PERTURB_EPISODE_BASE = 500_000_000
PERTURB_EPISODE_RANGE = 400_000_000
PERTURB_METHOD = "uniform_contact_tool_shift_v1"


def perturb_episode(clip: RealClip, tool_shift_mm: tuple[float, float]) -> int:
    payload = (
        f"{clip.layout}|{clip.task}|{clip.episode}|"
        f"{float(tool_shift_mm[0]):.6f}|{float(tool_shift_mm[1]):.6f}"
    )
    digest = int(hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8], 16)
    return PERTURB_EPISODE_BASE + digest % PERTURB_EPISODE_RANGE


def perturb_clip(
    clip: RealClip, *, tool_shift_mm: tuple[float, float]
) -> RealClip:
    """Shift every contact plateau in task space without adding joint noise."""

    if not clip.anchors:
        raise ValueError("perturbation needs at least one contact anchor")
    dx, dy = (float(value) / 1000.0 for value in tool_shift_mm)
    anchors = tuple(
        Anchor(
            frame=anchor.frame,
            owner=anchor.owner,
            object_xy_m=(
                anchor.object_xy_m[0] - dx,
                anchor.object_xy_m[1] - dy,
            ),
            kind=anchor.kind,
        )
        for anchor in clip.anchors
    )
    return RealClip(
        episode=perturb_episode(clip, tool_shift_mm),
        layout=clip.layout,
        task=clip.task,
        fps=clip.fps,
        anchors=anchors,
        joints_rad=clip.joints_rad.copy(),
        bias_m=dict(clip.bias_m),
        mechanism_bias_m=dict(clip.mechanism_bias_m),
        grip_bias_rad=clip.grip_bias_rad,
    )


__all__ = [
    "PERTURB_METHOD",
    "perturb_clip",
    "perturb_episode",
]
