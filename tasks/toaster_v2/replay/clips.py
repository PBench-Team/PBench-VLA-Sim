"""Load toaster_v21 clips for toaster_v2 dataset task ids.

Clip JSON still lives in ``tasks/assets/toaster/real_clips/`` under the old
catalog names.  This module is the only place that translates dataset task ids
onto those files.  Per-clip toaster/container bias is dropped: furniture poses
are the five frozen layouts, not a per-trajectory scene.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from tasks.toaster_v2.ids import CLIP_TASK_NAME, clip_stem

CLIP_DIR = Path(__file__).resolve().parents[2] / "assets" / "toaster" / "real_clips"
VARIANT_DIR = CLIP_DIR / "variants"
OWNERS = ("toaster", "container")


@dataclass(frozen=True)
class Anchor:
    """One frame where the arm touched a scene object, and where that was."""

    frame: int
    owner: str
    object_xy_m: tuple[float, float]
    kind: str


@dataclass(frozen=True)
class RealClip:
    episode: int
    layout: int
    task: str
    fps: int
    anchors: tuple[Anchor, ...]
    joints_rad: np.ndarray
    bias_m: dict[str, np.ndarray]
    mechanism_bias_m: dict[str, np.ndarray] = field(default_factory=dict)
    grip_bias_rad: float = 0.0

    @property
    def frame_count(self) -> int:
        return int(self.joints_rad.shape[0])


def _task_id_from_legacy(legacy_task: str) -> str:
    for task_id, name in CLIP_TASK_NAME.items():
        if name == legacy_task:
            return task_id
    raise KeyError(f"unknown legacy toaster clip task {legacy_task!r}")


def _from_dict(payload: dict, *, task_id: str | None = None) -> RealClip:
    resolved_task = task_id or _task_id_from_legacy(str(payload["task"]))
    # Furniture bias is a per-clip scene.  v2 keeps five layout poses and
    # applies trajectory corrections instead, so these stay at zero.
    bias = {owner: np.zeros(3, dtype=float) for owner in OWNERS}
    return RealClip(
        episode=int(payload["episode"]),
        layout=int(payload["layout"]),
        task=resolved_task,
        fps=int(payload["fps"]),
        anchors=tuple(
            Anchor(
                frame=int(a["frame"]),
                owner=str(a["owner"]),
                object_xy_m=(float(a["object_xy"][0]), float(a["object_xy"][1])),
                kind=str(a["kind"]),
            )
            for a in payload["anchors"]
        ),
        joints_rad=np.asarray(payload["joints_rad"], dtype=float),
        bias_m=bias,
        mechanism_bias_m={
            step: np.asarray(shift, dtype=float) / 1000.0
            for step, shift in payload.get("mechanism_bias_mm", {}).items()
        },
        grip_bias_rad=float(payload.get("grip_bias_rad", 0.0)),
    )


def _load(path: Path, *, task_id: str) -> RealClip:
    return _from_dict(json.loads(path.read_text()), task_id=task_id)


@lru_cache(maxsize=None)
def clip_for(layout_id: int, task_id: str) -> RealClip:
    """Return the reference real clip for one numbered layout and dataset task."""

    path = CLIP_DIR / f"{clip_stem(layout_id, task_id)}.json"
    if not path.exists():
        raise KeyError(f"no real clip for layout {layout_id} task {task_id!r}")
    return _load(path, task_id=task_id)


@lru_cache(maxsize=None)
def clip_variants(layout_id: int, task_id: str) -> tuple[RealClip, ...]:
    """Every extra clip for one cell, oldest episode first."""

    prefix = f"{clip_stem(layout_id, task_id)}_ep"
    return tuple(
        _load(path, task_id=task_id)
        for path in sorted(VARIANT_DIR.glob(f"{prefix}*.json"))
    )


def available_clips() -> tuple[tuple[int, str], ...]:
    pairs = []
    legacy_to_task = {legacy: task_id for task_id, legacy in CLIP_TASK_NAME.items()}
    for path in sorted(CLIP_DIR.glob("layout*_task*.json")):
        layout, task = path.stem.split("_", 1)
        pairs.append((int(layout.removeprefix("layout")), legacy_to_task[task]))
    return tuple(pairs)


__all__ = [
    "Anchor",
    "CLIP_DIR",
    "RealClip",
    "VARIANT_DIR",
    "available_clips",
    "clip_for",
    "clip_variants",
]
