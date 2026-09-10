"""Load toaster_v21 clips for toaster_v2 dataset task ids.

Clip JSON still lives in ``tasks/assets/toaster/real_clips/`` under the old
catalog names.  This module is the only place that translates dataset task ids
onto those files.  Per-clip toaster/container bias is dropped: furniture poses
are the five frozen layouts, not a per-trajectory scene.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from tasks.toaster_v2.ids import CLIP_TASK_NAME, clip_stem

CLIP_DIR = Path(__file__).resolve().parents[2] / "assets" / "toaster" / "real_clips"
VARIANT_DIR = CLIP_DIR / "variants"
# 430 条母轨迹的完整导出，冻结候选库与正式采集用的就是这一套。
FULL_EXPORT_DIR = CLIP_DIR / "full_export"
# Override the extra-clip directory without touching the baked variants.
# Completeness / collection of the full export set this to that directory.
VARIANT_DIR_ENV = "TOASTER_V2_VARIANT_DIR"
OWNERS = ("toaster", "container")


def active_variant_dir() -> Path:
    """Directory of extra clips: clean ``variants/`` unless an override is set."""

    raw = os.environ.get(VARIANT_DIR_ENV)
    if raw:
        return Path(raw)
    return VARIANT_DIR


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


def clip_variants(
    layout_id: int, task_id: str, directory: str | Path | None = None
) -> tuple[RealClip, ...]:
    """Every extra clip for one cell, oldest episode first.

    The default directory is the baked variants; ``TOASTER_V2_VARIANT_DIR`` or
    ``directory`` replaces that pool for a full-export run.
    """

    resolved = Path(directory) if directory is not None else active_variant_dir()
    return _clip_variants_cached(layout_id, task_id, str(resolved.resolve()))


@lru_cache(maxsize=None)
def _clip_variants_cached(
    layout_id: int, task_id: str, directory: str
) -> tuple[RealClip, ...]:
    prefix = f"{clip_stem(layout_id, task_id)}_ep"
    return tuple(
        _load(path, task_id=task_id)
        for path in sorted(Path(directory).glob(f"{prefix}*.json"))
    )


def cell_clip_pool(layout_id: int, task_id: str) -> tuple[RealClip, ...]:
    """Reference clip first, then extra clips from the active variant directory."""

    by_episode: dict[int, RealClip] = {}
    for clip in (clip_for(layout_id, task_id),) + clip_variants(layout_id, task_id):
        by_episode.setdefault(clip.episode, clip)
    reference = clip_for(layout_id, task_id)
    extras = tuple(
        clip
        for episode, clip in sorted(by_episode.items())
        if episode != reference.episode
    )
    return (reference,) + extras


def clip_for_episode(layout_id: int, task_id: str, episode: int) -> RealClip:
    """Return the real clip of this cell that carries ``episode``."""

    for clip in cell_clip_pool(layout_id, task_id):
        if clip.episode == episode:
            return clip
    raise KeyError(
        f"no real clip for layout {layout_id} task {task_id!r} episode {episode}"
    )


def spread_indices(n: int, k: int) -> tuple[int, ...]:
    """``k`` strictly increasing indices covering ``0 .. n-1``, ends included."""

    if n < 0 or k < 1:
        raise ValueError("n must be >= 0 and k must be positive")
    if n == 0:
        return ()
    if k == 1:
        return (0,)
    if k >= n:
        return tuple(range(n))
    return tuple(i * (n - 1) // (k - 1) for i in range(k))


def sample_cell_clips(
    layout_id: int, task_id: str, *, count: int = 3
) -> tuple[RealClip, ...]:
    """Up to ``count`` distinct real trajectories for one cell.

    ``count=1`` is the reference clip, matching the baseline gate.  Larger
    samples spread across episode order so neighbouring demos are not adjacent
    picks.  A cell whose active pool is smaller than ``count`` returns every
    available clip; this function does not invent trajectories.
    """

    if count < 1:
        raise ValueError("count must be positive")
    if count == 1:
        return (clip_for(layout_id, task_id),)
    by_episode: dict[int, RealClip] = {}
    for clip in cell_clip_pool(layout_id, task_id):
        by_episode.setdefault(clip.episode, clip)
    ordered = tuple(by_episode[episode] for episode in sorted(by_episode))
    return tuple(ordered[index] for index in spread_indices(len(ordered), count))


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
    "FULL_EXPORT_DIR",
    "RealClip",
    "VARIANT_DIR",
    "VARIANT_DIR_ENV",
    "active_variant_dir",
    "available_clips",
    "cell_clip_pool",
    "clip_for",
    "clip_for_episode",
    "clip_variants",
    "sample_cell_clips",
    "spread_indices",
]
