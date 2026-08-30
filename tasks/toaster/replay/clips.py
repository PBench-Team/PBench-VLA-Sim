"""Real toaster_v21 clips baked into the repository.

One clip per ``(layout, task)`` the real dataset actually covers - see
``catalog.REAL_DATASET_LAYOUTS`` for the combinations that were never recorded
and are therefore not implemented.  Each clip holds the follower's
measured 30 Hz joint trajectory plus the *anchors* that say where the real
objects were when the arm touched them.  ``ACTION_SPEC.md`` 1.1 records how the
anchors are measured; ``tools/toaster_export_clips.py`` is the exporter.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

CLIP_DIR = Path(__file__).resolve().parents[2] / "assets" / "toaster" / "real_clips"
# The extra real episodes that replay clean on their own calibration.  They sit
# in a subdirectory so ``available_clips`` keeps meaning "one reference clip per
# covered cell" - that glob is not recursive.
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
    # Presses and slider strokes are the one interaction with no anchor of its
    # own: the exporter can only locate an object where the jaws pinned it, so a
    # mechanism step's offset is whatever the neighbouring grasp interpolates
    # to.  This is that step's own calibration, keyed the way the replay names
    # mechanism steps ("press_switch:white"), and scanned like the rest.  A
    # press and a slider stroke in one clip want different offsets, so they get
    # one each.
    mechanism_bias_m: dict[str, np.ndarray] = field(default_factory=dict)
    grip_bias_rad: float = 0.0

    @property
    def frame_count(self) -> int:
        return int(self.joints_rad.shape[0])


def _from_dict(payload: dict) -> RealClip:
    bias = {
        owner: np.asarray(payload.get(f"{owner}_bias_mm", (0.0, 0.0, 0.0)), dtype=float)
        / 1000.0
        for owner in OWNERS
    }
    return RealClip(
        episode=int(payload["episode"]),
        layout=int(payload["layout"]),
        task=str(payload["task"]),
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


@lru_cache(maxsize=None)
def clip_for(layout_id: int, task_id: str) -> RealClip:
    """Return the reference real clip for one numbered layout and task."""

    path = CLIP_DIR / f"layout{int(layout_id)}_{task_id}.json"
    if not path.exists():
        raise KeyError(f"no real clip for layout {layout_id} task {task_id!r}")
    return _from_dict(json.loads(path.read_text()))


@lru_cache(maxsize=None)
def clip_variants(layout_id: int, task_id: str) -> tuple[RealClip, ...]:
    """Every extra clean clip for one cell, oldest episode first.

    ``clip_for`` returns the one clip a cell is guaranteed to have; these are
    the other real episodes of the same cell that replay clean, each carrying
    the calibration it was accepted with.  A cell can have none - the pool is a
    bonus on top of the reference clip, never a replacement for it.
    """

    prefix = f"layout{int(layout_id)}_{task_id}_ep"
    return tuple(
        _from_dict(json.loads(path.read_text()))
        for path in sorted(VARIANT_DIR.glob(f"{prefix}*.json"))
    )


def available_clips() -> tuple[tuple[int, str], ...]:
    pairs = []
    for path in sorted(CLIP_DIR.glob("layout*_task*.json")):
        layout, task = path.stem.split("_", 1)
        pairs.append((int(layout.removeprefix("layout")), task))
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
