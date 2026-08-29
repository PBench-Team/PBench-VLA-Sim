"""Real toaster_v21 clips baked into the repository.

One clip per ``(layout, task)`` the real dataset actually covers - see
``catalog.REAL_DATASET_LAYOUTS`` for the ten combinations that were never
recorded and are therefore not implemented.  Each clip holds the follower's
measured 30 Hz joint trajectory plus the *anchors* that say where the real
objects were when the arm touched them.  ``ACTION_SPEC.md`` 1.1 records how the
anchors are measured and
``artifacts/tasks/toaster/202608261620_real_retarget/`` holds the exporter.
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
class DerivedFrom:
    """Provenance of a clip that is a prefix of another task's clip.

    A multi-step episode contains its own shorter tasks: the first transfer of
    layout0 ``task0`` *is* layout0 ``task8``, same layout, same initial profile,
    same operator, same motion.  Stopping the replay after that step is not a
    cross-layout borrow - the motion is this layout's own real evidence - so it
    is allowed where borrowing another layout's episode is not (README "任务").
    """

    task: str
    steps: int
    cut_frame: int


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
    derived_from: DerivedFrom | None = None

    @property
    def frame_count(self) -> int:
        return int(self.joints_rad.shape[0])


def _materialise(payload: dict) -> dict:
    """Fill a derived clip's trajectory and anchors in from its source clip.

    The joint data lives in exactly one file.  The prefix keeps the anchors that
    belong to the steps it retains, and cuts the trajectory at ``cut_frame`` -
    far enough past the last release for the operator's own retreat to be in
    frame, so ``anchor_schedule`` still has room to decay its warp to zero and
    the runner's ramp home starts from a pose that is clear of the seat.
    """

    source = payload.get("derived_from")
    if source is None:
        return payload

    parent = json.loads(
        (CLIP_DIR / f"layout{payload['layout']}_{source['task']}.json").read_text()
    )
    cut = int(source["cut_frame"])
    joints = parent["joints_rad"]
    if not 0 < cut < len(joints):
        raise ValueError(
            f"derived clip layout{payload['layout']}_{payload['task']} cuts at "
            f"{cut}, outside its source's {len(joints)} frames"
        )
    anchors = [a for a in parent["anchors"] if int(a["frame"]) <= cut]
    if not anchors:
        raise ValueError(
            f"derived clip layout{payload['layout']}_{payload['task']} keeps no anchor"
        )
    return {
        **payload,
        "episode": parent["episode"],
        "fps": parent["fps"],
        "anchors": anchors,
        "joints_rad": joints[: cut + 1],
    }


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
        derived_from=(
            DerivedFrom(
                task=str(payload["derived_from"]["task"]),
                steps=int(payload["derived_from"]["steps"]),
                cut_frame=int(payload["derived_from"]["cut_frame"]),
            )
            if payload.get("derived_from")
            else None
        ),
    )


@lru_cache(maxsize=None)
def clip_for(layout_id: int, task_id: str) -> RealClip:
    """Return the reference real clip for one numbered layout and task."""

    path = CLIP_DIR / f"layout{int(layout_id)}_{task_id}.json"
    if not path.exists():
        raise KeyError(f"no real clip for layout {layout_id} task {task_id!r}")
    return _from_dict(_materialise(json.loads(path.read_text())))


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
        _from_dict(_materialise(json.loads(path.read_text())))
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
    "DerivedFrom",
    "RealClip",
    "VARIANT_DIR",
    "available_clips",
    "clip_for",
    "clip_variants",
]
