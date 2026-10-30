"""Primitive segments of a toaster_v2 clip: views, not copied joint tracks.

A segment is one catalog step plus the world state it starts from.  Joints,
mechanism bias and local corrections stay on the mother clip.  Spans match
``resolve_phases`` without needing a simulator trace.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from tasks.common.cadence import BASE_CONTROL_HZ
from tasks.toaster_v2.catalog import (
    BreadTransfer,
    MoveSlider,
    PressSwitch,
    PrimitiveStep,
    TaskSpec,
    initial_profile_for,
)
from tasks.toaster_v2.instance import profile_mechanisms, profile_seats
from tasks.toaster_v2.replay.clips import RealClip

# Same lead ``resolve_phases`` subtracts before the next grasp so a press dies
# before the following pick.  Duplicated so this module does not import MuJoCo.
PLATEAU_LEAD_FRAMES = 25
# Replay control rate; ``arm_collision.frame`` is a control index.
CONTROL_HZ = float(BASE_CONTROL_HZ)


@dataclass(frozen=True)
class WorldState:
    """Mechanism endpoints and which seat each slice sits in."""

    switch: str
    slider: str
    left: str
    right: str

    def key(self) -> str:
        return f"sw={self.switch} sl={self.slider} L={self.left} R={self.right}"

    def to_dict(self) -> dict[str, str]:
        return {
            "switch": self.switch,
            "slider": self.slider,
            "left": self.left,
            "right": self.right,
        }

    def seat(self, bread: str) -> str:
        if bread == "left":
            return self.left
        if bread == "right":
            return self.right
        raise KeyError(f"unknown bread id {bread!r}")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "WorldState":
        return cls(
            switch=str(raw["switch"]),
            slider=str(raw["slider"]),
            left=str(raw["left"]),
            right=str(raw["right"]),
        )


def initial_world(profile: str) -> WorldState:
    """World state implied by a catalog initial profile, before any step."""

    switch, slider = profile_mechanisms(profile)
    seats = profile_seats(profile)
    return WorldState(
        switch=switch, slider=slider, left=seats["left"], right=seats["right"]
    )


def apply_step(world: WorldState, step: PrimitiveStep) -> WorldState:
    """State after a successful primitive, used as the next step's precondition."""

    if isinstance(step, PressSwitch):
        switch = "white_pressed" if step.color == "white" else "black_pressed"
        return WorldState(switch, world.slider, world.left, world.right)
    if isinstance(step, MoveSlider):
        return WorldState(world.switch, step.direction, world.left, world.right)
    if isinstance(step, BreadTransfer):
        left = step.target if step.bread == "left" else world.left
        right = step.target if step.bread == "right" else world.right
        return WorldState(world.switch, world.slider, left, right)
    raise TypeError(f"unsupported toaster primitive {type(step).__name__}")


def primitive_key(step: PrimitiveStep) -> str:
    if isinstance(step, PressSwitch):
        return f"press:{step.color}"
    if isinstance(step, MoveSlider):
        return f"slider:{step.direction}"
    if isinstance(step, BreadTransfer):
        return f"bread:{step.bread}:{step.source}->{step.target}"
    raise TypeError(f"unsupported toaster primitive {type(step).__name__}")


def pre_match_key(primitive: str, pre: WorldState) -> tuple[str, ...]:
    """The pre-state a donor segment must share for this primitive to transfer.

    Exact ``WorldState`` equality also compares mechanisms the step never
    touches, which leaves every task5/task6 mechanism step with no donor
    outside its own mother task.  The model couples only the two buttons, to
    each other through ``toaster_interlock_rocker_joint``; the slider is an
    independent slide joint and each slice is a free body.  So a press depends
    on which button is down, a slider stroke on where the slider is, and a
    transfer on the seats plus the slider, which carries a seated slice down.
    Everything else is re-measured by the physics probe, not assumed here.
    """

    if primitive.startswith("press:"):
        return ("press", pre.switch)
    if primitive.startswith("slider:"):
        return ("slider", pre.slider)
    return ("bread", pre.slider, pre.left, pre.right)


def diagnostic_label(step: PrimitiveStep) -> str:
    """Key used in replay diagnostics for this step."""

    if isinstance(step, PressSwitch):
        return f"press_switch:{step.color}"
    if isinstance(step, MoveSlider):
        return f"move_slider:{step.direction}"
    if isinstance(step, BreadTransfer):
        return f"{step.bread}->{step.target}"
    raise TypeError(f"unsupported toaster primitive {type(step).__name__}")


def grasp_label(step: BreadTransfer) -> str:
    return f"{step.bread}@{step.source}"


def bystander_prefix(step: BreadTransfer) -> str:
    return f"@{step.bread}->{step.target}"


def _transfer_pairs(clip: RealClip) -> list[tuple[int, int]]:
    grasps = [i for i, anchor in enumerate(clip.anchors) if anchor.kind == "grasp"]
    releases = [i for i, anchor in enumerate(clip.anchors) if anchor.kind == "release"]
    if len(grasps) != len(releases):
        raise ValueError(
            f"clip ep{clip.episode:06d} has {len(grasps)} grasps and "
            f"{len(releases)} releases"
        )
    return list(zip(grasps, releases))


def _split_inclusive(lower: int, upper: int, count: int) -> tuple[tuple[int, int], ...]:
    """Split ``[lower, upper]`` into ``count`` contiguous inclusive windows."""

    if count < 1:
        raise ValueError("count must be positive")
    last = max(int(upper), int(lower))
    first = int(lower)
    width = last - first + 1
    out: list[tuple[int, int]] = []
    for index in range(count):
        start = first + width * index // count
        end = first + width * (index + 1) // count - 1
        out.append((start, max(end, start)))
    return tuple(out)


def step_spans(clip: RealClip, spec: TaskSpec) -> tuple[tuple[int, int, int | None], ...]:
    """``(first_frame, last_frame, grasp_frame)`` per catalog step.

    Transfer grasps sit ``PLATEAU_LEAD_FRAMES`` before the grasp anchor, same
    as ``resolve_phases``.  Consecutive mechanism steps split the gap until the
    next grasp's plateau (or the clip end) into non-overlapping windows.
    ``grasp_frame`` is None for presses and sliders.  Frame indices are inclusive.
    """

    pending = _transfer_pairs(clip)
    raw: list[tuple[int, int, int | None]] = []
    lower = 0
    index = 0
    last_frame = max(int(clip.frame_count) - 1, 0)
    while index < len(spec.steps):
        step = spec.steps[index]
        if isinstance(step, BreadTransfer):
            grasp_i, release_i = pending.pop(0)
            grasp = clip.anchors[grasp_i].frame
            release = clip.anchors[release_i].frame
            raw.append((max(grasp - PLATEAU_LEAD_FRAMES, 0), release, grasp))
            lower = release + 1
            index += 1
            continue
        run = index + 1
        while run < len(spec.steps) and not isinstance(spec.steps[run], BreadTransfer):
            run += 1
        upper = (
            clip.anchors[pending[0][0]].frame - PLATEAU_LEAD_FRAMES
            if pending
            else last_frame
        )
        for start, end in _split_inclusive(lower, max(upper, lower), run - index):
            raw.append((start, end, None))
        lower = max(upper, lower) + 1
        index = run
    return tuple(raw)


@dataclass(frozen=True)
class Segment:
    """One catalog step as a view onto a mother clip."""

    layout_id: int
    source_task: str
    episode: int
    step_index: int
    primitive: str
    pre: WorldState
    post: WorldState
    first_frame: int
    last_frame: int
    grasp_frame: int | None = None
    step_success: bool | None = None
    reasons: tuple[str, ...] = ()
    metrics: Mapping[str, Any] | None = None

    @property
    def usable(self) -> bool:
        """Semantic success with a valid prefix.  3.7 flags do not block this."""

        return bool(self.step_success) and "prefix_failed" not in self.reasons

    @property
    def clean(self) -> bool:
        return self.usable and not self.reasons

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout_id": self.layout_id,
            "source_task": self.source_task,
            "episode": self.episode,
            "step_index": self.step_index,
            "primitive": self.primitive,
            "pre": self.pre.to_dict(),
            "post": self.post.to_dict(),
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "grasp_frame": self.grasp_frame,
            "step_success": self.step_success,
            "reasons": list(self.reasons),
            "metrics": dict(self.metrics or {}),
            "usable": self.usable,
            "clean": self.clean,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Segment":
        grasp = raw.get("grasp_frame")
        success = raw.get("step_success")
        reasons = tuple(str(item) for item in (raw.get("reasons") or ()))
        metrics = raw.get("metrics")
        return cls(
            layout_id=int(raw["layout_id"]),
            source_task=str(raw["source_task"]),
            episode=int(raw["episode"]),
            step_index=int(raw["step_index"]),
            primitive=str(raw["primitive"]),
            pre=WorldState.from_dict(raw["pre"]),
            post=WorldState.from_dict(raw["post"]),
            first_frame=int(raw["first_frame"]),
            last_frame=int(raw["last_frame"]),
            grasp_frame=None if grasp is None else int(grasp),
            step_success=None if success is None else bool(success),
            reasons=reasons,
            metrics=None if metrics is None else dict(metrics),
        )


def walk_spec(
    spec: TaskSpec, layout_id: int, *, episode: int | None = None
) -> tuple[tuple[int, PrimitiveStep, WorldState, WorldState], ...]:
    """Step index, primitive, pre-state, post-state.  No clip required.

    The initial seats are a property of the cell, so the walk needs the layout
    and, for the cells that split between two placements, the real episode.
    """

    world = initial_world(
        initial_profile_for(layout_id, spec.task_id, episode=episode)
    )
    rows = []
    for index, step in enumerate(spec.steps):
        nxt = apply_step(world, step)
        rows.append((index, step, world, nxt))
        world = nxt
    return tuple(rows)


def segments_from_clip(clip: RealClip, spec: TaskSpec) -> tuple[Segment, ...]:
    """Cut the clip into catalog steps.  Completeness and cleanliness unset."""

    spans = step_spans(clip, spec)
    walked = walk_spec(spec, clip.layout, episode=clip.episode)
    if len(spans) != len(walked):
        raise ValueError(
            f"clip ep{clip.episode:06d} spans {len(spans)} vs {len(walked)} steps"
        )
    out: list[Segment] = []
    for (index, step, pre, post), (first, last, grasp) in zip(walked, spans):
        out.append(
            Segment(
                layout_id=int(clip.layout),
                source_task=spec.task_id,
                episode=int(clip.episode),
                step_index=index,
                primitive=primitive_key(step),
                pre=pre,
                post=post,
                first_frame=int(first),
                last_frame=int(last),
                grasp_frame=None if grasp is None else int(grasp),
            )
        )
    return tuple(out)


def control_frame_to_clip(control_frame: int, *, fps: float, offset: int = 0) -> int:
    """Map a replay control index onto a clip frame, ignoring the home ramps."""

    return int(round((int(control_frame) - int(offset)) * float(fps) / CONTROL_HZ))


__all__ = [
    "CONTROL_HZ",
    "PLATEAU_LEAD_FRAMES",
    "Segment",
    "WorldState",
    "apply_step",
    "bystander_prefix",
    "control_frame_to_clip",
    "diagnostic_label",
    "grasp_label",
    "initial_world",
    "primitive_key",
    "segments_from_clip",
    "step_spans",
    "walk_spec",
]
