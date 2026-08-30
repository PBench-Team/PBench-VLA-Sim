"""Shared slice-frame bread offset, one pair of seats per numbered layout.

Moving the furniture is the wrong response to a missed grasp.  The uncorrected
clip still aims at the seat; the slice is what the operator actually put there.
Offsets are ``(along, across)`` in the slice's own frame so the piece stays
inside the mouth.  The gripper is not followed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from tasks.toaster_v2.catalog import BREAD_IDS, TaskSpec
from tasks.toaster_v2.instance import (
    SLICE_JITTER_WINDOW_M,
    ToasterInstance,
    instance_for_task,
    seat_kind_for_profile,
)
from tasks.assets.toaster.model import ToasterScene

BREAD_AXES = ("slot_along", "container_along")
_LIMITS_M = {
    "slot_along": SLICE_JITTER_WINDOW_M["slot"][0],
    "slot_across": SLICE_JITTER_WINDOW_M["slot"][1],
    "container_along": SLICE_JITTER_WINDOW_M["container"][0],
    "container_across": SLICE_JITTER_WINDOW_M["container"][1],
}


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, float(value)))


@dataclass(frozen=True)
class BreadShift:
    """One layout's seated-slice offset, shared by every clip of that layout."""

    slot_along_m: float = 0.0
    slot_across_m: float = 0.0
    container_along_m: float = 0.0
    container_across_m: float = 0.0

    def rounded(self) -> BreadShift:
        return BreadShift(
            slot_along_m=round(float(self.slot_along_m), 4),
            slot_across_m=round(float(self.slot_across_m), 4),
            container_along_m=round(float(self.container_along_m), 4),
            container_across_m=round(float(self.container_across_m), 4),
        )

    def clamped(self) -> BreadShift:
        return BreadShift(
            slot_along_m=_clamp(self.slot_along_m, _LIMITS_M["slot_along"]),
            slot_across_m=_clamp(self.slot_across_m, _LIMITS_M["slot_across"]),
            container_along_m=_clamp(self.container_along_m, _LIMITS_M["container_along"]),
            container_across_m=_clamp(self.container_across_m, _LIMITS_M["container_across"]),
        )

    def shifted(self, axis: str, delta_m: float) -> BreadShift:
        values = {
            "slot_along": self.slot_along_m,
            "slot_across": self.slot_across_m,
            "container_along": self.container_along_m,
            "container_across": self.container_across_m,
        }
        if axis not in values:
            raise KeyError(f"unknown bread axis {axis!r}")
        values[axis] = values[axis] + float(delta_m)
        return BreadShift(
            slot_along_m=values["slot_along"],
            slot_across_m=values["slot_across"],
            container_along_m=values["container_along"],
            container_across_m=values["container_across"],
        ).clamped().rounded()

    def offset_m(self, seat_kind: str) -> tuple[float, float]:
        if seat_kind == "slot":
            return (self.slot_along_m, self.slot_across_m)
        if seat_kind == "container":
            return (self.container_along_m, self.container_across_m)
        raise KeyError(f"unknown seat kind {seat_kind!r}")

    def is_identity(self) -> bool:
        return self == BreadShift()

    def slice_jitter(self, initial_profile: str) -> dict[str, tuple[float, float]] | None:
        along, across = self.offset_m(seat_kind_for_profile(initial_profile))
        if along == 0.0 and across == 0.0:
            return None
        return {bread: (along, across) for bread in BREAD_IDS}

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_along_mm": round(self.slot_along_m * 1000.0, 2),
            "slot_across_mm": round(self.slot_across_m * 1000.0, 2),
            "container_along_mm": round(self.container_along_m * 1000.0, 2),
            "container_across_mm": round(self.container_across_m * 1000.0, 2),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any] | None) -> BreadShift:
        if not payload:
            return cls()
        scale = 0.001 if any(key.endswith("_mm") for key in payload) else 1.0

        def _get(stem: str) -> float:
            if f"{stem}_mm" in payload:
                return float(payload[f"{stem}_mm"]) * 0.001
            if f"{stem}_m" in payload:
                return float(payload[f"{stem}_m"]) * scale
            return 0.0

        return cls(
            slot_along_m=_get("slot_along"),
            slot_across_m=_get("slot_across"),
            container_along_m=_get("container_along"),
            container_across_m=_get("container_across"),
        ).rounded()


def instance_for_probe(
    spec: TaskSpec,
    scene: ToasterScene,
    bread: BreadShift | None = None,
) -> ToasterInstance:
    """Task instance with the layout's shared bread offset, if any."""

    shift = BreadShift() if bread is None else bread.clamped().rounded()
    return instance_for_task(spec, scene=scene, slice_jitter=shift.slice_jitter(spec.initial_profile))


__all__ = [
    "BREAD_AXES",
    "BreadShift",
    "instance_for_probe",
]
