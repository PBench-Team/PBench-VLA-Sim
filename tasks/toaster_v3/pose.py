"""Shared millimetre-scale furniture / table shift, one pose per layout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

MAX_XY_SHIFT_M = 0.040
MAX_TABLE_LOWER_M = 0.020
MAX_TABLE_RAISE_M = 0.0
MAX_TABLE_Z_M = MAX_TABLE_LOWER_M
AXES = ("toaster_x", "toaster_y", "container_x", "container_y", "table_z")
TOASTER_AXES = ("toaster_x", "toaster_y")
CONTAINER_AXES = ("container_x", "container_y")
# Keep or lower, never raise.  1 mm over 0..-20 mm; 0 first so ties stay put.
TABLE_Z_CANDIDATES_M = tuple(millimetres / 1000.0 for millimetres in range(0, -21, -1))


@dataclass(frozen=True)
class PoseShift:
    """One numbered layout's candidate, relative to the registered pose.

    XY moves the toaster and the bread box independently.  ``table_z_m`` moves
    the table top together with everything sitting on it; the robot stays put.
    Raising is forbidden (clamped to 0); the table may only stay or drop.
    """

    toaster_xy_m: tuple[float, float] = (0.0, 0.0)
    container_xy_m: tuple[float, float] = (0.0, 0.0)
    table_z_m: float = 0.0

    def rounded(self) -> PoseShift:
        return PoseShift(
            toaster_xy_m=(
                round(float(self.toaster_xy_m[0]), 4),
                round(float(self.toaster_xy_m[1]), 4),
            ),
            container_xy_m=(
                round(float(self.container_xy_m[0]), 4),
                round(float(self.container_xy_m[1]), 4),
            ),
            table_z_m=round(float(self.table_z_m), 4),
        )

    def with_table_z(self, table_z_m: float) -> PoseShift:
        return PoseShift(
            toaster_xy_m=self.toaster_xy_m,
            container_xy_m=self.container_xy_m,
            table_z_m=table_z_m,
        ).clamped().rounded()

    def clamped(self) -> PoseShift:
        return PoseShift(
            toaster_xy_m=_clamp_xy(self.toaster_xy_m),
            container_xy_m=_clamp_xy(self.container_xy_m),
            table_z_m=_clamp_table_z(self.table_z_m),
        )

    def shifted(self, axis: str, delta_m: float) -> PoseShift:
        tx, ty = self.toaster_xy_m
        cx, cy = self.container_xy_m
        tz = self.table_z_m
        if axis == "toaster_x":
            tx += delta_m
        elif axis == "toaster_y":
            ty += delta_m
        elif axis == "container_x":
            cx += delta_m
        elif axis == "container_y":
            cy += delta_m
        elif axis == "table_z":
            tz += delta_m
        else:
            raise KeyError(f"unknown pose axis {axis!r}")
        return PoseShift(
            toaster_xy_m=(tx, ty),
            container_xy_m=(cx, cy),
            table_z_m=tz,
        ).clamped().rounded()

    def to_dict(self) -> dict[str, Any]:
        return {
            "toaster_xy_mm": [round(v * 1000.0, 2) for v in self.toaster_xy_m],
            "container_xy_mm": [round(v * 1000.0, 2) for v in self.container_xy_m],
            "table_z_mm": round(self.table_z_m * 1000.0, 2),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any] | None) -> PoseShift:
        if not payload:
            return cls()
        toaster = payload.get("toaster_xy_mm") or payload.get("toaster_xy_m") or (0.0, 0.0)
        container = (
            payload.get("container_xy_mm") or payload.get("container_xy_m") or (0.0, 0.0)
        )
        table = payload.get("table_z_mm", payload.get("table_z_m", 0.0))
        scale = 0.001 if "toaster_xy_mm" in payload or "table_z_mm" in payload else 1.0
        return cls(
            toaster_xy_m=(float(toaster[0]) * scale, float(toaster[1]) * scale),
            container_xy_m=(float(container[0]) * scale, float(container[1]) * scale),
            table_z_m=float(table) * scale,
        ).clamped().rounded()


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, float(value)))


def _clamp_table_z(value: float) -> float:
    return max(-MAX_TABLE_LOWER_M, min(MAX_TABLE_RAISE_M, float(value)))


def _clamp_xy(xy: tuple[float, float]) -> tuple[float, float]:
    return (_clamp(xy[0], MAX_XY_SHIFT_M), _clamp(xy[1], MAX_XY_SHIFT_M))


def shift_from_residual(layout_id: int) -> PoseShift:
    """Bake v2's shared tool residual into the furniture / table instead."""

    from tasks.toaster_v2.layout import LAYOUT_RESIDUAL_M

    residual = LAYOUT_RESIDUAL_M[layout_id]
    toaster = residual["toaster"]
    container = residual["container"]
    return PoseShift(
        toaster_xy_m=(float(toaster[0]), float(toaster[1])),
        container_xy_m=(float(container[0]), float(container[1])),
        table_z_m=0.5 * (float(toaster[2]) + float(container[2])),
    ).clamped().rounded()


def shift_from_fit(layout_id: int) -> PoseShift:
    """Analytic millimetre guess from baseline-clip historical furniture bias."""

    from tasks.toaster_v2.alignment.fit import propose_layout_shifts

    row = next(
        item
        for item in propose_layout_shifts()["layouts"]
        if int(item["layout_id"]) == layout_id
    )
    toaster = row["suggested_toaster_shift_mm"] or [0.0, 0.0, 0.0]
    container = row["suggested_container_shift_mm"] or [0.0, 0.0, 0.0]
    return PoseShift(
        toaster_xy_m=(float(toaster[0]) / 1000.0, float(toaster[1]) / 1000.0),
        container_xy_m=(float(container[0]) / 1000.0, float(container[1]) / 1000.0),
        table_z_m=0.5 * (float(toaster[2]) + float(container[2])) / 1000.0,
    ).clamped().rounded()


__all__ = [
    "AXES",
    "CONTAINER_AXES",
    "MAX_TABLE_LOWER_M",
    "MAX_TABLE_RAISE_M",
    "MAX_TABLE_Z_M",
    "MAX_XY_SHIFT_M",
    "PoseShift",
    "TABLE_Z_CANDIDATES_M",
    "TOASTER_AXES",
    "shift_from_fit",
    "shift_from_residual",
]
