"""Fixed-layout expert-policy choices for the seven microwave atoms.

Microwave has one scene. ``catalog.py`` only stores initial poses and
instructions; this module owns contact geometry, grip, and route names that
match ``microwave_real_v21``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from tasks.assets.microwave.model import TIRAMISU_HALF_SIZE_M
from tasks.microwave.success import DRAWER_OPEN_MIN_M

REQUIRED_SITES: tuple[str, ...] = (
    "microwave_lever_grasp_site",
    "microwave_door_handle_site",
    "microwave_drawer_handle_site",
    "microwave_drawer_handle_top_site",
    "microwave_drawer_interior_site",
)


@dataclass(frozen=True)
class KnobStrategy:
    route: str
    wrist_delta_rad: float
    pinch_axis: tuple[float, float, float]
    grasp_half_width_m: float
    waypoint_standoff_m: float
    waypoint_lift_m: float
    pregrasp_standoff_m: float
    approach_grip_pct: float
    grasp_grip_pct: float
    clearance_drop_m: float
    clearance_retract_m: float


@dataclass(frozen=True)
class DoorOpenStrategy:
    route: str
    approach_standoff_m: float
    approach_lift_m: float
    approach_grip_pct: float
    hook_grip_pct: float
    sweep_target_rad: float
    sweep_steps: int


@dataclass(frozen=True)
class DoorCloseStrategy:
    route: str
    push_offset_m: float
    approach_grip_pct: float
    sweep_target_rad: float
    sweep_steps: int


@dataclass(frozen=True)
class DrawerPullStrategy:
    route: str
    approach_standoff_m: float
    lift_m: float
    approach_grip_pct: float
    hook_grip_pct: float
    pull_m: float


@dataclass(frozen=True)
class DrawerPushStrategy:
    route: str
    push_offset_m: float
    lift_m: float
    push_grip_pct: float
    push_m: float


@dataclass(frozen=True)
class PlaceTiramisuStrategy:
    route: str
    approach_axis: tuple[float, float, float]
    grasp_half_width_m: float
    pregrasp_lift_m: float
    approach_grip_pct: float
    grasp_grip_pct: float
    transport_lift_m: float
    release_front_offset_m: float
    maximum_release_height_above_handle_top_m: float
    retreat_lift_m: float


@dataclass(frozen=True)
class MicrowaveStrategy:
    knob_left_to_right: KnobStrategy
    knob_right_to_left: KnobStrategy
    open_door: DoorOpenStrategy
    close_door: DoorCloseStrategy
    pull_drawer: DrawerPullStrategy
    push_drawer: DrawerPushStrategy
    place_tiramisu: PlaceTiramisuStrategy

    def for_task(self, task_id: str) -> object:
        try:
            return TASK_STRATEGY_ATTR[task_id]
        except KeyError as error:
            raise ValueError(f"unknown microwave task {task_id!r}") from error

    def resolve(self, task_id: str) -> object:
        return getattr(self, self.for_task(task_id))


TASK_STRATEGY_ATTR: Mapping[str, str] = MappingProxyType(
    {
        "turn_knob_left_to_right": "knob_left_to_right",
        "turn_knob_right_to_left": "knob_right_to_left",
        "open_door": "open_door",
        "close_door": "close_door",
        "pull_drawer": "pull_drawer",
        "push_drawer": "push_drawer",
        "place_tiramisu_in_drawer": "place_tiramisu",
    }
)


_KNOB_SHARED = dict(
    pinch_axis=(-1.0, 0.0, 0.0),
    grasp_half_width_m=0.006,
    waypoint_standoff_m=0.060,
    waypoint_lift_m=0.050,
    pregrasp_standoff_m=0.030,
    approach_grip_pct=70.0,
    grasp_grip_pct=20.0,
    clearance_drop_m=0.042,
    clearance_retract_m=0.120,
)

STRATEGY = MicrowaveStrategy(
    knob_left_to_right=KnobStrategy(
        route="grasp_then_wrist_only_clockwise_90",
        wrist_delta_rad=np.deg2rad(90.0),
        **_KNOB_SHARED,
    ),
    knob_right_to_left=KnobStrategy(
        route="grasp_then_wrist_only_counterclockwise_90",
        wrist_delta_rad=np.deg2rad(90.0),
        **{**_KNOB_SHARED, "pinch_axis": (1.0, 0.0, 0.0)},
    ),
    open_door=DoorOpenStrategy(
        route="open_jaw_handle_straddle_arc_pull",
        approach_standoff_m=0.050,
        approach_lift_m=0.020,
        approach_grip_pct=45.0,
        hook_grip_pct=8.0,
        sweep_target_rad=np.deg2rad(95.0),
        sweep_steps=12,
    ),
    close_door=DoorCloseStrategy(
        route="outer_panel_push_close",
        push_offset_m=0.014,
        approach_grip_pct=10.0,
        sweep_target_rad=np.deg2rad(2.0),
        sweep_steps=12,
    ),
    pull_drawer=DrawerPullStrategy(
        route="inner_handle_hook_pull",
        approach_standoff_m=0.045,
        lift_m=0.110,
        approach_grip_pct=45.0,
        hook_grip_pct=15.0,
        pull_m=max(0.100, DRAWER_OPEN_MIN_M + 0.012),
    ),
    push_drawer=DrawerPushStrategy(
        route="front_face_push",
        push_offset_m=0.016,
        lift_m=0.090,
        push_grip_pct=5.0,
        push_m=0.100,
    ),
    place_tiramisu=PlaceTiramisuStrategy(
        route="top_down_pinch_then_drawer_place",
        approach_axis=(0.0, 0.0, -1.0),
        grasp_half_width_m=float(TIRAMISU_HALF_SIZE_M[0]) + 0.003,
        pregrasp_lift_m=0.055,
        approach_grip_pct=35.0,
        grasp_grip_pct=6.0,
        transport_lift_m=0.090,
        release_front_offset_m=0.004,
        maximum_release_height_above_handle_top_m=0.048,
        retreat_lift_m=0.060,
    ),
)


def strategy_for_task(task_id: str) -> object:
    return STRATEGY.resolve(task_id)


__all__ = [
    "REQUIRED_SITES",
    "STRATEGY",
    "MicrowaveStrategy",
    "strategy_for_task",
]
