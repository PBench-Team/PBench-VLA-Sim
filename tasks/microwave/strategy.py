"""Fixed-layout expert-policy choices for seven microwave atoms.

Microwave has one scene and eleven tasks. ``catalog.py`` stores task indices,
initial poses, instructions, and ordered atom ids; this module owns the atom
contact geometry, grip, and route names that match the real door/drawer and
knob demonstrations documented in ``ACTION_SPEC.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from tasks.assets.microwave.model import TIRAMISU_HALF_SIZE_M
from tasks.common import cadence
from tasks.microwave.success import DRAWER_OPEN_MIN_M

REQUIRED_SITES: tuple[str, ...] = (
    "microwave_lever_grasp_site",
    "microwave_door_handle_site",
    "microwave_door_upper_left_site",
    "microwave_drawer_handle_site",
    "microwave_drawer_handle_top_site",
    "microwave_drawer_interior_site",
)


@dataclass(frozen=True)
class KnobStrategy:
    route: str
    pregrasp_wrist_roll_rad: float
    wrist_delta_rad: float
    pinch_axis: tuple[float, float, float]
    data_grasp_seed_qpos_rad: tuple[float, float, float, float, float] | None
    data_closure_offset_m: float
    data_radial_offset_m: float
    grasp_half_width_m: float
    waypoint_standoff_m: float
    waypoint_lift_m: float
    pregrasp_standoff_m: float
    approach_grip_pct: float
    grasp_grip_pct: float
    release_grip_pct: float
    contact_squeeze_pct: float
    release_slide_m: float
    clearance_lift_m: float
    clearance_retract_m: float


@dataclass(frozen=True)
class DoorOpenStrategy:
    route: str
    hook_reference_geom: str
    hook_contact_offset_m: tuple[float, float, float]
    hook_approach_axis: tuple[float, float, float]
    hook_closure_axis: tuple[float, float, float]
    interaction_wrist_roll_rad: float
    approach_grip_pct: float
    hook_grip_pct: float
    hook_target_rad: float
    minimum_hook_angle_rad: float
    transition_lift_m: float
    sweep_reference_geom: str
    sweep_approach_axis: tuple[float, float, float]
    sweep_closure_axis: tuple[float, float, float]
    sweep_contact_offset_m: float
    sweep_grip_pct: float
    sweep_target_rad: float
    minimum_sweep_angle_rad: float
    sweep_waypoints: int


@dataclass(frozen=True)
class DoorCloseStrategy:
    route: str
    reference_geom: str
    transfer_outward_clearance_m: float
    transfer_inboard_m: float
    transfer_lift_m: float
    transfer_approach_axis: tuple[float, float, float]
    transfer_closure_axis: tuple[float, float, float]
    waypoint_standoff_m: float
    approach_axis: tuple[float, float, float]
    closure_axis: tuple[float, float, float]
    interaction_wrist_roll_rad: float
    push_offset_m: float
    approach_grip_pct: float
    sweep_target_rad: float
    maximum_sweep_step_rad: float


@dataclass(frozen=True)
class DrawerPullStrategy:
    route: str
    hook_reference_geom: str
    hook_contact_offset_m: tuple[float, float, float]
    approach_axis: tuple[float, float, float]
    closure_axis: tuple[float, float, float]
    interaction_wrist_roll_rad: float
    approach_grip_pct: float
    hook_grip_pct: float
    pull_m: float
    feedback_step_m: float


@dataclass(frozen=True)
class DrawerPushStrategy:
    route: str
    reference_geom: str
    contact_offset_m: tuple[float, float, float]
    approach_axis: tuple[float, float, float]
    closure_axis: tuple[float, float, float]
    interaction_wrist_roll_rad: float
    push_grip_pct: float
    push_m: float
    feedback_step_m: float
    closed_target_m: float
    closed_settle_frames: int
    left_knob_clearance_offset_x_m: float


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
    grasp_half_width_m=0.006,
    waypoint_standoff_m=0.060,
    waypoint_lift_m=0.050,
    pregrasp_standoff_m=0.030,
    approach_grip_pct=29.0,
    grasp_grip_pct=0.0,
    release_grip_pct=29.0,
    contact_squeeze_pct=0.0,
    release_slide_m=0.040,
    clearance_lift_m=0.050,
    clearance_retract_m=0.120,
)

_DIAGONAL = float(2.0**-0.5)

STRATEGY = MicrowaveStrategy(
    knob_left_to_right=KnobStrategy(
        route="data_aligned_bilateral_single_stage_clockwise",
        pregrasp_wrist_roll_rad=np.deg2rad(-43.3),
        wrist_delta_rad=np.deg2rad(-96.0),
        pinch_axis=(_DIAGONAL, 0.0, _DIAGONAL),
        data_grasp_seed_qpos_rad=tuple(np.deg2rad((-3.3, 10.9, 65.7, -72.9, -43.3))),
        data_closure_offset_m=-0.002,
        data_radial_offset_m=-0.006,
        **_KNOB_SHARED,
    ),
    knob_right_to_left=KnobStrategy(
        route="camera_safe_right_side_single_stage_counterclockwise",
        pregrasp_wrist_roll_rad=np.deg2rad(-127.0),
        wrist_delta_rad=np.deg2rad(98.0),
        pinch_axis=(-_DIAGONAL, 0.0, _DIAGONAL),
        data_grasp_seed_qpos_rad=tuple(np.deg2rad((0.5, 16.8, 66.6, -82.9, -127.0))),
        # closure re-tuned after the (-10, +5) mm layout shift: -6 mm sat on the
        # cliff edge there, -10 mm is inside the 19/19 plateau and keeps the
        # baseline episode at 750 control frames at 50 Hz
        # (202610271412_layout_reuse/knob_expert)
        data_closure_offset_m=-0.010,
        data_radial_offset_m=-0.006,
        **_KNOB_SHARED,
    ),
    open_door=DoorOpenStrategy(
        route="moving_jaw_hook_then_closed_jaw_panel_sweep",
        hook_reference_geom="moving_jaw_box2",
        hook_contact_offset_m=(0.011, 0.025, -0.015),
        hook_approach_axis=(0.0821, 0.4348, -0.8968),
        hook_closure_axis=(0.208, 0.969, 0.132),
        interaction_wrist_roll_rad=0.0,
        approach_grip_pct=30.0,
        hook_grip_pct=30.0,
        hook_target_rad=np.deg2rad(22.0),
        minimum_hook_angle_rad=np.deg2rad(18.0),
        transition_lift_m=0.070,
        sweep_reference_geom="fixed_jaw_box4",
        sweep_approach_axis=(0.1565, 0.5595, -0.8139),
        sweep_closure_axis=(0.4819, 0.8762, 0.0068),
        sweep_contact_offset_m=0.014,
        sweep_grip_pct=10.0,
        sweep_target_rad=np.deg2rad(110.0),
        minimum_sweep_angle_rad=np.deg2rad(95.0),
        sweep_waypoints=28,
    ),
    close_door=DoorCloseStrategy(
        route="upper_free_edge_arc_push_close",
        reference_geom="fixed_jaw_box4",
        transfer_outward_clearance_m=0.047,
        transfer_inboard_m=0.050,
        transfer_lift_m=0.030,
        transfer_approach_axis=(0.2565, 0.6971, -0.6695),
        transfer_closure_axis=(0.342, 0.893, 0.293),
        waypoint_standoff_m=0.020,
        approach_axis=(0.325, 0.5108, -0.7959),
        closure_axis=(0.559, 0.823, 0.095),
        interaction_wrist_roll_rad=0.0,
        push_offset_m=0.014,
        approach_grip_pct=5.0,
        sweep_target_rad=np.deg2rad(2.0),
        maximum_sweep_step_rad=np.deg2rad(3.5),
    ),
    pull_drawer=DrawerPullStrategy(
        route="top_down_moving_jaw_hook_pull",
        hook_reference_geom="moving_jaw_box2",
        hook_contact_offset_m=(0.050, 0.010, 0.005),
        approach_axis=(0.160, 0.5458, -0.8225),
        closure_axis=(0.278, 0.881, 0.382),
        interaction_wrist_roll_rad=0.0,
        approach_grip_pct=36.0,
        hook_grip_pct=36.0,
        pull_m=max(0.130, DRAWER_OPEN_MIN_M + 0.012),
        feedback_step_m=0.002,
    ),
    push_drawer=DrawerPushStrategy(
        route="top_down_fingertip_front_face_push",
        reference_geom="fixed_jaw_box4",
        contact_offset_m=(0.015, -0.012, 0.0),
        approach_axis=(0.2565, 0.6971, -0.6695),
        closure_axis=(0.342, 0.893, 0.293),
        interaction_wrist_roll_rad=0.0,
        push_grip_pct=5.0,
        push_m=0.100,
        feedback_step_m=0.001,
        closed_target_m=0.006,
        closed_settle_frames=cadence.frames(0.4),
        left_knob_clearance_offset_x_m=0.015,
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
