"""Layout-owned expert-policy choices for each toaster subtask family."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping

from tasks.assets.toaster.model import ToasterScene
from tasks.toaster.layout import LAYOUT_IDS, layout_id_for_scene

BreadBranchPolicy = Literal[
    "forward_continuation",
    "strict_suffix_reverse",
    "full_path_reverse",
]
BreadSource = Literal[
    "toaster_left_slot",
    "toaster_right_slot",
    "front_container",
    "rear_container",
]
ContainerRelease = Literal["gravity_drop", "guided_insertion"]
ContainerTransport = Literal[
    "direct_joint_to_reachable_placement",
    "cartesian_escape_then_direct_joint",
]

BREAD_SOURCES: tuple[BreadSource, ...] = (
    "toaster_left_slot",
    "toaster_right_slot",
    "front_container",
    "rear_container",
)


@dataclass(frozen=True)
class BreadBranchAnchor:
    candidate_id: str
    evidence_artifact: str
    endpoint_qpos_rad: tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class BreadSourceStrategy:
    local_x_m: float
    local_z_m: float
    approach_phi_rad: float
    requested_face_clearance_m: float
    fixed_pad_face_sign: float
    pregrasp_gripper_pct: float
    grasp_squeeze_pct: float
    branch_policy: BreadBranchPolicy
    branch_anchor: BreadBranchAnchor
    grasp_seating_offset_m: float | None = None
    grasp_seating_after_slider_raise_offset_m: float | None = None

    def seating_offset(self, *, slider_raised: bool = False) -> float | None:
        if slider_raised and self.grasp_seating_after_slider_raise_offset_m is not None:
            return self.grasp_seating_after_slider_raise_offset_m
        return self.grasp_seating_offset_m


@dataclass(frozen=True)
class ButtonStrategy:
    face_offset_m: float
    precontact_distance_m: float
    press_travel_m: float


@dataclass(frozen=True)
class SliderStrategy:
    up_fixed_wrist_roll_rad: float
    down_outer_tangent_offset_m: float


@dataclass(frozen=True)
class SlotToContainerStrategy:
    left_source: BreadSourceStrategy
    right_source: BreadSourceStrategy
    transport: ContainerTransport
    front_release: ContainerRelease
    rear_release: ContainerRelease
    left_rear_release_after_slider_raise: ContainerRelease | None
    release_settle_frames: int
    post_retreat_settle_frames: int
    post_retreat_settle_max_frames: int
    post_retreat_stable_checks: int
    adaptive_settle_after_slider_raise_only: bool
    right_rear_source_departure_m: float | None = None

    def source_for(self, source: str) -> BreadSourceStrategy:
        if source == "toaster_left_slot":
            return self.left_source
        if source == "toaster_right_slot":
            return self.right_source
        raise KeyError(f"not a toaster-slot source: {source!r}")

    def release_for(
        self, source: str, target: str, *, slider_raised: bool = False
    ) -> ContainerRelease:
        self.source_for(source)
        if target == "front_container":
            return self.front_release
        if target == "rear_container":
            if (
                source == "toaster_left_slot"
                and slider_raised
                and self.left_rear_release_after_slider_raise is not None
            ):
                return self.left_rear_release_after_slider_raise
            return self.rear_release
        raise KeyError(f"not a container target: {target!r}")

    def source_departure_for(
        self,
        source: str,
        target: str,
        *,
        default_m: float,
    ) -> float:
        self.source_for(source)
        if (
            source == "toaster_right_slot"
            and target == "rear_container"
            and self.right_rear_source_departure_m is not None
        ):
            return self.right_rear_source_departure_m
        return default_m


@dataclass(frozen=True)
class ContainerToSlotStrategy:
    front_source: BreadSourceStrategy
    rear_source: BreadSourceStrategy
    leading_point_right_offset_m: float
    leading_point_up_offset_m: float
    release_settle_frames: int
    post_retreat_settle_frames: int
    post_retreat_settle_max_frames: int
    post_retreat_stable_checks: int
    adaptive_settle_after_slider_raise_only: bool

    def source_for(self, source: str) -> BreadSourceStrategy:
        if source == "front_container":
            return self.front_source
        if source == "rear_container":
            return self.rear_source
        raise KeyError(f"not a container source: {source!r}")


@dataclass(frozen=True)
class LayoutStrategy:
    button: ButtonStrategy
    slider: SliderStrategy
    slot_to_container: SlotToContainerStrategy
    container_to_slot: ContainerToSlotStrategy

    def bread_source(self, source: str) -> BreadSourceStrategy:
        if source.startswith("toaster_"):
            return self.slot_to_container.source_for(source)
        return self.container_to_slot.source_for(source)

    def bread_transfer(
        self, source: str
    ) -> SlotToContainerStrategy | ContainerToSlotStrategy:
        self.bread_source(source)
        if source.startswith("toaster_"):
            return self.slot_to_container
        return self.container_to_slot


_CONTAINER_BRANCH_EVIDENCE = "202608220130_task1_right_live_phi_scan"


def _slot_source(
    *,
    layout_id: int,
    side: Literal["left", "right"],
    endpoint_qpos_rad: tuple[float, float, float, float, float, float],
    grasp_squeeze_pct: float = 10.0,
    grasp_seating_after_slider_raise_offset_m: float | None = None,
) -> BreadSourceStrategy:
    is_left = side == "left"
    return BreadSourceStrategy(
        local_x_m=0.0,
        local_z_m=0.025 if is_left else 0.028,
        approach_phi_rad=math.radians(40.0),
        requested_face_clearance_m=0.006 if is_left else 0.002,
        fixed_pad_face_sign=1.0,
        pregrasp_gripper_pct=12.0,
        grasp_squeeze_pct=grasp_squeeze_pct,
        branch_policy="strict_suffix_reverse",
        branch_anchor=BreadBranchAnchor(
            candidate_id=(
                f"layout{layout_id}_{side}_slot_seed_from_layout0_preclosed_12pct"
            ),
            evidence_artifact=_CONTAINER_BRANCH_EVIDENCE,
            endpoint_qpos_rad=endpoint_qpos_rad,
        ),
        grasp_seating_after_slider_raise_offset_m=(
            grasp_seating_after_slider_raise_offset_m
        ),
    )


def _front_container_source(*, layout_id: int) -> BreadSourceStrategy:
    return BreadSourceStrategy(
        local_x_m=0.004,
        local_z_m=0.025,
        approach_phi_rad=math.radians(60.0),
        requested_face_clearance_m=0.002,
        fixed_pad_face_sign=1.0,
        pregrasp_gripper_pct=60.0,
        grasp_squeeze_pct=10.0,
        branch_policy="strict_suffix_reverse",
        branch_anchor=BreadBranchAnchor(
            candidate_id=f"layout{layout_id}_front_container_bdf005603ab56775",
            evidence_artifact=_CONTAINER_BRANCH_EVIDENCE,
            endpoint_qpos_rad=(
                0.7675567072997191,
                -0.3783702671157478,
                0.5830920707962435,
                0.9105869031856458,
                0.7576940265902493,
                0.977386,
            ),
        ),
        grasp_seating_offset_m=0.00058,
    )


def _rear_container_source(*, layout_id: int) -> BreadSourceStrategy:
    return BreadSourceStrategy(
        local_x_m=0.004,
        local_z_m=0.025,
        approach_phi_rad=math.radians(60.0),
        requested_face_clearance_m=0.002261154,
        fixed_pad_face_sign=1.0,
        pregrasp_gripper_pct=60.0,
        grasp_squeeze_pct=10.0,
        branch_policy="full_path_reverse",
        branch_anchor=BreadBranchAnchor(
            candidate_id=f"layout{layout_id}_rear_container_374dd304c2633f31",
            evidence_artifact=_CONTAINER_BRANCH_EVIDENCE,
            endpoint_qpos_rad=(
                0.4525633019278155,
                0.7489641789441539,
                -0.8775149977052412,
                1.141252567623106,
                0.48401374297288074,
                0.977386,
            ),
        ),
    )


def _layout_strategy(
    layout_id: int,
    *,
    slider_up_wrist_roll_rad: float,
    slider_down_tangent_offset_m: float,
    left_anchor_qpos_rad: tuple[float, float, float, float, float, float],
    right_anchor_qpos_rad: tuple[float, float, float, float, float, float],
    container_transport: ContainerTransport,
    front_release: ContainerRelease,
    rear_release: ContainerRelease = "gravity_drop",
    left_rear_release_after_slider_raise: ContainerRelease | None = None,
    left_slot_grasp_seating_after_slider_raise_offset_m: float | None = None,
    slot_post_retreat_settle_max_frames: int = 50,
    slot_post_retreat_stable_checks: int = 1,
    slot_adaptive_settle_after_slider_raise_only: bool = False,
    right_rear_source_departure_m: float | None = None,
) -> LayoutStrategy:
    return LayoutStrategy(
        button=ButtonStrategy(0.001, 0.035, 0.012),
        slider=SliderStrategy(
            slider_up_wrist_roll_rad,
            slider_down_tangent_offset_m,
        ),
        slot_to_container=SlotToContainerStrategy(
            left_source=_slot_source(
                layout_id=layout_id,
                side="left",
                endpoint_qpos_rad=left_anchor_qpos_rad,
                grasp_seating_after_slider_raise_offset_m=(
                    left_slot_grasp_seating_after_slider_raise_offset_m
                ),
            ),
            right_source=_slot_source(
                layout_id=layout_id,
                side="right",
                endpoint_qpos_rad=right_anchor_qpos_rad,
            ),
            transport=container_transport,
            front_release=front_release,
            rear_release=rear_release,
            left_rear_release_after_slider_raise=(
                left_rear_release_after_slider_raise
            ),
            release_settle_frames=50,
            post_retreat_settle_frames=50,
            post_retreat_settle_max_frames=slot_post_retreat_settle_max_frames,
            post_retreat_stable_checks=slot_post_retreat_stable_checks,
            adaptive_settle_after_slider_raise_only=(
                slot_adaptive_settle_after_slider_raise_only
            ),
            right_rear_source_departure_m=right_rear_source_departure_m,
        ),
        container_to_slot=ContainerToSlotStrategy(
            front_source=_front_container_source(layout_id=layout_id),
            rear_source=_rear_container_source(layout_id=layout_id),
            leading_point_right_offset_m=0.012,
            leading_point_up_offset_m=0.015,
            release_settle_frames=50,
            post_retreat_settle_frames=50,
            post_retreat_settle_max_frames=50,
            post_retreat_stable_checks=1,
            adaptive_settle_after_slider_raise_only=False,
        ),
    )


STRATEGY_BY_LAYOUT: Mapping[int, LayoutStrategy] = MappingProxyType(
    {
        0: _layout_strategy(
            0,
            slider_up_wrist_roll_rad=-1.00,
            slider_down_tangent_offset_m=-0.008,
            left_anchor_qpos_rad=(
                0.20596237503144224,
                0.5903793440872239,
                -1.1808381959445613,
                1.4283454583900475,
                0.19302108742243806,
                0.0558532,
            ),
            right_anchor_qpos_rad=(
                0.43734696767647335,
                0.6267778558124949,
                -1.1118029831171448,
                1.199654738339641,
                0.39550587887677674,
                0.0558532,
            ),
            container_transport="direct_joint_to_reachable_placement",
            front_release="gravity_drop",
            left_rear_release_after_slider_raise="guided_insertion",
            left_slot_grasp_seating_after_slider_raise_offset_m=0.0004,
            slot_post_retreat_settle_max_frames=150,
            slot_post_retreat_stable_checks=3,
            slot_adaptive_settle_after_slider_raise_only=True,
            right_rear_source_departure_m=0.025,
        ),
        1: _layout_strategy(
            1,
            slider_up_wrist_roll_rad=-0.65,
            slider_down_tangent_offset_m=-0.008,
            left_anchor_qpos_rad=(
                0.20596237503144224,
                0.5903793440872239,
                -1.1808381959445613,
                1.4283454583900475,
                0.19302108742243806,
                0.0558532,
            ),
            right_anchor_qpos_rad=(
                0.43734696767647335,
                0.6267778558124949,
                -1.1118029831171448,
                1.199654738339641,
                0.39550587887677674,
                0.0558532,
            ),
            container_transport="direct_joint_to_reachable_placement",
            front_release="gravity_drop",
        ),
        2: _layout_strategy(
            2,
            slider_up_wrist_roll_rad=-0.65,
            slider_down_tangent_offset_m=-0.008,
            left_anchor_qpos_rad=(
                0.20596237503144224,
                0.5903793440872239,
                -1.1808381959445613,
                1.4283454583900475,
                0.19302108742243806,
                0.0558532,
            ),
            right_anchor_qpos_rad=(
                0.43734696767647335,
                0.6267778558124949,
                -1.1118029831171448,
                1.199654738339641,
                0.39550587887677674,
                0.0558532,
            ),
            container_transport="cartesian_escape_then_direct_joint",
            front_release="guided_insertion",
            left_rear_release_after_slider_raise="guided_insertion",
            slot_post_retreat_settle_max_frames=150,
            slot_post_retreat_stable_checks=3,
            slot_adaptive_settle_after_slider_raise_only=True,
        ),
        3: _layout_strategy(
            3,
            slider_up_wrist_roll_rad=-0.30,
            slider_down_tangent_offset_m=-0.012,
            left_anchor_qpos_rad=(
                0.20596237503144224,
                0.5903793440872239,
                -1.1808381959445613,
                1.4283454583900475,
                0.19302108742243806,
                0.0558532,
            ),
            right_anchor_qpos_rad=(
                0.43734696767647335,
                0.6267778558124949,
                -1.1118029831171448,
                1.199654738339641,
                0.39550587887677674,
                0.0558532,
            ),
            container_transport="direct_joint_to_reachable_placement",
            front_release="gravity_drop",
        ),
    }
)


def strategy_for_layout(layout_id: int) -> LayoutStrategy:
    try:
        return STRATEGY_BY_LAYOUT[layout_id]
    except (KeyError, TypeError) as error:
        raise KeyError(f"no toaster strategy for layout {layout_id!r}") from error


def strategy_for_scene(scene: ToasterScene) -> LayoutStrategy:
    return strategy_for_layout(layout_id_for_scene(scene))


if tuple(STRATEGY_BY_LAYOUT) != LAYOUT_IDS:
    raise RuntimeError("toaster strategies must cover exactly the four layouts")


__all__ = [
    "BREAD_SOURCES",
    "BreadBranchAnchor",
    "BreadSourceStrategy",
    "ButtonStrategy",
    "ContainerToSlotStrategy",
    "LayoutStrategy",
    "STRATEGY_BY_LAYOUT",
    "SliderStrategy",
    "SlotToContainerStrategy",
    "strategy_for_layout",
    "strategy_for_scene",
]
