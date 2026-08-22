"""Verified expert-policy choices for each toaster layout and subtask family."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping

from tasks.assets.toaster.model import ToasterScene
from tasks.toaster.layout import LAYOUT_IDS, layout_id_for_scene

ContainerRelease = Literal["gravity_drop", "guided_insertion"]
ContainerTransport = Literal[
    "direct_joint_to_reachable_placement",
    "cartesian_escape_then_direct_joint",
]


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
    transport: ContainerTransport
    front_release: ContainerRelease
    rear_release: ContainerRelease

    def release_for(self, target: str) -> ContainerRelease:
        if target == "front_container":
            return self.front_release
        if target == "rear_container":
            return self.rear_release
        raise KeyError(f"not a container target: {target!r}")


@dataclass(frozen=True)
class ContainerToSlotStrategy:
    leading_point_right_offset_m: float
    leading_point_up_offset_m: float


@dataclass(frozen=True)
class LayoutStrategy:
    button: ButtonStrategy
    slider: SliderStrategy
    slot_to_container: SlotToContainerStrategy
    container_to_slot: ContainerToSlotStrategy


_BUTTON = ButtonStrategy(0.001, 0.035, 0.012)
_CONTAINER_TO_SLOT = ContainerToSlotStrategy(0.012, 0.015)

STRATEGY_BY_LAYOUT: Mapping[int, LayoutStrategy] = MappingProxyType(
    {
        0: LayoutStrategy(
            _BUTTON,
            SliderStrategy(-1.00, -0.008),
            SlotToContainerStrategy(
                "direct_joint_to_reachable_placement",
                "gravity_drop",
                "gravity_drop",
            ),
            _CONTAINER_TO_SLOT,
        ),
        1: LayoutStrategy(
            _BUTTON,
            SliderStrategy(-0.65, -0.008),
            SlotToContainerStrategy(
                "direct_joint_to_reachable_placement",
                "gravity_drop",
                "gravity_drop",
            ),
            _CONTAINER_TO_SLOT,
        ),
        2: LayoutStrategy(
            _BUTTON,
            SliderStrategy(-0.65, -0.008),
            SlotToContainerStrategy(
                "cartesian_escape_then_direct_joint",
                "guided_insertion",
                "gravity_drop",
            ),
            _CONTAINER_TO_SLOT,
        ),
        3: LayoutStrategy(
            _BUTTON,
            SliderStrategy(-0.30, -0.012),
            SlotToContainerStrategy(
                "direct_joint_to_reachable_placement",
                "gravity_drop",
                "gravity_drop",
            ),
            _CONTAINER_TO_SLOT,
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
    "ButtonStrategy",
    "ContainerToSlotStrategy",
    "LayoutStrategy",
    "STRATEGY_BY_LAYOUT",
    "SliderStrategy",
    "SlotToContainerStrategy",
    "strategy_for_layout",
    "strategy_for_scene",
]
