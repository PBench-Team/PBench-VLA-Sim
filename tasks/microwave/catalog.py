"""Fixed-layout contracts for all eleven microwave tasks."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from tasks.assets.microwave.model import LEVER_RANGE_RAD, MicrowavePose


STANDARD_OPEN_DOOR_RAD = float(np.deg2rad(110.0))
STANDARD_DRAWER_OPEN_M = 0.100
STANDARD_LEVER_LEFT_RAD = float(LEVER_RANGE_RAD[0])
STANDARD_LEVER_RIGHT_RAD = float(LEVER_RANGE_RAD[1])


@dataclass(frozen=True)
class MicrowaveTaskSpec:
    task_index: int
    task_id: str
    instruction: str
    initial_pose: MicrowavePose
    steps: tuple[str, ...]

    @property
    def benchmark_id(self) -> str:
        return f"task{self.task_index}"

    @property
    def is_long_horizon(self) -> bool:
        return len(self.steps) > 1


TASKS = (
    MicrowaveTaskSpec(
        task_index=0,
        task_id="open_door",
        instruction="Open the door of the microwave",
        initial_pose=MicrowavePose(lever_angle_rad=STANDARD_LEVER_LEFT_RAD),
        steps=("open_door",),
    ),
    MicrowaveTaskSpec(
        task_index=1,
        task_id="close_door",
        instruction="Close the door of the microwave",
        initial_pose=MicrowavePose(
            door_angle_rad=STANDARD_OPEN_DOOR_RAD,
            lever_angle_rad=STANDARD_LEVER_LEFT_RAD,
        ),
        steps=("close_door",),
    ),
    MicrowaveTaskSpec(
        task_index=2,
        task_id="pull_drawer",
        instruction="Pull out the drawer",
        initial_pose=MicrowavePose(
            door_angle_rad=STANDARD_OPEN_DOOR_RAD,
            lever_angle_rad=STANDARD_LEVER_LEFT_RAD,
        ),
        steps=("pull_drawer",),
    ),
    MicrowaveTaskSpec(
        task_index=3,
        task_id="push_drawer",
        instruction="Push the drawer back",
        initial_pose=MicrowavePose(
            drawer_extension_m=STANDARD_DRAWER_OPEN_M,
            door_angle_rad=STANDARD_OPEN_DOOR_RAD,
            lever_angle_rad=STANDARD_LEVER_LEFT_RAD,
        ),
        steps=("push_drawer",),
    ),
    MicrowaveTaskSpec(
        task_index=4,
        task_id="place_tiramisu_in_drawer",
        instruction="Put the tiramisu in the drawer",
        initial_pose=MicrowavePose(
            drawer_extension_m=STANDARD_DRAWER_OPEN_M,
            door_angle_rad=STANDARD_OPEN_DOOR_RAD,
            lever_angle_rad=STANDARD_LEVER_LEFT_RAD,
        ),
        steps=("place_tiramisu_in_drawer",),
    ),
    MicrowaveTaskSpec(
        task_index=5,
        task_id="open_door_then_pull_drawer",
        instruction="Open the door of the microwave, then pull out the drawer",
        initial_pose=MicrowavePose(lever_angle_rad=STANDARD_LEVER_LEFT_RAD),
        steps=("open_door", "pull_drawer"),
    ),
    MicrowaveTaskSpec(
        task_index=6,
        task_id="push_drawer_then_close_door",
        instruction="Push the drawer back, then close the door of the microwave",
        initial_pose=MicrowavePose(
            drawer_extension_m=STANDARD_DRAWER_OPEN_M,
            door_angle_rad=STANDARD_OPEN_DOOR_RAD,
            lever_angle_rad=STANDARD_LEVER_LEFT_RAD,
        ),
        steps=("push_drawer", "close_door"),
    ),
    MicrowaveTaskSpec(
        task_index=7,
        task_id="turn_knob_left_to_right",
        instruction="Turn the knob clockwise from the left to the right",
        initial_pose=MicrowavePose(lever_angle_rad=STANDARD_LEVER_LEFT_RAD),
        steps=("turn_knob_left_to_right",),
    ),
    MicrowaveTaskSpec(
        task_index=8,
        task_id="turn_knob_right_to_left",
        instruction="Turn the knob counterclockwise from the right to the left",
        initial_pose=MicrowavePose(lever_angle_rad=STANDARD_LEVER_RIGHT_RAD),
        steps=("turn_knob_right_to_left",),
    ),
    MicrowaveTaskSpec(
        task_index=9,
        task_id="turn_knob_right_to_left_then_open_door_then_pull_drawer",
        instruction=(
            "Turn the knob counterclockwise from the right to the left, open "
            "the door of the microwave, then pull out the drawer"
        ),
        initial_pose=MicrowavePose(lever_angle_rad=STANDARD_LEVER_RIGHT_RAD),
        steps=(
            "turn_knob_right_to_left",
            "open_door",
            "pull_drawer",
        ),
    ),
    MicrowaveTaskSpec(
        task_index=10,
        task_id=(
            "place_tiramisu_in_drawer_then_push_drawer_then_close_door_then_"
            "turn_knob_left_to_right"
        ),
        instruction=(
            "Put the tiramisu in the drawer, push the drawer back, close the "
            "door of the microwave, then turn the knob clockwise from the left "
            "to the right"
        ),
        initial_pose=MicrowavePose(
            drawer_extension_m=STANDARD_DRAWER_OPEN_M,
            door_angle_rad=STANDARD_OPEN_DOOR_RAD,
            lever_angle_rad=STANDARD_LEVER_LEFT_RAD,
        ),
        steps=(
            "place_tiramisu_in_drawer",
            "push_drawer",
            "close_door",
            "turn_knob_left_to_right",
        ),
    ),
)

ATOMIC_TASK_IDS = frozenset(
    step for task in TASKS for step in task.steps if len(task.steps) == 1
)
TASK_BY_ID: Mapping[str, MicrowaveTaskSpec] = MappingProxyType(
    {task.task_id: task for task in TASKS}
)
TASK_BY_INDEX: Mapping[int, MicrowaveTaskSpec] = MappingProxyType(
    {task.task_index: task for task in TASKS}
)
TASK_BY_ALIAS: Mapping[str, MicrowaveTaskSpec] = MappingProxyType(
    {alias: task for task in TASKS for alias in (task.task_id, task.benchmark_id)}
)


def get_task(task_id: str | int) -> MicrowaveTaskSpec:
    try:
        if isinstance(task_id, int) and not isinstance(task_id, bool):
            return TASK_BY_INDEX[task_id]
        return TASK_BY_ALIAS[task_id]
    except (KeyError, TypeError) as error:
        raise ValueError(f"unknown microwave task {task_id!r}") from error


__all__ = [
    "ATOMIC_TASK_IDS",
    "TASKS",
    "TASK_BY_ID",
    "TASK_BY_INDEX",
    "MicrowaveTaskSpec",
    "STANDARD_DRAWER_OPEN_M",
    "STANDARD_LEVER_LEFT_RAD",
    "STANDARD_LEVER_RIGHT_RAD",
    "STANDARD_OPEN_DOOR_RAD",
    "get_task",
]
