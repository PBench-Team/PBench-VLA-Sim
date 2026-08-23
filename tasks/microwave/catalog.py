"""Fixed-layout contracts for the seven microwave subtasks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tasks.assets.microwave.model import LEVER_RANGE_RAD, MicrowavePose


@dataclass(frozen=True)
class MicrowaveTaskSpec:
    task_id: str
    instruction: str
    initial_pose: MicrowavePose


TASKS = (
    MicrowaveTaskSpec(
        task_id="open_door",
        instruction="Open the microwave door.",
        initial_pose=MicrowavePose(),
    ),
    MicrowaveTaskSpec(
        task_id="close_door",
        instruction="Close the microwave door.",
        initial_pose=MicrowavePose(door_angle_rad=np.deg2rad(90.0)),
    ),
    MicrowaveTaskSpec(
        task_id="pull_drawer",
        instruction="Pull out the microwave drawer.",
        initial_pose=MicrowavePose(door_angle_rad=np.deg2rad(90.0)),
    ),
    MicrowaveTaskSpec(
        task_id="push_drawer",
        instruction="Push the microwave drawer back in.",
        initial_pose=MicrowavePose(
            drawer_extension_m=0.100,
            door_angle_rad=np.deg2rad(90.0),
        ),
    ),
    MicrowaveTaskSpec(
        task_id="turn_knob_left_to_right",
        instruction="Turn the microwave knob clockwise from left to right.",
        initial_pose=MicrowavePose(lever_angle_rad=LEVER_RANGE_RAD[0]),
    ),
    MicrowaveTaskSpec(
        task_id="turn_knob_right_to_left",
        instruction="Turn the microwave knob counterclockwise from right to left.",
        initial_pose=MicrowavePose(lever_angle_rad=LEVER_RANGE_RAD[1]),
    ),
    MicrowaveTaskSpec(
        task_id="place_tiramisu_in_drawer",
        instruction="Place the tiramisu in the microwave drawer.",
        initial_pose=MicrowavePose(
            drawer_extension_m=0.100,
            door_angle_rad=np.deg2rad(90.0),
        ),
    ),
)

TASK_BY_ID = {task.task_id: task for task in TASKS}


def get_task(task_id: str) -> MicrowaveTaskSpec:
    try:
        return TASK_BY_ID[task_id]
    except KeyError as error:
        raise ValueError(f"unknown microwave task {task_id!r}") from error


__all__ = ["TASKS", "MicrowaveTaskSpec", "get_task"]
