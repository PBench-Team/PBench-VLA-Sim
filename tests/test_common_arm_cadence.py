from __future__ import annotations

from tasks.common.arm import Arm


def test_action_boundary_alignment_waits_on_current_target() -> None:
    arm = Arm.__new__(Arm)
    arm.action_hold_frames = 2
    arm.control_tick_index = 3
    waits = []

    def step_frames(frames: int) -> None:
        waits.append(frames)
        arm.control_tick_index += frames

    arm.step_frames = step_frames  # type: ignore[method-assign]

    assert arm.align_action_boundary() == 1
    assert arm.control_tick_index == 4
    assert waits == [1]
    assert arm.align_action_boundary() == 0
    assert waits == [1]
