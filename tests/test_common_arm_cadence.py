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


def test_step_frames_track_30_hz_wall_time() -> None:
    import mujoco

    arm = Arm.__new__(Arm)
    arm.m = mujoco.MjModel.from_xml_string(
        "<mujoco><option timestep='0.001'/><worldbody/></mujoco>"
    )
    arm.d = mujoco.MjData(arm.m)
    arm.rec = None
    arm.control_tick_index = 0

    for tick in range(1, 61):
        arm.step_frames(1)
        assert abs(arm.d.time - tick / 30) <= 0.00067
    assert arm.control_tick_index == 60
    assert round(arm.d.time * 1000) == 2000
