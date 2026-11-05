from __future__ import annotations

import mujoco
import numpy as np

from tasks.common.tool_ik import ToolRetargeter
from tasks.toaster_v2.environment import make_env


def test_solve_moves_the_jaw_pad_midpoint_by_the_warp() -> None:
    env = make_env()
    try:
        env.reset()
        mujoco.mj_forward(env.model, env.data)
        ik = ToolRetargeter(env.model, env.data)
        # A reachable working pose in front of the robot.
        q6 = np.radians([0.0, -30.0, 40.0, 60.0, 0.0, 10.0])
        start, _, _ = ik.tool_pose(q6)
        for warp in ([0.01, 0.0, 0.0], [0.0, -0.015, 0.0], [0.0, 0.0, 0.02]):
            solved, position_error, _ = ik.solve(q6, np.asarray(warp))
            reached, _, _ = ik.tool_pose(solved)
            assert position_error < 5e-4
            assert np.linalg.norm(reached - (start + warp)) < 5e-4
            assert solved[5] == q6[5]
    finally:
        env.close()
