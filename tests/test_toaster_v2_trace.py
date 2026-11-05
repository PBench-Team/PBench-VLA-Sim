from __future__ import annotations

import mujoco
import numpy as np

from tasks.common.cadence import physics_steps
from tasks.toaster_v2.environment import make_env
from tasks.toaster_v2.replay.trace import ReplayTrace, arm_collisions


def test_trace_samples_once_per_tick_and_maps_clip_frames() -> None:
    env = make_env()
    try:
        env.reset()
        model, data = env.model, env.data
        trace = ReplayTrace(model, offset=5)
        for tick in range(20):
            for _ in range(physics_steps(tick)):
                mujoco.mj_step(model, data)
            trace.sample(data)
        assert len(trace) == 20
        assert len(trace.tool_m) == 20
        assert all(len(v) == 20 for v in trace.bread_center_m.values())
        assert trace.control_index(0) == 5
        assert trace.control_index(100) == 19
        assert trace.clip_frame(7) == 2
        assert np.allclose(trace.tool_at(0), trace.tool_m[5])
    finally:
        env.close()


def test_arm_collisions_sorts_by_peak_force() -> None:
    env = make_env()
    try:
        trace = ReplayTrace(env.model)
        trace.body_hit = {
            ("wrist_box", "toaster"): [12.5, 40.0, 3.0],
            ("camera_box2", "bread_box"): [63.0, 10.0, 9.0],
        }
        report = arm_collisions(trace)
        assert list(report) == ["camera_box2->bread_box", "wrist_box->toaster"]
        assert report["camera_box2->bread_box"] == {
            "peak_n": 63.0,
            "frame": 10,
            "frames": 9,
        }
    finally:
        env.close()
