from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from so101_sim_robot.simulation.physics_trace import (
    STATE_SPEC,
    PhysicsTrace,
    contact_stalls,
    replay_step,
)


def test_recording_does_not_change_contact_dynamics_and_replays_exactly(tmp_path):
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><option timestep="0.001"/>
      <worldbody><geom type="plane" size="1 1 .1"/>
        <body name="base"><body pos="0 0 .0999">
          <joint name="slider" type="slide" axis="1 0 0"/>
          <geom type="box" size=".1 .1 .1" mass="1"/>
        </body></body>
      </worldbody><actuator><position joint="slider" kp="10"/></actuator>
    </mujoco>""")
    arm = SimpleNamespace(qadr=np.array([0]), dadr=np.array([0]), aids=np.array([0]))
    recorded, plain = mujoco.MjData(model), mujoco.MjData(model)
    trace = PhysicsTrace(model, arm, tmp_path)
    for frame in range(10):
        for data in (recorded, plain):
            data.ctrl[:] = 0.02 * frame
        trace.begin(
            recorded,
            frame=frame + 1,
            prompt="slide",
            phase="policy",
            steps=20,
            raw_action=[0.02 * frame],
        )
        for data in (recorded, plain):
            for _ in range(20):
                mujoco.mj_step(model, data)
        trace.end(recorded)
        states = [np.empty(mujoco.mj_stateSize(model, STATE_SPEC)) for _ in range(2)]
        for data, state in zip((recorded, plain), states, strict=True):
            mujoco.mj_getState(model, data, state, STATE_SPEC)
        np.testing.assert_array_equal(*states)
    assert trace.close()["steps"] == 10
    with np.load(tmp_path / "trace.npz") as archive:
        assert len(archive["contacts"]) > 0
    assert replay_step(tmp_path, 0)["exact"]
    assert replay_step(tmp_path, 9)["exact"]
    (tmp_path / "model.mjb").write_bytes(b"wrong model")
    with pytest.raises(ValueError, match="checksum"):
        replay_step(tmp_path, 0)


def test_stall_diagnostic_separates_idle_from_loaded_tracking_failure():
    arrays = {
        "qpos": np.zeros((120, 6)),
        "command": np.zeros((120, 6)),
        "steps": np.full(120, 20),
        "prompt": np.full(120, "sort"),
        "phase": np.full(120, "policy"),
        "frame": np.arange(1, 121),
        "peak_contact_normal_n": np.full(120, 10.0),
    }
    assert contact_stalls(arrays, 0.001) == []
    arrays["command"][:, 0] = 0.2
    intervals = contact_stalls(arrays, 0.001)
    assert len(intervals) == 1
    assert intervals[0]["end_frame"] == 120
    arrays["peak_contact_normal_n"][:] = 0
    assert contact_stalls(arrays, 0.001) == []
