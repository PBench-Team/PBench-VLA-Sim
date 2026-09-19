from __future__ import annotations

import numpy as np

from tasks.common.arm import Arm
from tasks.microwave.catalog import get_task
from tasks.microwave.collection.recording import DatasetSnapshotRecorder
from tasks.microwave.config import sample_episode_config
from tasks.microwave.environment import make_env


def test_snapshot_recorder_pairs_pre_step_state_with_pending_control_at_25hz() -> None:
    config = sample_episode_config("open_door", 0, "baseline")
    env = make_env(episode_config=config)
    recorder = DatasetSnapshotRecorder(env, get_task("open_door"), every=2)
    arm = Arm(env.model, env.data, recorder)
    recorder.bind_arm(arm)
    try:
        observations = []
        actions = []
        for tick in range(4):
            env.data.ctrl[arm.aids] = arm.qpos() + 0.01 * (tick + 1)
            if tick % 2 == 0:
                observations.append(arm.qpos().astype(np.float32))
                actions.append(env.data.ctrl[arm.aids].astype(np.float32).copy())
            recorder.before_step(env.data)
            recorder.capture(env.data)

        assert len(recorder.records) == 2
        for record, observation, action in zip(
            recorder.records, observations, actions, strict=True
        ):
            np.testing.assert_array_equal(record.observation_state, observation)
            np.testing.assert_array_equal(record.action, action)
        assert recorder.records[0].time == 0.0
    finally:
        recorder.close()
        env.close()


def test_finalize_marks_only_the_terminal_snapshot_successful() -> None:
    config = sample_episode_config("open_door", 0, "baseline")
    env = make_env(episode_config=config)
    recorder = DatasetSnapshotRecorder(env, get_task("open_door"), every=2)
    arm = Arm(env.model, env.data, recorder)
    recorder.bind_arm(arm)
    try:
        for _ in range(4):
            recorder.before_step(env.data)
            recorder.capture(env.data)
        recorder.finalize(success=True)

        assert [record.effective_success for record in recorder.records] == [
            False,
            True,
        ]
        assert [record.metrics["reward"] for record in recorder.records] == [
            0.0,
            1.0,
        ]
    finally:
        recorder.close()
        env.close()
