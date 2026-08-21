from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("so101_nexus_core")

from so101_sim_robot.simulation.eef_control import EefActionController
from so101_sim_robot.simulation.observation import ObservationBuilder
from so101_sim_robot.tasks.api import EpisodeRequest
from so101_sim_robot.tasks.desk01_v2.episode import run_episode
from tasks.common.arm import Arm
from tasks.common.eef_pose import EefPoseHelper
from tasks.desk01_v2.catalog import get_scene
from tasks.desk01_v2.environment import make_env
from tasks.desk01_v2.layout import instantiate_scene


def _environment():
    scene = get_scene("D1")
    return make_env(
        scene,
        instance=instantiate_scene(scene, 300000, task_index=0),
    )


def test_eef_observation_matches_recorder_fk() -> None:
    env = _environment()
    try:
        arm = Arm(env.model, env.data)
        builder = ObservationBuilder(
            env,
            arm,
            {"observation_spec": {"states": ["eef_pose"]}},
        )
        expected = EefPoseHelper(env.model, arm).pose_from_data(
            env.data,
            float(env.data.qpos[arm.qadr[5]]),
        )
        assert np.allclose(builder._state(), expected, atol=1e-7)
    finally:
        env.close()


def test_eef_observation_unwraps_across_pi() -> None:
    class Data:
        qpos = np.zeros(6)

    class Env:
        data = Data()

    class ArmStub:
        qadr = np.arange(6)

    class PoseHelper:
        def __init__(self) -> None:
            self.values = iter(
                (
                    np.array([0, 0, 0, 0, 0, 3.13, 0], dtype=np.float32),
                    np.array([0, 0, 0, 0, 0, -3.13, 0], dtype=np.float32),
                )
            )

        def pose_from_data(self, data, gripper):
            return next(self.values)

    builder = object.__new__(ObservationBuilder)
    builder.env = Env()
    builder.arm = ArmStub()
    builder.state_name = "eef_pose"
    builder._eef_helper = PoseHelper()
    builder._previous_rpy = None
    assert builder._state()[5] == pytest.approx(3.13, abs=1e-6)
    assert builder._state()[5] == pytest.approx(2 * np.pi - 3.13, abs=1e-6)


def test_eef_ik_reconstructs_reachable_fk_targets_and_bounds_unreachable() -> None:
    env = _environment()
    try:
        arm = Arm(env.model, env.data)
        helper = EefPoseHelper(env.model, arm)
        controller = EefActionController(env.model, env.data, arm)
        rng = np.random.default_rng(20260812)
        center = arm.qpos()
        converged = []
        position_residuals = []
        rotation_residuals = []
        for _ in range(100):
            joints = np.clip(
                center + rng.normal(0.0, [0.18, 0.14, 0.14, 0.12, 0.18, 0.2]),
                arm.lo + 0.02,
                arm.hi - 0.02,
            )
            target = helper.pose_from_joints(env.data, joints)
            result = controller.solve(target)
            converged.append(result.converged)
            position_residuals.append(result.position_residual_m)
            rotation_residuals.append(result.rotation_residual_rad)
            assert result.command[5] == pytest.approx(target[6], abs=1e-8)
        assert sum(converged) >= 99
        assert np.percentile(position_residuals, 95) <= 0.002
        assert np.percentile(rotation_residuals, 95) <= 0.05

        unreachable = controller.solve(np.array([10, 10, 10, 0, 0, 0, 0], dtype=float))
        assert np.isfinite(unreachable.command).all()
        assert np.all(unreachable.command >= arm.lo)
        assert np.all(unreachable.command <= arm.hi)
        assert not unreachable.converged
    finally:
        env.close()


def test_fake_eef_worker_runs_closed_loop_and_records_ik_diagnostics(
    tmp_path,
    monkeypatch,
) -> None:
    from tasks.desk01_v2.environment import DeskEnv

    monkeypatch.setattr(
        DeskEnv,
        "render_cameras",
        lambda self: {
            "wrist_camera": np.zeros((32, 32, 3), dtype=np.uint8),
            "overhead_left_camera": np.zeros((32, 32, 3), dtype=np.uint8),
            "overhead_right_camera": np.zeros((32, 32, 3), dtype=np.uint8),
        },
    )

    class Worker:
        def request(self, message_type, payload):
            if message_type == "reset":
                return {"reset": True}
            state = np.asarray(payload["states"]["eef_pose"], dtype=np.float32)
            return {
                "actions": np.repeat(state[None, :], 50, axis=0),
                "timing": {"model_inference_ms": 1.0},
            }

    metadata = {
        "observation_spec": {
            "images": [
                {
                    "role": role,
                    "target_size": [32, 32],
                    "geometry": "resize",
                    "color_space": "RGB",
                    "encoding": {"format": "png"},
                }
                for role in ("wrist", "left_rear", "right_rear")
            ],
            "states": ["eef_pose"],
            "prompt": True,
        },
        "action_spec": {"representation": "eef_pose", "dim": 7},
        "chunk_size": 50,
        "capabilities": {"inference_seed": True},
    }
    outcome = run_episode(
        EpisodeRequest(
            spec={
                "episode_id": "fake_eef_D1",
                "scene_id": "D1",
                "task_index": 0,
                "layout_seed": 1400000,
                "sampling_mode": "task_layout",
                "layout_id": "blue_left_red_right",
            },
            worker=Worker(),
            metadata=metadata,
            output_dir=tmp_path,
            control={
                "execute_horizon": 1,
                "action_ema_alpha": 0.5,
                "max_policy_steps": 1,
                "final_settle_steps": 0,
                "inference_seed": 42,
            },
            video_policy="none",
        )
    )
    assert outcome.error is None
    assert outcome.result["status"] == "completed"
    assert outcome.result["policy_steps"] == 1
    assert outcome.result["ik_nonconverged_steps"] == 0
    assert outcome.result["ik_held_steps"] == 0
    assert outcome.result["ik_solve"]["count"] == 1
