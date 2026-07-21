"""Rollout execution for one PickLift dataset collection attempt."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from picklift_collection.config import (
    REST_QPOS_RAD,
    RobotTrialConfig,
    StepRecord,
    TrialSpec,
)
from picklift_collection.env import make_env
from picklift_collection.expert import PickLiftScriptedExpert, qpos_rad_to_dataset_units

if TYPE_CHECKING:
    from so101_nexus_core.objects import SceneObject


@lru_cache(maxsize=1)
def _normalization_context_builders():
    from so101_nexus_core.lerobot_adapter.normalization import (
        build_so101_motors,
        read_gripper_limits_rad,
    )
    from so101_nexus_core.lerobot_adapter.synthetic_calibration import (
        build_synthetic_calibration,
    )

    return build_so101_motors, read_gripper_limits_rad, build_synthetic_calibration


def _build_lerobot_normalization_context(env: object) -> dict[str, object]:
    build_so101_motors, read_gripper_limits_rad, build_synthetic_calibration = (
        _normalization_context_builders()
    )
    return {
        "motors": build_so101_motors(use_degrees=False),
        "calibration": build_synthetic_calibration(),
        "gripper_limits_rad": read_gripper_limits_rad(env),
    }


def collect_one_attempt(
    *,
    seed: int,
    max_steps: int,
    live: bool,
    env_kwargs: dict,
    sampling_kwargs: dict,
    objects: list[SceneObject] | None = None,
    n_distractors: int = 0,
) -> tuple[bool, list[StepRecord], TrialSpec]:
    env = make_env(
        live=live,
        objects=objects,
        n_distractors=n_distractors,
        **env_kwargs,
    )
    rng = np.random.default_rng(seed)
    robot = RobotTrialConfig.sample(rng, **sampling_kwargs)
    expert = PickLiftScriptedExpert(max_steps=max_steps, robot=robot)
    records: list[StepRecord] = []
    try:
        obs, _info = env.reset(seed=seed)
        assert isinstance(obs, dict)
        tcp_z = float(env.unwrapped._get_tcp_pose()[2])
        if tcp_z < 0.02:
            env.close()
            safe_env_kwargs = {**env_kwargs, "robot_init_qpos_noise": 0.0}
            env = make_env(
                live=live,
                objects=objects,
                n_distractors=n_distractors,
                **safe_env_kwargs,
            )
            obs, _info = env.reset(seed=seed, options={"init_qpos": REST_QPOS_RAD})
            assert isinstance(obs, dict)
        expert.reset(env)
        trial = expert.trial_spec(seed=seed)
        norm = _build_lerobot_normalization_context(env)
        success_hold_duration = next(
            rule.duration for rule in expert.motion_rules if rule.name == "success_hold"
        )
        success_hold_frames = 0
        success_hold_failed = False

        for step_index in range(max_steps):
            stage, action = expert.action_for_step(step_index)
            action = np.clip(action, env.action_space.low, env.action_space.high).astype(np.float32)
            obs, _reward, _terminated, _truncated, _info = env.step(action)
            expert.update_contact_stop(env, stage)
            assisted_active = expert.apply_assist_if_needed(env, stage)
            obs = env.unwrapped._get_obs()
            info = env.unwrapped._get_info()
            assert isinstance(obs, dict)
            effective_success = expert.effective_success(env, info, assisted_active)
            target_pos = env.unwrapped._get_target_reference_pos()
            eef_pose = np.asarray(env.unwrapped._get_tcp_pose(), dtype=np.float64)
            tcp_pos = eef_pose[:3]

            record = StepRecord(
                observation_state=qpos_rad_to_dataset_units(
                    obs["state"],
                    motors=norm["motors"],
                    calibration=norm["calibration"],
                    gripper_limits_rad=norm["gripper_limits_rad"],
                ),
                action=qpos_rad_to_dataset_units(
                    action,
                    motors=norm["motors"],
                    calibration=norm["calibration"],
                    gripper_limits_rad=norm["gripper_limits_rad"],
                ),
                eef_pose=eef_pose,
                wrist_image=np.asarray(obs["wrist_camera"], dtype=np.uint8),
                overhead_image=np.asarray(obs["overhead_camera"], dtype=np.uint8),
                stage=stage,
                tcp_pos=[float(x) for x in tcp_pos],
                target_pos=[float(x) for x in target_pos],
                is_grasped=float(info.get("is_grasped", 0.0)),
                lift_height=float(info.get("lift_height", 0.0)),
                env_success=bool(info.get("success", False)),
                effective_success=bool(effective_success),
                assisted_grasp=assisted_active,
            )
            records.append(record)

            if live:
                env.render()
            if stage == "success_hold":
                success_hold_frames += 1
                success_hold_failed = success_hold_failed or not effective_success
                if success_hold_frames >= success_hold_duration:
                    return bool(effective_success and not success_hold_failed), records, trial
        return False, records, trial
    finally:
        env.close()
