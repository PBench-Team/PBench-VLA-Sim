from __future__ import annotations

import json
import math

import mujoco
import numpy as np
import pytest

from tasks.assets.microwave.model import (
    DRAWER_HANDLE_LOCAL_Y_M,
    DRAWER_OPENING_CENTER_LOCAL_M,
    DRAWER_OPENING_HALF_XY_M,
    MICROWAVE_ROOT_POSITION_M,
    TIRAMISU_HALF_SIZE_M,
)
from tasks.common.arm import Arm
from tasks.microwave import config as microwave_config
from tasks.microwave.catalog import TASKS, get_task
from tasks.microwave.config import (
    DOOR_COLLECTION_RANGE_RAD,
    DOOR_HOOK_X_FROZEN_SCREEN_M,
    DOOR_HOOK_X_SCREEN_M,
    DOOR_ROBUSTNESS_RANGE_RAD,
    DRAWER_COLLECTION_RANGE_M,
    DRAWER_HOOK_X_COLLECTION_RANGE_M,
    DRAWER_ROBUSTNESS_RANGE_M,
    MicrowaveEpisodeConfig,
    sample_episode_config,
)
from tasks.microwave.environment import make_env
from tasks.microwave.expert import _body_rotation, _door_hinge, _door_tangent, _site
from tasks.microwave.tiramisu_planner import (
    _CopiedStateCollisionChecker,
    generate_tiramisu_candidates,
)


def test_baseline_config_matches_explicit_scene_presets() -> None:
    right_start = {
        "turn_knob_right_to_left",
        "turn_knob_right_to_left_then_open_door_then_pull_drawer",
    }
    for task in TASKS:
        config = sample_episode_config(task.task_id, 123, "baseline")
        assert config.initial_pose == task.initial_pose
        assert config.path_template == "reference"
        assert config.tempo_profile == "p50"
        assert config.door_hook_x_offset_m == 0.0
        assert config.door_pull_direction_offset_rad == 0.0
        assert config.door_hook_transition_rad == pytest.approx(np.deg2rad(22.0))
        assert config.door_final_angle_rad == pytest.approx(np.deg2rad(110.0))
        assert config.drawer_final_extension_m == pytest.approx(0.100)
        expected_lever = 0.0 if task.task_id in right_start else -np.pi / 2.0
        assert config.initial_pose.lever_angle_rad == pytest.approx(expected_lever)
        if task.task_id in right_start:
            expected_final_lever = -np.pi / 2.0
        elif "turn_knob_left_to_right" in task.steps:
            expected_final_lever = 0.0
        else:
            expected_final_lever = expected_lever
        assert config.knob_final_angle_rad == pytest.approx(expected_final_lever)


def test_episode_config_is_deterministic_and_json_round_trips() -> None:
    first = sample_episode_config("task10", 9182, "collection")
    second = sample_episode_config("task10", 9182, "collection")

    assert first == second
    encoded = json.dumps(first.to_dict(), sort_keys=True)
    restored = MicrowaveEpisodeConfig.from_dict(json.loads(encoded))
    assert restored == first


def test_random_fields_use_independent_named_substreams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = sample_episode_config("open_door", 41, "collection")
    monkeypatch.setattr(microwave_config, "PATH_TEMPLATES", ("reference",))
    changed_choice_space = sample_episode_config("open_door", 41, "collection")

    assert changed_choice_space.path_template == "reference"
    assert changed_choice_space.door_hook_x_offset_m == original.door_hook_x_offset_m
    assert (
        changed_choice_space.door_pull_direction_offset_rad
        == original.door_pull_direction_offset_rad
    )
    assert (
        changed_choice_space.door_hook_transition_rad
        == original.door_hook_transition_rad
    )
    assert changed_choice_space.door_final_angle_rad == original.door_final_angle_rad


def test_collection_and_robustness_state_ranges_are_task_scoped() -> None:
    assert DOOR_COLLECTION_RANGE_RAD == pytest.approx(np.deg2rad((95.0, 125.0)))
    assert DOOR_ROBUSTNESS_RANGE_RAD == pytest.approx(np.deg2rad((10.0, 150.0)))
    non_knob_tasks = [
        task
        for task in TASKS
        if not any(step.startswith("turn_knob_") for step in task.steps)
    ]
    for seed in range(30):
        for task in non_knob_tasks:
            config = sample_episode_config(task.task_id, seed, "collection")
            assert config.initial_pose.lever_angle_rad == pytest.approx(-np.pi / 2.0)

        close = sample_episode_config("close_door", seed, "robustness")
        assert DOOR_ROBUSTNESS_RANGE_RAD[0] <= close.initial_pose.door_angle_rad
        assert close.initial_pose.door_angle_rad <= DOOR_ROBUSTNESS_RANGE_RAD[1]

        push = sample_episode_config("push_drawer", seed, "robustness")
        assert DRAWER_ROBUSTNESS_RANGE_M[0] <= push.initial_pose.drawer_extension_m
        assert push.initial_pose.drawer_extension_m <= DRAWER_ROBUSTNESS_RANGE_M[1]

        long_close = sample_episode_config("task6", seed, "collection")
        assert DOOR_COLLECTION_RANGE_RAD[0] <= long_close.initial_pose.door_angle_rad
        assert long_close.initial_pose.door_angle_rad <= DOOR_COLLECTION_RANGE_RAD[1]
        assert (
            DRAWER_COLLECTION_RANGE_M[0]
            <= long_close.initial_pose.drawer_extension_m
            <= DRAWER_COLLECTION_RANGE_M[1]
        )

        left_turn = sample_episode_config("task10", seed, "collection")
        assert np.deg2rad(-90.0) <= left_turn.initial_pose.lever_angle_rad
        assert left_turn.initial_pose.lever_angle_rad <= np.deg2rad(-80.0)
        assert left_turn.knob_final_angle_rad == pytest.approx(0.0)
        right_turn = sample_episode_config("task9", seed, "collection")
        assert np.deg2rad(-10.0) <= right_turn.initial_pose.lever_angle_rad <= 0.0
        assert right_turn.knob_final_angle_rad == pytest.approx(np.deg2rad(-90.0))

        robust_open = sample_episode_config("open_door", seed, "robustness")
        assert np.deg2rad(100.0) <= robust_open.door_final_angle_rad
        assert robust_open.door_final_angle_rad <= np.deg2rad(120.0)


def test_door_hook_offset_is_door_local_x_and_tangent_is_live() -> None:
    env = make_env(get_task("open_door").initial_pose)
    try:
        base_local = np.array([0.011, 0.025, -0.015])
        handle = _site(env, "microwave_door_handle_site")
        closed_rotation = _body_rotation(env, "microwave_right_door")
        baseline = handle + closed_rotation @ base_local
        shifted = handle + closed_rotation @ (base_local + np.array([0.020, 0.0, 0.0]))
        assert shifted - baseline == pytest.approx((0.020, 0.0, 0.0))

        door = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "microwave_right_door_joint"
        )
        env.data.qpos[env.model.jnt_qposadr[door]] = np.deg2rad(70.0)
        mujoco.mj_forward(env.model, env.data)
        rotation = _body_rotation(env, "microwave_right_door")
        world_shift = rotation @ np.array([0.020, 0.0, 0.0])
        assert not np.allclose(world_shift, (0.020, 0.0, 0.0))

        local_contact = base_local + np.array([0.020, 0.0, 0.0])
        tangent = _door_tangent(env, opening=True, contact_offset_local_m=local_contact)
        contact = _site(env, "microwave_door_handle_site") + rotation @ local_contact
        radial = contact - _door_hinge(env)
        radial[2] = 0.0
        assert np.dot(tangent, radial) == pytest.approx(0.0, abs=1e-8)
        outward = _door_tangent(
            env,
            opening=True,
            contact_offset_local_m=local_contact,
            direction_offset_rad=np.deg2rad(5.0),
        )
        assert np.dot(outward, radial / np.linalg.norm(radial)) > 0.0
    finally:
        env.close()


def test_robustness_open_screen_uses_only_declared_candidates() -> None:
    observed = {
        sample_episode_config("open_door", seed, "robustness").door_hook_x_offset_m
        for seed in range(200)
    }
    assert observed <= set(DOOR_HOOK_X_SCREEN_M)
    assert 0.0 in observed


def test_collection_hook_offsets_stay_inside_frozen_intervals() -> None:
    configs = [
        sample_episode_config(task_id, seed, "collection")
        for task_id in ("open_door", "pull_drawer")
        for seed in range(200)
    ]

    assert all(
        DOOR_HOOK_X_FROZEN_SCREEN_M[0]
        <= config.door_hook_x_offset_m
        <= DOOR_HOOK_X_FROZEN_SCREEN_M[-1]
        for config in configs
    )
    assert all(
        DRAWER_HOOK_X_COLLECTION_RANGE_M[0]
        <= config.drawer_hook_x_offset_m
        <= DRAWER_HOOK_X_COLLECTION_RANGE_M[1]
        for config in configs
    )


def test_tiramisu_pose_reset_and_24_local_candidates_follow_yaw() -> None:
    config = sample_episode_config("place_tiramisu_in_drawer", 7, "collection")
    env = make_env(episode_config=config)
    try:
        assert config.tiramisu is not None
        body = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "tiramisu")
        assert env.data.xpos[body] == pytest.approx(config.tiramisu.initial_center_m)
        if config.tiramisu.requested_side == "right":
            rotation = np.asarray(env.data.xmat[body]).reshape(3, 3)
            projected_half_x = sum(
                abs(rotation[0, axis]) * TIRAMISU_HALF_SIZE_M[axis] for axis in (0, 1)
            )
            assert env.data.xpos[body][0] + projected_half_x <= 0.160 + 1e-9
            projected_half_y = sum(
                abs(rotation[1, axis]) * TIRAMISU_HALF_SIZE_M[axis] for axis in (0, 1)
            )
            drawer_front_y = (
                MICROWAVE_ROOT_POSITION_M[1]
                + DRAWER_HANDLE_LOCAL_Y_M
                - config.initial_pose.drawer_extension_m
            )
            assert (
                env.data.xpos[body][1]
                + projected_half_y
                + microwave_config.TIRAMISU_RIGHT_DRAWER_CLEARANCE_M
                <= drawer_front_y + 1e-9
            )
        candidates = generate_tiramisu_candidates(env)
        assert len(candidates) == 24
        assert len({candidate.candidate_id for candidate in candidates}) == 24
        assert {round(candidate.local_point_m[2], 3) for candidate in candidates} == {
            0.0,
            0.004,
        }
        tangential = {
            round(
                candidate.local_point_m[
                    1 if abs(candidate.local_pinch_axis[0]) > 0.5 else 0
                ],
                3,
            )
            for candidate in candidates
        }
        assert tangential == {-0.006, 0.0, 0.006}
        for candidate in candidates:
            assert candidate.required_opening_m == pytest.approx(
                2.0
                * TIRAMISU_HALF_SIZE_M[
                    0 if abs(candidate.local_pinch_axis[0]) > 0.5 else 1
                ]
            )
            assert np.linalg.norm(candidate.world_pinch_axis) == pytest.approx(1.0)
            assert candidate.world_pinch_axis[2] == pytest.approx(0.0)
    finally:
        env.close()


def test_task_environment_only_includes_tiramisu_when_requested() -> None:
    plain = sample_episode_config("open_door", 0, "baseline")
    with_tiramisu = sample_episode_config("place_tiramisu_in_drawer", 0, "baseline")
    assert with_tiramisu.tiramisu is not None

    plain_env = make_env(episode_config=plain)
    configured_env = make_env(episode_config=with_tiramisu)
    explicit_env = make_env(tiramisu_pose=with_tiramisu.tiramisu)
    try:
        assert (
            mujoco.mj_name2id(plain_env.model, mujoco.mjtObj.mjOBJ_BODY, "tiramisu")
            == -1
        )
        for env in (configured_env, explicit_env):
            assert (
                mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "tiramisu") >= 0
            )
    finally:
        plain_env.close()
        configured_env.close()
        explicit_env.close()

    with pytest.raises(
        ValueError, match="tiramisu_pose and episode_config.tiramisu disagree"
    ):
        make_env(
            episode_config=plain,
            tiramisu_pose=with_tiramisu.tiramisu,
        )


def test_tiramisu_release_sampling_keeps_five_millimeter_margin() -> None:
    for seed in range(100):
        config = sample_episode_config("place_tiramisu_in_drawer", seed, "collection")
        assert config.tiramisu is not None
        pose = config.tiramisu
        c = abs(math.cos(pose.initial_yaw_rad))
        s = abs(math.sin(pose.initial_yaw_rad))
        half_x = c * TIRAMISU_HALF_SIZE_M[0] + s * TIRAMISU_HALF_SIZE_M[1]
        half_y = s * TIRAMISU_HALF_SIZE_M[0] + c * TIRAMISU_HALF_SIZE_M[1]
        center = np.asarray(MICROWAVE_ROOT_POSITION_M[:2]) + np.array(
            [
                DRAWER_OPENING_CENTER_LOCAL_M[0],
                DRAWER_OPENING_CENTER_LOCAL_M[1]
                - config.initial_pose.drawer_extension_m,
            ]
        )
        delta = np.abs(np.asarray(pose.release_center_xy_m) - center)
        assert delta[0] >= 0.006
        assert delta[0] + half_x + 0.005 <= DRAWER_OPENING_HALF_XY_M[0] + 1e-9
        assert delta[1] + half_y + 0.005 <= DRAWER_OPENING_HALF_XY_M[1] + 1e-9


def test_copied_state_checker_rejects_object_overlapping_robot() -> None:
    config = sample_episode_config("place_tiramisu_in_drawer", 0, "baseline")
    env = make_env(episode_config=config)
    try:
        assert config.tiramisu is not None
        arm = Arm(env.model, env.data, None)
        checker = _CopiedStateCollisionChecker(
            env, arm, config.tiramisu.initial_yaw_rad
        )
        fixed_jaw = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_box4"
        )
        overlap_center = np.asarray(env.data.geom_xpos[fixed_jaw], dtype=float)
        collisions = checker.collisions(
            arm.qpos(),
            overlap_center,
            allow_pad_object=False,
            held_object=True,
        )
        assert collisions
    finally:
        env.close()
