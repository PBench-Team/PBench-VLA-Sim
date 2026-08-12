from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from tasks.assets.toaster.model import (
    BUTTON_TRAVEL_M,
    ROCKER_RANGE_RAD,
    SLIDER_RANGE_M,
)
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD, ROBOT_JOINT_NAMES
from tasks.toaster.environment import make_env

ASSET_DIR = Path("tasks/assets/toaster")


def _joint_qpos(env, name: str) -> float:
    joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
    assert joint >= 0
    return float(env.data.qpos[env.model.jnt_qposadr[joint]])


def _geom_min_world_y(env, name: str) -> float:
    geom = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert geom >= 0
    return float(env.data.geom_xpos[geom, 1] - env.model.geom_size[geom, 1])


def test_toaster_asset_manifest_matches_imported_meshes() -> None:
    manifest = json.loads((ASSET_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["units"] == "meter"
    assert manifest["stl_format"] == "binary"
    assert len(manifest["files"]) == 15
    for entry in manifest["files"]:
        path = ASSET_DIR / "raw" / entry["file"]
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]


def test_toaster_scene_compiles_with_operable_mechanisms() -> None:
    env = make_env()
    try:
        assert env.model.neq == 2
        assert np.isclose(_joint_qpos(env, "toaster_slider_joint"), 0.0)
        assert np.isclose(_joint_qpos(env, "toaster_left_button_joint"), 0.0)
        assert np.isclose(_joint_qpos(env, "toaster_right_button_joint"), 0.0)
        assert np.isclose(_joint_qpos(env, "toaster_interlock_rocker_joint"), 0.0)
        # The black button starts pressed and flush with the y=-67.5 mm front
        # plane; the released white button protrudes 8 mm farther outward.
        assert np.isclose(
            _geom_min_world_y(env, "toaster_right_button_collision"),
            env.scene.toaster_center_xy_m[1] - 0.0675,
        )
        assert np.isclose(
            _geom_min_world_y(env, "toaster_left_button_collision"),
            env.scene.toaster_center_xy_m[1] - 0.0755,
        )
        white = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, "toaster_left_button_collision"
        )
        black = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, "toaster_right_button_collision"
        )
        assert np.isclose(
            env.data.geom_xpos[white, 0], env.scene.toaster_center_xy_m[0] + 0.036
        )
        assert np.isclose(
            env.data.geom_xpos[black, 0], env.scene.toaster_center_xy_m[0] - 0.036
        )

        slider = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "toaster_slider_joint"
        )
        rocker = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "toaster_interlock_rocker_joint",
        )
        assert np.allclose(env.model.jnt_range[slider], SLIDER_RANGE_M)
        assert np.allclose(env.model.jnt_range[rocker], ROCKER_RANGE_RAD)

        actual_robot_qpos = []
        for name in ROBOT_JOINT_NAMES:
            joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            actual_robot_qpos.append(env.data.qpos[env.model.jnt_qposadr[joint]])
        assert np.allclose(actual_robot_qpos, ROBOT_INITIAL_QPOS_RAD)
    finally:
        env.close()


def test_interlock_end_states_keep_buttons_opposed() -> None:
    env = make_env()
    try:
        initial_positions = {
            name: env.data.xpos[
                mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, name)
            ].copy()
            for name in ("toaster_left_button", "toaster_right_button")
        }
        values = {
            "toaster_interlock_rocker_joint": ROCKER_RANGE_RAD[1],
            "toaster_left_button_joint": BUTTON_TRAVEL_M,
            "toaster_right_button_joint": BUTTON_TRAVEL_M,
        }
        for name, value in values.items():
            joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            env.data.qpos[env.model.jnt_qposadr[joint]] = value
        mujoco.mj_forward(env.model, env.data)

        assert np.isclose(
            _joint_qpos(env, "toaster_left_button_joint"), BUTTON_TRAVEL_M
        )
        assert np.isclose(
            _joint_qpos(env, "toaster_right_button_joint"), BUTTON_TRAVEL_M
        )
        left = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, "toaster_left_button"
        )
        right = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, "toaster_right_button"
        )
        assert env.data.xpos[left, 1] > initial_positions["toaster_left_button"][1]
        assert env.data.xpos[right, 1] < initial_positions["toaster_right_button"][1]
        assert np.max(np.abs(env.data.efc_pos[: env.model.neq])) < 1e-9
    finally:
        env.close()


def test_pressing_either_button_drives_the_rocker_and_opposite_button() -> None:
    env = make_env()
    try:
        front_plane_y = env.scene.toaster_center_xy_m[1] - 0.0675
        released_face_y = front_plane_y - BUTTON_TRAVEL_M
        assert np.isclose(
            _geom_min_world_y(env, "toaster_left_button_collision"),
            released_face_y,
        )
        assert np.isclose(
            _geom_min_world_y(env, "toaster_right_button_collision"),
            front_plane_y,
        )
        left = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "toaster_left_button_joint"
        )
        env.data.qfrc_applied[env.model.jnt_dofadr[left]] = 0.1
        for _ in range(500):
            mujoco.mj_step(env.model, env.data)

        assert _joint_qpos(env, "toaster_left_button_joint") > 0.0075
        assert _joint_qpos(env, "toaster_right_button_joint") > 0.0075
        assert _joint_qpos(env, "toaster_interlock_rocker_joint") > 0.15
        assert np.isclose(
            _geom_min_world_y(env, "toaster_left_button_collision"),
            front_plane_y,
            atol=5e-4,
        )
        assert np.isclose(
            _geom_min_world_y(env, "toaster_right_button_collision"),
            released_face_y,
            atol=5e-4,
        )
        assert np.max(np.abs(env.data.efc_pos[: env.model.neq])) < 3e-5

        right = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "toaster_right_button_joint"
        )
        env.data.qfrc_applied[:] = 0.0
        env.data.qfrc_applied[env.model.jnt_dofadr[right]] = -0.1
        for _ in range(500):
            mujoco.mj_step(env.model, env.data)

        assert abs(_joint_qpos(env, "toaster_left_button_joint")) < 1e-5
        assert abs(_joint_qpos(env, "toaster_right_button_joint")) < 1e-5
        assert _joint_qpos(env, "toaster_interlock_rocker_joint") < 0.001
        assert np.isclose(
            _geom_min_world_y(env, "toaster_left_button_collision"),
            released_face_y,
            atol=5e-5,
        )
        assert np.isclose(
            _geom_min_world_y(env, "toaster_right_button_collision"),
            front_plane_y,
            atol=5e-5,
        )
    finally:
        env.close()


def test_toaster_initial_assembly_remains_finite_while_settling() -> None:
    env = make_env()
    try:
        initial_bread_qpos = {
            name: env.data.qpos[
                env.model.jnt_qposadr[
                    mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                ] : env.model.jnt_qposadr[
                    mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                ]
                + 7
            ].copy()
            for name in ("toaster_bread_left_free", "toaster_bread_right_free")
        }
        for _ in range(250):
            mujoco.mj_step(env.model, env.data)
        assert np.all(np.isfinite(env.data.qpos))
        assert np.all(np.isfinite(env.data.qvel))
        assert SLIDER_RANGE_M[0] - 1e-6 <= _joint_qpos(
            env, "toaster_slider_joint"
        ) <= SLIDER_RANGE_M[1] + 1e-6
        for name, initial in initial_bread_qpos.items():
            joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            qpos = env.data.qpos[
                env.model.jnt_qposadr[joint] : env.model.jnt_qposadr[joint] + 7
            ]
            assert np.allclose(qpos, initial, atol=5e-5)
    finally:
        env.close()


def test_slider_can_be_pushed_through_its_full_vertical_travel() -> None:
    env = make_env()
    try:
        handle = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "toaster_slider_handle_collision",
        )
        assert np.allclose(
            [
                env.model.geom_pos[handle, 0] - env.model.geom_size[handle, 0],
                env.model.geom_pos[handle, 0] + env.model.geom_size[handle, 0],
            ],
            [-0.123, -0.087],
        )
        joint = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "toaster_slider_joint"
        )
        qpos_address = env.model.jnt_qposadr[joint]
        dof_address = env.model.jnt_dofadr[joint]

        env.data.qfrc_applied[dof_address] = -2.0
        for _ in range(500):
            mujoco.mj_step(env.model, env.data)
        assert np.isclose(env.data.qpos[qpos_address], SLIDER_RANGE_M[0], atol=5e-5)

        env.data.qfrc_applied[dof_address] = 0.0
        held_down = float(env.data.qpos[qpos_address])
        for _ in range(250):
            mujoco.mj_step(env.model, env.data)
        assert np.isclose(env.data.qpos[qpos_address], held_down, atol=1e-4)

        env.data.qfrc_applied[dof_address] = 2.0
        for _ in range(500):
            mujoco.mj_step(env.model, env.data)
        assert np.isclose(env.data.qpos[qpos_address], SLIDER_RANGE_M[1], atol=5e-5)
    finally:
        env.close()


def test_bread_is_a_dynamic_graspable_body_and_toaster_stays_fixed() -> None:
    env = make_env()
    try:
        toaster = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, "toaster"
        )
        toaster_position = env.data.xpos[toaster].copy()
        assert env.model.body_jntnum[toaster] == 0
        assert env.model.body_mocapid[toaster] == -1

        bread_joint = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "toaster_bread_left_free"
        )
        assert env.model.jnt_type[bread_joint] == mujoco.mjtJoint.mjJNT_FREE
        bread_body = env.model.jnt_bodyid[bread_joint]
        assert env.model.body_mass[bread_body] > 0.0
        bread_geom = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, "toaster_bread_left_collision"
        )
        assert env.model.geom_contype[bread_geom] != 0
        assert env.model.geom_conaffinity[bread_geom] != 0

        qpos_address = env.model.jnt_qposadr[bread_joint]
        dof_address = env.model.jnt_dofadr[bread_joint]
        start = env.data.qpos[qpos_address : qpos_address + 3].copy()
        env.data.qfrc_applied[dof_address + 2] = 0.5
        for _ in range(100):
            mujoco.mj_step(env.model, env.data)
        lifted = env.data.qpos[qpos_address : qpos_address + 3].copy()

        assert lifted[2] > start[2] + 0.010
        assert np.allclose(env.data.xpos[toaster], toaster_position, atol=1e-12)
    finally:
        env.close()
