import mujoco
import numpy as np

from tasks.assets.desk.model import ROBOT_XML as DESK_ROBOT_XML
from tasks.assets.fridge.model import ROBOT_XML as FRIDGE_ROBOT_XML
from tasks.assets.stove.model import ROBOT_XML as STOVE_ROBOT_XML
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD, ROBOT_JOINT_NAMES
from tasks.desk_place_all.scene import make_env
from tasks.desk_place_all_v2.scene import (
    ARM_JOINTS,
    INITIAL_QPOS_RAD,
    make_env as make_v2_env,
)


def test_only_desk_uses_menagerie_robot_model() -> None:
    assert DESK_ROBOT_XML.name == "so101.xml"
    assert DESK_ROBOT_XML.parent.name == "SO101_menagerie"
    assert FRIDGE_ROBOT_XML.name == "so101_new_calib.xml"
    assert STOVE_ROBOT_XML.name == "so101_new_calib.xml"


def test_desk_compiles_resets_and_preserves_menagerie_wrist_camera() -> None:
    env = make_env()
    try:
        env.data.qpos[:6] = 0.0
        env.data.ctrl[:6] = 0.0
        env.reset()
        qpos_addresses = []
        for name, value in zip(
            ROBOT_JOINT_NAMES,
            ROBOT_INITIAL_QPOS_RAD,
            strict=True,
        ):
            joint = mujoco.mj_name2id(
                env.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )
            actuator = mujoco.mj_name2id(
                env.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                name,
            )
            qpos_address = env.model.jnt_qposadr[joint]
            qpos_addresses.append(qpos_address)
            assert env.model.qpos0[qpos_address] == 0.0
            assert env.data.qpos[qpos_address] == value
            assert env.data.ctrl[actuator] == value

        env.data.qpos[qpos_addresses] = 0.0
        mujoco.mj_resetData(env.model, env.data)
        env.reset()
        np.testing.assert_allclose(
            env.data.qpos[qpos_addresses],
            ROBOT_INITIAL_QPOS_RAD,
        )
        camera = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
        )
        np.testing.assert_allclose(
            env.model.cam_pos[camera],
            [0.0, 0.055, -0.045],
        )
        assert env.model.cam_fovy[camera] == 48.5
    finally:
        env.close()


def test_v2_initial_pose_is_valid_and_has_no_penetration() -> None:
    env = make_v2_env()
    try:
        for name, value in zip(ARM_JOINTS, INITIAL_QPOS_RAD, strict=True):
            joint = mujoco.mj_name2id(
                env.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )
            low, high = env.model.jnt_range[joint]
            assert low <= value <= high
            assert env.model.qpos0[env.model.jnt_qposadr[joint]] == 0.0
        for contact in env.data.contact:
            assert contact.dist >= 0.0
    finally:
        env.close()
