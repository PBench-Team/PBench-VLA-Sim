"""仿真与真机的 wrist_roll 必须是同一个零位和同一根转轴。

这组测试把"为什么 ``DEFAULT_WRIST_ROLL_OFFSET_DEG`` 是 0"钉死成可执行的事实。
上游 ``so101_nexus_core`` 的默认值是 -90（docstring 只说"沿用之前的 helper"，
没有物理依据）；沿用它会让同一个 leader 姿态在仿真里比真机从动臂多转 90°，
采出来的数据腕部角度系统性错位。

真机 URDF 来自 collect-studio 参考项目；找不到时跳过，不阻塞常规测试。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim_collect_studio.leader import DEFAULT_WRIST_ROLL_OFFSET_DEG
from sim_collect_studio.registry import open_world
from tasks.common.arm import Arm

REAL_URDF = Path(
    "/Users/pengkun/code/SO101/collect-studio/assets/so101_new_calib.urdf"
)
FK_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
TARGET_LINK = "gripper_frame_link"

requires_real_urdf = pytest.mark.skipif(
    not REAL_URDF.is_file(), reason=f"缺少真机 URDF：{REAL_URDF}"
)


def _rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _transform(xyz, rpy) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = _rpy_to_matrix(*rpy)
    matrix[:3, 3] = xyz
    return matrix


def _axis_rotation(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s, t = np.cos(angle), np.sin(angle), 1.0 - np.cos(angle)
    matrix = np.eye(4)
    matrix[:3, :3] = np.array(
        [
            [x * x * t + c, x * y * t - z * s, x * z * t + y * s],
            [y * x * t + z * s, y * y * t + c, y * z * t - x * s],
            [z * x * t - y * s, z * y * t + x * s, z * z * t + c],
        ]
    )
    return matrix


def _urdf_joints() -> dict[str, dict]:
    root = ET.parse(REAL_URDF).getroot()
    joints = {}
    for joint in root.findall("joint"):
        origin, axis = joint.find("origin"), joint.find("axis")
        joints[joint.find("child").get("link")] = {
            "name": joint.get("name"),
            "type": joint.get("type"),
            "parent": joint.find("parent").get("link"),
            "xyz": [
                float(v)
                for v in (origin.get("xyz") if origin is not None else "0 0 0").split()
            ],
            "rpy": [
                float(v)
                for v in (origin.get("rpy") if origin is not None else "0 0 0").split()
            ],
            "axis": [
                float(v)
                for v in (axis.get("xyz") if axis is not None else "0 0 1").split()
            ],
        }
    return joints


def _urdf_chain() -> list[dict]:
    joints = _urdf_joints()
    chain, link = [], TARGET_LINK
    while link in joints:
        chain.append(joints[link])
        link = joints[link]["parent"]
    chain.reverse()
    return chain


def _urdf_tcp(joint_angles_rad: np.ndarray) -> np.ndarray:
    """真机 URDF 的 base → gripper_frame_link，纯弧度，不经标定。"""
    matrix = np.eye(4)
    for joint in _urdf_chain():
        matrix = matrix @ _transform(joint["xyz"], joint["rpy"])
        if joint["type"] == "revolute" and joint["name"] in FK_JOINTS:
            angle = joint_angles_rad[FK_JOINTS.index(joint["name"])]
            matrix = matrix @ _axis_rotation(joint["axis"], angle)
    return matrix


def _rotation_gap_deg(first: np.ndarray, second: np.ndarray) -> float:
    delta = first.T @ second
    return float(np.degrees(np.arccos(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))))


def test_studio_applies_no_wrist_roll_offset_by_default():
    """默认值必须是 0；改成非 0 就等于宣称仿真与真机腕部零位不同。"""
    assert DEFAULT_WRIST_ROLL_OFFSET_DEG == 0.0


@requires_real_urdf
def test_wrist_roll_frame_matches_the_real_urdf():
    """MuJoCo 的 gripper body 系与真机 URDF 的 wrist_roll 关节系必须是同一个。"""
    urdf_wrist = next(
        joint for joint in _urdf_chain() if joint["name"] == "wrist_roll"
    )
    world = open_world("microwave")
    try:
        model = world.model
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        assert body >= 0

        np.testing.assert_allclose(
            model.body_pos[body], urdf_wrist["xyz"], atol=1e-9
        )

        sim_rotation = np.zeros(9)
        mujoco.mju_quat2Mat(sim_rotation, model.body_quat[body])
        gap = _rotation_gap_deg(
            sim_rotation.reshape(3, 3), _rpy_to_matrix(*urdf_wrist["rpy"])
        )
        assert gap < 0.01, f"wrist_roll 坐标系相差 {gap:.4f} 度"

        # 两边都绕各自系的局部 z 轴转。
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wrist_roll")
        np.testing.assert_allclose(model.jnt_axis[joint], [0, 0, 1], atol=1e-12)
        np.testing.assert_allclose(urdf_wrist["axis"], [0, 0, 1], atol=1e-12)
    finally:
        world.close()


@requires_real_urdf
@pytest.mark.parametrize("wrist_roll_deg", [0.0, 90.0, -90.0, 37.5])
def test_same_radians_give_the_same_tcp_orientation(wrist_roll_deg):
    """同一组弧度关节角，在仿真和真机 URDF 里必须是同一个物理姿态。

    姿态（而不是位置）是判据：MuJoCo 的 ``gripperframe`` site 与 URDF 的
    ``gripper_frame_link`` 是两个不同的 TCP 定义，相差一个**与关节角无关**的
    固定平移，这不影响腕部角度是否对齐的结论。
    """
    angles = np.array([0.15, -0.62, 0.48, 0.31, np.radians(wrist_roll_deg)])
    world = open_world("microwave")
    try:
        model, data = world.model, world.data
        arm = Arm(model, data)
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        data.qpos[arm.qadr] = np.append(angles, 0.0)
        mujoco.mj_forward(model, data)

        base_rotation = data.xmat[base].reshape(3, 3)
        sim_rotation = base_rotation.T @ data.site_xmat[arm.tcp].reshape(3, 3)
        gap = _rotation_gap_deg(sim_rotation, _urdf_tcp(angles)[:3, :3])
        assert gap < 0.01, (
            f"wrist_roll={wrist_roll_deg}° 时仿真与真机 TCP 姿态相差 {gap:.4f} 度"
        )
    finally:
        world.close()


@requires_real_urdf
def test_a_90_degree_offset_would_be_detectable():
    """反证：真加上 90° 偏置，姿态差会跳到 90°，说明上面的判据不是恒真。"""
    angles = np.array([0.15, -0.62, 0.48, 0.31, 0.0])
    world = open_world("microwave")
    try:
        model, data = world.model, world.data
        arm = Arm(model, data)
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        shifted = angles.copy()
        shifted[4] += np.radians(-90.0)
        data.qpos[arm.qadr] = np.append(shifted, 0.0)
        mujoco.mj_forward(model, data)

        base_rotation = data.xmat[base].reshape(3, 3)
        sim_rotation = base_rotation.T @ data.site_xmat[arm.tcp].reshape(3, 3)
        gap = _rotation_gap_deg(sim_rotation, _urdf_tcp(angles)[:3, :3])
        assert 89.0 < gap < 91.0, f"预期 90° 错位，实测 {gap:.4f} 度"
    finally:
        world.close()
