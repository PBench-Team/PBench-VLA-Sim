"""所有正式任务共用的桌面、坐标系和三相机配置。"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

TABLE_WIDTH_M = 0.450
TABLE_DEPTH_M = 0.450
TABLE_THICKNESS_M = 0.015
TABLE_CENTER_M = np.array([0.0, TABLE_DEPTH_M / 2.0, -TABLE_THICKNESS_M / 2.0])
GROUND_Z_M = -0.500
TABLE_RGBA = "0.75 0.35 0.22 1"

ROBOT_TABLE_OVERLAP_M = 0.010
ROBOT_BASE_FRONT_M = 0.08346093
# desk_place_all_v2 的 S1 实测结论：基座整体沿 +y 前移 30 mm，改善桌面前排可达性。
ROBOT_FORWARD_OFFSET_M = 0.030
ROBOT_BASE_Y_M = ROBOT_TABLE_OVERLAP_M - ROBOT_BASE_FRONT_M + ROBOT_FORWARD_OFFSET_M
ROBOT_SUPPORT_WIDTH_M = 0.800
ROBOT_SUPPORT_DEPTH_M = 0.120
ROBOT_SUPPORT_CENTER_M = np.array([
    0.0,
    -ROBOT_SUPPORT_DEPTH_M / 2.0,
    -TABLE_THICKNESS_M / 2.0,
])
ROBOT_SUPPORT_RGBA = "0.45 0.45 0.45 1"

# 服务器 EGL 渲染时，方向光 shadow map 会在无限地面的远处/掠射角区域产生
# shadow acne 噪点（Mac 渲染无此问题）。地面只保留碰撞、不参与渲染（alpha=0），
# 背景色改由 flat skybox 提供，保证两台机器渲染一致。
GROUND_RGBA = "0.42 0.46 0.5 0"
SKYBOX_TEXTURE_XML = (
    '<texture type="skybox" builtin="flat" rgb1="0.66 0.71 0.78" '
    'rgb2="0.66 0.71 0.78" width="32" height="32"/>'
)

# MuJoCo friction 的第一项是无量纲滑动摩擦；后两项是带长度单位的扭转与滚动摩擦，
# 不能统一写成同一个数值。这里只统一滑动摩擦，扭转与滚动保持各资产自己的取值。
SLIDING_FRICTION = 0.6

# Preserve the legacy global solver setting used to collect the training data.
# Individual task assets may narrow a known problematic contact pair.
NOSLIP_ITERATIONS = 5
# Bump when robot dynamics, contact geometry, or solver parameters change;
# PBench includes this version in its immutable configuration and trial hashes.
CONTACT_PHYSICS_VERSION = "so101-contact-v8-series-compliance"

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# 4x MSAA，与 MuJoCo 默认一致。关掉后物体边缘锯齿明显；采集与评测走同一条渲染
# 路径，不引入偏差。代价是多重采样解析在不同进程、不同卡上有 ±1 LSB 的像素差
# （一帧约 40 个像素，全在几何边缘），输入差异可能在闭环中放大，增加评估波动，
# 闭环评测不再逐位可复现。
RENDER_OFFSAMPLES = 4

WRIST_CAMERA_NAME = "wrist_cam"

WRIST_FOVY_DEG = 90.0
WRIST_PITCH_DEG = -20.0
WRIST_POSITION_M = np.array([0.0, 0.060, -0.025])
# 20 mm 会拍到支架前唇；22 mm 只裁掉该螺孔，支架仍在场景里正常投影。
WRIST_NEAR_CLIP_M = 0.022

# 第三视角为左后上方 / 右后上方各一个，对齐真机装法：相机俯视 43.5 度，光轴相对
# 正后方（+y）向桌面中线偏转 26 度，距各自注视点 0.65 m。左右严格镜像（x 取反），
# 左相机在 x<0、光轴朝 +x 偏。位置由这组角度推导，避免坐标与装法两处各写一份。
THIRD_PERSON_SIDES = ("left", "right")
THIRD_PERSON_CAMERA_NAMES = {"left": "overhead_left_cam", "right": "overhead_right_cam"}
THIRD_PERSON_OBSERVATION_NAMES = {
    "left": "overhead_left_camera",
    "right": "overhead_right_camera",
}
THIRD_PERSON_FOVY_DEG = 52.5
THIRD_PERSON_PITCH_DEG = 43.5
THIRD_PERSON_YAW_DEG = 26.0
THIRD_PERSON_DISTANCE_M = 0.650
THIRD_PERSON_LOOKAT_M = {
    "left": np.array([-0.035, 0.200, 0.0]),
    "right": np.array([0.035, 0.200, 0.0]),
}

ROBOT_YAW_DEG = 90.0
ROBOT_JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
# 收缩初态，单位为 rad。取真机四个数据集第 0 帧 observation.pos_state 经 real_joints
# 换算后的中位数（pan 3.4°、lift −105.2°、elbow 90.25° 顶住肘部卡位、夹爪 −6.7°）。
# 例外：wrist 真机为 73.6°，仿真腕部/夹爪碰撞盒在约 70.6° 就压到肩部，所以取 70°；
# wrist_roll 各条散布大，取 0。证据：artifacts/tasks/desk01_v2/202611032037_home_elbow_limit/。
ROBOT_INITIAL_QPOS_RAD = np.radians([3.4, -105.2, 90.25, 70.0, 0.0, -6.7])


def third_person_axis(
    side: str,
    pitch_deg: float = THIRD_PERSON_PITCH_DEG,
    yaw_deg: float = THIRD_PERSON_YAW_DEG,
) -> np.ndarray:
    """第三视角相机的光轴单位向量：俯角 ``pitch_deg``，向桌面中线偏转 ``yaw_deg``。

    ``side`` 为 ``"left"``（x<0，光轴朝 +x 偏）或 ``"right"``（x>0，朝 -x 偏）。
    默认角度即真机装法，调参工具会传入其它角度试摆位。
    """
    if side not in THIRD_PERSON_SIDES:
        raise ValueError(f"第三视角只有 {THIRD_PERSON_SIDES}, 收到 {side!r}")
    pitch = np.radians(pitch_deg)
    yaw = np.radians(yaw_deg) * (1.0 if side == "left" else -1.0)
    horizontal = np.cos(pitch)
    return np.array([horizontal * np.sin(yaw), horizontal * np.cos(yaw), -np.sin(pitch)])


THIRD_PERSON_POSITION_M = {
    side: THIRD_PERSON_LOOKAT_M[side] - THIRD_PERSON_DISTANCE_M * third_person_axis(side)
    for side in THIRD_PERSON_SIDES
}


def horizontal_fov_deg(vertical_fov_deg: float, width: int, height: int) -> float:
    """由垂直视角和原生画幅计算水平视角。"""
    vertical = np.radians(vertical_fov_deg)
    return float(np.degrees(2.0 * np.arctan(width / height * np.tan(vertical / 2.0))))


THIRD_PERSON_FOVX_DEG = horizontal_fov_deg(
    THIRD_PERSON_FOVY_DEG, CAMERA_WIDTH, CAMERA_HEIGHT
)


def camera_xyaxes(position: np.ndarray, lookat: np.ndarray) -> str:
    """由相机位置与注视点算出 MJCF ``xyaxes``（右向量 + 上向量）。"""
    forward = np.asarray(lookat, dtype=float) - np.asarray(position, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    values = np.concatenate((right, up))
    return " ".join(f"{value:.9f}" for value in values)


def _third_person_camera_xml(side: str) -> str:
    position = THIRD_PERSON_POSITION_M[side]
    xyaxes = camera_xyaxes(position, THIRD_PERSON_LOOKAT_M[side])
    pos = " ".join(f"{value:.9f}" for value in position)
    return (
        f'    <camera name="{THIRD_PERSON_CAMERA_NAMES[side]}"\n'
        f'            pos="{pos}"\n'
        f'            xyaxes="{xyaxes}" fovy="{THIRD_PERSON_FOVY_DEG}"/>'
    )


def rig_worldbody_xml() -> str:
    """返回所有任务共用的实验台：灯光、地面、机器人底座支撑和两个第三视角相机。

    **不含桌面**。需要桌面的任务自行拼接 :func:`table_geom_xml`，这样 fridge、stove
    这类不在桌面上做的任务不会被迫带上一张 450 mm 的桌子。
    """
    support = ROBOT_SUPPORT_CENTER_M
    support_half = (
        ROBOT_SUPPORT_WIDTH_M / 2.0,
        ROBOT_SUPPORT_DEPTH_M / 2.0,
        TABLE_THICKNESS_M / 2.0,
    )
    cameras = "\n".join(
        _third_person_camera_xml(side) for side in THIRD_PERSON_SIDES
    )
    return f"""
    <light pos="0 -0.6 1.4" dir="0 0.45 -0.89" directional="true"
           diffuse="0.65 0.65 0.65"/>
    <light pos="-0.5 0.5 1.2" dir="0.35 -0.35 -0.87" directional="true"
           diffuse="0.35 0.35 0.35"/>
    <geom name="ground" type="plane" pos="0 0 {GROUND_Z_M}" size="0 0 0.01"
          rgba="{GROUND_RGBA}" contype="1" conaffinity="1" condim="3"
          friction="2 0.005 0.0001" solref="0.005 1"
          solimp="0.99 0.999 0.001"/>
    <geom name="robot_support" type="box"
          size="{support_half[0]} {support_half[1]} {support_half[2]}"
          pos="{support[0]} {support[1]} {support[2]}"
          rgba="{ROBOT_SUPPORT_RGBA}" contype="1" conaffinity="1" condim="3"
          friction="2 0.005 0.0001" solref="0.005 1"
          solimp="0.99 0.999 0.001"/>
{cameras}
"""


def table_geom_xml() -> str:
    """返回 450×450 mm 桌面 geom（名为 ``table``，台面上表面在 z=0）。"""
    table = TABLE_CENTER_M
    return f"""
    <geom name="table" type="box"
          size="{TABLE_WIDTH_M / 2.0} {TABLE_DEPTH_M / 2.0} {TABLE_THICKNESS_M / 2.0}"
          pos="{table[0]} {table[1]} {table[2]}" rgba="{TABLE_RGBA}"
          contype="1" conaffinity="1" condim="3" friction="2 0.005 0.0001"
          solref="0.005 1" solimp="0.99 0.999 0.001"/>
"""


def reset_task_data(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """恢复原有初态，并同步位置执行器目标。"""
    mujoco.mj_resetData(model, data)
    for name, value in zip(
        ROBOT_JOINT_NAMES,
        ROBOT_INITIAL_QPOS_RAD,
        strict=True,
    ):
        joint = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )
        if joint < 0:
            raise ValueError(f"模型缺少机械臂关节 {name!r}")
        actuator = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            name,
        )
        if actuator < 0:
            raise ValueError(f"模型缺少机械臂执行器 {name!r}")
        data.qpos[model.jnt_qposadr[joint]] = value
        data.ctrl[actuator] = value
    mujoco.mj_forward(model, data)


def apply_common_model_config(model: mujoco.MjModel) -> None:
    """在编译后统一 SO101 朝向、滑动摩擦和腕部相机内外参。"""
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    yaw = np.radians(ROBOT_YAW_DEG) / 2.0
    model.body_pos[base] = [0.0, ROBOT_BASE_Y_M, 0.0]
    model.body_quat[base] = [np.cos(yaw), 0.0, 0.0, np.sin(yaw)]
    model.geom_friction[:, 0] = SLIDING_FRICTION

    camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, WRIST_CAMERA_NAME)
    if camera < 0:
        raise ValueError(f"模型缺少腕部相机 {WRIST_CAMERA_NAME!r}")
    # 固定相机（cam_mode=0）只读 cam_pos / cam_quat；cam_pos0 和 cam_mat0 是 track
    # 模式才用的派生量，写了不会影响渲染。保持真实安装的正向画面，不做旋转、镜像或后处理。
    model.cam_pos[camera] = WRIST_POSITION_M
    pitch = np.radians(WRIST_PITCH_DEG)
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, np.array([pitch, 0.0, 0.0]), "XYZ")
    model.cam_quat[camera] = quat
    model.cam_fovy[camera] = WRIST_FOVY_DEG


def set_scene_near_clip(scene: mujoco.MjvScene, near_clip_m: float) -> None:
    """推进近裁剪面，同时保持当前投影视场不变。"""

    near_clip_m = float(near_clip_m)
    if not np.isfinite(near_clip_m) or near_clip_m <= 0.0:
        raise ValueError("near_clip_m must be finite and positive")
    for camera in scene.camera:
        scale = near_clip_m / float(camera.frustum_near)
        camera.frustum_top *= scale
        camera.frustum_bottom *= scale
        camera.frustum_width *= scale
        camera.frustum_center *= scale
        camera.frustum_near = near_clip_m


def make_renderer(
    model: mujoco.MjModel,
    *,
    height: int = CAMERA_HEIGHT,
    width: int = CAMERA_WIDTH,
) -> mujoco.Renderer:
    """构造离屏渲染器，统一套用 RENDER_OFFSAMPLES。

    offsamples 只在渲染器分配帧缓冲时读取一次，必须先写模型再建渲染器，
    所以本仓所有 mujoco.Renderer 都从这里出，不要直接构造。
    """

    model.vis.quality.offsamples = RENDER_OFFSAMPLES
    return mujoco.Renderer(model, height=height, width=width)


@dataclass
class TaskCameraRenderer:
    """以固定 640×480 输出腕部与左右两个第三视角 RGB 图像。"""

    model: mujoco.MjModel

    def __post_init__(self) -> None:
        self._renderer = make_renderer(self.model)
        self._option = mujoco.MjvOption()
        self._option.geomgroup[3] = 0

    def render(self, data: mujoco.MjData) -> dict[str, np.ndarray]:
        images = {}
        for observation_name, camera_name in (
            ("wrist_camera", WRIST_CAMERA_NAME),
            *(
                (THIRD_PERSON_OBSERVATION_NAMES[side], THIRD_PERSON_CAMERA_NAMES[side])
                for side in THIRD_PERSON_SIDES
            ),
        ):
            self._renderer.update_scene(data, camera=camera_name, scene_option=self._option)
            if observation_name == "wrist_camera":
                set_scene_near_clip(self._renderer.scene, WRIST_NEAR_CLIP_M)
            images[observation_name] = self._renderer.render().copy()
        return images

    def close(self) -> None:
        self._renderer.close()
