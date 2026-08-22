"""第三视角相机实时调参工具。

在浏览器里实时预览两个第三视角相机（左后上方 / 右后上方）的画面，拖动滑块调
`pos` / `lookat` / `fovy`，满意后直接复制可粘贴进 `scene_base.py` 的常量片段。

渲染完全复用 `scene_base` 的参数化方式（相机位置 + 注视点 + 垂直视角），分辨率
固定 640×480，因此预览画面与数据集实际采集到的 `overhead_camera` 一致。

用法::

    "$SO101_NEXUS_ROOT/.venv/bin/python" tasks/tools/camera_tuner/camera_tuner.py
    "$SO101_NEXUS_ROOT/.venv/bin/python" tasks/tools/camera_tuner/camera_tuner.py \
        --task desk01_v2 --scene D1 --port 8765

当前默认读取 DESK01 v2 的冻结场景；用 ``--scene`` 指定 D1–D5。
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import os
import platform
import sys
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

if platform.system() == "Darwin" and os.environ.get("MUJOCO_GL") == "egl":
    del os.environ["MUJOCO_GL"]

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from tasks.common.scene_base import (  # noqa: E402
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    ROBOT_JOINT_NAMES,
    TABLE_CENTER_M,
    THIRD_PERSON_DISTANCE_M,
    THIRD_PERSON_FOVY_DEG,
    THIRD_PERSON_LOOKAT_M,
    THIRD_PERSON_PITCH_DEG,
    THIRD_PERSON_SIDES,
    THIRD_PERSON_YAW_DEG,
    WRIST_CAMERA_NAME,
    WRIST_FOVY_DEG,
    WRIST_PITCH_DEG,
    WRIST_POSITION_M,
    camera_xyaxes,
    horizontal_fov_deg,
    third_person_axis,
)

PAGE_PATH = HERE / "camera_tuner.html"
ARM_JOINTS = ROBOT_JOINT_NAMES
LEFT_RGBA = (0.20, 0.55, 0.95, 1.0)
RIGHT_RGBA = (0.95, 0.45, 0.15, 1.0)
LOOKAT_RGBA = (0.15, 0.80, 0.35, 1.0)

# 预览初始姿态的五个臂关节：把腕部相机举到桌面上方（约 0.28 m 高、光轴朝下 43 度、
# 落点在桌面中心区），且不与桌面/自身穿模。夹爪另取关节下限（见 preview_pose）。
#
# 这里不能直接用 arm.REST：REST 的 gripper=-1.1 是喂给 data.ctrl 的**饱和闭合
# 指令**，执行器 ctrlrange 会把它限幅到关节下限 -0.1745 才收敛成闭合；而调参页是直接
# 写 qpos 渲染，mj_forward 不做限幅，-1.1 越界 63 度会把动爪甩到手掌背面、渲成张开
# 65 mm 的坏姿态。REST 同时也让相机只有 0.099 m 高、几乎贴着桌面。
PREVIEW_ARM_POSE = (0.0, -0.2550, -0.5915, 1.6500, 0.0)


@dataclass
class CameraConfig:
    """一个第三视角相机的外参与视角。"""

    position: np.ndarray
    lookat: np.ndarray
    fovy: float

    def as_dict(self) -> dict:
        """转成前端可用的普通 dict。"""
        return {
            "position": [float(value) for value in self.position],
            "lookat": [float(value) for value in self.lookat],
            "fovy": float(self.fovy),
        }


def camera_from_angles(
    side: str, pitch_deg: float, yaw_deg: float, distance_m: float, lookat, fovy: float
) -> CameraConfig:
    """由「俯角 / 偏转 / 距离 / 注视点」反推相机位置。"""
    lookat = np.asarray(lookat, dtype=float)
    return CameraConfig(
        position=lookat - distance_m * third_person_axis(side, pitch_deg, yaw_deg),
        lookat=lookat.copy(),
        fovy=fovy,
    )


def angles_of(config: CameraConfig, side: str) -> dict:
    """由外参反算俯角 / 偏转 / 距离，用于核对与出片。"""
    axis = np.asarray(config.lookat, dtype=float) - np.asarray(config.position, dtype=float)
    distance = float(np.linalg.norm(axis))
    axis = axis / distance
    sign = 1.0 if side == "left" else -1.0
    return {
        "pitch": float(np.degrees(np.arcsin(np.clip(-axis[2], -1.0, 1.0)))),
        "yaw": float(np.degrees(np.arctan2(sign * axis[0], axis[1]))),
        "distance": distance,
    }


def default_cameras() -> dict[str, CameraConfig]:
    """``scene_base`` 当前落定的双相机，作为调参起点。"""
    return {
        side: camera_from_angles(
            side,
            THIRD_PERSON_PITCH_DEG,
            THIRD_PERSON_YAW_DEG,
            THIRD_PERSON_DISTANCE_M,
            THIRD_PERSON_LOOKAT_M[side],
            THIRD_PERSON_FOVY_DEG,
        )
        for side in THIRD_PERSON_SIDES
    }


def orbit_camera(position: np.ndarray, lookat: np.ndarray) -> mujoco.MjvCamera:
    """把「相机位置 + 注视点」转成 MuJoCo 自由相机（方位角 / 仰角 / 距离）。"""
    forward = np.asarray(lookat, dtype=float) - np.asarray(position, dtype=float)
    distance = float(np.linalg.norm(forward))
    if distance < 1e-6:
        raise ValueError("相机位置与注视点重合")
    forward = forward / distance
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = np.asarray(lookat, dtype=float)
    camera.distance = distance
    camera.azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
    camera.elevation = float(np.degrees(np.arcsin(np.clip(forward[2], -1.0, 1.0))))
    return camera


def _add_sphere(scene: mujoco.MjvScene, pos: np.ndarray, rgba: tuple, radius: float) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, radius, radius]),
        np.asarray(pos, dtype=float),
        np.eye(3).flatten(),
        np.array(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def _add_ray(scene: mujoco.MjvScene, start: np.ndarray, end: np.ndarray, rgba: tuple) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).flatten(),
        np.array(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        0.003,
        np.asarray(start, dtype=float),
        np.asarray(end, dtype=float),
    )
    scene.ngeom += 1


class TunerScene:
    """持有 MuJoCo 场景与离屏渲染器，按请求渲染任意相机参数。"""

    def __init__(self, task: str, scene_id: str | None = None) -> None:
        if task != "desk01_v2":
            raise ValueError("camera tuner currently supports only desk01_v2")
        catalog = importlib.import_module("tasks.desk01_v2.catalog")
        layout = importlib.import_module("tasks.desk01_v2.layout")
        environment = importlib.import_module("tasks.desk01_v2.environment")
        scene = catalog.get_scene(scene_id)
        instance = layout.instantiate_scene(scene, 0, task_index=0)
        self.env = environment.make_env(scene, instance=instance)
        self.model = self.env.model
        self.data = self.env.data
        self.renderer = mujoco.Renderer(self.model, height=CAMERA_HEIGHT, width=CAMERA_WIDTH)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0
        self._qpos_adr = []
        for name in ARM_JOINTS:
            joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint < 0:
                raise ValueError(f"模型缺少关节 {name!r}")
            self._qpos_adr.append(int(self.model.jnt_qposadr[joint]))
        self._wrist_cam = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_CAMERA, WRIST_CAMERA_NAME
        )
        self.set_arm(self.preview_pose())

    def preview_pose(self) -> np.ndarray:
        """预览初始姿态：腕部相机在桌面上方朝下，夹爪闭合。

        夹爪取关节下限——实测该处爪尖间距 2.6 mm（即闭合），也正是 ``REST`` 那条
        饱和闭合指令经执行器限幅后收敛到的位置。
        """
        gripper = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
        return np.array([*PREVIEW_ARM_POSE, float(self.model.jnt_range[gripper][0])])

    def set_arm(self, qpos: np.ndarray) -> None:
        """写入机械臂关节角并前向学。"""
        for adr, value in zip(self._qpos_adr, qpos, strict=True):
            self.data.qpos[adr] = float(value)
        mujoco.mj_forward(self.model, self.data)

    def joint_limits(self) -> list[list[float]]:
        """返回六个关节的角度上下限（弧度）。"""
        limits = []
        for name in ARM_JOINTS:
            joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            low, high = self.model.jnt_range[joint]
            limits.append([float(low), float(high)])
        return limits

    def render_wrist(self, position: np.ndarray, pitch_deg: float, fovy: float) -> np.ndarray:
        """按给定腕部安装参数渲染一张 640×480 的腕部画面。

        腕部相机是挂在腕部 body 上的固定相机，位置 / 朝向都是 **相对该 body 的局部量**，
        且只有 ``cam_pos`` / ``cam_quat`` 会影响渲染（``cam_pos0`` / ``cam_mat0`` 是
        track 模式的派生量）。改完必须 ``mj_forward`` 重算相机运动学。
        """
        self.model.cam_pos[self._wrist_cam] = np.asarray(position, dtype=float)
        quat = np.zeros(4)
        mujoco.mju_euler2Quat(quat, np.array([np.radians(pitch_deg), 0.0, 0.0]), "XYZ")
        self.model.cam_quat[self._wrist_cam] = quat
        self.model.cam_fovy[self._wrist_cam] = float(fovy)
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(
            self.data, camera=WRIST_CAMERA_NAME, scene_option=self.option
        )
        return self.renderer.render().copy()

    def render_camera(self, config: CameraConfig) -> np.ndarray:
        """按给定外参渲染一张 640×480 的第三视角画面。"""
        self.model.vis.global_.fovy = float(config.fovy)
        camera = orbit_camera(config.position, config.lookat)
        self.renderer.update_scene(self.data, camera=camera, scene_option=self.option)
        return self.renderer.render().copy()

    def render_overview(
        self, cameras: dict[str, CameraConfig], azimuth: float, elevation: float, distance: float
    ) -> np.ndarray:
        """渲染俯瞰全景，并用彩色标记画出两个相机的位置与视线。"""
        self.model.vis.global_.fovy = 45.0
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = TABLE_CENTER_M
        camera.distance = float(distance)
        camera.azimuth = float(azimuth)
        camera.elevation = float(elevation)
        self.renderer.update_scene(self.data, camera=camera, scene_option=self.option)
        scene = self.renderer.scene
        for side, rgba in (("left", LEFT_RGBA), ("right", RIGHT_RGBA)):
            config = cameras[side]
            _add_sphere(scene, config.position, rgba, 0.022)
            _add_ray(scene, config.position, config.lookat, (*rgba[:3], 0.55))
        _add_sphere(scene, cameras["left"].lookat, LOOKAT_RGBA, 0.014)
        _add_sphere(scene, cameras["right"].lookat, LOOKAT_RGBA, 0.014)
        return self.renderer.render().copy()


def snippet_text(cameras: dict[str, CameraConfig]) -> str:
    """生成可直接粘贴回 ``scene_base.py`` 的常量片段。"""
    left = angles_of(cameras["left"], "left")
    right = angles_of(cameras["right"], "right")
    fovx = horizontal_fov_deg(cameras["left"].fovy, CAMERA_WIDTH, CAMERA_HEIGHT)
    lines = [
        "# tasks/common/scene_base.py —— 双第三视角相机常量",
        f"# 对齐真机装法: 俯角 {left['pitch']:.1f}/{right['pitch']:.1f} deg, "
        f"向中线偏转 {left['yaw']:.1f}/{right['yaw']:.1f} deg, "
        f"距注视点 {left['distance']:.3f}/{right['distance']:.3f} m",
        f"# 640x480 方形像素: 垂直 {cameras['left'].fovy:.1f} deg -> 水平 {fovx:.1f} deg",
        f"THIRD_PERSON_FOVY_DEG = {cameras['left'].fovy:.1f}",
    ]
    if abs(cameras["left"].fovy - cameras["right"].fovy) > 1e-6:
        lines[-1] = (
            f"THIRD_PERSON_LEFT_FOVY_DEG = {cameras['left'].fovy:.1f}\n"
            f"THIRD_PERSON_RIGHT_FOVY_DEG = {cameras['right'].fovy:.1f}"
        )
    for side in ("left", "right"):
        config = cameras[side]
        name = side.upper()
        position = ", ".join(f"{value:.4f}" for value in config.position)
        lookat = ", ".join(f"{value:.5f}" for value in config.lookat)
        lines.append(f"THIRD_PERSON_{name}_POSITION_M = np.array([{position}])")
        lines.append(f"THIRD_PERSON_{name}_LOOKAT_M = np.array([{lookat}])")
    lines.append("")
    lines.append("# 编译期写进 MJCF 的等效值, 由上面常量推导, 仅供核对")
    for side in ("left", "right"):
        config = cameras[side]
        lines.append(f'# {side:>5}: xyaxes="{camera_xyaxes(config.position, config.lookat)}"')
    return "\n".join(lines)


def wrist_snippet_text(position: np.ndarray, pitch_deg: float, fovy: float) -> str:
    """生成可直接粘贴回 ``scene_base.py`` 的腕部相机常量片段。"""
    fovx = horizontal_fov_deg(fovy, CAMERA_WIDTH, CAMERA_HEIGHT)
    coords = ", ".join(f"{value:.4f}" for value in position)
    return "\n".join([
        "# tasks/common/scene_base.py —— 腕部相机常量",
        f"# 640x480 方形像素: 垂直 {fovy:.1f} deg -> 水平 {fovx:.1f} deg",
        "# 位置 / 俯仰是相对腕部 body 的局部量, 由 apply_common_model_config 写入",
        "# cam_pos / cam_quat (cam_pos0 / cam_mat0 对固定相机无效)",
        f"WRIST_FOVY_DEG = {fovy:.1f}",
        f"WRIST_PITCH_DEG = {pitch_deg:.1f}",
        f"WRIST_POSITION_M = np.array([{coords}])",
    ])


def _floats(query: dict, key: str, count: int) -> np.ndarray:
    values = [float(value) for value in query[key][0].split(",")]
    if len(values) != count:
        raise ValueError(f"参数 {key} 需要 {count} 个数值")
    return np.array(values)


def _camera_from_query(query: dict, prefix: str) -> CameraConfig:
    return CameraConfig(
        position=_floats(query, f"{prefix}_pos", 3),
        lookat=_floats(query, f"{prefix}_lookat", 3),
        fovy=float(query[f"{prefix}_fovy"][0]),
    )


def _jpeg(image: np.ndarray, quality: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


Response = tuple[bytes, str]


def _apply_arm(scene: TunerScene, query: dict) -> None:
    if "joints" in query:
        scene.set_arm(_floats(query, "joints", len(ARM_JOINTS)))


def _route_page(scene: TunerScene, task: str, query: dict) -> Response:
    return PAGE_PATH.read_bytes(), "text/html; charset=utf-8"


def _route_state(scene: TunerScene, task: str, query: dict) -> Response:
    payload = json.dumps(
        {
            "task": task,
            "cameras": {
                side: {
                    "pitch": THIRD_PERSON_PITCH_DEG,
                    "yaw": THIRD_PERSON_YAW_DEG,
                    "distance": THIRD_PERSON_DISTANCE_M,
                    "lookat": [float(value) for value in THIRD_PERSON_LOOKAT_M[side]],
                    "fovy": THIRD_PERSON_FOVY_DEG,
                }
                for side in THIRD_PERSON_SIDES
            },
            "wrist": {
                "position": [float(value) for value in WRIST_POSITION_M],
                "pitch": WRIST_PITCH_DEG,
                "fovy": WRIST_FOVY_DEG,
            },
            "joints": {
                "names": list(ARM_JOINTS),
                "initial": [float(value) for value in scene.preview_pose()],
                "limits": scene.joint_limits(),
            },
            "resolution": [CAMERA_WIDTH, CAMERA_HEIGHT],
        }
    ).encode()
    return payload, "application/json"


def _route_render(scene: TunerScene, task: str, query: dict) -> Response:
    _apply_arm(scene, query)
    image = scene.render_camera(_camera_from_query(query, "cam"))
    return _jpeg(image, int(query.get("q", ["82"])[0])), "image/jpeg"


def _route_overview(scene: TunerScene, task: str, query: dict) -> Response:
    _apply_arm(scene, query)
    image = scene.render_overview(
        {
            "left": _camera_from_query(query, "left"),
            "right": _camera_from_query(query, "right"),
        },
        azimuth=float(query["az"][0]),
        elevation=float(query["el"][0]),
        distance=float(query["dist"][0]),
    )
    return _jpeg(image, int(query.get("q", ["82"])[0])), "image/jpeg"


def _route_snippet(scene: TunerScene, task: str, query: dict) -> Response:
    text = snippet_text(
        {
            "left": _camera_from_query(query, "left"),
            "right": _camera_from_query(query, "right"),
        }
    )
    return text.encode(), "text/plain; charset=utf-8"


def _route_render_wrist(scene: TunerScene, task: str, query: dict) -> Response:
    _apply_arm(scene, query)
    image = scene.render_wrist(
        _floats(query, "wrist_pos", 3),
        float(query["wrist_pitch"][0]),
        float(query["wrist_fovy"][0]),
    )
    return _jpeg(image, int(query.get("q", ["82"])[0])), "image/jpeg"


def _route_snippet_wrist(scene: TunerScene, task: str, query: dict) -> Response:
    text = wrist_snippet_text(
        _floats(query, "wrist_pos", 3),
        float(query["wrist_pitch"][0]),
        float(query["wrist_fovy"][0]),
    )
    return text.encode(), "text/plain; charset=utf-8"


ROUTES = {
    "/": _route_page,
    "/index.html": _route_page,
    "/state": _route_state,
    "/render": _route_render,
    "/overview": _route_overview,
    "/snippet": _route_snippet,
    "/render_wrist": _route_render_wrist,
    "/snippet_wrist": _route_snippet_wrist,
}


def make_handler(scene: TunerScene, task: str) -> type[BaseHTTPRequestHandler]:
    """构造绑定到某个场景实例的 HTTP handler 类。"""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            return

        def _send(self, status: int, payload: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            route = ROUTES.get(parsed.path)
            if route is None:
                self.send_error(404)
                return
            try:
                payload, content_type = route(scene, task, parse_qs(parsed.query))
            except Exception as error:
                self._send(
                    400,
                    f"{type(error).__name__}: {error}".encode(),
                    "text/plain; charset=utf-8",
                )
                return
            self._send(200, payload, content_type)

    return Handler


def main() -> None:
    """启动本地调参服务。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="desk01_v2", help="用哪个任务的场景做预览")
    parser.add_argument(
        "--scene", default="D1", help="DESK01 v2 场景 id（D1–D5）"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    scene = TunerScene(args.task, args.scene)
    server = HTTPServer((args.host, args.port), make_handler(scene, args.task))
    print(f"相机调参页: http://{args.host}:{args.port}/  (任务: {args.task}, Ctrl-C 退出)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        server.server_close()
        scene.renderer.close()


if __name__ == "__main__":
    main()
