"""在无干扰单方块场景中验证 desk01 的真实双指夹取。

刻意不走 ``scene.py``：这里要的是最容易的一档（单块、无盒子、无干扰物），
用来把「夹爪能不能稳定夹住并抬起」与「场景布局是否可达」两件事分开定位。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402

from tasks.assets.desk.model import BLOCK_SPECS, BlockInstance, compile_model  # noqa: E402
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD, SLIDING_FRICTION  # noqa: E402
from tasks.desk01.feasibility.pick_place_probe import DeskPickPlaceProbe  # noqa: E402

EASY_CUBE = BlockInstance(
    "easy_cube",
    "cube",
    (0.0, 0.190, BLOCK_SPECS["cube"]["extent_m"][2] / 2.0),
    "red",
)
APPROACH_HEIGHT_M = 0.080
CARRY_CENTER_Z_M = 0.095
HOLD_FRAMES = 50  # 50 Hz control，保持 1 秒。
MAX_GRIPPER_PENETRATION_M = 0.001


@dataclass
class EasyGraspEnv:
    model: mujoco.MjModel
    data: mujoco.MjData

    def close(self) -> None:
        pass


@dataclass
class GraspContactRecorder:
    model: mujoco.MjModel
    viewer: object | None = None
    target_geoms: set[int] = field(init=False)
    fixed_geoms: set[int] = field(init=False)
    moving_geoms: set[int] = field(init=False)
    max_gripper_penetration_m: float = 0.0

    def __post_init__(self) -> None:
        target = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, EASY_CUBE.name
        )
        fixed = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper"
        )
        moving = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1"
        )
        self.target_geoms = {
            geom
            for geom in range(self.model.ngeom)
            if self.model.geom_bodyid[geom] == target
        }
        self.fixed_geoms = self._grasp_geoms(fixed)
        self.moving_geoms = self._grasp_geoms(moving)

    def _grasp_geoms(self, body: int) -> set[int]:
        return {
            geom
            for geom in range(self.model.ngeom)
            if self.model.geom_bodyid[geom] == body
            and self.model.geom_contype[geom] != 0
            and self.model.geom_condim[geom] == 6
        }

    def capture(self, data: mujoco.MjData) -> None:
        jaw_geoms = self.fixed_geoms | self.moving_geoms
        for contact in data.contact:
            pair = {int(contact.geom1), int(contact.geom2)}
            if not pair & self.target_geoms or not pair & jaw_geoms:
                continue
            self.max_gripper_penetration_m = max(
                self.max_gripper_penetration_m,
                max(0.0, -float(contact.dist)),
            )
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.sync()
            time.sleep(1.0 / 50.0)

    def close(self) -> dict:
        return {}


def make_easy_grasp_env() -> EasyGraspEnv:
    """构建单方块、无盒子和无干扰物的确定性夹取场景。

    基座前移与统一滑动摩擦由 ``compile_model`` 内的 ``apply_common_model_config``
    施加，这里不再做编译后手改。
    """
    model = compile_model("desk01_easy_grasp", (), (EASY_CUBE,))
    return EasyGraspEnv(model=model, data=mujoco.MjData(model))


def _unexpected_initial_penetration(env: EasyGraspEnv) -> float:
    table = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    target = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_BODY, EASY_CUBE.name
    )
    target_geoms = {
        geom
        for geom in range(env.model.ngeom)
        if env.model.geom_bodyid[geom] == target
    }
    deepest = 0.0
    for contact in env.data.contact:
        pair = {int(contact.geom1), int(contact.geom2)}
        if table in pair and pair & target_geoms:
            continue
        deepest = max(deepest, max(0.0, -float(contact.dist)))
    return deepest


def _execute_easy_grasp(
    env: EasyGraspEnv, recorder: GraspContactRecorder
) -> dict:
    probe = DeskPickPlaceProbe(env, recorder=recorder)
    probe.arm.init_rest(settle=25, pose=ROBOT_INITIAL_QPOS_RAD)
    initial_penetration = _unexpected_initial_penetration(env)
    body = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_BODY, EASY_CUBE.name
    )
    initial_center = env.data.xpos[body].copy()
    above = initial_center + np.array([0.0, 0.0, APPROACH_HEIGHT_M])
    q_probe, _ = probe.arm.solve_ik(
        above, probe.arm.qpos(), probe.arm.qpos()[4]
    )
    roll, axis_score = probe.arm.roll_for_axis(
        np.array([1.0, 0.0, 0.0]), q_probe, signed=True
    )

    above_residual = probe.move_grasp_center(
        above, roll, grip_pct=40.0, frames=30
    )
    axis = probe.grasp_axis()
    fixed_pad_offset = 0.016
    probe.move_static_pad(
        above - fixed_pad_offset * axis,
        roll,
        grip_pct=40.0,
        frames=12,
    )
    grasp_residual = probe.move_static_pad(
        initial_center - fixed_pad_offset * axis,
        roll,
        grip_pct=40.0,
        frames=24,
    )
    contacted = probe.arm.close_until_contact(
        [EASY_CUBE.name],
        min_pct=2.0,
        start_pct=40.0,
        squeeze_pct=0.25,
        max_frames=60,
    )
    pads_after_close = probe._pad_contacts(EASY_CUBE.name)

    carry_target = initial_center.copy()
    carry_target[2] = CARRY_CENTER_Z_M
    probe._move_body_center(body, carry_target, roll, frames=30)
    pads_after_lift = probe._pad_contacts(EASY_CUBE.name)
    lifted_center_z = float(env.data.xpos[body, 2])
    lift_m = lifted_center_z - float(initial_center[2])

    probe.arm.step_frames(HOLD_FRAMES)
    pads_after_hold = probe._pad_contacts(EASY_CUBE.name)
    held_center_z = float(env.data.xpos[body, 2])
    hold_drop_m = lifted_center_z - held_center_z

    success = bool(
        initial_penetration == 0.0
        and contacted
        and all(pads_after_close)
        and all(pads_after_lift)
        and all(pads_after_hold)
        and lift_m >= 0.060
        and abs(hold_drop_m) <= 0.002
        and recorder.max_gripper_penetration_m
        <= MAX_GRIPPER_PENETRATION_M
    )
    return {
        "success": success,
        "sliding_friction": SLIDING_FRICTION,
        "cube_center_m": [float(value) for value in EASY_CUBE.center_m],
        "initial_unexpected_penetration_mm": initial_penetration * 1000.0,
        "above_residual_mm": above_residual * 1000.0,
        "grasp_residual_mm": grasp_residual * 1000.0,
        "pinch_axis_score": float(axis_score),
        "contacted": bool(contacted),
        "dual_pad_after_close": bool(all(pads_after_close)),
        "dual_pad_after_lift": bool(all(pads_after_lift)),
        "dual_pad_after_hold": bool(all(pads_after_hold)),
        "lift_mm": lift_m * 1000.0,
        "hold_drop_mm": hold_drop_m * 1000.0,
        "max_gripper_penetration_mm": (
            recorder.max_gripper_penetration_m * 1000.0
        ),
    }


def run_easy_grasp() -> dict:
    """无头夹取、抬升并保持 1 秒，返回量化诊断。"""
    env = make_easy_grasp_env()
    try:
        return _execute_easy_grasp(env, GraspContactRecorder(env.model))
    finally:
        env.close()


def run_easy_grasp_with_viewer() -> dict:
    """以 50 Hz 实时播放夹取，完成后保持画面直到窗口关闭。"""
    env = make_easy_grasp_env()
    try:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.lookat[:] = [0.0, 0.19, 0.06]
            viewer.cam.distance = 0.52
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -25.0
            viewer.opt.geomgroup[3] = 0
            result = _execute_easy_grasp(
                env, GraspContactRecorder(env.model, viewer=viewer)
            )
            print("夹取完成；关闭 Viewer 窗口退出。", flush=True)
            while viewer.is_running():
                viewer.sync()
                time.sleep(1.0 / 50.0)
            return result
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--viewer", action="store_true", help="在原生 MuJoCo Viewer 中实时播放"
    )
    args = parser.parse_args()
    result = run_easy_grasp_with_viewer() if args.viewer else run_easy_grasp()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    raise SystemExit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
