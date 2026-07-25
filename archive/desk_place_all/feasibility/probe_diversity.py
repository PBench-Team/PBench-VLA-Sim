"""S2 可行性探针：测试数据多样性扩展方向对脚本专家的影响。

对四个独立方向做无图扫描，判断哪些能在不改专家的前提下放开，哪些必须先改专家：

1. 出生位置解绑（形状专属锚点 -> 共享区域连续采样）；
2. 位置包络扩大（物块 x 范围、盒子中心范围分档放大）；
3. 抓取顺序解绑（固定形状顺序 -> 由位置决定的近到远 / 完全随机）；
4. 夹爪捏合轴自适应（世界 X 轴 -> 垂直于基座径向）。

用法::

    uv run --project "$SO101_NEXUS_ROOT" --package so101-nexus-mujoco \
      python tasks/desk_place_all/feasibility/probe_diversity.py --seeds 24

结果写入 ``feasibility/diversity_probe_<stamp>.json``，只做无图物理 rollout，不产生数据集。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import mujoco  # noqa: E402

from tasks.assets.desk.model import BLOCK_SPECS  # noqa: E402
from tasks.common.desk_pick_place_probe import DeskPickPlaceProbe  # noqa: E402
from tasks.common.scene_base import ROBOT_BASE_Y_M  # noqa: E402
from tasks.desk_place_all.expert.expert import (  # noqa: E402
    prepare_initial_state,
    sample_initial_qpos,
    sample_motion,
    sample_targets,
)
from tasks.desk_place_all.scene import (  # noqa: E402
    COLORS,
    COLLECTION_BOX_KINDS,
    SHAPES,
    SPAWN_CLEARANCE_M,
    SceneSpec,
    _footprints_overlap,
    make_env,
    scene_instruction,
)

BOX_EXTENT_M = {"medium": (0.200, 0.200), "large": (0.300, 0.200)}
BASE_XY = np.array([0.0, ROBOT_BASE_Y_M])
LIFT_THRESHOLD_M = 0.060
TRANSPORT_DISPLACEMENT_THRESHOLD_M = 0.010
# 基线锚点，与 scene.py::_sample_block_centers 保持一致。
BASELINE_ANCHORS = {
    1: {
        "l_block": np.array([0.0, 0.155]),
        "cuboid": np.array([0.0, 0.160]),
        "cube": np.array([0.0, 0.185]),
    },
    3: {
        "l_block": np.array([0.0, 0.145]),
        "cuboid": np.array([-0.080, 0.150]),
        "cube": np.array([0.0, 0.210]),
    },
}

# Menagerie 碰撞集的探针内分组。box1/box2 等粗结构 primitive 与 split mesh 一并归入
# structural_mesh；这些分组只服务本探针，不改变 expert_lib.Arm.pads 的公共语义。
GRIPPER_GEOM_NAMES = {
    "planar_pad": (
        "fixed_jaw_box4",
        "fixed_jaw_box5",
        "fixed_jaw_box6",
        "fixed_jaw_box7",
        "moving_jaw_box2",
        "moving_jaw_box3",
    ),
    "auxiliary_tip": (
        "fixed_jaw_sph_tip1",
        "fixed_jaw_sph_tip2",
        "fixed_jaw_sph_tip3",
        "fixed_jaw_box3",
        "moving_jaw_sph_tip1",
        "moving_jaw_sph_tip2",
        "moving_jaw_sph_tip3",
    ),
    "structural_mesh": (
        "fixed_jaw_box1",
        "fixed_jaw_box2",
        "fixed_jaw_mesh0",
        "moving_jaw_box1",
        "moving_jaw_mesh0",
        "moving_jaw_mesh1",
    ),
}
FRAME_FIELDS = (
    "frame",
    "stage",
    "body_z_m",
    "height_delta_m",
    "xy_displacement_m",
    "dual_side_contact",
    "approach_tilt_deg",
    "pad_position_residual_m",
    "geom_force_norm_n",
    "contacts",
)
CONTACT_FIELDS = (
    "jaw_geom",
    "jaw_group",
    "block_geom",
    "point_m",
    "normal_world",
    "dist_m",
    "force_contact_frame_n",
)


class ProbeDiagnosticsRecorder:
    """逐控制帧记录物块高度、夹爪接触、逐 geom 受力和位姿误差。"""

    def __init__(self, env) -> None:
        self.env = env
        self.model, self.data = env.model, env.data
        self.arm = None
        self.frame_index = 0
        self.stage = "initial"
        self.target: np.ndarray | None = None
        self.body_name: str | None = None
        self._traces: dict[str, list[dict]] = {}
        self._initial_centers: dict[str, np.ndarray] = {}
        self.geom_groups = {
            group: tuple(self._geom_id(name) for name in names)
            for group, names in GRIPPER_GEOM_NAMES.items()
        }
        flat = [geom for geoms in self.geom_groups.values() for geom in geoms]
        if len(flat) != len(set(flat)):
            raise RuntimeError("gripper diagnostic geom groups overlap")
        self._group_by_geom = {
            geom: group for group, geoms in self.geom_groups.items() for geom in geoms
        }

    def _geom_id(self, name: str) -> int:
        geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom < 0:
            raise RuntimeError(f"missing diagnostic gripper geom: {name}")
        return geom

    def _geom_name(self, geom: int) -> str:
        return mujoco.mj_id2name(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, geom
        ) or f"geom_{geom}"

    def bind_arm(self, arm) -> None:
        self.arm = arm

    def set_stage(
        self,
        stage: str,
        target: np.ndarray | None = None,
        body_name: str | None = None,
    ) -> None:
        self.stage = stage
        if target is not None:
            self.target = np.asarray(target, dtype=float).copy()
        if body_name is not None:
            self.body_name = body_name
            if body_name not in self._initial_centers:
                body = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, body_name
                )
                self._initial_centers[body_name] = self.data.xpos[body].copy()
                self._traces[body_name] = []

    def _approach_tilt_deg(self) -> float | None:
        if self.arm is None:
            return None
        rotation = self.data.site_xmat[self.arm.tcp].reshape(3, 3)
        approach = rotation @ self.arm.approach_axis_local()
        cosine = float(np.clip(abs(approach[2]), 0.0, 1.0))
        return float(np.degrees(np.arccos(cosine)))

    def _pad_position_residual_m(self) -> float | None:
        if self.arm is None or self.target is None:
            return None
        fixed_ref, moving_ref = self.env_probe_refs
        if self.stage in {"align_fixed_pad", "descend"}:
            actual = self.data.geom_xpos[fixed_ref]
        elif self.stage == "close_gripper":
            actual = np.mean(
                [self.data.geom_xpos[fixed_ref], self.data.geom_xpos[moving_ref]],
                axis=0,
            )
        else:
            return None
        return float(np.linalg.norm(actual - self.target))

    @property
    def env_probe_refs(self) -> tuple[int, int]:
        return (
            self._geom_id("fixed_jaw_box4"),
            self._geom_id("moving_jaw_box2"),
        )

    def capture(self, data: mujoco.MjData) -> None:
        if self.body_name is None:
            self.frame_index += 1
            return
        body = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, self.body_name
        )
        center = data.xpos[body].copy()
        initial = self._initial_centers[self.body_name]
        block_geoms = {
            geom
            for geom in range(self.model.ngeom)
            if self.model.geom_bodyid[geom] == body
        }
        # 仅写有接触的 geom；manifest 中存在但本帧缺席的 geom 力为 0 N，避免多 seed
        # 报告被重复的零值撑大。
        force_by_geom: dict[str, float] = {}
        contacts = []
        fixed_contact = moving_contact = False
        force = np.zeros(6)
        for index in range(data.ncon):
            contact = data.contact[index]
            pair = {int(contact.geom1), int(contact.geom2)}
            jaw = pair & self._group_by_geom.keys()
            block = pair & block_geoms
            if not jaw or not block:
                continue
            jaw_geom = next(iter(jaw))
            block_geom = next(iter(block))
            mujoco.mj_contactForce(self.model, data, index, force)
            force_norm = float(np.linalg.norm(force[:3]))
            jaw_name = self._geom_name(jaw_geom)
            force_by_geom[jaw_name] = force_by_geom.get(jaw_name, 0.0) + force_norm
            fixed_contact |= jaw_name.startswith("fixed_jaw_")
            moving_contact |= jaw_name.startswith("moving_jaw_")
            contacts.append(
                {
                    "jaw_geom": jaw_name,
                    "jaw_group": self._group_by_geom[jaw_geom],
                    "block_geom": self._geom_name(block_geom),
                    "point_m": [float(value) for value in contact.pos],
                    "normal_world": [float(value) for value in contact.frame[:3]],
                    "dist_m": float(contact.dist),
                    "force_contact_frame_n": [float(value) for value in force],
                    "force_norm_n": force_norm,
                }
            )
        self._traces[self.body_name].append(
            {
                "frame": self.frame_index,
                "stage": self.stage,
                "body_z_m": float(center[2]),
                "height_delta_m": float(center[2] - initial[2]),
                "xy_displacement_m": float(np.linalg.norm(center[:2] - initial[:2])),
                "dual_side_contact": bool(fixed_contact and moving_contact),
                "approach_tilt_deg": self._approach_tilt_deg(),
                "pad_position_residual_m": self._pad_position_residual_m(),
                "geom_force_norm_n": force_by_geom,
                "contacts": contacts,
            }
        )
        self.frame_index += 1

    def geom_manifest(self) -> dict[str, list[str]]:
        return {
            group: [self._geom_name(geom) for geom in geoms]
            for group, geoms in self.geom_groups.items()
        }

    @staticmethod
    def _rounded(value: float | None, digits: int = 6) -> float | None:
        return None if value is None else round(float(value), digits)

    def _serialize_contact(self, contact: dict) -> list:
        return [
            contact["jaw_geom"],
            contact["jaw_group"],
            contact["block_geom"],
            [self._rounded(value) for value in contact["point_m"]],
            [self._rounded(value) for value in contact["normal_world"]],
            self._rounded(contact["dist_m"], 7),
            [self._rounded(value, 4) for value in contact["force_contact_frame_n"]],
        ]

    def _serialize_frame(self, frame: dict) -> list:
        return [
            frame["frame"],
            frame["stage"],
            self._rounded(frame["body_z_m"], 7),
            self._rounded(frame["height_delta_m"], 7),
            self._rounded(frame["xy_displacement_m"], 7),
            frame["dual_side_contact"],
            self._rounded(frame["approach_tilt_deg"], 3),
            self._rounded(frame["pad_position_residual_m"], 7),
            {
                name: self._rounded(force, 4)
                for name, force in frame["geom_force_norm_n"].items()
            },
            [self._serialize_contact(contact) for contact in frame["contacts"]],
        ]

    def diagnostics(self, body_name: str, result: dict) -> dict:
        frames = list(self._traces.get(body_name, ()))
        max_lift = max((frame["height_delta_m"] for frame in frames), default=0.0)
        max_displacement = max(
            (frame["xy_displacement_m"] for frame in frames), default=0.0
        )
        lifted = displaced = had_dual_contact = False
        lost_during_transport = False
        for frame in frames:
            lifted |= frame["height_delta_m"] >= LIFT_THRESHOLD_M
            displaced |= (
                frame["xy_displacement_m"] >= TRANSPORT_DISPLACEMENT_THRESHOLD_M
            )
            had_dual_contact |= frame["dual_side_contact"]
            if (
                had_dual_contact
                and lifted
                and displaced
                and frame["stage"] in {"carry_direct", "lower_into_box"}
                and not frame["dual_side_contact"]
            ):
                lost_during_transport = True
        close_tilts = [
            frame["approach_tilt_deg"]
            for frame in frames
            if frame["stage"] == "close_gripper"
            and frame["approach_tilt_deg"] is not None
        ]
        descend_residuals = [
            frame["pad_position_residual_m"]
            for frame in frames
            if frame["stage"] == "descend"
            and frame["pad_position_residual_m"] is not None
        ]
        return {
            "body": body_name,
            "pad_position_residual_m_at_grasp": (
                result.get("grasp_residual_m")
                if result.get("grasp_residual_m") is not None
                else (descend_residuals[-1] if descend_residuals else None)
            ),
            "approach_tilt_deg_at_close": close_tilts[-1] if close_tilts else None,
            "max_lift_m": max_lift,
            "max_xy_displacement_m": max_displacement,
            "transport_confirmed": bool(
                max_lift >= LIFT_THRESHOLD_M
                and max_displacement >= TRANSPORT_DISPLACEMENT_THRESHOLD_M
            ),
            "lost_during_transport": lost_during_transport,
            "frames": [self._serialize_frame(frame) for frame in frames],
        }


@dataclass(frozen=True)
class DiversityConfig:
    """一组多样性开关；默认值即当前正式集使用的基线。"""

    name: str
    spawn_mode: str = "anchored"  # anchored | shared
    anchor_jitter_m: float = 0.008
    spawn_x_range: tuple[float, float] = (-0.100, 0.100)
    spawn_y_range: tuple[float, float] = (0.135, 0.215)
    spawn_min_radius_m: float = 0.180
    box_x_range: tuple[float, float] = (-0.020, 0.020)
    box_y_range: tuple[float, float] = (0.335, 0.340)
    order_mode: str = "fixed_shape"  # fixed_shape | near_to_far | random
    init_noise_scale: float = 0.0
    grasp_axis_mode: str = "world_x"  # world_x | radial_perp
    counts: tuple[int, ...] = (1, 2, 3)
    # 物块之间的最小平面间隙。基线 8 mm 只保证不重叠，不保证夹爪能插入。
    spawn_clearance_m: float = SPAWN_CLEARANCE_M
    # 搬运途中是否随径向重解手腕 roll（仅在 radial_perp 下有意义）。
    adaptive_carry_roll: bool = False
    # 搬运限速：每帧最大末端位移（m）。None 表示沿用基线固定帧数。
    max_carry_disp_m: float | None = None
    # 夹持深度（双垫接触后额外闭合的行程百分比）。基线 2.0。
    # ⚠️ 加大该值会加深夹爪网格与物块的互穿，成功率提升可能是假夹取，不能直接采信。
    squeeze_pct: float | None = None


def _radial_perp_axis(center_xy: np.ndarray) -> np.ndarray:
    """返回垂直于「基座 -> 该点」径向的水平捏合轴；正前方退化为世界 X 轴。"""
    radial = np.asarray(center_xy, dtype=float) - BASE_XY
    norm = float(np.linalg.norm(radial))
    if norm < 1e-6:
        return np.array([1.0, 0.0, 0.0])
    return np.array([radial[1] / norm, -radial[0] / norm, 0.0])


class TunedProbe(DeskPickPlaceProbe):
    """带可开关专家改进的探针；三个开关全关时行为与基线专家完全一致。"""

    radial_axis = False
    adaptive_carry_roll = False
    squeeze_pct: float | None = None
    max_penetration_m = 0.0
    # 搬运阶段每帧允许的最大末端位移（m）。None 表示沿用基线的固定帧数。
    max_carry_disp_m: float | None = None
    _raw_roll_for_axis = None

    def _record_penetration(self, body_id: int) -> None:
        """记录夹爪与物块之间的最深互穿，用于识别「靠嵌入换来的假夹取」。"""
        block_geoms = {
            g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == body_id
        }
        jaw_geoms = set(self.arm.pads["static"]) | set(self.arm.pads["moving"])
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            pair = {contact.geom1, contact.geom2}
            if pair & block_geoms and pair & jaw_geoms:
                self.max_penetration_m = max(
                    self.max_penetration_m, float(-contact.dist)
                )

    def _move_body_center(self, body_id, target, roll, frames):
        """按径向重解 roll，并按实际搬运距离限速（帧数随距离增长）。"""
        self._record_penetration(body_id)
        target = np.asarray(target, dtype=float)
        if self.adaptive_carry_roll and self._raw_roll_for_axis is not None:
            probe_q, _ = self.arm.solve_ik(target, self.arm.qpos(), self.arm.qpos()[4])
            roll, _ = self._raw_roll_for_axis(
                _radial_perp_axis(target[:2]), probe_q, signed=True
            )
        if self.max_carry_disp_m:
            distance = float(np.linalg.norm(target - self.data.xpos[body_id]))
            frames = max(frames, int(np.ceil(distance / self.max_carry_disp_m)))
        return super()._move_body_center(body_id, target, roll, frames)

    def place(self, body_name, shape, target_center, motion=None):
        """Optionally bind the pinch axis to this block's radial perpendicular."""
        if self.squeeze_pct is not None:
            close = self.arm.close_until_contact

            def squeezed(bodies, **kwargs):
                kwargs["squeeze_pct"] = self.squeeze_pct
                return close(bodies, **kwargs)

            self.arm.close_until_contact = squeezed
        try:
            return self._place_with_axis(body_name, shape, target_center, motion)
        finally:
            if self.squeeze_pct is not None:
                self.arm.close_until_contact = close

    def _place_with_axis(self, body_name, shape, target_center, motion):
        """Run the parent place, optionally under a radial pinch-axis binding."""
        if not self.radial_axis:
            return super().place(body_name, shape, target_center, motion)

        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        desired = _radial_perp_axis(self.data.xpos[body_id][:2].copy())
        original = self.arm.roll_for_axis
        self._raw_roll_for_axis = original

        def patched(u, arm_q, *args, **kwargs):
            del u
            return original(desired, arm_q, *args, **kwargs)

        self.arm.roll_for_axis = patched
        try:
            return super().place(body_name, shape, target_center, motion)
        finally:
            self.arm.roll_for_axis = original
            self._raw_roll_for_axis = None


def _reachable(xy: np.ndarray, cfg: DiversityConfig) -> bool:
    return bool(np.linalg.norm(xy - BASE_XY) >= cfg.spawn_min_radius_m)


def _sample_positions(
    rng: np.random.Generator,
    cfg: DiversityConfig,
    box_kind: str,
    box_center: tuple[float, float],
    shapes: tuple[str, ...],
) -> tuple[tuple[float, float, float], ...] | None:
    """在配置的模式下采样互不重叠的出生位置，失败返回 None。"""
    box_extent = np.asarray(BOX_EXTENT_M[box_kind], dtype=float)
    box_xy = np.asarray(box_center, dtype=float)
    anchors = BASELINE_ANCHORS[1 if len(shapes) == 1 else 3]

    for _ in range(400):
        candidates: list[np.ndarray] = []
        for shape in shapes:
            if cfg.spawn_mode == "anchored":
                xy = anchors[shape] + rng.uniform(
                    -cfg.anchor_jitter_m, cfg.anchor_jitter_m, size=2
                )
            else:
                xy = np.array([
                    rng.uniform(*cfg.spawn_x_range),
                    rng.uniform(*cfg.spawn_y_range),
                ])
            extent = np.asarray(BLOCK_SPECS[shape]["extent_m"], dtype=float)
            candidates.append(np.array([xy[0], xy[1], extent[2] / 2.0]))

        if cfg.spawn_mode == "shared" and not all(
            _reachable(center[:2], cfg) for center in candidates
        ):
            continue
        if any(
            _footprints_overlap(
                center,
                np.asarray(BLOCK_SPECS[shape]["extent_m"], dtype=float),
                np.array([*box_xy, 0.0]),
                box_extent,
                SPAWN_CLEARANCE_M,
            )
            for shape, center in zip(shapes, candidates, strict=True)
        ):
            continue
        if any(
            _footprints_overlap(
                candidates[i],
                np.asarray(BLOCK_SPECS[shapes[i]]["extent_m"], dtype=float),
                candidates[j],
                np.asarray(BLOCK_SPECS[shapes[j]]["extent_m"], dtype=float),
                cfg.spawn_clearance_m,
            )
            for i in range(len(candidates))
            for j in range(i + 1, len(candidates))
        ):
            continue
        return tuple(tuple(float(v) for v in center) for center in candidates)
    return None


def sample_diverse_scene(seed: int, cfg: DiversityConfig) -> SceneSpec | None:
    """按配置采样一个场景；采样器耗尽返回 None。"""
    rng = np.random.default_rng(seed)
    count = int(rng.choice(cfg.counts))
    sampled = {str(s) for s in rng.choice(SHAPES, size=count, replace=False)}
    shapes = tuple(shape for shape in SHAPES if shape in sampled)
    box_kind = str(rng.choice(COLLECTION_BOX_KINDS))
    box_center = (
        float(rng.uniform(*cfg.box_x_range)),
        float(rng.uniform(*cfg.box_y_range)),
    )
    centers = _sample_positions(rng, cfg, box_kind, box_center, shapes)
    if centers is None:
        return None

    if cfg.order_mode == "near_to_far":
        order = sorted(
            range(len(shapes)),
            key=lambda i: float(np.linalg.norm(np.array(centers[i][:2]) - BASE_XY)),
        )
    elif cfg.order_mode == "random":
        order = list(rng.permutation(len(shapes)))
    else:
        order = list(range(len(shapes)))

    shapes = tuple(shapes[i] for i in order)
    centers = tuple(centers[i] for i in order)
    return SceneSpec(
        box_kind=box_kind,
        box_center=box_center,
        box_color=str(rng.choice(COLORS)),
        shapes=shapes,
        block_colors=tuple(str(rng.choice(COLORS)) for _ in shapes),
        block_centers=centers,
    )


def run_attempt(seed: int, cfg: DiversityConfig) -> dict:
    """跑一次无图物理 rollout，返回成败与失败归因。"""
    scene = sample_diverse_scene(seed, cfg)
    if scene is None:
        return {"seed": seed, "success": False, "reason": "scene_sampling_exhausted"}

    record = {
        "seed": seed,
        "n_blocks": len(scene.shapes),
        "box_kind": scene.box_kind,
        "shapes": list(scene.shapes),
        "block_centers_m": [list(c) for c in scene.block_centers],
        "box_center_m": list(scene.box_center),
        "instruction": scene_instruction(scene),
    }
    env = make_env(scene_spec=scene)
    rng = np.random.default_rng(seed + 1_000_003)
    try:
        initial_reject = "initial_pose_sampling_exhausted"
        for _ in range(20):
            qpos = sample_initial_qpos(rng, noise_scale=cfg.init_noise_scale)
            initial_reject = prepare_initial_state(env, qpos)
            if initial_reject is None:
                break
        if initial_reject is not None:
            record.update(success=False, reason=initial_reject)
            return record

        targets = sample_targets(rng, scene)
        motions = {b.name: sample_motion(rng, b.shape) for b in env.blocks}
        diagnostics_recorder = ProbeDiagnosticsRecorder(env)
        probe = TunedProbe(env, recorder=diagnostics_recorder)
        diagnostics_recorder.bind_arm(probe.arm)
        record["gripper_geom_groups"] = diagnostics_recorder.geom_manifest()
        record["diagnostic_schema"] = {
            "frame_fields": list(FRAME_FIELDS),
            "contact_fields": list(CONTACT_FIELDS),
        }
        record["geom_force_encoding"] = (
            "geom_force_norm_n only lists active contacts; omitted manifest geoms are 0 N"
        )
        record["grasp_diagnostics"] = []
        probe.radial_axis = cfg.grasp_axis_mode == "radial_perp"
        probe.adaptive_carry_roll = cfg.adaptive_carry_roll
        probe.max_carry_disp_m = cfg.max_carry_disp_m
        probe.squeeze_pct = cfg.squeeze_pct

        motion_ok = True
        for index, block in enumerate(env.blocks):
            if index:
                probe.prepare_for_next(motions[block.name])
            result = probe.place(
                block.name, block.shape, targets[block.shape], motions[block.name]
            )
            diagnostics = diagnostics_recorder.diagnostics(block.name, result)
            record["grasp_diagnostics"].append(diagnostics)
            motion_ok &= bool(result["placed"])
            if not motion_ok:
                record["failed_block_index"] = index
                record["failed_shape"] = block.shape
                record["failed_stage"] = _attribute_failure(result, diagnostics)
                record["failed_detail"] = {
                    "picked": result.get("picked"),
                    "dual_pad_contact_maintained": result.get(
                        "dual_pad_contact_maintained"
                    ),
                    "released": result.get("released"),
                    "lift_m": result.get("lift_m"),
                    "target_error_m": result.get("target_error_m"),
                    "lower_residual_m": result.get("lower_residual_m"),
                }
                record["failed_block_xy"] = list(block.center_m[:2])
                break

        info = env.get_info()
        record["max_penetration_mm"] = round(probe.max_penetration_m * 1000.0, 3)
        record.update(
            success=bool(motion_ok and info["success"]),
            reason=None if (motion_ok and info["success"]) else "expert_rollout_failed",
            num_correctly_placed=int(info["num_correctly_placed"]),
        )
        return record
    except Exception as exc:  # noqa: BLE001 - 探针需要把异常也算作失败归因
        record.update(success=False, reason=f"exception:{type(exc).__name__}: {exc}")
        return record
    finally:
        env.close()


def _attribute_failure(result: dict, diagnostics: dict | None = None) -> str:
    """把 placed=False 细分到具体失效环节，便于区分抓取失败与搬运/释放失败。"""
    if result.get("failure"):
        return str(result["failure"])
    if not result.get("picked"):
        return "pick_failed"
    max_lift = float(
        (diagnostics or {}).get("max_lift_m", result.get("lift_m") or 0.0)
    )
    # 必须先确认物块离桌，再讨论是否在搬运途中丢失；旧顺序把闭合瞬间的双侧接触
    # 与零抬升混在一起，误报为 grip_lost_during_carry。
    if max_lift < LIFT_THRESHOLD_M:
        return "no_lift_after_grasp"
    if not result.get("dual_pad_contact_maintained"):
        if (diagnostics or {}).get("lost_during_transport"):
            return "lost_during_transport"
        return "grip_lost_before_transport"
    if not result.get("released"):
        return "release_failed"
    return "place_incomplete_other"


def run_config(cfg: DiversityConfig, seeds: range, verbose: bool) -> dict:
    """扫描一组 seed，返回该配置的成功率与失败归因分布。"""
    start = time.time()
    records = []
    for seed in seeds:
        record = run_attempt(seed, cfg)
        records.append(record)
        if verbose:
            mark = "OK " if record["success"] else "FAIL"
            print(
                f"  [{cfg.name}] seed={seed} {mark} "
                f"N={record.get('n_blocks', '?')} "
                f"reason={record.get('reason')} "
                f"stage={record.get('failed_stage', '')}",
                flush=True,
            )
    successes = sum(r["success"] for r in records)
    reasons = Counter(r.get("reason") for r in records if not r["success"])
    stages = Counter(
        r.get("failed_stage") for r in records if not r["success"] and r.get("failed_stage")
    )
    by_shape = Counter(r.get("failed_shape") for r in records if r.get("failed_shape"))
    by_count: dict[int, list[int]] = {}
    for r in records:
        if "n_blocks" in r:
            by_count.setdefault(r["n_blocks"], []).append(int(r["success"]))
    return {
        "config": {k: v for k, v in cfg.__dict__.items()},
        "seeds": [seeds.start, seeds.stop],
        "attempts": len(records),
        "successes": successes,
        "success_rate": successes / max(1, len(records)),
        "elapsed_s": round(time.time() - start, 1),
        "failure_reasons": dict(reasons),
        "failure_stages": dict(stages),
        "failure_by_shape": dict(by_shape),
        "success_rate_by_count": {
            str(k): sum(v) / len(v) for k, v in sorted(by_count.items())
        },
        "records": records,
    }


BASELINE = DiversityConfig(name="A0_baseline")

SWEEP = (
    # A: 基线复现
    BASELINE,
    # B: 只解绑出生位置（共享区域，范围与基线大致相当）
    replace(
        BASELINE,
        name="B1_shared_spawn_narrow",
        spawn_mode="shared",
        spawn_x_range=(-0.090, 0.030),
        spawn_y_range=(0.140, 0.210),
    ),
    # C: 解绑 + 扩大 x 包络
    replace(
        BASELINE,
        name="C1_shared_spawn_wide_x",
        spawn_mode="shared",
        spawn_x_range=(-0.150, 0.150),
        spawn_y_range=(0.135, 0.215),
    ),
    # D: 解绑 + 扩大 x 包络 + 自适应捏合轴
    replace(
        BASELINE,
        name="D1_wide_x_radial_axis",
        spawn_mode="shared",
        spawn_x_range=(-0.150, 0.150),
        spawn_y_range=(0.135, 0.215),
        grasp_axis_mode="radial_perp",
    ),
    # E: 抓取顺序解绑（几何近到远）
    replace(
        BASELINE,
        name="E1_near_to_far_order",
        spawn_mode="shared",
        spawn_x_range=(-0.090, 0.030),
        spawn_y_range=(0.140, 0.210),
        order_mode="near_to_far",
        counts=(2, 3),
    ),
    # F: 抓取顺序完全随机
    replace(
        BASELINE,
        name="F1_random_order",
        spawn_mode="shared",
        spawn_x_range=(-0.090, 0.030),
        spawn_y_range=(0.140, 0.210),
        order_mode="random",
        counts=(2, 3),
    ),
    # G: 盒子位置包络扩大
    replace(
        BASELINE,
        name="G1_wide_box",
        box_x_range=(-0.060, 0.060),
        box_y_range=(0.320, 0.355),
    ),
    # H: 初态扰动放大 4 倍
    replace(BASELINE, name="H1_init_noise_x4", init_noise_scale=4.0),
)

# 第二轮：把「多物块间距」与「侧向可达 / 捏合轴」两个混杂因素分别隔离。
# 间距扫描共用同一个足够大的出生区域：窄区域装不下大间距（L 块本身 60x80 mm），
# 会退化成采样器耗尽而不是专家失败。区域固定后，跨间距比较才是干净的。
PAIR_SHARED = replace(
    BASELINE,
    name="_pair_shared",
    spawn_mode="shared",
    spawn_x_range=(-0.130, 0.130),
    spawn_y_range=(0.130, 0.220),
    counts=(2,),
)
WIDE_SINGLE = replace(
    BASELINE,
    name="_wide_single",
    spawn_mode="shared",
    spawn_x_range=(-0.150, 0.150),
    spawn_y_range=(0.135, 0.215),
    counts=(1,),
)

SWEEP2 = (
    # 间距扫描：多物块失败是采样器间距太小，还是专家能力不足？
    replace(PAIR_SHARED, name="S_clear_008", spawn_clearance_m=0.008),
    replace(PAIR_SHARED, name="S_clear_020", spawn_clearance_m=0.020),
    replace(PAIR_SHARED, name="S_clear_035", spawn_clearance_m=0.035),
    replace(PAIR_SHARED, name="S_clear_050", spawn_clearance_m=0.050),
    # 间距放开后再叠加近到远顺序，看顺序是否还有额外代价
    replace(
        PAIR_SHARED,
        name="S_clear_035_near_far",
        spawn_clearance_m=0.035,
        order_mode="near_to_far",
    ),
    # N=1 侧向可达：三种捏合轴策略对照，排除多物块干扰
    replace(WIDE_SINGLE, name="W_single_world_x", grasp_axis_mode="world_x"),
    replace(WIDE_SINGLE, name="W_single_radial", grasp_axis_mode="radial_perp"),
    replace(
        WIDE_SINGLE,
        name="W_single_radial_carry",
        grasp_axis_mode="radial_perp",
        adaptive_carry_roll=True,
    ),
)

# 第三轮：sweep2 证明径向轴解决了侧向抓取，但远侧向搬运会丢夹持（成功平均 |x|=40mm，
# 丢夹持平均 |x|=116mm）。这里检验「搬运按距离限速」能否补上最后一环。
RADIAL_SINGLE = replace(
    WIDE_SINGLE, name="_radial_single", grasp_axis_mode="radial_perp"
)

SWEEP3 = (
    replace(WIDE_SINGLE, name="V_world_x_nolimit", grasp_axis_mode="world_x"),
    replace(RADIAL_SINGLE, name="V_radial_nolimit"),
    replace(RADIAL_SINGLE, name="V_radial_limit_004", max_carry_disp_m=0.004),
    replace(RADIAL_SINGLE, name="V_radial_limit_002", max_carry_disp_m=0.002),
    replace(RADIAL_SINGLE, name="V_radial_limit_001", max_carry_disp_m=0.001),
    # 限速对固定世界轴是否也有帮助（区分「限速」与「径向轴」各自的贡献）
    replace(
        WIDE_SINGLE,
        name="V_world_x_limit_002",
        grasp_axis_mode="world_x",
        max_carry_disp_m=0.002,
    ),
    # 最优组合回到多物块，看是否能把 N=2 也救回来
    replace(
        BASELINE,
        name="V_pair_radial_limit_002",
        spawn_mode="shared",
        spawn_x_range=(-0.130, 0.130),
        spawn_y_range=(0.130, 0.220),
        counts=(2,),
        grasp_axis_mode="radial_perp",
        max_carry_disp_m=0.002,
    ),
)

# 第四轮：sweep3 排除了搬运限速。剩下的候选是夹持本身太弱。
# ⚠️ 本轮成功率必须连同 max_penetration_mm 一起看：靠加深互穿换来的成功是假夹取。
SWEEP4 = (
    replace(RADIAL_SINGLE, name="Q_squeeze_02", squeeze_pct=2.0),
    replace(RADIAL_SINGLE, name="Q_squeeze_05", squeeze_pct=5.0),
    replace(RADIAL_SINGLE, name="Q_squeeze_09", squeeze_pct=9.0),
)

CONFIGS = {cfg.name: cfg for cfg in (*SWEEP, *SWEEP2, *SWEEP3, *SWEEP4)}


def parse_args() -> argparse.Namespace:
    """Parse the bounded probe CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, default=24, help="每个配置扫描的 seed 数")
    parser.add_argument("--seed-start", type=int, default=700000)
    parser.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help=f"只跑指定配置，默认跑第一轮；可选：{', '.join(CONFIGS)}",
    )
    parser.add_argument(
        "--sweep2",
        action="store_true",
        help="跑第二轮隔离实验（间距扫描 + N=1 捏合轴对照）",
    )
    parser.add_argument(
        "--sweep3",
        action="store_true",
        help="跑第三轮（捏合轴 x 搬运限速 对照）",
    )
    parser.add_argument(
        "--sweep4",
        action="store_true",
        help="跑第四轮（夹持深度扫描，须连同穿透深度一起解读）",
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the configured diversity sweep and persist a JSON report."""
    args = parse_args()
    if args.configs:
        selected = [CONFIGS[name] for name in args.configs]
    elif args.sweep4:
        selected = list(SWEEP4)
    elif args.sweep3:
        selected = list(SWEEP3)
    elif args.sweep2:
        selected = list(SWEEP2)
    else:
        selected = list(SWEEP)
    seeds = range(args.seed_start, args.seed_start + args.seeds)

    summaries = []
    for cfg in selected:
        print(f"=== {cfg.name} ===", flush=True)
        summary = run_config(cfg, seeds, verbose=not args.quiet)
        summaries.append(summary)
        print(
            f"--> {cfg.name}: {summary['successes']}/{summary['attempts']} "
            f"({summary['success_rate']:.0%}) in {summary['elapsed_s']}s "
            f"stages={summary['failure_stages']}",
            flush=True,
        )

    stamp = time.strftime("%Y%m%d_%H%M%S")
    output = args.output or HERE / f"diversity_probe_{stamp}.json"
    output.write_text(json.dumps(summaries, ensure_ascii=False, separators=(",", ":")))
    print(f"\nsaved {output}")
    print("\n配置                       成功率      失败阶段")
    for summary in summaries:
        print(
            f"{summary['config']['name']:<26} "
            f"{summary['successes']:>2}/{summary['attempts']:<3} "
            f"({summary['success_rate']:>4.0%})  {summary['failure_stages']}"
        )


if __name__ == "__main__":
    main()
