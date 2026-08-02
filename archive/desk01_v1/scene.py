"""DESK01 统一桌面分拣任务的唯一场景源（采集 + 闭环 eval 共用）。

设计要点（做减法）：

- **场景 = 一组固定桌面资产**（哪些盒子 + 哪些物块）。资产相同即同一场景。
  用尽量少的资产布局，每个布局承载尽量多的子任务。
- 形式化数据在 ``scenes/scenes.json``（单个 JSON，``{"scenes": [...]}``）：
  资产用**规范 id**（盒 = ``size_color``、块 = ``shape_color``，全局唯一）写成字符串数组，
  属性由本文件的目录反查；任务只存 ``targets``（块 id → 盒 id 或 ``null`` 留桌）。
  **子任务由 ``classify_targets`` 从 ``targets`` 自动派生，不入库**；**坐标不入库**，由布局函数算。
- 指令一律**显式点名目标盒（尺寸 + 颜色）**，由 ``targets`` 套模板生成，全子任务共用。
- 成功判据**通用**：每个放置块在其 ``targets`` 指定盒内、留桌块不在任何盒里；由
  ``tasks/desk01/success.py::placement_metrics`` 支撑，无子任务专属逻辑。

MuJoCo / 资产相关的 import 一律**惰性**，纯 Python 部分在无仿真环境下也能运行：
``python tasks/desk01/scene.py``。
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:  # 仅类型检查时引入，运行期惰性 import
    import mujoco

    from tasks.assets.desk.model import BlockInstance, BoxInstance
    from tasks.desk01.layout import SceneInstance

HERE = Path(__file__).resolve().parent
SCENES_PATH = HERE / "scenes" / "scenes.json"

TASK_NAME = "desk01"
MAX_SCENES = 10
MAX_BLOCKS_PER_SCENE = 5

# 成功判据的声明式说明（权威实现在本文件 ``evaluate``，度量在 ``desk01/success.py``）。
# 放在这里是为了兑现 tasks/README.md「scene.py 包含成功判据」这条规则。
SUCCESS_CRITERIA = {
    "placed_block_center_over_target_box_opening": True,
    "minimum_solid_xy_fraction": 0.5,
    "placed_block_supported_by_target_box": True,
    "no_placed_block_contacts_table_or_robot": True,
    "left_on_desk_block_in_no_box": True,
    "all_blocks_stable": True,
}

# 子任务命名（沿用用户定义）。用 T 前缀以免与生命周期阶段 S0–S6 混淆。
# 子任务只是对同一份资产给出的不同 targets，由分类器从 targets 派生。
SUBTASKS = {
    "T1": "夹取所有物块",
    "T2": "颜色对应放入",
    "T3": "颜色不对应放入",
    "T4": "按形状放入",
    "T5": "按形状+颜色放入",
}

SHAPE_WORDS = {"cube": "cube", "cuboid": "rectangular block", "l_block": "L-shaped block"}

# --------------------------------------------------------------------------------------
# 资产目录与规范 id（盒 = size_color、块 = shape_color，全局唯一）
# --------------------------------------------------------------------------------------

ASSET_COLORS = ("red", "yellow", "blue")
ASSET_SIZES = ("large", "medium", "small")
ASSET_SHAPES = ("cube", "cuboid", "l_block")

ALL_BOX_IDS = tuple(f"{size}_{color}" for size in ASSET_SIZES for color in ASSET_COLORS)
ALL_BLOCK_IDS = tuple(f"{shape}_{color}" for shape in ASSET_SHAPES for color in ASSET_COLORS)


def box_attrs(box_id: str) -> dict[str, str]:
    """规范盒 id → {id, size, color}。id 形如 ``large_red``。"""
    size, color = box_id.rsplit("_", 1)  # color 无下划线，size 可能有（无）——rsplit 稳妥
    if size not in ASSET_SIZES or color not in ASSET_COLORS:
        raise ValueError(f"非法盒 id: {box_id!r}")
    return {"id": box_id, "size": size, "color": color}


def block_attrs(block_id: str) -> dict[str, str]:
    """规范块 id → {id, shape, color}。id 形如 ``cube_red`` / ``l_block_yellow``。"""
    shape, color = block_id.rsplit("_", 1)  # l_block 含下划线，故用 rsplit 只切最后一段颜色
    if shape not in ASSET_SHAPES or color not in ASSET_COLORS:
        raise ValueError(f"非法块 id: {block_id!r}")
    return {"id": block_id, "shape": shape, "color": color}


def expand_scene(raw: dict) -> dict[str, Any]:
    """把 scenes.json 里的原始场景（资产为规范 id 数组）展开成内部对象形式。"""
    return {
        "scene_id": raw["id"],
        "boxes": [box_attrs(bid) for bid in raw["boxes"]],
        "blocks": [block_attrs(bid) for bid in raw["blocks"]],
        "tasks": [dict(task) for task in raw["tasks"]],
    }


def collapse_scene(scene: dict) -> dict[str, Any]:
    """内部对象形式 → scenes.json 原始形式（只保留权威字段：资产 id + targets）。"""
    return {
        "id": scene["scene_id"],
        "boxes": [b["id"] for b in scene["boxes"]],
        "blocks": [b["id"] for b in scene["blocks"]],
        "tasks": [{"targets": task["targets"]} for task in scene["tasks"]],
    }


# --------------------------------------------------------------------------------------
# 旧的确定性布局常量（只供基线探针/未指定 SceneInstance 时使用）。
# 正式随机 episode 由 layout.py 物化；盒和块共享同一桌面域，不使用以下前后排槽位。
# --------------------------------------------------------------------------------------

BOX_Y_M = 0.35
DESK_HALF_X_M = 0.225
BOX_OUTER_X_M = {"large": 0.300, "medium": 0.200, "small": 0.100}
BOX_OUTER_Y_M = {"large": 0.200, "medium": 0.200, "small": 0.100}
BOX_CAPACITY = {"large": 4, "medium": 3, "small": 2}  # 小盒=2 为资产事实；中/大为 S2 待验证假设
# 物块 footprint（俯视外形，米），供前端示意图用；z 高度不入库。
BLOCK_EXTENT_XY_M = {"cube": (0.030, 0.030), "cuboid": (0.030, 0.050), "l_block": (0.060, 0.080)}
# 旧基线的物块出生槽位：前排单排，最多 5 个，x 均匀铺开。
#
# y=0.19 是实测出来的，不能随手改小：机械臂初始位姿的夹爪就停在 (x≈0, y≈0.15) 正上方，
# 中心槽位放在 y≤0.17 会与夹爪初态穿模 4~14 mm（只有 x=0 那一列会撞）。上界则由盒子
# 决定——L 块 y 向 80 mm，槽位 y≥0.22 时其远端会伸进 y=0.25 起的盒壁。可用窗口是
# [0.19, 0.21]，取下界以尽量保留搬运行程。改动前后必须重跑 feasibility/probe_scene.py。
BLOCK_SLOT_Y_M = 0.19
BLOCK_SLOTS_M = tuple(
    (x, BLOCK_SLOT_Y_M) for x in (-0.18, -0.09, 0.00, 0.09, 0.18)
)

# 盒资产组合白名单（不约束空间位置）：大 / 中中 / 中小小 / 大小；禁止大中。
BOX_CONFIG_WHITELIST = (
    ("large",),
    ("medium",),
    ("small",),
    ("medium", "medium"),
    ("large", "small"),
    ("medium", "small"),
    ("small", "small"),
    ("medium", "small", "small"),
    ("small", "small", "small"),
)


# --------------------------------------------------------------------------------------
# 子任务判别（明确成文的谓词）；classify_targets 返回全部命中的子任务。
# --------------------------------------------------------------------------------------


def _placed(targets: dict[str, str | None]) -> dict[str, str]:
    return {bid: tid for bid, tid in targets.items() if tid is not None}


def _is_place_all(scene: dict, targets: dict) -> bool:  # T1：全部放入，无留桌
    placed = _placed(targets)
    return len(placed) >= 1 and len(placed) == len(targets)


def _is_color_match(scene: dict, targets: dict) -> bool:  # T2：每个放置块与盒同色
    box_color = {b["id"]: b["color"] for b in scene["boxes"]}
    blk_color = {b["id"]: b["color"] for b in scene["blocks"]}
    placed = _placed(targets)
    return len(placed) >= 1 and all(blk_color[bid] == box_color[tid] for bid, tid in placed.items())


def _is_color_mismatch(scene: dict, targets: dict) -> bool:  # T3：每个放置块与盒异色
    box_color = {b["id"]: b["color"] for b in scene["boxes"]}
    blk_color = {b["id"]: b["color"] for b in scene["blocks"]}
    placed = _placed(targets)
    return len(placed) >= 1 and all(blk_color[bid] != box_color[tid] for bid, tid in placed.items())


def _is_by_shape(scene: dict, targets: dict) -> bool:  # T4：同形状→同盒，且≥2 形状进≥2 盒
    blk_shape = {b["id"]: b["shape"] for b in scene["blocks"]}
    placed = _placed(targets)
    by_shape: dict[str, set[str]] = {}
    for bid, tid in placed.items():
        by_shape.setdefault(blk_shape[bid], set()).add(tid)
    if not by_shape or any(len(boxes) > 1 for boxes in by_shape.values()):
        return False
    boxes_used = {next(iter(boxes)) for boxes in by_shape.values()}
    return len(by_shape) >= 2 and len(boxes_used) >= 2


def _is_by_shape_color(scene: dict, targets: dict) -> bool:  # T5：形状与颜色两轴都参与判别
    blk = {b["id"]: b for b in scene["blocks"]}
    placed = _placed(targets)
    ids = list(placed)
    pairs = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]]
    shape_disc = any(
        blk[a]["shape"] == blk[b]["shape"] and blk[a]["color"] != blk[b]["color"] and placed[a] != placed[b]
        for a, b in pairs
    )
    color_disc = any(
        blk[a]["color"] == blk[b]["color"] and blk[a]["shape"] != blk[b]["shape"] and placed[a] != placed[b]
        for a, b in pairs
    )
    return shape_disc and color_disc


SUBTASK_PREDICATES: dict[str, Callable[[dict, dict], bool]] = {
    "T1": _is_place_all,
    "T2": _is_color_match,
    "T3": _is_color_mismatch,
    "T4": _is_by_shape,
    "T5": _is_by_shape_color,
}


def classify_targets(scene: dict, targets: dict[str, str | None]) -> list[str]:
    """返回该 targets 命中的全部子任务（空列表 = 未归类 / 基础放置）。scene 需为展开形式。"""
    return [sid for sid, pred in SUBTASK_PREDICATES.items() if pred(scene, targets)]


def enumerate_tasks(
    scene: dict,
    *,
    require_placed: bool = True,
    only_classified: bool = False,
) -> list[dict[str, Any]]:
    """一键枚举当前场景资产下所有合法 targets 组合（每块 → 某盒 或 留桌），并逐一分类。

    每块的选择空间 = {场上各盒} ∪ {留桌(None)}，笛卡尔积共 ``(盒数+1) ** 块数`` 种；桌面盒 ≤3、
    块 ≤5，故上限 4**5=1024，可穷举。合法性约束：

    - **盒容量**：放进某盒的块数 ≤ 该盒容量（大4/中3/小2）。
    - ``require_placed``：至少放置一块（去掉全留桌的空任务）。
    - ``only_classified``：只保留命中 ≥1 子任务的组合（其余为「未归类/基础放置」）。

    返回按「命中子任务数降序、放置块数降序」排序的 ``[{targets, subtasks, instruction}]``，
    每条 targets 唯一（笛卡尔积天然不重复）。
    """
    block_ids = [b["id"] for b in scene["blocks"]]
    box_ids = [b["id"] for b in scene["boxes"]]
    cap = {b["id"]: BOX_CAPACITY[b["size"]] for b in scene["boxes"]}
    choices: list[str | None] = [*box_ids, None]

    out: list[dict[str, Any]] = []
    for combo in itertools.product(choices, repeat=len(block_ids)):
        counts: dict[str, int] = {}
        for tid in combo:
            if tid is not None:
                counts[tid] = counts.get(tid, 0) + 1
        if any(counts[tid] > cap[tid] for tid in counts):
            continue
        if require_placed and not counts:
            continue
        targets = dict(zip(block_ids, combo, strict=True))
        subs = classify_targets(scene, targets)
        if only_classified and not subs:
            continue
        out.append(
            {"targets": targets, "subtasks": subs, "instruction": build_instruction(scene, targets)}
        )

    out.sort(key=lambda t: (-len(t["subtasks"]), -sum(v is not None for v in t["targets"].values())))
    return out


# --------------------------------------------------------------------------------------
# 加载 / 保存 / 指令生成（纯 Python，无 MuJoCo 依赖）
# --------------------------------------------------------------------------------------


def load_scenes(path: Path = SCENES_PATH) -> list[dict[str, Any]]:
    """读取 scenes.json，展开资产、现算每个 task 的 ``subtasks``（派生）与 ``instruction``。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    scenes = [expand_scene(item) for item in raw["scenes"]]
    for scene in scenes:
        for task in scene["tasks"]:
            task["subtasks"] = classify_targets(scene, task["targets"])
            task["instruction"] = build_instruction(scene, task["targets"])
    return scenes


def save_scenes(scenes: list[dict], path: Path = SCENES_PATH) -> None:
    """把展开形式的场景写回 scenes.json（原子写，只落权威字段）。"""
    payload = {"scenes": [collapse_scene(scene) for scene in scenes]}
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def get_scene(scene_id: str, path: Path = SCENES_PATH) -> dict[str, Any]:
    for scene in load_scenes(path):
        if scene["scene_id"] == scene_id:
            return scene
    raise KeyError(f"scene {scene_id!r} 不在 {path}")


def _block_phrase(block: dict) -> str:
    return f"{block['color']} {SHAPE_WORDS[block['shape']]}"


def _join_phrases(phrases: list[str]) -> str:
    if len(phrases) == 1:
        return phrases[0]
    if len(phrases) == 2:
        return f"{phrases[0]} and {phrases[1]}"
    return ", ".join(phrases[:-1]) + f", and {phrases[-1]}"


def build_instruction(scene: dict, targets: dict[str, str | None]) -> str:
    """由 targets 生成唯一显式指令：点名每块进哪个『尺寸+颜色』盒，留桌块单列。

    空盒（无块指向）故意不写进指令，作为纯视觉干扰项。scene 需为展开形式。
    """
    boxes = scene["boxes"]
    blocks = scene["blocks"]
    clauses: list[str] = []
    for box in boxes:
        members = [b for b in blocks if targets.get(b["id"]) == box["id"]]
        if not members:
            continue
        subject = _join_phrases([_block_phrase(b) for b in members])
        clauses.append(f"{subject} into the {box['size']} {box['color']} box")

    if not clauses:
        body = ""
    # 子句内部已用 "and" 连接多物块时，子句之间改用逗号，避免连续 and 无法断句。
    elif len(clauses) == 2 and any(" and " in clause for clause in clauses):
        body = f"{clauses[0]}, and {clauses[1]}"
    else:
        body = _join_phrases(clauses)
    text = f"Place {body}" if body else ""

    leftovers = [b for b in blocks if targets.get(b["id"]) is None]
    if leftovers:
        phrase = _join_phrases([_block_phrase(b) for b in leftovers])
        text += f", and leave {phrase} on the desk" if text else f"Leave {phrase} on the desk"
    return text


# --------------------------------------------------------------------------------------
# 场景校验（结构层面，轻量，无 MuJoCo）；scene 为展开形式
# --------------------------------------------------------------------------------------


def validate_scene(scene: dict) -> list[str]:
    """检查资产合法/唯一、盒摆放白名单、targets 合法性、盒容量。返回错误列表（空=通过）。"""
    errors: list[str] = []
    sid = scene.get("scene_id", "?")
    box_by_id = {b["id"]: b for b in scene["boxes"]}
    blk_by_id = {b["id"]: b for b in scene["blocks"]}
    if len(box_by_id) != len(scene["boxes"]):
        errors.append(f"{sid}: 盒 id 重复")
    if len(blk_by_id) != len(scene["blocks"]):
        errors.append(f"{sid}: 块 id 重复")
    for bid in box_by_id:
        if bid not in ALL_BOX_IDS:
            errors.append(f"{sid}: 未知盒 id {bid!r}")
    for bid in blk_by_id:
        if bid not in ALL_BLOCK_IDS:
            errors.append(f"{sid}: 未知块 id {bid!r}")
    if len(scene["blocks"]) > MAX_BLOCKS_PER_SCENE:
        errors.append(
            f"{sid}: 物块数 {len(scene['blocks'])} 超过当前规划器上限 "
            f"{MAX_BLOCKS_PER_SCENE}"
        )

    sizes = tuple(sorted(b["size"] for b in scene["boxes"]))
    if scene["boxes"] and sizes not in {tuple(sorted(c)) for c in BOX_CONFIG_WHITELIST}:
        errors.append(f"{sid}: 盒资产组合 {sizes} 不在白名单内")

    for index, task in enumerate(scene["tasks"]):
        tag = f"{sid}/task{index}"
        targets = task["targets"]
        if set(targets) != set(blk_by_id):
            errors.append(f"{tag}: targets 未覆盖全部物块或含未知块 id")
            continue
        counts: dict[str, int] = {}
        for bid, tid in targets.items():
            if tid is None:
                continue
            if tid not in box_by_id:
                errors.append(f"{tag}: 目标盒 {tid!r} 不存在")
                continue
            counts[tid] = counts.get(tid, 0) + 1
        for tid, n in counts.items():
            cap = BOX_CAPACITY[box_by_id[tid]["size"]]
            if n > cap:
                errors.append(f"{tag}: 盒 {tid} 放入 {n} 块超过容量 {cap}")
    return errors


def validate_catalog(scenes: list[dict]) -> list[str]:
    """Validate cross-scene invariants in addition to each scene itself."""
    errors: list[str] = []
    if len(scenes) > MAX_SCENES:
        errors.append(f"场景数 {len(scenes)} 超过上限 {MAX_SCENES}")
    ids = [scene["scene_id"] for scene in scenes]
    if len(set(ids)) != len(ids):
        errors.append("场景 id 重复")
    signatures: dict[tuple[tuple[str, ...], tuple[str, ...]], str] = {}
    for item in scenes:
        errors.extend(validate_scene(item))
        signature = (
            tuple(sorted(box["id"] for box in item["boxes"])),
            tuple(sorted(block["id"] for block in item["blocks"])),
        )
        if signature in signatures:
            errors.append(
                f"{item['scene_id']}: 资产集合与场景 {signatures[signature]} 重复"
            )
        else:
            signatures[signature] = item["scene_id"]
    return errors


# --------------------------------------------------------------------------------------
# 确定性布局 → MuJoCo env（惰性 import；需要 so101_nexus 仿真环境）
# --------------------------------------------------------------------------------------


def box_centers(sizes: list[str]) -> list[float]:
    """返回旧基线布局的盒中心；随机 episode 不调用此函数。"""
    widths = [BOX_OUTER_X_M[size] for size in sizes]
    gap = (2 * DESK_HALF_X_M - sum(widths)) / (len(widths) + 1)
    centers: list[float] = []
    cursor = -DESK_HALF_X_M + gap
    for width in widths:
        centers.append(round(cursor + width / 2.0, 4))
        cursor += width + gap
    return centers


@dataclass
class DeskEnv:
    model: "mujoco.MjModel"
    data: "mujoco.MjData"
    boxes: tuple["BoxInstance", ...]
    blocks: tuple["BlockInstance", ...]
    scene: dict[str, Any]
    instance: "SceneInstance | None" = None
    _camera_renderer: Any = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        from tasks.common.scene_base import reset_task_data

        reset_task_data(self.model, self.data)

    def evaluate(self, targets: dict[str, str | None]) -> dict:
        return evaluate(self, targets)

    def render_cameras(self) -> dict:
        from tasks.common.scene_base import TaskCameraRenderer

        if self._camera_renderer is None:
            self._camera_renderer = TaskCameraRenderer(self.model)
        return self._camera_renderer.render(self.data)

    def close(self) -> None:
        if self._camera_renderer is not None:
            self._camera_renderer.close()
            self._camera_renderer = None


def make_env(
    scene: dict | SceneInstance,
    *,
    instance: SceneInstance | None = None,
) -> DeskEnv:
    """Compile a deterministic template or an exact randomized instance.

    ``make_env(instance)`` resolves a saved catalog template by ``scene_id``.
    ``make_env(scene, instance=instance)`` also supports an unsaved Web draft.
    """
    import mujoco

    from tasks.assets.desk.model import BLOCK_SPECS, BlockInstance, BoxInstance, compile_model
    from tasks.desk01.layout import SceneInstance

    if isinstance(scene, SceneInstance):
        if instance is not None:
            raise ValueError("instance was provided twice")
        instance = scene
        scene = get_scene(instance.scene_id)
    elif instance is not None and instance.scene_id != scene["scene_id"]:
        raise ValueError(
            f"instance scene_id={instance.scene_id!r} does not match "
            f"{scene['scene_id']!r}"
        )

    if instance is None:
        sizes = [b["size"] for b in scene["boxes"]]
        centers = box_centers(sizes)
        boxes = tuple(
            BoxInstance(
                name=b["id"],
                kind=b["size"],
                center_xy=(cx, BOX_Y_M),
                color=b["color"],
            )
            for b, cx in zip(scene["boxes"], centers, strict=True)
        )
        blocks = tuple(
            BlockInstance(
                name=b["id"],
                shape=b["shape"],
                center_m=(
                    BLOCK_SLOTS_M[i][0],
                    BLOCK_SLOTS_M[i][1],
                    float(BLOCK_SPECS[b["shape"]]["extent_m"][2] / 2.0),
                ),
                color=b["color"],
            )
            for i, b in enumerate(scene["blocks"])
        )
    else:
        box_poses = {placement.asset_id: placement for placement in instance.boxes}
        block_poses = {placement.asset_id: placement for placement in instance.blocks}
        boxes = tuple(
            BoxInstance(
                name=b["id"],
                kind=b["size"],
                center_xy=tuple(box_poses[b["id"]].center_m[:2]),
                color=b["color"],
                yaw_rad=box_poses[b["id"]].yaw_rad,
            )
            for b in scene["boxes"]
        )
        blocks = tuple(
            BlockInstance(
                name=b["id"],
                shape=b["shape"],
                center_m=tuple(block_poses[b["id"]].center_m),
                color=b["color"],
                yaw_rad=block_poses[b["id"]].yaw_rad,
            )
            for b in scene["blocks"]
        )
    model = compile_model(TASK_NAME, boxes, blocks)
    data = mujoco.MjData(model)
    from tasks.common.scene_base import reset_task_data

    reset_task_data(model, data)
    return DeskEnv(
        model=model,
        data=data,
        boxes=boxes,
        blocks=blocks,
        scene=scene,
        instance=instance,
    )


def evaluate(env: DeskEnv, targets: dict[str, str | None]) -> dict:
    """通用成功判据：目标放稳进盒；其余物块释放并稳定留在桌面。"""
    from tasks.desk01.success import placement_metrics

    metrics = placement_metrics(env.model, env.data, env.boxes, env.blocks)
    box_names = [box.name for box in env.boxes]
    per_block: dict[str, bool] = {}
    for block in env.blocks:
        target = targets.get(block.name)
        if target is None:
            representative = metrics[block.name][box_names[0]]
            per_block[block.name] = bool(
                not any(
                    metrics[block.name][name]["in_box"]
                    for name in box_names
                )
                and representative["table_contact"]
                and representative["released"]
                and representative["stable"]
                and not representative["robot_contact"]
            )
        else:
            per_block[block.name] = bool(metrics[block.name][target]["in_box"])
    return {
        "success": all(per_block.values()),
        "num_blocks": len(env.blocks),
        "num_correct": int(sum(per_block.values())),
        "per_block": per_block,
        "placement_metrics": metrics,
    }


# --------------------------------------------------------------------------------------
# CLI：列出全部 (场景 × 任务) 的指令与派生子任务，并跑结构校验（无 MuJoCo）
# --------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, default=SCENES_PATH)
    parser.add_argument("--enumerate", metavar="SCENE_ID", help="一键枚举该场景所有合法任务组合")
    parser.add_argument("--all", action="store_true", help="配合 --enumerate：连未归类组合一并列出")
    args = parser.parse_args()

    if args.enumerate:
        scene = get_scene(args.enumerate, args.scenes)
        combos = enumerate_tasks(scene, only_classified=not args.all)
        per_subtask: dict[str, int] = {sid: 0 for sid in SUBTASKS}
        for task in combos:
            for sid in task["subtasks"]:
                per_subtask[sid] += 1
        head = "全部合法组合" if args.all else "命中子任务的组合"
        print(f"[{scene['scene_id']}] {head}：{len(combos)} 条")
        print("每子任务命中：" + ", ".join(f"{sid}={per_subtask[sid]}" for sid in SUBTASKS))
        for task in combos:
            tags = "+".join(task["subtasks"]) or "未归类"
            print(f"    [{tags}] {task['instruction']}")
        return

    scenes = load_scenes(args.scenes)

    all_errors: list[str] = []
    coverage: dict[str, int] = {sid: 0 for sid in SUBTASKS}
    unclassified = 0
    for scene in scenes:
        all_errors.extend(validate_scene(scene))
        for task in scene["tasks"]:
            if not task["subtasks"]:
                unclassified += 1
            for sid in task["subtasks"]:
                coverage[sid] = coverage.get(sid, 0) + 1

    for scene in scenes:
        assets = (
            " | 盒: " + ", ".join(b["id"] for b in scene["boxes"])
            + " | 块: " + ", ".join(b["id"] for b in scene["blocks"])
        )
        print(f"[{scene['scene_id']}]{assets}  (任务数 {len(scene['tasks'])})")
        for task in scene["tasks"]:
            tags = "+".join(task["subtasks"]) or "未归类"
            print(f"    [{tags}] {task['instruction']}")

    print(
        "\n子任务覆盖：" + ", ".join(f"{sid}={coverage[sid]}" for sid in SUBTASKS)
        + f", 未归类={unclassified}"
    )
    missing = [sid for sid, n in coverage.items() if n == 0]
    if missing:
        print(f"⚠️  未覆盖子任务：{missing}")
    if all_errors:
        print("\n校验错误：")
        for err in all_errors:
            print(f"  - {err}")
        raise SystemExit(1)
    print("结构校验通过。")


if __name__ == "__main__":
    main()
