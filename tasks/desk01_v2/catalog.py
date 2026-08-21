"""DESK01 目录、任务语义和指令的唯一纯 Python 数据源。

设计要点（做减法）：

- **场景 = 一组固定盒资产 + 一组任务**。通常物块在场景级共享；当同一逻辑大场景的任务
  会替换物块（当前为 D4）时，task 用可选 ``blocks`` 声明该任务实际加载的物块。
- 形式化数据在 ``data/scenes.json``（单个 JSON，``{"scenes": [...]}``）：
  资产用**规范 id**（盒 = ``size_color``、块 = ``shape_color``，全局唯一）写成字符串数组，
  属性由本文件的目录反查；任务只存 ``targets``（块 id → 盒 id 或 ``null`` 留桌）。
  **子任务由 ``classify_targets`` 从 ``targets`` 自动派生，不入库**；**坐标不入库**，由布局函数算。
- 指令一律**显式点名目标盒（尺寸 + 颜色）**，由 ``targets`` 套模板生成，全子任务共用。
- 成功判据**通用**：每个放置块在其 ``targets`` 指定盒内、留桌块不在任何盒里；由
  ``tasks/desk01_v2/success.py::placement_metrics`` 支撑，无子任务专属逻辑。

本模块不导入 MuJoCo；可用 ``python -m tasks.desk01_v2 catalog`` 独立校验。
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any, Callable, NotRequired, TypedDict

HERE = Path(__file__).resolve().parent
SCENES_PATH = HERE / "data" / "scenes.json"

TASK_NAME = "desk01_v2"
MAX_SCENES = 10
MAX_BLOCKS_PER_SCENE = 5


class BoxSpec(TypedDict):
    id: str
    size: str
    color: str


class BlockSpec(TypedDict):
    id: str
    shape: str
    color: str


class TaskSpec(TypedDict):
    targets: dict[str, str | None]
    blocks: NotRequired[list[BlockSpec]]
    subtasks: NotRequired[list[str]]
    instruction: NotRequired[str]


class SceneSpec(TypedDict):
    scene_id: str
    boxes: list[BoxSpec]
    blocks: list[BlockSpec]
    tasks: list[TaskSpec]


# 成功判据的声明式说明；权威实现在 environment.py，度量在 success.py。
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

SHAPE_WORDS = {
    "cube": "cube",
    "cuboid": "rectangular block",
    "l_block": "L-shaped block",
}

# --------------------------------------------------------------------------------------
# 资产目录与规范 id（盒 = size_color、块 = shape_color，全局唯一）
# --------------------------------------------------------------------------------------

BOX_COLORS = ("red", "yellow", "blue")
BLOCK_COLORS = ("red", "yellow", "blue", "green", "black", "white")
ASSET_SIZES = ("large", "medium", "small")
ASSET_SHAPES = ("cube", "cuboid", "l_block")

ALL_BOX_IDS = tuple(f"{size}_{color}" for size in ASSET_SIZES for color in BOX_COLORS)
ALL_BLOCK_IDS = tuple(
    f"{shape}_{color}" for shape in ASSET_SHAPES for color in BLOCK_COLORS
)


def box_attrs(box_id: str) -> BoxSpec:
    """规范盒 id → {id, size, color}。id 形如 ``large_red``。"""
    size, color = box_id.rsplit(
        "_", 1
    )  # color 无下划线，size 可能有（无）——rsplit 稳妥
    if size not in ASSET_SIZES or color not in BOX_COLORS:
        raise ValueError(f"非法盒 id: {box_id!r}")
    return {"id": box_id, "size": size, "color": color}


def block_attrs(block_id: str) -> BlockSpec:
    """规范块 id → {id, shape, color}。id 形如 ``cube_red`` / ``l_block_yellow``。"""
    shape, color = block_id.rsplit(
        "_", 1
    )  # l_block 含下划线，故用 rsplit 只切最后一段颜色
    if shape not in ASSET_SHAPES or color not in BLOCK_COLORS:
        raise ValueError(f"非法块 id: {block_id!r}")
    return {"id": block_id, "shape": shape, "color": color}


def expand_scene(raw: dict[str, Any]) -> SceneSpec:
    """把 scenes.json 里的原始场景（资产为规范 id 数组）展开成内部对象形式。"""
    tasks: list[TaskSpec] = []
    for raw_task in raw["tasks"]:
        task: TaskSpec = {"targets": dict(raw_task["targets"])}
        if "blocks" in raw_task:
            task["blocks"] = [block_attrs(bid) for bid in raw_task["blocks"]]
        tasks.append(task)
    return {
        "scene_id": raw["id"],
        "boxes": [box_attrs(bid) for bid in raw["boxes"]],
        "blocks": [block_attrs(bid) for bid in raw.get("blocks", [])],
        "tasks": tasks,
    }


def collapse_scene(scene: SceneSpec) -> dict[str, Any]:
    """内部对象形式 → scenes.json 原始形式（只保留权威字段：资产 id + targets）。"""
    raw: dict[str, Any] = {
        "id": scene["scene_id"],
        "boxes": [b["id"] for b in scene["boxes"]],
        "tasks": [],
    }
    if scene["blocks"]:
        raw["blocks"] = [b["id"] for b in scene["blocks"]]
    for task in scene["tasks"]:
        raw_task: dict[str, Any] = {"targets": task["targets"]}
        if "blocks" in task:
            raw_task["blocks"] = [block["id"] for block in task["blocks"]]
        raw["tasks"].append(raw_task)
    return raw


def task_blocks(scene: dict, task_index: int) -> list[BlockSpec]:
    """Return the assets active for one task in a logical DESK01 scene."""
    if not 0 <= task_index < len(scene["tasks"]):
        raise IndexError(
            f"task index {task_index} is outside scene {scene['scene_id']}"
        )
    task = scene["tasks"][task_index]
    return list(task.get("blocks", scene["blocks"]))


def scene_for_task(scene: dict, task_index: int) -> SceneSpec:
    """Materialize the task-specific asset set while preserving its scene id."""
    return {
        **scene,
        "blocks": task_blocks(scene, task_index),
    }


def _blocks_for_targets(scene: dict, targets: dict[str, str | None]) -> list[BlockSpec]:
    known = {
        block["id"]: block
        for block in (
            *scene.get("blocks", []),
            *(block for task in scene["tasks"] for block in task.get("blocks", [])),
        )
    }
    return [known.get(block_id, block_attrs(block_id)) for block_id in targets]


BOX_OUTER_X_M = {"large": 0.300, "medium": 0.200, "small": 0.100}
BOX_OUTER_Y_M = {"large": 0.200, "medium": 0.200, "small": 0.100}
BOX_CAPACITY = {"large": 4, "medium": 3, "small": 2}
BLOCK_EXTENT_XY_M = {
    "cube": (0.030, 0.030),
    "cuboid": (0.030, 0.050),
    "l_block": (0.060, 0.080),
}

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
    blk_color = {b["id"]: b["color"] for b in _blocks_for_targets(scene, targets)}
    placed = _placed(targets)
    return len(placed) >= 1 and all(
        blk_color[bid] == box_color[tid] for bid, tid in placed.items()
    )


def _is_color_mismatch(scene: dict, targets: dict) -> bool:  # T3：每个放置块与盒异色
    box_color = {b["id"]: b["color"] for b in scene["boxes"]}
    blk_color = {b["id"]: b["color"] for b in _blocks_for_targets(scene, targets)}
    placed = _placed(targets)
    return len(placed) >= 1 and all(
        blk_color[bid] != box_color[tid] for bid, tid in placed.items()
    )


def _is_by_shape(
    scene: dict, targets: dict
) -> bool:  # T4：同形状→同盒，且≥2 形状进≥2 盒
    blk_shape = {b["id"]: b["shape"] for b in _blocks_for_targets(scene, targets)}
    placed = _placed(targets)
    by_shape: dict[str, set[str]] = {}
    for bid, tid in placed.items():
        by_shape.setdefault(blk_shape[bid], set()).add(tid)
    if not by_shape or any(len(boxes) > 1 for boxes in by_shape.values()):
        return False
    boxes_used = {next(iter(boxes)) for boxes in by_shape.values()}
    return len(by_shape) >= 2 and len(boxes_used) >= 2


def _is_by_shape_color(
    scene: dict, targets: dict
) -> bool:  # T5：形状与颜色两轴都参与判别
    blk = {b["id"]: b for b in _blocks_for_targets(scene, targets)}
    placed = _placed(targets)
    ids = list(placed)
    pairs = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1 :]]
    shape_disc = any(
        blk[a]["shape"] == blk[b]["shape"]
        and blk[a]["color"] != blk[b]["color"]
        and placed[a] != placed[b]
        for a, b in pairs
    )
    color_disc = any(
        blk[a]["color"] == blk[b]["color"]
        and blk[a]["shape"] != blk[b]["shape"]
        and placed[a] != placed[b]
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
            {
                "targets": targets,
                "subtasks": subs,
                "instruction": build_instruction(scene, targets),
            }
        )

    out.sort(
        key=lambda t: (
            -len(t["subtasks"]),
            -sum(v is not None for v in t["targets"].values()),
        )
    )
    return out


# --------------------------------------------------------------------------------------
# 加载 / 保存 / 指令生成（纯 Python，无 MuJoCo 依赖）
# --------------------------------------------------------------------------------------


def load_scenes(path: Path = SCENES_PATH) -> list[SceneSpec]:
    """读取 scenes.json，展开资产、现算每个 task 的 ``subtasks``（派生）与 ``instruction``。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    scenes = [expand_scene(item) for item in raw["scenes"]]
    for scene in scenes:
        for task in scene["tasks"]:
            task["subtasks"] = classify_targets(scene, task["targets"])
            task["instruction"] = build_instruction(scene, task["targets"])
    return scenes


def save_scenes(scenes: list[SceneSpec], path: Path = SCENES_PATH) -> None:
    """把展开形式的场景写回 scenes.json（原子写，只落权威字段）。"""
    payload = {"scenes": [collapse_scene(scene) for scene in scenes]}
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def get_scene(scene_id: str, path: Path = SCENES_PATH) -> SceneSpec:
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
    blocks = _blocks_for_targets(scene, targets)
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
        text += (
            f", and leave {phrase} on the desk"
            if text
            else f"Leave {phrase} on the desk"
        )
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
        blocks = task.get("blocks", scene["blocks"])
        task_block_by_id = {block["id"]: block for block in blocks}
        if len(task_block_by_id) != len(blocks):
            errors.append(f"{tag}: 物块 id 重复")
        for bid in task_block_by_id:
            if bid not in ALL_BLOCK_IDS:
                errors.append(f"{tag}: 未知物块 id {bid!r}")
        if len(blocks) > MAX_BLOCKS_PER_SCENE:
            errors.append(
                f"{tag}: 物块数 {len(blocks)} 超过当前规划器上限 {MAX_BLOCKS_PER_SCENE}"
            )
        targets = task["targets"]
        if set(targets) != set(task_block_by_id):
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


__all__ = [
    "ALL_BLOCK_IDS",
    "ALL_BOX_IDS",
    "BLOCK_COLORS",
    "BLOCK_EXTENT_XY_M",
    "BOX_CAPACITY",
    "BOX_CONFIG_WHITELIST",
    "BOX_COLORS",
    "BOX_OUTER_X_M",
    "BOX_OUTER_Y_M",
    "MAX_BLOCKS_PER_SCENE",
    "MAX_SCENES",
    "SCENES_PATH",
    "BlockSpec",
    "BoxSpec",
    "SceneSpec",
    "SUBTASKS",
    "TASK_NAME",
    "TaskSpec",
    "block_attrs",
    "box_attrs",
    "build_instruction",
    "classify_targets",
    "collapse_scene",
    "enumerate_tasks",
    "expand_scene",
    "get_scene",
    "load_scenes",
    "save_scenes",
    "scene_for_task",
    "task_blocks",
    "validate_catalog",
    "validate_scene",
]
