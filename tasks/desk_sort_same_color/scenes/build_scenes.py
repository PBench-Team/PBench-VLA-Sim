"""确定性生成 desk_sort_same_color 的 50 个任务场景定义。

产出三个文件（默认写在本目录）：

- ``scenes.jsonl``  机器可读场景配置，供 scene.py / 专家脚本 / 成功判据消费；
- ``tasks.jsonl``   LeRobot 数据集用的 ``{"task_index", "task"}``，与 scenes.jsonl 逐行对应；
- ``SCENES.md``     中文核对表，人工过一遍用。

场景骨架（盒子配置 / 物块数 / 匹配类型 / 是否含同色多物块组）是**手工配额表**，
保证边缘分布精确命中；颜色与形状由 seeded RNG 在硬约束下填充，并按 SKU 使用次数做均衡。

用法::

    uv run --project "$SO101_NEXUS_ROOT" --package so101-nexus-mujoco python tasks/desk_sort_same_color/scenes/build_scenes.py

"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------------------
# 资产常量（与 tasks/assets/desk/model.py 保持一致）
# --------------------------------------------------------------------------------------

BOX_OUTER_X_M = {"large": 0.300, "medium": 0.200, "small": 0.100}
BOX_Y_M = 0.35
DESK_HALF_X_M = 0.225

COLORS = ("red", "yellow", "blue")
SHAPES = ("cube", "cuboid", "l_block")

SHAPE_WORDS = {"cube": "cube", "cuboid": "rectangular block", "l_block": "L-shaped block"}

# ⚠️ 假设值，尚未通过 S2 物理探针验证：每个盒子最多容纳多少个物块。
# 探针给出真值后改这里并重跑本脚本即可。
BOX_CAPACITY = {"large": 3, "medium": 2, "small": 1}

# 物块出生槽位（前排，交错排布避免 L 形块互相压边）。同为 S2 待验证的临时值。
BLOCK_SLOTS_M = ((-0.12, 0.16), (-0.03, 0.22), (0.06, 0.16), (0.15, 0.22))

# 桌面盒子摆放白名单：你给的规则穷举，不做面积预算式推导。
BOX_CONFIG_WHITELIST = {
    ("large",),
    ("medium",),
    ("small",),
    ("medium", "medium"),
    ("large", "small"),
    ("medium", "small"),
    ("small", "small"),
    ("medium", "small", "small"),
}

MATCH_TYPES = ("full", "leftover", "partial_empty", "both")

# 场景指纹撞车时的最大重采样次数。
MAX_RESAMPLE = 200

# --------------------------------------------------------------------------------------
# 50 条场景骨架：(盒子配置, 物块数, 匹配类型, 是否要求出现同色多物块组)
#
# 匹配类型语义：
#   full           每个物块都有同色盒且每个盒都有物块 —— 无干扰项
#   leftover       每个盒都有物块，但存在无匹配盒的余块（必须留在桌面）
#   partial_empty  每个物块都有匹配盒，但存在无匹配物块的空盒
#   both           同时存在余块和空盒
#
# 结构性事实：只有 3 种颜色 + 盒色互不相同（无歧义约束）=> 3 个盒子会用光所有颜色，
# 因此 3 盒场景不可能有余块，只能是 full / partial_empty。
# --------------------------------------------------------------------------------------

SKELETONS: tuple[tuple[tuple[str, ...], int, str, bool], ...] = (
    # ---- 单盒 14 条（单盒不可能有空盒，否则场景无任何匹配）----
    (("small",), 1, "full", False),
    (("small",), 2, "leftover", False),
    (("small",), 3, "leftover", False),
    (("small",), 2, "leftover", False),
    (("medium",), 1, "full", False),
    (("medium",), 2, "full", True),
    (("medium",), 2, "leftover", False),
    (("medium",), 3, "leftover", True),
    (("medium",), 2, "leftover", False),
    (("large",), 1, "full", False),
    (("large",), 2, "full", True),
    (("large",), 3, "full", True),
    (("large",), 2, "leftover", False),
    (("large",), 3, "leftover", True),
    # ---- 双盒 26 条 ----
    (("medium", "medium"), 2, "full", False),
    (("medium", "medium"), 2, "both", False),
    (("medium", "medium"), 3, "full", True),
    (("medium", "medium"), 3, "leftover", False),
    (("medium", "medium"), 3, "both", False),
    (("medium", "medium"), 4, "full", True),
    (("medium", "medium"), 2, "partial_empty", False),
    (("large", "small"), 2, "full", False),
    (("large", "small"), 3, "full", True),
    (("large", "small"), 3, "leftover", False),
    (("large", "small"), 4, "leftover", True),
    (("large", "small"), 4, "leftover", False),
    (("large", "small"), 3, "both", False),
    (("large", "small"), 1, "partial_empty", False),
    (("medium", "small"), 2, "full", False),
    (("medium", "small"), 3, "full", True),
    (("medium", "small"), 3, "leftover", False),
    (("medium", "small"), 4, "leftover", False),
    (("medium", "small"), 1, "partial_empty", False),
    (("medium", "small"), 2, "both", False),
    (("small", "small"), 2, "full", False),
    (("small", "small"), 3, "leftover", False),
    (("small", "small"), 4, "leftover", False),
    (("small", "small"), 2, "both", False),
    (("small", "small"), 3, "both", False),
    (("small", "small"), 1, "partial_empty", False),
    # ---- 三盒 10 条（只能 full / partial_empty）----
    (("medium", "small", "small"), 3, "full", False),
    (("medium", "small", "small"), 3, "full", False),
    (("medium", "small", "small"), 4, "full", True),
    (("medium", "small", "small"), 2, "partial_empty", False),
    (("medium", "small", "small"), 2, "partial_empty", False),
    (("medium", "small", "small"), 3, "full", False),
    (("medium", "small", "small"), 3, "full", False),
    (("medium", "small", "small"), 2, "partial_empty", False),
    (("medium", "small", "small"), 3, "partial_empty", True),
    (("medium", "small", "small"), 3, "full", False),
)


# --------------------------------------------------------------------------------------
# 结构枚举：给定骨架，枚举所有满足匹配类型和容量的 (填充盒集合, 每盒物块数, 余块数)
# --------------------------------------------------------------------------------------


def enumerate_structures(
    box_kinds: tuple[str, ...],
    n_blocks: int,
    match_type: str,
    needs_same_color: bool,
) -> list[tuple[tuple[int, ...], tuple[int, ...], int]]:
    """返回所有合法结构 ``(filled_box_indices, per_box_counts, n_leftover)``。"""
    n_boxes = len(box_kinds)
    caps = [BOX_CAPACITY[kind] for kind in box_kinds]
    # 余块只能使用未被盒子占用的颜色，每种颜色最多 3 个物块（3 种形状各一）。
    max_leftover = (len(COLORS) - n_boxes) * len(SHAPES)

    out: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []
    for mask in range(1, 1 << n_boxes):
        filled = tuple(i for i in range(n_boxes) if mask >> i & 1)
        n_empty = n_boxes - len(filled)
        if match_type in ("full", "leftover") and n_empty != 0:
            continue
        if match_type in ("partial_empty", "both") and n_empty == 0:
            continue

        for counts in product(*(range(1, caps[i] + 1) for i in filled)):
            n_leftover = n_blocks - sum(counts)
            if match_type in ("full", "partial_empty") and n_leftover != 0:
                continue
            if match_type in ("leftover", "both") and n_leftover < 1:
                continue
            if n_leftover < 0 or n_leftover > max_leftover:
                continue
            if needs_same_color and max(counts) < 2:
                continue
            out.append((filled, counts, n_leftover))
    return out


def enumerate_leftover_splits(n_leftover: int, n_free_colors: int) -> list[tuple[int, ...]]:
    """把余块数拆到未使用的颜色上，每种颜色最多 3 个（形状互不相同）。"""
    if n_free_colors == 0:
        return [()] if n_leftover == 0 else []
    return [
        combo
        for combo in product(range(len(SHAPES) + 1), repeat=n_free_colors)
        if sum(combo) == n_leftover
    ]


# --------------------------------------------------------------------------------------
# 填充：颜色 / 形状 / 位置
# --------------------------------------------------------------------------------------


def pick_shapes(color: str, count: int, usage: Counter, rng: random.Random) -> list[str]:
    """为某颜色挑 ``count`` 个互不相同的形状，优先挑该 SKU 用得最少的。"""
    order = list(SHAPES)
    rng.shuffle(order)
    order.sort(key=lambda shape: usage[(color, shape)])
    chosen = order[:count]
    for shape in chosen:
        usage[(color, shape)] += 1
    return chosen


def box_layout(box_kinds: tuple[str, ...]) -> tuple[list[float], float]:
    """把盒子沿桌面后排从左到右等间隙排开，返回中心 x 列表和最小间隙。"""
    widths = [BOX_OUTER_X_M[kind] for kind in box_kinds]
    gap = (2 * DESK_HALF_X_M - sum(widths)) / (len(widths) + 1)
    centers: list[float] = []
    cursor = -DESK_HALF_X_M + gap
    for width in widths:
        centers.append(round(cursor + width / 2.0, 4))
        cursor += width + gap
    return centers, round(gap, 4)


def scene_config_key(scene: dict) -> tuple:
    """场景的去重指纹：盒子集合 + 物块及其目标（忽略左右顺序和出生槽位）。"""
    return (
        tuple(sorted((b["kind"], b["color"]) for b in scene["boxes"])),
        tuple(sorted((b["color"], b["shape"], b["target_box"]) for b in scene["blocks"])),
    )


def build_scene(
    index: int,
    skeleton: tuple[tuple[str, ...], int, str, bool],
    rng: random.Random,
    usage: Counter,
) -> tuple[dict, Counter]:
    """构造一个场景。``usage`` 不被就地修改，返回更新后的副本由调用方提交。"""
    usage = usage.copy()
    box_kinds, n_blocks, match_type, needs_same_color = skeleton

    if tuple(sorted(box_kinds)) not in {tuple(sorted(c)) for c in BOX_CONFIG_WHITELIST}:
        raise ValueError(f"scene {index}: 盒子配置 {box_kinds} 不在桌面白名单内")

    # 先打乱盒子左右顺序（避免尺寸/颜色与空间位置绑定），再按打乱后的顺序枚举结构，
    # 否则 filled 索引会对应到错误的盒尺寸，容量约束形同虚设。
    kinds = list(box_kinds)
    rng.shuffle(kinds)
    kinds_t = tuple(kinds)
    centers, min_gap = box_layout(kinds_t)

    structures = enumerate_structures(kinds_t, n_blocks, match_type, needs_same_color)
    if not structures:
        raise ValueError(
            f"scene {index}: 骨架 {box_kinds} n={n_blocks} {match_type} "
            f"same_color={needs_same_color} 无可行结构"
        )
    filled, counts, n_leftover = rng.choice(structures)

    box_colors = rng.sample(COLORS, len(kinds_t))
    free_colors = [color for color in COLORS if color not in box_colors]

    splits = enumerate_leftover_splits(n_leftover, len(free_colors))
    if not splits:
        raise ValueError(f"scene {index}: 余块数 {n_leftover} 无法分配到 {free_colors}")
    split = rng.choice(splits)

    boxes = [
        {
            "name": f"box_{color}",
            "kind": kind,
            "color": color,
            "center_xy_m": [center, BOX_Y_M],
            "capacity": BOX_CAPACITY[kind],
        }
        for kind, color, center in zip(kinds_t, box_colors, centers, strict=True)
    ]

    blocks: list[dict] = []
    per_box_count = dict(zip(filled, counts, strict=True))
    for box_index, count in per_box_count.items():
        color = box_colors[box_index]
        for shape in pick_shapes(color, count, usage, rng):
            blocks.append(
                {
                    "shape": shape,
                    "color": color,
                    "target_box": boxes[box_index]["name"],
                }
            )
    for color, count in zip(free_colors, split, strict=True):
        for shape in pick_shapes(color, count, usage, rng):
            blocks.append({"shape": shape, "color": color, "target_box": None})

    rng.shuffle(blocks)
    for slot, block in enumerate(blocks):
        block["name"] = f"block_{slot}_{block['shape']}"
        block["slot"] = slot
        block["center_xy_m"] = list(BLOCK_SLOTS_M[slot])
    blocks = [
        {
            "name": b["name"],
            "shape": b["shape"],
            "color": b["color"],
            "slot": b["slot"],
            "center_xy_m": b["center_xy_m"],
            "target_box": b["target_box"],
        }
        for b in blocks
    ]

    empty_boxes = [box["name"] for box in boxes if box["name"] not in {
        b["target_box"] for b in blocks
    }]
    leftover_blocks = [b["name"] for b in blocks if b["target_box"] is None]
    group_sizes = Counter(b["target_box"] for b in blocks if b["target_box"])

    scene = {
        "scene_id": f"S{index:03d}",
        "task_index": index,
        "match_type": match_type,
        "box_config": list(kinds_t),
        "num_boxes": len(boxes),
        "num_blocks": len(blocks),
        "num_placed": len(blocks) - len(leftover_blocks),
        "has_same_color_group": bool(group_sizes and max(group_sizes.values()) >= 2),
        "empty_boxes": empty_boxes,
        "leftover_blocks": leftover_blocks,
        "min_box_gap_m": min_gap,
        "boxes": boxes,
        "blocks": blocks,
        "instruction": "",  # 稍后填
    }
    return scene, usage


# --------------------------------------------------------------------------------------
# 指令文本（对齐 desk_place_all 风格：物块不带冠词也不带尺寸，盒子带 "the <size> <color> box"）
# --------------------------------------------------------------------------------------


def block_phrase(block: dict) -> str:
    return f"{block['color']} {SHAPE_WORDS[block['shape']]}"


def join_phrases(phrases: list[str]) -> str:
    if len(phrases) == 1:
        return phrases[0]
    if len(phrases) == 2:
        return f"{phrases[0]} and {phrases[1]}"
    return ", ".join(phrases[:-1]) + f", and {phrases[-1]}"


def make_instruction(scene: dict) -> str:
    by_box = {box["name"]: box for box in scene["boxes"]}
    clauses: list[str] = []
    for box in scene["boxes"]:
        members = [b for b in scene["blocks"] if b["target_box"] == box["name"]]
        if not members:
            continue  # 空盒故意不写进指令，让它保持为纯视觉干扰项
        subject = join_phrases([block_phrase(b) for b in members])
        target = f"the {by_box[box['name']]['kind']} {box['color']} box"
        clauses.append(f"{subject} into {target}")

    # 子句内部已经用 "and" 连接同色多物块时，子句之间必须用逗号分隔，
    # 否则 "A and B into X and C and D into Y" 这种连续 and 无法断句。
    if len(clauses) == 2 and any(" and " in clause for clause in clauses):
        body = f"{clauses[0]}, and {clauses[1]}"
    else:
        body = join_phrases(clauses)
    text = f"Place {body}"
    leftovers = [b for b in scene["blocks"] if b["target_box"] is None]
    if leftovers:
        text += f", and leave {join_phrases([block_phrase(b) for b in leftovers])} on the desk"
    return text


# --------------------------------------------------------------------------------------
# 落盘
# --------------------------------------------------------------------------------------


def write_scenes_md(scenes: list[dict], path: Path) -> None:
    size_cn = {"large": "大", "medium": "中", "small": "小"}
    shape_cn = {"cube": "立方体", "cuboid": "长方体", "l_block": "L方体"}
    color_cn = {"red": "红", "yellow": "黄", "blue": "蓝"}
    match_cn = {
        "full": "全匹配",
        "leftover": "部分-有余块",
        "partial_empty": "部分-有空盒",
        "both": "双重干扰",
    }

    lines = [
        "# desk_sort_same_color 场景核对表",
        "",
        "由 `build_scenes.py` 生成，请勿手改；改配额或容量假设后重跑脚本。",
        "",
        "> ⚠️ 盒容量 `大=3 / 中=2 / 小=1` 与物块出生槽位均为**待 S2 探针验证的假设值**。",
        "",
        "| # | 匹配类型 | 盒子（左→右） | 物块 → 目标 | 空盒 | 余块 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for scene in scenes:
        boxes = " / ".join(
            f"{size_cn[b['kind']]}{color_cn[b['color']]}" for b in scene["boxes"]
        )
        blocks = "；".join(
            f"{color_cn[b['color']]}{shape_cn[b['shape']]}→"
            + (
                f"{size_cn[next(x['kind'] for x in scene['boxes'] if x['name'] == b['target_box'])]}"
                f"{color_cn[next(x['color'] for x in scene['boxes'] if x['name'] == b['target_box'])]}"
                if b["target_box"]
                else "桌面"
            )
            for b in scene["blocks"]
        )
        empty = (
            "、".join(
                f"{size_cn[b['kind']]}{color_cn[b['color']]}"
                for b in scene["boxes"]
                if b["name"] in scene["empty_boxes"]
            )
            or "—"
        )
        leftover = str(len(scene["leftover_blocks"])) if scene["leftover_blocks"] else "—"
        lines.append(
            f"| {scene['task_index']} | {match_cn[scene['match_type']]} | {boxes} "
            f"| {blocks} | {empty} | {leftover} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()

    if len(SKELETONS) != 50:
        raise ValueError(f"骨架表应有 50 条，实际 {len(SKELETONS)}")

    rng = random.Random(args.seed)
    usage: Counter = Counter()
    seen: set[tuple] = set()
    scenes = []
    for index, skeleton in enumerate(SKELETONS):
        # 骨架表里有重复条目（例如三条 MSS,2,partial_empty），组合空间小，可能撞出
        # 完全相同的场景配置 —— 拒绝重采样直到指纹唯一。
        for attempt in range(MAX_RESAMPLE):
            scene, next_usage = build_scene(index, skeleton, rng, usage)
            if scene_config_key(scene) not in seen:
                break
        else:
            raise ValueError(
                f"scene {index}: 骨架 {skeleton} 重采样 {MAX_RESAMPLE} 次仍与已有场景重复，"
                "请调整骨架表使其不再重复该组合"
            )
        seen.add(scene_config_key(scene))
        usage = next_usage
        scene["instruction"] = make_instruction(scene)
        scenes.append(scene)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "scenes.jsonl").write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in scenes), encoding="utf-8"
    )
    (args.out_dir / "tasks.jsonl").write_text(
        "".join(
            json.dumps({"task_index": s["task_index"], "task": s["instruction"]}, ensure_ascii=False)
            + "\n"
            for s in scenes
        ),
        encoding="utf-8",
    )
    write_scenes_md(scenes, args.out_dir / "SCENES.md")
    print(f"wrote {len(scenes)} scenes to {args.out_dir} (seed={args.seed})")


if __name__ == "__main__":
    main()
