"""确定性生成 desk_sort_diff_color（颜色不匹配放置）的 50 个任务场景定义。

产出三个文件（默认写在本目录）：

- ``scenes.jsonl``  机器可读场景配置，供 scene.py / 专家脚本 / 成功判据消费；
- ``tasks.jsonl``   LeRobot 数据集用的 ``{"task_index", "task"}``，与 scenes.jsonl 逐行对应；
- ``SCENES.md``     中文核对表，人工过一遍用。

与 ``desk_sort_same_color`` 的差异（本任务是它的兄弟生成器，复用骨架 / 指令 / 落盘框架）：

1. **颜色不匹配放置**：每个被放置物块满足 ``target_box.color != block.color``；``target_box`` 显式给定，
   不依赖颜色规则推断（同一物块可放进多个异色盒是多解，我们不做多解，直接在指令里点名目标盒）。
2. **"留桌"（leftover）判据翻转**：一个物块 color=c 必须留桌，当且仅当场上所有盒都是 c 色
   （``set(盒色) == {c}``）——即没有任何异色盒可放。结构上只有**盒色单色**的场景才可能产生留桌块，
   因物理唯一性（每个 (size,color) 只有一个实体），单色多盒只能是"全不同尺寸同一色"：单盒 /
   ``(large,small)`` / ``(medium,small)``。三小盒 / 中中 / 小小 / 中小小 含同尺寸重复 → 被迫多色 → 永不留桌。
3. **盒色约束放松**：不再要求"盒色两两不同"，改为每个 ``(kind,color)`` 场景内唯一（允许同色不同尺寸，
   如 大红 + 小红，靠指令里的 ``the <size> <color> box`` 消歧）。

场景骨架（盒子配置 / 物块数 / 匹配类型 / 是否要求出现多物块盒）是**手工配额表**，保证边缘分布精确命中；
颜色与形状由 seeded RNG 在硬约束下填充，并按 SKU 使用次数做均衡。

用法::

    uv run --project "$SO101_NEXUS_ROOT" --package so101-nexus-mujoco python tasks/desk_sort_diff_color/scenes/build_scenes.py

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
# 用户已确认小盒=2（资产事实）；中/大随尺寸单调递增以支撑极少数 5 物块场景。
# 探针给出真值后改这里并重跑本脚本即可。
BOX_CAPACITY = {"large": 4, "medium": 3, "small": 2}

# 物块出生槽位：单排前排（y=0.15），最多 5 个，x 均匀铺开。
# 该排 block 背沿 y=0.15+0.04(l_block 半深)=0.19，小于任何盒的前沿（中/大盒 0.25、小盒 0.30），
# 且相邻槽位间距 0.09 > 任何物块宽（l_block 0.06）——所以 block↔盒、block↔block 天然无 footprint 重叠。
# 仍是 S2 待验证的临时值。
BLOCK_SLOTS_M = ((-0.18, 0.15), (-0.09, 0.15), (0.00, 0.15), (0.09, 0.15), (0.18, 0.15))

# 桌面盒子摆放白名单（same_color 的 8 种 + 三小盒）；排除 (large, medium)。
BOX_CONFIG_WHITELIST = {
    ("large",),
    ("medium",),
    ("small",),
    ("medium", "medium"),
    ("large", "small"),
    ("medium", "small"),
    ("small", "small"),
    ("medium", "small", "small"),
    ("small", "small", "small"),
}

MATCH_TYPES = ("full", "leftover", "partial_empty", "both")

# 场景指纹撞车时的最大重采样次数。
MAX_RESAMPLE = 400

# --------------------------------------------------------------------------------------
# 50 条场景骨架：(盒子配置, 物块数, 匹配类型, 是否要求出现多物块盒)
#
# 匹配类型语义（放置 = 放进异色盒）：
#   full           每个物块都放进某异色盒，且每个盒都被用上 —— 无干扰项
#   leftover       每个盒都被用上，但存在无异色盒可放的余块（必须留桌）
#   partial_empty  每个物块都放进异色盒，但存在没被指定物块的空盒（纯视觉干扰）
#   both           同时存在留桌块和空盒
#
# 结构性事实：leftover / both 需要"盒色单色" => 只用 单盒 / (large,small) / (medium,small)；
# 其余配置（含同尺寸重复）被迫多色，永远只能 full / partial_empty。
# 三盒 (mss / sss) 每盒 >=1 块才算 full，故 full 三盒的物块数 >= 3。
# --------------------------------------------------------------------------------------

SKELETONS: tuple[tuple[tuple[str, ...], int, str, bool], ...] = (
    # ---- 单盒 10 条（单盒只能 full / leftover）----
    (("large",), 3, "full", True),
    (("large",), 2, "leftover", False),
    (("large",), 5, "leftover", True),   # 极少数 5 物块
    (("medium",), 1, "full", False),
    (("medium",), 3, "leftover", False),
    (("medium",), 2, "leftover", False),
    (("small",), 1, "full", False),
    (("small",), 2, "full", True),
    (("small",), 2, "leftover", False),
    (("small",), 3, "leftover", False),
    # ---- 双盒 20 条 ----
    # 中+中（被迫异色 → full / partial_empty）
    (("medium", "medium"), 2, "full", False),
    (("medium", "medium"), 3, "full", True),
    (("medium", "medium"), 1, "partial_empty", False),
    (("medium", "medium"), 2, "partial_empty", False),
    # 大+小（可同色 → 可 leftover / both）
    (("large", "small"), 2, "full", False),
    (("large", "small"), 3, "full", True),
    (("large", "small"), 4, "full", False),
    (("large", "small"), 2, "partial_empty", False),
    (("large", "small"), 3, "leftover", False),
    (("large", "small"), 4, "both", True),
    # 中+小（可同色 → 可 leftover / both）
    (("medium", "small"), 2, "full", False),
    (("medium", "small"), 3, "full", True),
    (("medium", "small"), 2, "full", False),
    (("medium", "small"), 1, "partial_empty", False),
    (("medium", "small"), 3, "leftover", False),
    (("medium", "small"), 3, "both", False),
    # 小+小（被迫异色）
    (("small", "small"), 2, "full", False),
    (("small", "small"), 3, "full", True),
    (("small", "small"), 1, "partial_empty", False),
    (("small", "small"), 2, "partial_empty", False),
    # ---- 三盒 20 条（被迫多色 → full / partial_empty）----
    # 中+小+小
    (("medium", "small", "small"), 3, "full", False),
    (("medium", "small", "small"), 3, "full", False),
    (("medium", "small", "small"), 4, "full", True),
    (("medium", "small", "small"), 5, "full", True),   # 极少数 5 物块
    (("medium", "small", "small"), 4, "full", False),
    (("medium", "small", "small"), 3, "full", False),
    (("medium", "small", "small"), 2, "partial_empty", False),
    (("medium", "small", "small"), 3, "partial_empty", True),
    # 小+小+小（红/黄/蓝三向不匹配主力）
    (("small", "small", "small"), 3, "full", False),
    (("small", "small", "small"), 3, "full", False),
    (("small", "small", "small"), 3, "full", False),
    (("small", "small", "small"), 3, "full", False),
    (("small", "small", "small"), 4, "full", True),
    (("small", "small", "small"), 4, "full", True),
    (("small", "small", "small"), 5, "full", True),   # 极少数 5 物块
    (("small", "small", "small"), 3, "full", False),
    (("small", "small", "small"), 2, "partial_empty", False),
    (("small", "small", "small"), 2, "partial_empty", False),
    (("small", "small", "small"), 3, "partial_empty", False),
    (("small", "small", "small"), 1, "partial_empty", False),
)


# --------------------------------------------------------------------------------------
# 结构枚举：给定骨架，枚举所有满足匹配类型和容量的 (填充盒集合, 每盒物块数, 余块数)
# --------------------------------------------------------------------------------------


def enumerate_structures(
    box_kinds: tuple[str, ...],
    n_blocks: int,
    match_type: str,
    needs_multi: bool,
    monochrome: bool,
) -> list[tuple[tuple[int, ...], tuple[int, ...], int]]:
    """返回所有合法结构 ``(filled_box_indices, per_box_counts, n_leftover)``。"""
    n_boxes = len(box_kinds)
    caps = [BOX_CAPACITY[kind] for kind in box_kinds]
    # 余块只可能出现在盒色单色的场景，颜色 = 那个盒色，最多 3 个（3 种形状各一）。
    max_leftover = len(SHAPES) if monochrome else 0
    # 被放置块颜色必须 != 盒色。单色场景下所有放置块都来自"另外两色 x 三形状"= 6 个 SKU。
    max_placed = (len(COLORS) - 1) * len(SHAPES) if monochrome else len(COLORS) * len(SHAPES)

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
            if sum(counts) > max_placed:
                continue
            if needs_multi and max(counts) < 2:
                continue
            out.append((filled, counts, n_leftover))
    return out


# --------------------------------------------------------------------------------------
# 填充：盒色 / 物块颜色+形状 / 位置
# --------------------------------------------------------------------------------------


def assign_box_colors(
    box_kinds: tuple[str, ...], monochrome: bool, rng: random.Random
) -> list[str]:
    """给盒子分配颜色。硬约束：每个 (kind,color) 场景内唯一（同尺寸盒被迫异色，异尺寸盒可同色）。

    ``monochrome=True`` 时所有盒同一色（leftover/both 场景，盒必为异尺寸集合，故一定合法）。
    """
    if monochrome:
        c0 = rng.choice(COLORS)
        return [c0] * len(box_kinds)
    used: dict[str, set[str]] = {}
    colors: list[str] = []
    for kind in box_kinds:
        avail = [c for c in COLORS if c not in used.get(kind, set())]
        color = rng.choice(avail)
        used.setdefault(kind, set()).add(color)
        colors.append(color)
    return colors


def pick_mismatch_skus(
    box_color: str,
    count: int,
    used_skus: set[tuple[str, str]],
    usage: Counter,
    rng: random.Random,
) -> list[tuple[str, str]]:
    """为某盒挑 ``count`` 个 **颜色 != 盒色** 且全场景 SKU 唯一的物块，优先挑用得最少的 SKU。"""
    cands = [
        (color, shape)
        for color in COLORS
        if color != box_color
        for shape in SHAPES
        if (color, shape) not in used_skus
    ]
    rng.shuffle(cands)
    cands.sort(key=lambda sku: usage[sku])
    chosen = cands[:count]
    if len(chosen) < count:
        raise _Resample("异色 SKU 不够分配")
    for sku in chosen:
        used_skus.add(sku)
        usage[sku] += 1
    return chosen


def pick_leftover_skus(
    color: str,
    count: int,
    used_skus: set[tuple[str, str]],
    usage: Counter,
    rng: random.Random,
) -> list[tuple[str, str]]:
    """为留桌块挑 ``count`` 个指定颜色、形状互不相同且 SKU 唯一的物块。"""
    cands = [(color, shape) for shape in SHAPES if (color, shape) not in used_skus]
    rng.shuffle(cands)
    cands.sort(key=lambda sku: usage[sku])
    chosen = cands[:count]
    if len(chosen) < count:
        raise _Resample("留桌 SKU 不够分配")
    for sku in chosen:
        used_skus.add(sku)
        usage[sku] += 1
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


class _Resample(Exception):
    """可恢复错误：当前采样组合不可行，触发同骨架重采样。"""


def build_scene(
    index: int,
    skeleton: tuple[tuple[str, ...], int, str, bool],
    rng: random.Random,
    usage: Counter,
) -> tuple[dict, Counter]:
    """构造一个场景。``usage`` 不被就地修改，返回更新后的副本由调用方提交。"""
    usage = usage.copy()
    box_kinds, n_blocks, match_type, needs_multi = skeleton
    monochrome = match_type in ("leftover", "both")

    if tuple(sorted(box_kinds)) not in {tuple(sorted(c)) for c in BOX_CONFIG_WHITELIST}:
        raise ValueError(f"scene {index}: 盒子配置 {box_kinds} 不在桌面白名单内")

    # 先打乱盒子左右顺序（避免尺寸/颜色与空间位置绑定），再按打乱后的顺序枚举结构。
    kinds = list(box_kinds)
    rng.shuffle(kinds)
    kinds_t = tuple(kinds)
    centers, min_gap = box_layout(kinds_t)

    structures = enumerate_structures(kinds_t, n_blocks, match_type, needs_multi, monochrome)
    if not structures:
        raise ValueError(
            f"scene {index}: 骨架 {box_kinds} n={n_blocks} {match_type} "
            f"multi={needs_multi} 无可行结构"
        )
    filled, counts, n_leftover = rng.choice(structures)

    box_colors = assign_box_colors(kinds_t, monochrome, rng)
    leftover_color = box_colors[0] if monochrome else None

    boxes = [
        {
            "name": f"box_{kind}_{color}",
            "kind": kind,
            "color": color,
            "center_xy_m": [center, BOX_Y_M],
            "capacity": BOX_CAPACITY[kind],
        }
        for kind, color, center in zip(kinds_t, box_colors, centers, strict=True)
    ]

    used_skus: set[tuple[str, str]] = set()
    blocks: list[dict] = []
    per_box_count = dict(zip(filled, counts, strict=True))
    for box_index, count in per_box_count.items():
        box_color = box_colors[box_index]
        for color, shape in pick_mismatch_skus(box_color, count, used_skus, usage, rng):
            blocks.append(
                {"shape": shape, "color": color, "target_box": boxes[box_index]["name"]}
            )
    if n_leftover:
        assert leftover_color is not None
        for color, shape in pick_leftover_skus(
            leftover_color, n_leftover, used_skus, usage, rng
        ):
            blocks.append({"shape": shape, "color": color, "target_box": None})

    rng.shuffle(blocks)
    if len(blocks) > len(BLOCK_SLOTS_M):
        raise ValueError(
            f"scene {index}: 物块数 {len(blocks)} 超过槽位数 {len(BLOCK_SLOTS_M)}"
        )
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

    empty_boxes = [
        box["name"]
        for box in boxes
        if box["name"] not in {b["target_box"] for b in blocks}
    ]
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
        "has_multi_block_box": bool(group_sizes and max(group_sizes.values()) >= 2),
        "empty_boxes": empty_boxes,
        "leftover_blocks": leftover_blocks,
        "min_box_gap_m": min_gap,
        "boxes": boxes,
        "blocks": blocks,
        "instruction": "",  # 稍后填
    }
    return scene, usage


# --------------------------------------------------------------------------------------
# 指令文本（对齐 same_color 风格：物块不带冠词也不带尺寸，盒子带 "the <size> <color> box"）
# 因为盒子短语自带尺寸词，同色不同尺寸的两盒天然可区分。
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

    # 子句内部已经用 "and" 连接多物块时，子句之间必须用逗号分隔，否则连续 and 无法断句。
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
        "full": "全部放入",
        "leftover": "有留桌",
        "partial_empty": "有空盒",
        "both": "留桌+空盒",
    }

    lines = [
        "# desk_sort_diff_color 场景核对表",
        "",
        "由 `build_scenes.py` 生成，请勿手改；改配额或容量假设后重跑脚本。",
        "",
        "> 任务语义：把物块放进**与自身颜色不同**的盒子；目标盒在指令里显式点名（不做多解）。",
        "> ⚠️ 盒容量 `大=4 / 中=3 / 小=2` 与物块出生槽位均为**待 S2 探针验证的假设值**。",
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
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()

    if len(SKELETONS) != 50:
        raise ValueError(f"骨架表应有 50 条，实际 {len(SKELETONS)}")

    rng = random.Random(args.seed)
    usage: Counter = Counter()
    seen: set[tuple] = set()
    scenes = []
    for index, skeleton in enumerate(SKELETONS):
        # 骨架表里有重复条目（例如多条 SSS,3,full），组合空间大但仍可能撞车 —— 拒绝重采样直到指纹唯一。
        for _attempt in range(MAX_RESAMPLE):
            try:
                scene, next_usage = build_scene(index, skeleton, rng, usage)
            except _Resample:
                continue
            if scene_config_key(scene) not in seen:
                break
        else:
            raise ValueError(
                f"scene {index}: 骨架 {skeleton} 重采样 {MAX_RESAMPLE} 次仍失败或与已有场景重复"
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
