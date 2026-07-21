"""校验 scenes.jsonl 的硬约束，并打印配额覆盖统计。

硬约束（任何一条不满足即退出码非零）：

1. 盒子桌面配置在白名单内，且盒子外边界不越出公共桌面 x=[-0.225, 0.225]；
2. 无歧义：同一场景内盒子颜色两两不同；
3. 物块 SKU 唯一：场景内 (颜色, 形状) 不重复（9 个物块每种只有一个实体）；
4. 盒容量：每个盒的目标物块数 <= 容量；
5. 余块必须真的无匹配：其颜色不得出现在盒子颜色集合里（否则指令与"同色"规则自相矛盾）；
6. 每个场景至少有一个物块有匹配盒，且物块数在 1..4 之间；
   匹配类型标注与实际的空盒 / 余块情况一致。

用法::

    uv run --project "$SO101_NEXUS_ROOT" --package so101-nexus-mujoco python tasks/desk_sort_same_color/scenes/validate_scenes.py

"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from build_scenes import (
    BOX_CAPACITY,
    BOX_CONFIG_WHITELIST,
    BOX_OUTER_X_M,
    COLORS,
    DESK_HALF_X_M,
    SHAPES,
)

HERE = Path(__file__).resolve().parent

EXPECTED_MATCH = {"full": 20, "leftover": 16, "partial_empty": 8, "both": 6}
EXPECTED_BLOCKS = {1: 6, 2: 18, 3: 20, 4: 6}
EXPECTED_BOXES = {1: 14, 2: 26, 3: 10}
MIN_PER_CONFIG = 4
MIN_SAME_COLOR = 10
MIN_SKU_USES = 5


def check(scene: dict, errors: list[str]) -> None:
    sid = scene["scene_id"]
    boxes = scene["boxes"]
    blocks = scene["blocks"]

    config = tuple(sorted(box["kind"] for box in boxes))
    if config not in {tuple(sorted(c)) for c in BOX_CONFIG_WHITELIST}:
        errors.append(f"{sid}: 盒子配置 {config} 不在桌面白名单内")

    for box in boxes:
        half = BOX_OUTER_X_M[box["kind"]] / 2.0
        left, right = box["center_xy_m"][0] - half, box["center_xy_m"][0] + half
        if left < -DESK_HALF_X_M - 1e-9 or right > DESK_HALF_X_M + 1e-9:
            errors.append(f"{sid}: 盒 {box['name']} x 跨度 [{left:.3f},{right:.3f}] 越出桌面")

    colors = [box["color"] for box in boxes]
    if len(set(colors)) != len(colors):
        errors.append(f"{sid}: 盒子颜色重复 {colors} —— 违反无歧义约束")
    if any(color not in COLORS for color in colors):
        errors.append(f"{sid}: 盒子颜色超出 {COLORS}")

    skus = [(b["color"], b["shape"]) for b in blocks]
    if len(set(skus)) != len(skus):
        errors.append(f"{sid}: 物块 SKU 重复 {skus} —— 资产里每种只有一个实体")
    if any(shape not in SHAPES for _, shape in skus):
        errors.append(f"{sid}: 物块形状超出 {SHAPES}")

    per_box = Counter(b["target_box"] for b in blocks if b["target_box"])
    for box in boxes:
        used = per_box.get(box["name"], 0)
        if used > BOX_CAPACITY[box["kind"]]:
            errors.append(
                f"{sid}: 盒 {box['name']}({box['kind']}) 装 {used} 块 > 容量 "
                f"{BOX_CAPACITY[box['kind']]}"
            )

    for block in blocks:
        if block["target_box"] is None:
            if block["color"] in colors:
                errors.append(
                    f"{sid}: 余块 {block['name']} 颜色 {block['color']} 场上有同色盒 —— 矛盾"
                )
        else:
            target = next(box for box in boxes if box["name"] == block["target_box"])
            if target["color"] != block["color"]:
                errors.append(f"{sid}: {block['name']} 目标盒非同色")

    if not (1 <= len(blocks) <= 4):
        errors.append(f"{sid}: 物块数 {len(blocks)} 越界")
    if not per_box:
        errors.append(f"{sid}: 没有任何物块有匹配盒 —— 空任务")

    has_empty = len(per_box) < len(boxes)
    has_leftover = any(b["target_box"] is None for b in blocks)
    expected = {
        (False, False): "full",
        (False, True): "leftover",
        (True, False): "partial_empty",
        (True, True): "both",
    }[(has_empty, has_leftover)]
    if expected != scene["match_type"]:
        errors.append(f"{sid}: 匹配类型标注 {scene['match_type']}，实际结构是 {expected}")

    if scene["has_same_color_group"] != (bool(per_box) and max(per_box.values()) >= 2):
        errors.append(f"{sid}: has_same_color_group 标注与实际不符")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, default=HERE / "scenes.jsonl")
    parser.add_argument("--tasks", type=Path, default=HERE / "tasks.jsonl")
    args = parser.parse_args()

    scenes = [json.loads(line) for line in args.scenes.read_text(encoding="utf-8").splitlines()]
    tasks = [json.loads(line) for line in args.tasks.read_text(encoding="utf-8").splitlines()]

    errors: list[str] = []
    if len(scenes) != 50:
        errors.append(f"场景数 {len(scenes)} != 50")
    if len(tasks) != len(scenes):
        errors.append("tasks.jsonl 与 scenes.jsonl 行数不一致")
    for scene, task in zip(scenes, tasks, strict=False):
        if scene["task_index"] != task["task_index"] or scene["instruction"] != task["task"]:
            errors.append(f"{scene['scene_id']}: tasks.jsonl 与 scenes.jsonl 不对应")
        check(scene, errors)

    # 场景配置必须唯一。指令文本则允许碰撞：空盒刻意不写进指令（保持为纯视觉干扰项），
    # 所以"有空盒"与"无空盒"的两个场景可以共享同一句指令 —— 这是有意保留的对照组，
    # 但必须确认它们的差异确实只来自空盒。
    config_key = lambda s: (  # noqa: E731
        tuple(sorted((b["kind"], b["color"]) for b in s["boxes"])),
        tuple(sorted((b["color"], b["shape"], b["target_box"]) for b in s["blocks"])),
    )
    if len({config_key(s) for s in scenes}) != len(scenes):
        errors.append("存在完全重复的场景配置")

    by_text: dict[str, list[dict]] = {}
    for scene in scenes:
        by_text.setdefault(scene["instruction"], []).append(scene)
    contrast_pairs = 0
    for text, group in by_text.items():
        if len(group) == 1:
            continue
        contrast_pairs += len(group) - 1
        blocks = {
            tuple(sorted((b["color"], b["shape"], b["target_box"]) for b in s["blocks"]))
            for s in group
        }
        filled = {
            tuple(sorted((b["kind"], b["color"]) for b in s["boxes"] if b["name"] not in s["empty_boxes"]))
            for s in group
        }
        if len(blocks) != 1 or len(filled) != 1:
            errors.append(f"指令碰撞的场景差异不止空盒：{text!r}")
    print(f"空盒对照组（同指令不同场景）{contrast_pairs} 对")

    # ---- 配额统计 ----
    match_counts = Counter(s["match_type"] for s in scenes)
    block_counts = Counter(s["num_blocks"] for s in scenes)
    box_counts = Counter(s["num_boxes"] for s in scenes)
    config_counts = Counter(tuple(s["box_config"]) for s in scenes)
    config_counts = Counter(
        tuple(sorted(s["box_config"], key=lambda k: -BOX_OUTER_X_M[k])) for s in scenes
    )
    same_color = sum(s["has_same_color_group"] for s in scenes)
    sku = Counter((b["color"], b["shape"]) for s in scenes for b in s["blocks"])
    l_in_small = sum(
        1
        for s in scenes
        for b in s["blocks"]
        if b["shape"] == "l_block"
        and b["target_box"]
        and next(x for x in s["boxes"] if x["name"] == b["target_box"])["kind"] == "small"
    )

    print("== 配额覆盖 ==")
    print(f"匹配类型 {dict(match_counts)}  期望 {EXPECTED_MATCH}")
    print(f"物块数   {dict(sorted(block_counts.items()))}  期望 {EXPECTED_BLOCKS}")
    print(f"盒数     {dict(sorted(box_counts.items()))}  期望 {EXPECTED_BOXES}")
    print(f"盒配置   {dict(config_counts)}  每种期望 >= {MIN_PER_CONFIG}")
    print(f"同色多物块组 {same_color} 条  期望 >= {MIN_SAME_COLOR}")
    print(f"L 形块进小盒 {l_in_small} 次  期望 >= 4")
    print(f"SKU 出现次数 min={min(sku.values())} max={max(sku.values())} 共 {len(sku)}/9 种")
    print(f"  {dict(sorted(sku.items()))}")

    if dict(match_counts) != EXPECTED_MATCH:
        errors.append("匹配类型配额未命中")
    if dict(block_counts) != EXPECTED_BLOCKS:
        errors.append("物块数配额未命中")
    if dict(box_counts) != EXPECTED_BOXES:
        errors.append("盒数配额未命中")
    if len(config_counts) != 8 or min(config_counts.values()) < MIN_PER_CONFIG:
        errors.append("盒配置覆盖不足")
    if same_color < MIN_SAME_COLOR:
        errors.append(f"同色多物块组 {same_color} < {MIN_SAME_COLOR}")
    if len(sku) != 9 or min(sku.values()) < MIN_SKU_USES:
        errors.append("SKU 覆盖不均衡")
    if l_in_small < 4:
        errors.append("L 形块进小盒的样本不足")

    print()
    if errors:
        print(f"== 校验失败：{len(errors)} 条 ==")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("== 校验通过：50 个场景全部满足硬约束与配额 ==")
    return 0


if __name__ == "__main__":
    sys.exit(main())
