"""校验 desk_sort_diff_color 的 scenes.jsonl 硬约束，并打印配额覆盖统计。

硬约束（任何一条不满足即退出码非零）：

1. 盒子桌面配置在白名单内，且盒子外边界不越出公共桌面 x=[-0.225, 0.225]；
2. 盒子实体唯一：同一场景内 (kind, color) 不重复（每个尺寸+颜色只有一个实体；同色不同尺寸允许）；
3. 物块 SKU 唯一：场景内 (颜色, 形状) 不重复（9 个物块每种只有一个实体）；
4. 盒容量：每个盒的目标物块数 <= 容量；
5. **颜色不匹配**：每个被放置物块的目标盒颜色 != 物块颜色；
   **留桌判据**：每个留桌物块（target 为 null）→ 场上所有盒都是该物块颜色（无异色盒可放）；
6. 每个场景至少有一个物块被放置，物块数在 1..5 之间；匹配类型标注与实际的空盒 / 留桌情况一致；
7. has_multi_block_box 标注与实际一致。

用法::

    uv run --project "$SO101_NEXUS_ROOT" --package so101-nexus-mujoco python tasks/desk_sort_diff_color/scenes/validate_scenes.py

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

# 以下三项由骨架表确定性给出，用等值断言（改骨架必须同步改这里）。
EXPECTED_MATCH = {"full": 28, "leftover": 8, "partial_empty": 12, "both": 2}
EXPECTED_BLOCKS = {1: 6, 2: 15, 3: 20, 4: 6, 5: 3}
EXPECTED_BOXES = {1: 10, 2: 20, 3: 20}
# 以下为覆盖下限（RNG 相关，用 >= 判断）。
MIN_PER_CONFIG = 3
MIN_MULTI_BLOCK = 15       # 有盒收 >=2 块的场景
MIN_MONO_MULTIBOX = 4      # 同色多盒（如 大红+小红）场景 —— 本任务特有卖点
MIN_THREE_SMALL = 8        # 三小盒（红/黄/蓝三向不匹配）主力场景
MIN_LEFTOVER_SCENES = 8    # 含留桌块的场景（leftover + both）
MIN_L_IN_SMALL = 4         # L 形块进小盒的样本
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

    kc = [(box["kind"], box["color"]) for box in boxes]
    if len(set(kc)) != len(kc):
        errors.append(f"{sid}: 盒子 (kind,color) 重复 {kc} —— 每种实体只有一个")
    if any(box["color"] not in COLORS for box in boxes):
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

    box_colors = {box["color"] for box in boxes}
    by_name = {box["name"]: box for box in boxes}
    for block in blocks:
        if block["target_box"] is None:
            # 留桌 = 无异色盒可放 = 场上所有盒都是该物块颜色。
            if box_colors != {block["color"]}:
                errors.append(
                    f"{sid}: 留桌块 {block['name']}({block['color']}) 场上存在异色盒 "
                    f"{sorted(box_colors)} —— 本应可放，不该留桌"
                )
        else:
            target = by_name.get(block["target_box"])
            if target is None:
                errors.append(f"{sid}: {block['name']} 目标盒 {block['target_box']} 不存在")
            elif target["color"] == block["color"]:
                errors.append(
                    f"{sid}: {block['name']} 放进同色盒 {target['name']} —— 违反颜色不匹配"
                )

    if not (1 <= len(blocks) <= 5):
        errors.append(f"{sid}: 物块数 {len(blocks)} 越界")
    if not per_box:
        errors.append(f"{sid}: 没有任何物块被放置 —— 空任务")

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

    if scene["has_multi_block_box"] != (bool(per_box) and max(per_box.values()) >= 2):
        errors.append(f"{sid}: has_multi_block_box 标注与实际不符")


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

    # 场景配置必须唯一。指令文本允许碰撞：空盒刻意不写进指令，所以"有空盒"与"无空盒"的两个场景
    # 可以共享同一句指令 —— 有意保留的对照组，但必须确认差异确实只来自空盒。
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
    config_counts = Counter(
        tuple(sorted(s["box_config"], key=lambda k: -BOX_OUTER_X_M[k])) for s in scenes
    )
    multi_block = sum(s["has_multi_block_box"] for s in scenes)
    mono_multibox = sum(
        1
        for s in scenes
        if s["num_boxes"] > 1 and len({b["color"] for b in s["boxes"]}) == 1
    )
    three_small = sum(1 for s in scenes if sorted(s["box_config"]) == ["small", "small", "small"])
    leftover_scenes = sum(1 for s in scenes if s["leftover_blocks"])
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
    print(f"多物块盒场景 {multi_block} 条  期望 >= {MIN_MULTI_BLOCK}")
    print(f"同色多盒场景 {mono_multibox} 条  期望 >= {MIN_MONO_MULTIBOX}")
    print(f"三小盒场景   {three_small} 条  期望 >= {MIN_THREE_SMALL}")
    print(f"含留桌块场景 {leftover_scenes} 条  期望 >= {MIN_LEFTOVER_SCENES}")
    print(f"L 形块进小盒 {l_in_small} 次  期望 >= {MIN_L_IN_SMALL}")
    print(f"SKU 出现次数 min={min(sku.values())} max={max(sku.values())} 共 {len(sku)}/9 种")
    print(f"  {dict(sorted(sku.items()))}")

    if dict(match_counts) != EXPECTED_MATCH:
        errors.append("匹配类型配额未命中")
    if dict(block_counts) != EXPECTED_BLOCKS:
        errors.append("物块数配额未命中")
    if dict(box_counts) != EXPECTED_BOXES:
        errors.append("盒数配额未命中")
    if len(config_counts) != len(BOX_CONFIG_WHITELIST) or min(config_counts.values()) < MIN_PER_CONFIG:
        errors.append("盒配置覆盖不足")
    if multi_block < MIN_MULTI_BLOCK:
        errors.append(f"多物块盒场景 {multi_block} < {MIN_MULTI_BLOCK}")
    if mono_multibox < MIN_MONO_MULTIBOX:
        errors.append(f"同色多盒场景 {mono_multibox} < {MIN_MONO_MULTIBOX}")
    if three_small < MIN_THREE_SMALL:
        errors.append(f"三小盒场景 {three_small} < {MIN_THREE_SMALL}")
    if leftover_scenes < MIN_LEFTOVER_SCENES:
        errors.append(f"含留桌块场景 {leftover_scenes} < {MIN_LEFTOVER_SCENES}")
    if len(sku) != 9 or min(sku.values()) < MIN_SKU_USES:
        errors.append("SKU 覆盖不均衡")
    if l_in_small < MIN_L_IN_SMALL:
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
