# 任务卡：桌面颜色不匹配放置（desk_sort_diff_color）

## 概要

| 项 | 内容 |
| --- | --- |
| 一句话目标 | 在公共桌面上，把每个物块放进**与自身颜色不同**的盒子；目标盒在指令里显式点名 |
| 语言指令 | 每场景一句，形如 `Place blue cube into the small red box, and leave red cube on the desk`（逐场景见 `scenes/tasks.jsonl`）|
| 成功判据 | 每个物块落在其**显式 `target_box`** 内、留桌块不落入任何盒，并满足实体投影与盒子承托判据（见下）|
| 所用资产 | `assets/desk/`（大/中/小盒 × 红/黄/蓝；立方体/长方体/L方体 × 红/黄/蓝）|
| 当前阶段 | S0/S1：50 个任务定义已生成并通过硬约束校验；S2 可行性、专家采集、eval 待后续 |

与兄弟任务 `desk_sort_same_color`（同色匹配）对称：本任务把"同色"改成"异色"，且因存在多解，
**不做多解** —— 直接在 prompt 里指定每个物块该进哪个盒（靠 `the <size> <color> box` 消歧）。

## 关键语义

1. **颜色不匹配放置**：每个被放置物块满足 `target_box.color != block.color`。
2. **留桌（部分匹配）**：一个物块 color=c 必须留桌，当且仅当场上所有盒都是 c 色（没有异色盒可放）。
   结构上只有**盒色单色**的场景才可能产生留桌块 —— 即单盒、或"同色不同尺寸"的 `(大,小)` / `(中,小)`。
3. **允许同色不同尺寸盒共存**（如 大红 + 小红），是本任务特有卖点；靠指令里的尺寸词消歧。
   硬约束放松为"每个 `(kind,color)` 场景内唯一"（每个尺寸+颜色只有一个实体）。

## 资产与容量假设

| 盒 | 外框(mm) | 开口(mm) | 容量(物块) |
| --- | --- | --- | --- |
| 大 large | 300×200×60 | 280×180 | 4 |
| 中 medium | 200×200×60 | 180×180 | 3 |
| 小 small | 100×100×60 | 80×80 | 2 |

| 物块 | 尺寸(mm) | 质量(kg) |
| --- | --- | --- |
| 立方体 cube | 30×30×30 | 0.030 |
| 长方体 cuboid | 30×50×30 | 0.045 |
| L方体 l_block | 60×80×30（腿宽 20）| 0.060 |

> ⚠️ **盒容量与物块出生槽位（`scenes/build_scenes.py` 里的 `BOX_CAPACITY` / `BLOCK_SLOTS_M`）均为待 S2
> 物理探针验证的假设值**。小盒=2 是用户确认的资产事实；中/大随尺寸单调递增。探针给出真值后改常量重跑脚本即可。
> 物块槽位取单排前排（y=0.15），已按几何论证与任何盒 footprint 无重叠、相邻槽位互不重叠（详见脚本注释）。

## 桌面盒子摆放白名单

`(large)` `(medium)` `(small)` `(medium,medium)` `(large,small)` `(medium,small)` `(small,small)`
`(medium,small,small)` `(small,small,small)` —— 共 9 种；**排除 `(large,medium)`**。三小盒是颜色不匹配的
干净三向场景（被迫红/黄/蓝），是本任务主力。

## 50 个场景的配额

| 维度 | 分布 |
| --- | --- |
| 盒数 | 单盒 10 / 双盒 20 / 三盒 20 |
| 匹配类型 | full 28 / leftover 8 / partial_empty 12 / both 2（含留桌 = 10）|
| 物块数 | 1:6 / 2:15 / 3:20 / 4:6 / 5:3（1–3 常见、4 偶尔、5 极少）|
| 三小盒 | 12 条（最大单一场景类型）|
| 同色多盒 | 7 条（如 大红+小红）|
| SKU 均衡 | 9 个 (颜色,形状) 各出现 15 次 |

## 场景定义文件（`scenes/`）

| 文件 | 说明 |
| --- | --- |
| `build_scenes.py` | 确定性生成器（手工骨架配额表 + seeded RNG 填色/填形），产出下面三个文件 |
| `scenes.jsonl` | 机器可读场景（含每盒/每块的 `color` / `target_box` 等，供 scene.py / 专家 / 判据消费）|
| `tasks.jsonl` | LeRobot 用的 `{"task_index", "task"}`，与 `scenes.jsonl` 逐行对应 |
| `SCENES.md` | 中文核对表 |
| `validate_scenes.py` | 硬约束 + 配额校验 |

`scenes.jsonl` 单行结构：顶层 `scene_id / task_index / match_type / box_config / num_boxes / num_blocks /
num_placed / has_multi_block_box / empty_boxes / leftover_blocks / min_box_gap_m / boxes / blocks / instruction`；
`boxes[]` 为 `name(=box_{kind}_{color}) / kind / color / center_xy_m / capacity`；
`blocks[]` 为 `name / shape / color / slot / center_xy_m / target_box(盒 name 或 null)`。

## 复现

```bash
# 生成三个产物文件（纯 CPU，无需 MuJoCo 渲染）
uv run --project "$SO101_NEXUS_ROOT" --package so101-nexus-mujoco python tasks/desk_sort_diff_color/scenes/build_scenes.py
# 校验硬约束与配额
uv run --project "$SO101_NEXUS_ROOT" --package so101-nexus-mujoco python tasks/desk_sort_diff_color/scenes/validate_scenes.py
```

## 后续阶段（尚未开工）

- **S2 可行性**：编写 `scene.py`（把 `scenes.jsonl` 桥接成 `BoxInstance`/`BlockInstance` 的 MuJoCo env）+
  成功判据 —— **判据是"每个物块落在其显式 `target_box` 内 + 留桌块不落入任何盒"**（不匹配性由构造保证，
  不像 same_color 用颜色规则）；复用 `common/desk_success.py` 的 `placement_metrics`（中心过开口、实体投影
  ≥50%、目标盒承托、不触桌/机器人、静止）。多视角视频验收是采集前置门禁。
- **S3+**：专家采集 → 训练 → 闭环 eval，走 `tasks/README.md` 的 S0–S6 生命周期与门禁。
