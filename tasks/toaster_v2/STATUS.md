# Toaster v2 状态

本文件只记当前可复现结论。稳定合同见 [`README.md`](README.md)，逐格数字见
[`INVENTORY.md`](INVENTORY.md)。

## 当前结论

- 日期：2026-09-09（Asia/Shanghai）。采集和合成仍以任务语义成功为硬门禁，3.7 干净度单独检测、排序。
- 去掉段间 home 后，原计划为 414/430，缺 L0 task3 五条、L0 task4 两条、L3 task3 七条、L4 task4 两条。
- 新增 `--bridge native`：保留母轨迹抓取 plateau 前最多 1 秒的原始接近运动，同源相邻步骤连续复制，只在换母轨迹处插值。不越过上一释放/撤离、机构动作或 home；合成序列进入 home 阈值即拒绝。
- 同一组 372 个双搬运组合：direct 成功 116，native 成功 **283**（87 clean）；恢复 173 个旧失败组合，6 个旧成功组合退化。新模式不是全局替换，保留已验证 direct 候选。
- 合并计划恢复 **430/430**：300 whole + 113 stitched + 17 perturbed，261 条过程干净。430 条仍是候选计划；重排前入选的 31 条 native 已单独采集为验收集，没有覆盖已有数据集。

## Native 验收集

- 数据集（87）：`artifacts/datasets/sim/toaster_v2/202609091953_native_acceptance/`。
- 范围：仅 430 计划中的 native 入选轨迹，L0 task3 8 条、L0 task4 7 条、L3 task3 11 条、L4 task4 5 条。
- 31/31 成功，13,721 帧、25 Hz，零硬失败；15 clean、16 条保留接触告警，人工验收待定。
- 实际 `observation.pos_state` 与 `pos_action` 均未发现中途 home；三相机、预览、parquet、trace 帧数与视频校验和已复核。子集的 `task_index` 保留原始 3/4，meta 使用完整任务目录。
- 清单与独立校验：`artifacts/tasks/toaster_v2/202609091953_native_acceptance/README.md`、`acceptance.json`。本地同路径保留预览，完整数据集仍在 87。
- 此验收集对应多样性重排前的计划。新计划中有 25 条仍入选；新计划共选 34 条 native，尚未按新名单补采。

## 质量优先的多样性排序

- 当前计划（87）：`artifacts/tasks/toaster_v2/202609092034_quality_diversity_plan/collection_plan.json`，对照见同目录 `comparison.json`。
- 保持 whole → stitched → perturbed、clean 与原有质量评分的层级；只在同等质量内，减少相同组合重复、覆盖少用步骤来源并平衡复用。episode ID 仅作最后的确定性排序。
- 逐格质量分布和全部候选库存均与旧计划一致：430 条、261 clean、300 whole + 113 stitched + 17 perturbed。仅重排名单，未改轨迹或重采数据。
- L3 task4 第一段来源 1→7（7 条拼接）；L4 task4 独立组合 6→7；L0 task6 最后一段来源 9→12；L4 task5 三个步骤的来源各由 2→3。
- L0 task3 的第二段成功来源仍只有 ep69，不以较差候选换取多样性。L4 task4 仍保留一组不同 bridge 的同源组合，因为 clean 优先于组合去重。
- 当前优化的是母轨迹/步骤来源覆盖，不代表已经衡量或保证几何运动差异。

## 关键产物（87）

本轮目录：`artifacts/tasks/toaster_v2/202609091913_continuous_stitch_diagnose/`。

- `native_same_task/summary.json`：372 个组合的完整物理、顺序、保持性和末尾回 home 验证。
- `comparison.json`：同母轨迹组合逐格恢复/退化统计。
- `collection_plan.json`：合并今日旧候选与 native 后的 430 条计划，输入 summary 路径完整保存在文件中。
- `results.jsonl` / `approach.jsonl`：延长撤离与保留原始接近段的对照实验。
- `previews/`：L0 task3 `60→69`、L0 task4 `61→63` 的三视角视频、关键帧与诊断，均语义成功但非 clean。
- 母轨迹：`202609012345_full_export_recovered/`；基准计划与 segment 池：`202609091505_home_fix_recollect/`。

## 修复判断

1. **不能只加长撤离。** 12 个失败组合分别保留 24/48/72 帧撤离，36 次均失败。原始接近段保留 1 秒恢复 6/12，2 秒和 3 秒各恢复 5/12。
2. **接触窗口不是完整接近路径。** 直接连到 grasp 前 25 帧会丢掉母轨迹更早的接近运动；native 保留这部分关节与夹爪时序，而不是添加统一绕行姿态。
3. **成功不等于无碰撞。** native 不是碰撞规划器，仍需完整物理检查；代表视频分别保留 `seat_stray` 和 `arm_collision` 标记。训练划分继续按母 episode / 来源组合分组。
4. **采集必须按策略重建。** `sources[].bridge=native` 使用独立 ID；单测验证采集端重建的关节序列和 anchor 完全一致，不能复用旧模式成功标记。

## 下一步

- 先人工验收独立 native 集，再决定是否合入正式数据集；计划满额不代表 430 条均已落盘。
- 若继续优化过渡，应优先减少已记录的碰撞与非目标接触，而不是增加同母轨迹的小幅变体。

## 五组冻结位姿

家具坐标未改。轨迹对准仍使用 `sim_center - clip_object_xy + LAYOUT_RESIDUAL_M`。

| 布局 | 面包机 XY (m) | 容器 XY (m) |
| ---: | --- | --- |
| 0 | `(0.124, 0.331)` | `(-0.116, 0.270)` |
| 1 | `(0.070, 0.342)` | `(-0.128, 0.165)` |
| 2 | `(0.075, 0.330)` | `(0.166, 0.144)` |
| 3 | `(-0.045, 0.327)` | `(0.140, 0.243)` |
| 4 | `(0.028, 0.330)` | `(0.166, 0.144)` |
