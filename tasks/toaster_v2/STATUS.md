# Toaster v2 状态

本文件只记当前可复现结论。稳定合同见 [`README.md`](README.md)，逐格数字见
[`INVENTORY.md`](INVENTORY.md)。旧包 [`../toaster/`](../toaster/) 保留不改。

## 当前结论

- 日期：2026-09-02（Asia/Shanghai）
- 采集和合成的硬门禁仍是任务语义成功；ACTION_SPEC 3.7 只检测、排序，不挡入库。
- 真机配额 430；430 条现在都能导出。原先 11 条额外夹爪闭合通过冻结布局锚点残差恢复，完整物理重放新增 2 条成功，整 clip 从 298 增至 **300**。
- 段间回 `ROBOT_INITIAL_QPOS_RAD` 的 home bridge 修复了直接换段的状态跳变。整 clip + direct/home 重接可规划 **390/430**。
- linked 拼接连续保留同一母轨迹的相邻 step，只在真正换母轨迹时插桥。L0 task6 的 `linked_direct` 通过 **23/54**，`linked_home` 通过 **22/54**；两组均为 0 clean，但完整任务语义、保持性和回 home 已通过。
- 当前正式候选计划为 **430/430**：整 clip 300 + 重接 106 + ±2 mm 扰动 24，共 254 条过程干净。L0 task6 已是 3 whole + 17 stitched，不再使用该格的扰动；另有 15 条备份。
- 已落盘数据集仍是 **353** 条：`artifacts/datasets/sim/toaster_v2/202609011545_inventory/`，`automatic_checks_passed=true`，129203 帧。本轮只生成并验证了 collection plan，尚未重采 430 数据集。

## 关键产物（87）

- 恢复额外闭合：`artifacts/tasks/toaster_v2/202609012355_recovered_probe/`（2/11）。
- 合并整轨迹：`202609020026_combined_recovered_align/`、`202609020026_combined_recovered_screen/`（300 条语义成功，186 条过程干净）。
- home bridge：`202609020006_home_bridge_same_task/`（186/344）、`202609020030_home_bridge_l0_cross/`（21/108）、`202609020045_home_bridge_l1_task5/`（0/32）。
- L0 task6 连续子轨迹：`202609020955_l0_task6_linked_direct_full/`（23/54）、`202609020955_l0_task6_linked_home_full/`（22/54）。
- ±2 mm 多母轨迹扰动：`202609020130_perturb_2mm_l0/`、`202609020140_perturb_2mm_l1/`、`202609020145_perturb_2mm_l3/`、`202609020145_perturb_2mm_l4/`、`202609020210_perturb_2mm_l0_three_sources/`、`202609020220_perturb_2mm_l1_task8_three_sources/`。
- 正式计划：`artifacts/datasets/sim/toaster_v2/202609021040_recovered_linked_direct_perturb_dry/collection_plan.json`（430/430）。`linked_home` 未放入正式计划，只保留作备份。

## 修复判断

1. **额外闭合可恢复，但不能靠闭合序号硬猜。** 导出器枚举 carry 子集，使用真机抓取/释放位姿反推家具位置；最佳子集最大锚点误差必须不超过 50 mm，且 RMS 必须比次优至少好 25 mm。歧义轨迹继续拒绝。
2. **同源相邻 step 必须保持连续。** 旧实现会在同一母轨迹的白键→上滑之间也插桥。linked 模式把连续 step 合成一个原始子轨迹，只在前缀/后缀来源切换处使用 direct 或 home bridge；这是 L0 task6 从 1 条重接增至足额的关键。
3. **扰动只改接触任务空间目标，不加关节噪声。** 当前方法 `uniform_contact_tool_shift_v1` 保留真实关节序列，统一平移各接触 plateau，再经过完整语义与 3.7 检测。collection 始终按 whole → stitched → perturbed 排序。

## 下一步

- 按 430 计划正式采集并跑数据集自动校验；当前只是 dry-run plan，不等于 430 条已落盘。
- L0 task6 的 17 条 stitched 全部未通过 3.7 干净度。训练抽样和 heldout 划分必须按母 episode / 来源组合分组，不能把同源子轨迹拆到两侧。
- 后续真机补采仍优先用于替换 L0 task6 的 dirty stitched，提升过程干净度，而不是继续增加小幅扰动。

## 五组冻结位姿

家具坐标未改。轨迹对准仍使用 `sim_center - clip_object_xy + LAYOUT_RESIDUAL_M`。

| 布局 | 面包机 XY (m) | 容器 XY (m) |
| ---: | --- | --- |
| 0 | `(0.124, 0.331)` | `(-0.116, 0.270)` |
| 1 | `(0.070, 0.342)` | `(-0.128, 0.165)` |
| 2 | `(0.075, 0.330)` | `(0.166, 0.144)` |
| 3 | `(-0.045, 0.327)` | `(0.140, 0.243)` |
| 4 | `(0.028, 0.330)` | `(0.166, 0.144)` |
