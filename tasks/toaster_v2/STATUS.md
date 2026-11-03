# Toaster v2 状态

本文件只记当前可复现结论。稳定合同见 [`README.md`](README.md)，逐格数字见
[`INVENTORY.md`](INVENTORY.md)（其中均为旧舵机下的数字）。

## 当前状态：回放生产线需在 v1 机器人上重建（2026-11-03）

- 机器人改为真实 STS3215 舵机（kp 19）和打印件卡位限位，toaster 不再把手臂 kv 钉回 2.731。
- clip 校准、`LAYOUT_RESIDUAL_M`、候选库、采集计划和数据集都是在旧舵机加读数驱动下得到的，需要重建。
  重建前不得运行 `python -m tasks.collection --task toaster` 做正式采集。
- 新口径的开环回放：用真机 `pos_action` 晚 2 拍、v1 换算、不做重定向，430 条中 221 条成功
  （冻结布局下 148，旧做法 177）。证据和复现命令见
  `artifacts/tasks/toaster_v2/202611031849_v1_real_replay/`。
- 母轨迹导出器 `tools/toaster_export_clips.py` 仍按旧口径导出：测量关节、导出器角度、不减零点偏差。
  `--verify` 对现有校准 clip 零误差依赖这一点。换算实现与 v1 共用 `tasks/common/real_joints.py`。

## 重建待办

1. **家具位置**：逐布局整体平移，五个布局都离机器人更远 5–20 mm，与微波炉 v1 方向一致。
   最优值在上述证据目录的 `base_t2c1.json`，`layout.py` 未改。
2. **母轨迹与 clip 校准**：导出改用 `real_to_sim_rad` 与 `delayed_commands`，现有校准 clip 及其
   bias、`LAYOUT_RESIDUAL_M` 一并重做。
3. **面包片初始位姿**：v1 回放的剩余失败主要是搬运空夹。真机面包片在盒里每条摆法不同
   （容器夹取 y 向逐条标准差 4–7 mm，L1 前盒 22 mm），一个固定布局只能吸收平均偏差，
   需要逐条确定，例如用首帧视觉或夹取锚点反推。
4. **按键**：L0 白键/黑键约一半失败，未逐条看。
5. 候选库、采集计划和档次普查按新回放线重跑。

## 仍然有效的结论

### 初始摆放（2026-09-19）

同一条指令在不同桌上摆法不同，例如 task5 在四张桌上都是"前盒 + 左槽"的混合摆法，四个格子还在两种摆法之间
逐条交替。依据是 `toaster_v21` 全部 430 条 episode 的首帧：面包片是场景里唯一会动的黄色物体，逐布局取一块
容器掩膜即可数出盒里有几片，其余由任务自身的取放座位定死。

- 逐格结论在 `catalog.INITIAL_PROFILE_BY_CELL`，逐条差异在 `catalog.EPISODE_INITIAL_PROFILE`。
- 31 个格子加 4 个分裂格的第二种摆法共 35 种初始状态，全部通过静置门禁（门槛 2 mm / 2°）。
  产物 `artifacts/tasks/toaster_v2/202609191500_placement_fix/`。
- `toaster_inserted_*` 两个 profile 真机从未出现，已删除。

### 两处候选生成改动

1. **native 前导 home 裁剪**（`replay/compose.py::native_first_frame`）。单步母 clip（task0/1/2/7）
   和 task6 的第 0 步 `press:white` 都从 frame 0 起步，`stitch_clip` 末尾的「中途经过静止位」检查会把
   task6 全部拒掉。现在机构段跳到离开静止球的第一帧再复制；尾部 home 由 `_trim_return_home` 裁掉，
   回放侧 `replay/runner.py` 自己补 `joint_ramp(home, targets[0])`，不丢动作。
2. **前置状态放宽**（`replay/segments.py::pre_match_key` + `stitch --relax-pre`）。模型中唯一的机构
   耦合是左右按键↔`toaster_interlock_rocker_joint`，滑杆是独立 slide 关节，面包是自由体；因此按键只看
   switch、滑杆只看 slider、搬运看 slider 与两个座位。放宽只放开候选生成，每个候选仍要跑完整物理、
   顺序、保持性与回 home 检查。

配套：`stitch` 的 per-cell 截断在同等质量层内按来源铺开（`alignment/stitch.py::_capped`），
否则放大后的候选池会把配额全花在同一条母轨迹上。

### 采集取用策略

`--tiered --verify-actions` 按四档排序取用：**干净且可回放 > 可回放 > 干净 > 仅完成**，档内优先不同
母轨迹；两个门禁是标签而不是过滤器。`tasks/collection/runner.py` 的 toaster 分支固定传这套参数。
`filled[key]` 按计划顺序消费，并发度不影响选中哪些候选（读代码得到，尚未两次实跑逐条比对）。
补采预算 `TIER_ATTEMPT_BUDGET = 4.0` 是旧舵机下定的，重建后复核。

### 真机数据本身的限制

- L0 task6 的 `slider:up` 只有自身 4 段，`mechanism_drive` 为 0.004–0.51（门槛 0.70），是侧向楔着
  把滑杆蹭上去。真机 layout0 没录过独立的滑杆向上（task7 只有 L1/L4），需要真机补录。
  **不要为此放宽 `mechanism_drive`**：该指标是手部力沿机构行程方向的占比，低值对应视频上明显错误的动作。
- L2 task5 改正后是"前盒 + 左槽"，layout2 唯一的另一个任务 task6 是"左右槽"，前置状态不互通，
  段级捐赠只能靠扰动补；要么真机补录 layout2，要么接受这一格配额不足。
- `toaster_v21` 的 430 个 episode 已逐条导出为母轨迹（`tasks/assets/toaster/real_clips/full_export/`），
  clip 层面没有未挖的真机数据。

## 旧舵机下的结果（2026-09-19，只作对照）

- `--tiered` 429/429 计划；50/50 节拍普查 346 一档、83 二档、三四档为 0。
- 产物：数据集 `artifacts/datasets/sim/toaster_v2/202609191810_placement_fixed_tiered/`（25 Hz），
  档次普查 `artifacts/tasks/toaster_v2/202609192030_tier_survey_50hz/`，采集计划
  `artifacts/tasks/toaster_v2/202609192000_collection_plan_tiered4x_50hz/`，候选库重建
  `artifacts/tasks/toaster_v2/202609191700_candidate_rebuild/`，冻结候选库 `tasks/toaster_v2/data/candidates/`。
- 当时二档的主要成因：腕部 `camera_box2` 按白键时撞进烤面包机（L0 task6、L0 task0），面包入槽磕碰
  （`seat_rim` / `seat_stray`）。

## 五组冻结位姿

`layout.py` 现行坐标；轨迹对准使用 `sim_center - clip_object_xy + LAYOUT_RESIDUAL_M`。v1 建议平移见重建待办第 1 条。

| 布局 | 面包机 XY (m) | 容器 XY (m) |
| ---: | --- | --- |
| 0 | `(0.124, 0.331)` | `(-0.116, 0.270)` |
| 1 | `(0.070, 0.342)` | `(-0.128, 0.165)` |
| 2 | `(0.075, 0.330)` | `(0.166, 0.144)` |
| 3 | `(-0.045, 0.327)` | `(0.140, 0.243)` |
| 4 | `(0.028, 0.330)` | `(0.166, 0.144)` |
