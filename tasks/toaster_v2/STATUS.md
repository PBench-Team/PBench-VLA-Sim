# Toaster v2 状态

本文件只记当前可复现结论。稳定合同见 [`README.md`](README.md)，逐格数字见
[`INVENTORY.md`](INVENTORY.md)。

## 当前结论

- 日期：2026-09-19（Asia/Shanghai）。硬门禁是任务语义成功 + 3.7 干净 + `pos_action` 可回放。
- 真机 `toaster_v21` 的 430 个 episode 已逐条导出为母轨迹，clip 层面没有未挖的真机数据；
  可扩的只有段级候选池。
- `--clean-only` 的覆盖从 319/430 提到 **345/430**；PBench 2-1 对应的 task5+task6 从
  **54/100 提到 80/100**，且四格（L0 task5、L1 task6、L2 task5、L2 task6）补满配额。
- 实采验证：`--clean-only --verify-actions` 双门禁下 task5+task6 采到 **79/80**，
  152 次尝试、零硬失败、最大动作裁剪 5.7e-08 rad。

## 两处改动

1. **native 前导 home 裁剪**（`replay/compose.py::native_first_frame`）。机构段此前原样
   返回 `segment.first_frame`。单步母 clip（task0/1/2/7）整条就是一个 step，起点即静止位；
   **task6 的第 0 步 `press:white` 在自己的母 clip 里同样从 frame 0 起步**。于是
   `stitch_clip` 末尾的「中途经过静止位」检查把 task6 全部拒掉——实测 0/600。现在机构段跳到
   离开静止球的第一帧再复制；尾部 home 本来就由 `_trim_return_home` 裁掉，回放侧
   `replay/runner.py` 自己会补 `joint_ramp(home, targets[0])`，不丢动作。
2. **前置状态放宽**（`replay/segments.py::pre_match_key` + `stitch --relax-pre`）。原先要求
   `WorldState` 四维全等，把 task5/task6 的机构步骤锁死在自己的母任务里。模型中唯一的机构
   耦合是左右按键↔`toaster_interlock_rocker_joint`，滑杆是独立 slide 关节，面包是自由体；
   因此按键只看 switch、滑杆只看 slider、搬运看 slider 与两个座位。放宽只放开候选生成，
   每个候选仍要跑完整物理、顺序、保持性与回 home 检查。

配套：`stitch` 的 per-cell 截断从「按 episode id 取前 N」改为在同等质量层内按来源铺开
（`alignment/stitch.py::_capped`），否则放大后的候选池会把配额全花在同一条母轨迹上。

## 多样性

最终入选计划里每一步的不同母轨迹数：

| 格子 | 改动前 | 改动后 |
| --- | --- | --- |
| L1 task6 | `[1, 1, 7]` | `[12, 12, 10]` |
| L0 task5 | `[3, 3, 6]` | `[3, 18, 14]` |
| L2 task6 | `[2, 2, 3]` | `[3, 6, 5]` |
| L1 task5 | `[3]` | `[5, 8, 8]` |

## 剩余 85 条缺口

三类成因，都不是候选数量问题：

1. **腕部相机支架碰撞（38 条）**：L0 task6 20、L0 task0 14、L4 task0 4。`so101.xml` 的
   `camera_box2`（腕部 42×42×6 mm 碰撞盒）在按白键时撞进烤面包机本体，峰值中位 38 N、
   最大 82 N，占全部 `arm_collision` 的 58/62。L0 的 press:white 20 段可用里只有 1 段干净。
2. **面包入槽磕碰（42 条）**：L0 task3 11、L1 task4 10、L0 task4 7、L4 task3 7、L4 task4 7。
   拒收原因几乎全是 `seat_rim` / `seat_stray`。
3. **单步任务零头（5 条）**：L1 task8 1、L3 task9 3、L4 task7 1。

L0 task6 另有一层：它的 `slider:up` 只有自身 4 段，`mechanism_drive` 为 0.004–0.51
（门槛 0.70），是侧向楔着把滑杆蹭上去，不是推。真机 layout0 没录过独立的滑杆向上
（task7 只有 L1/L4），这一格从 `toaster_v21` 里挖不出来。**不要为此放宽
`mechanism_drive`**：该指标是手部力沿机构行程方向的占比，低值对应视频上明显错误的动作。

## 关键产物（87）

- 候选验证：`artifacts/tasks/toaster_v2/202609190104_relaxed_prestate_stitch/`
  （`trimmed_strict` 1304 成功 / 531 干净，`trimmed_relaxed` 1167 / 558，各 1893 个候选）。
- 数据集：`artifacts/datasets/sim/toaster_v2/202609190220_relaxed_prestate_task21/`
  （79 episodes、44,292 帧、25 Hz、237 视频）。
- 母轨迹：`tasks/assets/toaster/real_clips/full_export/`（430 条 + `_manifest.json`）。

## 下一步

- `pos_action` 回放是现在唯一的产出瓶颈：152 次尝试通过 79 次（52%），全部失败都是
  `step_success_false`，逐格差异很大（L4 task5 100%、L1 task6 84%、L1 task5 26%）。
  候选池已经足够用备选补齐，但要提高产出效率应从这里入手。
- 修 `camera_box2` 与烤面包机的几何干涉，可一次性解开 38 条缺口。
- L0 task6 若要有多样性，需要真机补录 layout0 的独立滑杆向上。

## 五组冻结位姿

家具坐标未改。轨迹对准仍使用 `sim_center - clip_object_xy + LAYOUT_RESIDUAL_M`。

| 布局 | 面包机 XY (m) | 容器 XY (m) |
| ---: | --- | --- |
| 0 | `(0.124, 0.331)` | `(-0.116, 0.270)` |
| 1 | `(0.070, 0.342)` | `(-0.128, 0.165)` |
| 2 | `(0.075, 0.330)` | `(0.166, 0.144)` |
| 3 | `(-0.045, 0.327)` | `(0.140, 0.243)` |
| 4 | `(0.028, 0.330)` | `(0.166, 0.144)` |
