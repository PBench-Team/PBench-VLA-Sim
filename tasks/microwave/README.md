# Microwave 仿真任务

场景使用 2026-08-23 微波炉 STEP/STL 总装和提拉米苏夹取物，复用 SO101、橙色桌面、三相机及
LeRobot v2.1 公共契约。微波炉布局固定在桌面右后方，旋钮中心在世界 `x=0`（真机回放标定，见
[资产 README](../assets/microwave/README.md)）；不随 episode 移动微波炉、机器人或相机。

仿真数据不再由脚本专家生成，改为逐条回放真机 `microwave_v21`（real2sim）：统一映射原样通过为
A 级，只改任务开始时机构或物体初值为 B1，单步局部动作修复为 B2。流程、判据和进度在
`artifacts/tasks/microwave/real2sim/`（`PLAN.md`、`STATUS.md`），当前状态见 [`STATUS.md`](STATUS.md)。
真机数据和关节换算见 [`REAL_DATA.md`](REAL_DATA.md)。

## 任务目录

`task0`–`task10` 是 Benchmark 编号，与真机数据集 `task_index` 一致；代码使用语义 `task_id`。

| index | task_id | 基准初态 | 有序步骤与成功条件 |
| ---: | --- | --- | --- |
| 0 | `open_door` | 门关、旋钮左端 | 开门，终态 ≥70° |
| 1 | `close_door` | 门开 110°、旋钮左端 | 关门，终态 ≤5° |
| 2 | `pull_drawer` | 门开 110°、抽屉收回、旋钮左端 | 拉抽屉 ≥90 mm，门保持开启 |
| 3 | `push_drawer` | 门开 110°、抽屉伸出 100 mm、旋钮左端 | 关抽屉 ≤10 mm |
| 4 | `place_tiramisu_in_drawer` | 门开 110°、抽屉伸出 100 mm、提拉米苏在桌面 | 提拉米苏稳定落入抽屉 |
| 5 | `open_door_then_pull_drawer` | 门关、抽屉收回 | 开门 -> 拉抽屉 |
| 6 | `push_drawer_then_close_door` | 门开 110°、抽屉伸出 100 mm | 关抽屉 -> 关门 |
| 7 | `turn_knob_left_to_right` | 旋钮左端 `-90°` | 旋钮到右端，终态 ≥ −10° |
| 8 | `turn_knob_right_to_left` | 旋钮右端 `0°` | 旋钮到左端，终态 ≤ −80° |
| 9 | `turn_knob_right_to_left_then_open_door_then_pull_drawer` | 旋钮右端、门关、抽屉收回 | 旋钮右到左 -> 开门 -> 拉抽屉 |
| 10 | `place_tiramisu_in_drawer_then_push_drawer_then_close_door_then_turn_knob_left_to_right` | 提拉米苏在桌面、抽屉伸出 100 mm、门开 110°、旋钮左端 | 放置 -> 关抽屉 -> 关门 -> 旋钮左到右 |

阈值在 `success.py`；长程任务的 `evaluate_task` 需要调用方给出已完成步骤（real2sim 由回放中的
机构窗口判定）。旋钮关节范围 `[-90°, 0°]`，铰链阻尼 `0.064`、摩擦损失 `0.02`。只有 task4、
task10 编译提拉米苏。

## 代码

| 文件 | 内容 |
| --- | --- |
| `catalog.py` | 11 项任务的 `task_index`、初态、指令和有序 `steps` |
| `config.py` | `MicrowaveEpisodeConfig`：机构初态、提拉米苏位姿；路径/节奏等字段只为读取旧专家数据集保留 |
| `environment.py` | `make_env(pose, episode_config=, tiramisu_pose=)` 与三相机渲染 |
| `success.py` | 任务与步骤判据、提拉米苏放置度量 |

## 历史数据

`artifacts/datasets/sim/microwave/202608252356_real_quota_v1/` 与 `202608261740_real_quota_v2/`
是旧舵机下脚本专家采集的数据集，只读保留；对应专家代码已于 2026-11-03 删除。
