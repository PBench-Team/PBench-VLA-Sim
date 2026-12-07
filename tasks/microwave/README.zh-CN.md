# Microwave 仿真任务

[English](README.md) | [中文](README.zh-CN.md)

场景使用微波炉 STL 总装和提拉米苏夹取物，复用 SO101、橙色桌面、三相机及 LeRobot v2.1 公共契约。微波炉布局固定在桌面右后方，旋钮中心在世界 `x=0`（见 [资产说明](../assets/microwave/README.zh-CN.md)）；不随 episode 移动微波炉、机器人或相机。

本任务不使用脚本专家，仿真数据集由仓库内置的 324 条冻结 real2sim 驱动轨迹（`data/real2sim_drives/`）逐位回放并离线渲染三视角生成。导出命令：

```bash
uv run --no-sync python -m tasks.collection collect \
  --output-dir ./datasets/so101_sim \
  --task microwave --workers 8 --egl-device 0

# 单条抽样导出
uv run --no-sync python -m tasks.microwave.real2sim \
  --output-dir ./tmp/microwave_smoke --clips ep000 --workers 1 --egl-device 0 --no-preview
```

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
| `config.py` | `MicrowaveEpisodeConfig`：机构初态与提拉米苏位姿 |
| `environment.py` | `make_env(pose, episode_config=, tiramisu_pose=)` 与三相机渲染 |
| `real2sim.py` | 冻结驱动轨迹（`data/real2sim_drives/`）的 MuJoCo 逐位回放与导出入口 |
| `success.py` | 任务与步骤判据、提拉米苏放置度量 |
