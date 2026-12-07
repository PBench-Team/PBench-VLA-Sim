# 任务工作区（`tasks/`）

[English](README.md) | [中文](README.zh-CN.md)

`tasks/` 统一维护 SO101 仿真资产、环境定义、成功判据、专家采集与冻结 real2sim 驱动回放；数据生成与闭环评测共用同一套场景实现。

## 目录结构

```text
tasks/
├── assets/         # 机器人与场景资产（robotstudio_so101、desk、tic_tac_toe、microwave、toaster）
├── collection/     # 四任务统一数据生成入口（python -m tasks.collection collect）
├── common/         # 任务无关公共层（arm、cadence、eef_pose、placement、recorder、real2sim_export、scene_base）
├── desk01/         # D1–D5 桌面连续夹取与分拣（422 条，脚本专家）
├── tic_tac_toe/    # 井字棋指定格位放置（150 条，脚本专家）
├── microwave/      # 微波炉长程操作（324 条，冻结 real2sim 驱动回放）
└── toaster/        # 面包机装配与开关操作（430 条，冻结 real2sim 驱动回放）
```

## 核心不变量

1. **单一场景源**：数据生成与 PBench 闭环评测共用各任务目录的环境构建、英文指令与成功判据。
2. **统一初始与回位协议**：episode 从 `common/scene_base.py::ROBOT_INITIAL_QPOS_RAD` 出发，结束后不重置物体并碰撞检查回到同一姿态。
3. **公共层边界**：`common/` 不反向导入 `tasks.assets.*` 或具体任务模块；各任务参数保留在自身目录内。
4. **统一数据合同**：全部任务输出 30 Hz、弧度制 LeRobot v2.1 + GR00T `modality.json`（三路 480×640 相机，`observation.pos_state`/`pos_action` 与 `observation.eef_state`/`eef_action`）。

数据生成命令见 [数据生成指南](../docs/zh-CN/01-data-generation.md)（[English](../docs/01-data-generation.md)）。
