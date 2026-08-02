# SO101 VLA 任务总体规划

## 任务族

| 目录 | 范围 | 当前阶段 |
| --- | --- | --- |
| `desk01/` | 随机桌面连续夹取与分拣 | S3：D1/D2 专家数据生产与 D1 优化 |
| `microwave/` | 开门、抽屉、按钮 | S0：等待任务与资产明细 |
| `stove/` | 夹取、盖盖、旋钮 | S0：等待任务与资产明细 |

三类任务共享 SO101、橙色桌面、三相机和 LeRobot v2.1。机械臂控制、相机、记录器及容器无关
放置度量位于 `tasks/common/`；资产语义、场景、规划和成功判据留在具体任务目录。

## 通用 episode 合同

1. 从 `tasks/common/scene_base.py::ROBOT_INITIAL_QPOS_RAD` 开始；
2. 完成任务后不重置物体，碰撞检查回同一机器人姿态；
3. 同时满足任务语义、接触/稳定性、无意外碰撞和回位才算成功；
4. 每个 attempt 都记录结构化失败，失败轨迹不进入训练 episode；
5. 进入训练前审核 Parquet、trace、三视频帧数、完整解码和哈希。

## DESK01 当前路线

- shipped catalog 只包含 D1/D2；A/B/C 与历史可行性工具已归档到 `archive/desk01_v1/`。
- 场景只存资产和 `targets`，每个 episode 由唯一 seed 物化精确连续 XY/yaw。
- 生产固定 guided 初始化和连续多夹取：上一个物体的安全 retreat 直接作为下一个物体起点，
  全部完成后才回初始位。
- 专家从 MuJoCo 真值规划抓取、盒内联合排布、物体顺序和碰撞路径；动态失败重建相同初态，
  保留成功前缀并重算失败连续后缀。
- 至少 20 个动态实例后检查约 80% Success@2，指标不足只告警；3 N acquisition、5 mm
  穿透、release 前失联、最终语义和文件完整性仍是硬门禁。

最新数字与下一步只维护在 [`desk01/STATUS.md`](desk01/STATUS.md)。
