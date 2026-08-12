# SO101 VLA 任务总体规划

## 任务族

| 目录 | 范围 | 当前阶段 |
| --- | --- | --- |
| `desk01/` | 随机桌面连续夹取与分拣 | S3：D1/D2 专家数据生产与 D1 优化 |
| `tic_tac_toe/` | 黑/白方残局唯一最优落子 | S3：唯一随机活动棋子场景重新采集 300 条数据 |
| `microwave/` | 开门、抽屉、按钮 | S0：等待任务与资产明细 |
| `toaster/` | 面包机装配、滑杆和互锁按钮 | S1：机械装配完成，任务语义待冻结 |

四类任务共享 SO101、橙色桌面、三相机和 LeRobot v2.1。机械臂控制、相机、记录器及容器无关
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

## 井字棋当前路线

- 黑方固定先手，SO101 按 episode 执黑或执白，每条轨迹只完成当前方的一步；
- 从合法未终局状态中只保留结果型 minimax 的唯一最优格状态，旋转/镜像方向不折叠；
- 一级按执棋方与已有棋子数分桶，二级按 `win_now`、`block`、`strategic` 分类；
- 棋盘固定在 `(0, 0.280 m)`，活动棋子在前方/左侧/右侧随机出现，生产集严格按 seed 奇偶生成
  150 条 yaw=0 和 150 条连续随机 yaw；
- 完整 footprint 双层成功判定使用 0.5 mm 格内余量，自适应专家按活动棋子 yaw 规划候选；
- S2 自动检查 300 个布局、18 个代表抓放、成功边界负例及三相机证据，随后连续运行 pilot、
  production preflight 和四分片采集；
- 原 `v1_split_seed42.json` 的 orbit split 与 300 个状态保持不变；训练后按固定 25 条 train-seen 选择 checkpoint/控制参数，再运行一次
  25 条 D4 orbit-heldout。
