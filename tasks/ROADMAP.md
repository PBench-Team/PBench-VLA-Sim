# SO101 VLA 任务总体规划

## 任务族

| 目录 | 范围 | 当前阶段 |
| --- | --- | --- |
| `desk01_v2/` | D1–D5 命名布局连续夹取与分拣 | S3：9 个 task、450 条专家数据生产 |
| `tic_tac_toe/` | 单枚黑/白棋指定格位放置 | S3：验收左右侧随机布局后重新采集 150 条数据 |
| `microwave/` | 门、抽屉、双向旋钮、提拉米苏放置 | S3：v1 已归档，v2 自动采集验证通过、人工复核待完成 |
| `toaster/` | 面包机装配、面包搬运、滑杆和互锁按钮 | 历史 S2 实现，保留不改 |
| `toaster_v2/` | 同上，对齐 toaster_v21 的 430 条配额 | 可写 353/430。表见 [`toaster_v2/INVENTORY.md`](toaster_v2/INVENTORY.md) |
| `toaster_v3/` | 实验：挪家具 / 降低桌面，不改动作 | 桌面只降不升；联合扫描 44/82（高度 0 mm）；见 [`toaster_v3/STATUS.md`](toaster_v3/STATUS.md) |

四类任务共享 SO101、橙色桌面、三相机和 LeRobot v2.1。机械臂控制、相机、记录器及容器无关
放置度量位于 `tasks/common/`；资产语义、场景、规划和成功判据留在具体任务目录。

## 通用 episode 合同

1. 从 `tasks/common/scene_base.py::ROBOT_INITIAL_QPOS_RAD` 开始；
2. 完成任务后不重置物体，碰撞检查回同一机器人姿态；
3. 同时满足任务语义、接触/稳定性、无意外碰撞和回位才算成功；
4. 每个 attempt 都记录结构化失败，失败轨迹不进入训练 episode；
5. 进入训练前审核 Parquet、trace、三视频帧数、完整解码和哈希。

## DESK01 v2 当前路线

- catalog 只包含最新 D1–D5；盒位由命名布局冻结，物块保持连续 XY/yaw 随机。
- D1–D5 均只对目标物块按初始中心 x 从左到右夹取；D4 使用受限物块域，D4/D5 的 20→30
  分段由权威计划直接驱动。
- 上一个物体的安全 retreat 直接作为下一个物体起点，全部完成后才回初始位。
- 动态失败重建相同初态，保留成功前缀并重算失败连续后缀。
- Success@2 低于 80% 时写 WARNING；3 N acquisition、5 mm 穿透、release 前失联、最终语义、
  回位和文件完整性仍是硬门禁。

最新合同见 [`desk01_v2/README.md`](desk01_v2/README.md)。

## Microwave 当前路线

- S2 的 11 个任务、三种路径、三档人类节奏及动作参数范围已经完成自动与三视角人工门禁；
- S3 v2 权威计划为 `microwave/data/collection_plan.json`：324 条成功 episode、648 次 attempt 上限；
- 门初态与开门目标覆盖 95–125°；旋钮每任务 24 条精确初态、16 条带内变化初态，目标固定为
  `0°/-90°`；提拉米苏额外均衡左右区域、8 个 yaw 层和释放 X 侧别；
- 正式入口固定为 `python -m tasks.microwave collect --dataset-root <path> --max-workers 7`，11 个
  task shard 动态保持最多 7 个并行，全部通过后再合并并以 7 worker 验证；
- v1 数据集 `artifacts/datasets/sim/microwave/202608252356_real_quota_v1/` 保留为历史版本；v2
  数据集 `artifacts/datasets/sim/microwave/202608261740_real_quota_v2/` 已完成 324 条独立重采、
  合并和 7-worker 自动验证，等待人工三视角复核；尚未划分 heldout 或训练。

## 井字棋当前路线

- 棋盘按 `state_id` 摆好原有棋子，各自在整枚棋子保持格内的完整可行区域二维均匀采样；棋盘外每个 episode
  只出现一枚活动棋子；提示词直接给出颜色和具体放置格，不包含棋规；
- 棋盘整体在桌面左后方 `(-0.100, 0.300 m)` 或右后方 `(0.100, 0.300 m)`；九个目标格均使用；
- 黑棋仅在机械臂左侧区域随机出现，白棋仅在右侧区域随机出现，棋子始终位于棋盘外；
- 生产集使用冻结清单前 150 条：棋盘左后方 100 条、右后方 50 条；150 条棋子 yaw 均在
  `[-π/4, π/4)` 连续均匀采样；
- 完整 footprint 双层成功判定使用 0.5 mm 格内余量，自适应专家按活动棋子 yaw 规划候选；
- S2 自动检查 150 个布局、15 个代表抓放、成功边界负例及三相机证据，随后运行
  production preflight 和四分片采集；小规模试采使用生产计划的 `--limit`；
- `v1_split_seed42.json` 是唯一权威数据规划，正式生产固定取其前 150 条；场景字段由
  `layout_seed` 运行时推导，不再维护其他版本清单。

## Toaster v2 当前路线

- 跳过 S2。任务 ID 等于 `toaster_v21` 的 `task_index`；五个布局的面包机和容器冻结在注册坐标，不按 episode 改场景。
- 十格基线（每布局：夹取放置 + 上滑滑杆）已于 2026-08-29 全部通过：
  `artifacts/tasks/toaster_v2/202608292102_baseline_align_traj_fix8/`，`automatic_checks_passed=true`。
- 家具坐标未改；轨迹侧使用布局共享残差 `LAYOUT_RESIDUAL_M` 和局部修正。
- 当前完成度 298/419，可写 **353/430**（整 clip + 换段按格封顶），还空 77。ACTION_SPEC 3.7 只检测。表见 [`toaster_v2/INVENTORY.md`](toaster_v2/INVENTORY.md)。
- 换段：同任务 175/468，跨任务 146/431。L0 task3/task4 仍 0。
- 数据集 `artifacts/datasets/sim/toaster_v2/202609011545_inventory/`：**353/430**（`automatic_checks_passed=true`）。旧 3.7 门禁 192 条保留。

## Toaster v3 当前路线

- 独立实验包，不改 `toaster_v2` 源码，也不改数据集动作。任务格子和 clip 借用 v2。
- 五个布局共用一个桌面高度，只允许降低或保持（最多 20 mm），不能抬高；家具 XY ±40 mm。联合 (x, y, z) 扫描冻结为 **44/82**、高度 0 mm。
- 把 v2 工具残差直接写进家具会降到 25/82。v2 改动作仍是 65/82。见 [`toaster_v3/STATUS.md`](toaster_v3/STATUS.md)。
