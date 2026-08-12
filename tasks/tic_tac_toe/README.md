# 井字棋唯一最优落子任务

SO101 在标准 3×3 井字棋的合法未终局状态中，作为当前轮到的黑方或白方，抓取对应颜色的
活动方块并下到唯一最优格。黑方固定先手；每个 episode 只完成当前方的一步，不执行对手响应。

## 任务合同

| 项 | 内容 |
| --- | --- |
| 一句话目标 | SO101 根据棋盘状态，为当前执棋方下出唯一的 minimax 最优手 |
| 棋盘 | 固定中心 `(0, 0.280 m)`、yaw=0 |
| 活动物块 | 前方/左侧/右侧按 50%/25%/25% 采样；距桌边 50 mm、距棋盘 10 mm |
| 活动物块 yaw | 偶数 layout seed 为 0；奇数 seed 在 `[-π/4, π/4)` 均匀采样 |
| 已有棋子 | 所属格中心附近 XY 各 `±10 mm` 确定性扰动，yaw=0 |
| 成功语义 | 完整旋转 footprint 以 0.5 mm 余量位于初始空格内；`task_success` 再要求等于 `optimal_cell` |
| 所用资产 | 灰色棋盘复用 `tasks/assets/tic_tac_toe`，棋子复用 `desk/raw/cube.stl` |
| 场景模式 | 仅支持 `randomized_active`；历史 v1/v2 数据只归档，不由当前代码直接运行 |

## 状态目录与轨道划分

`game.py` 是棋规、合法状态生成、结果型 minimax 和 D4 对称变换的唯一实现；`catalog.py` 只做
唯一最优筛选、稳定 ID、提示词和统计。目录保留全部 2,406 个原始方向状态，旋转/镜像只记录为
`symmetry_orbit_id`，不折叠状态。

历史文件 `data/v1_split_seed42.json` 的内容和 hash 已冻结并继续作为唯一 split：262 个训练轨道、
66 个 heldout 轨道、300 个训练状态、20 个 pilot、25 个 train-seen 和 25 个 orbit-heldout。
文件名保留仅为了 hash 兼容，运行时代码不再区分场景版本。

## 命令

```bash
python -m tasks.tic_tac_toe catalog
python -m tasks.tic_tac_toe web --port 8000

python -m tasks.tic_tac_toe s2 \
  --split-manifest tasks/tic_tac_toe/data/v1_split_seed42.json \
  --workers 4 \
  --output-dir /path/to/artifacts/tasks/tic_tac_toe/<run>_scene_validation

python -m tasks.tic_tac_toe collect \
  --selection pilot \
  --split-manifest tasks/tic_tac_toe/data/v1_split_seed42.json \
  --output-dir /path/to/artifacts/tasks/tic_tac_toe/<run>_pilot_collection

python -m tasks.tic_tac_toe preflight \
  --split-manifest tasks/tic_tac_toe/data/v1_split_seed42.json \
  --shard-index 0 --num-shards 1 \
  --output-dir /path/to/artifacts/tasks/tic_tac_toe/<run>_production_preflight

python -m tasks.tic_tac_toe collect \
  --selection production --num-shards 4 --shard-index 0 \
  --split-manifest tasks/tic_tac_toe/data/v1_split_seed42.json \
  --output-dir /path/to/shard_00

python -m tasks.tic_tac_toe merge \
  --shard /path/to/shard_00 --shard /path/to/shard_01 \
  --shard /path/to/shard_02 --shard /path/to/shard_03 \
  --output-dir /path/to/artifacts/datasets/sim/tic_tac_toe/<run>_randomized_active
```

S2 自动检查 300 个生产布局、18 个代表性完整抓放和成功判定边界；pilot、preflight、正式采集
均由自动门禁控制，不要求人工暂停。每条正式 episode 保存三路原始视频和三画面 preview。

## 数据与评测

- 数据合同为 LeRobot v2.1、`robot_type=sim_so101`、25 Hz、关节弧度、三相机。
- collection manifest 记录完整 `scene_config`、`scene_config_sha256`、split hash、活动区域和 yaw。
- `placement_success` 表示落入任一初始空格；`task_success` 表示落入 minimax 最优格。
- 闭环评测继续使用冻结的 train-seen/orbit-heldout D4 轨道划分，episode plan 的唯一
  `sampling_mode` 为 `randomized_active`。
