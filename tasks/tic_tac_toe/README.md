# 井字棋唯一最优落子任务

SO101 在标准 3×3 井字棋的合法未终局状态中，作为当前轮到的黑方或白方，抓取对应颜色的
活动方块并下到唯一最优格。黑方固定先手；每个 episode 只完成当前方的一步，不执行对手响应。

## 任务合同

| 项 | 内容 |
| --- | --- |
| 一句话目标 | SO101 根据棋盘状态，为当前执棋方下出唯一的 minimax 最优手 |
| 执棋方 | 黑方或白方；黑方先手，偶数枚轮到黑方、奇数枚轮到白方 |
| 语言指令 | 由 `catalog.py::INSTRUCTIONS` 按当前执棋方生成，不泄漏棋子数量或目标格 |
| 最优定义 | 只比较胜 / 和 / 负；多个相同结果走法均算最优，目录仅保留最优格唯一的状态 |
| 成功语义 | `placement_success` 要求完整旋转 footprint 位于初始空格内；`task_success` 再要求等于 `optimal_cell`，`success` 映射到后者 |
| 所用资产 | 灰色棋盘复用 [`../assets/tic_tac_toe`](../assets/tic_tac_toe/)，棋子复用 `desk/raw/cube.stl` |
| 当前阶段 | S4：v1 300 条正式数据已完成，OpenPI 训练与闭环测试配置已就绪 |

## 状态目录

`game.py` 是棋规、合法状态生成、结果型 minimax 和 D4 对称变换的唯一实现；`catalog.py` 只做
唯一最优筛选、稳定 ID、提示词和统计。网页不重复实现任何棋规。

目录包含全部 2,406 个原始方向状态：执黑 1,246 个、执白 1,160 个；旋转/镜像只记录为
`symmetry_orbit_id`，不折叠状态。一级分桶为执棋方和落子前已有棋子数，二级分类为：

- `win_now`：当前方存在立即获胜走法；
- `block`：当前方不能立即获胜、对手存在立即获胜威胁；
- `strategic`：双方都没有立即获胜走法。

`black_n0` 没有唯一最优格，不进入目录；`black_n8` 虽只有一个空格，仍作为密集放置状态保留。

## 本地网页

```bash
python -m tasks.tic_tac_toe catalog
python -m tasks.tic_tac_toe web --port 8000
python -m tasks.tic_tac_toe s2 --output-dir /path/to/artifacts/tasks/tic_tac_toe/<run>
python -m tasks.tic_tac_toe split \
  --output tasks/tic_tac_toe/data/v1_split_seed42.json
python -m tasks.tic_tac_toe collect \
  --selection pilot \
  --split-manifest tasks/tic_tac_toe/data/v1_split_seed42.json \
  --output-dir /path/to/artifacts/datasets/sim/tic_tac_toe/<run>
python -m tasks.tic_tac_toe collect \
  --selection production --num-shards 4 --shard-index 0 \
  --split-manifest tasks/tic_tac_toe/data/v1_split_seed42.json \
  --output-dir /path/to/shard_00
python -m tasks.tic_tac_toe merge \
  --shard /path/to/shard_00 --shard /path/to/shard_01 \
  --shard /path/to/shard_02 --shard /path/to/shard_03 \
  --output-dir /path/to/artifacts/datasets/sim/tic_tac_toe/<run>_v1_fixed
```

网页为只读状态浏览器：左侧按执棋方、棋子数与战术过滤，中央显示橙色桌面、灰色棋盘、活动棋子
及目标格同色虚影，右侧显示当前状态、最优格、结局和语言指令。三维预览使用与 DESK01 网页
相同的 Three.js CDN 简化模型，不加载 STL，也不写回任何目录数据。

## 阶段记录

### S0 资产引入

- [x] 棋盘 STL 单位、包围盒、哈希与灰色材质约定已记录；
- [x] 视觉 STL 与约 62 mm 单格内腔 primitive 碰撞已分离，静置检查进入 S2 自动报告。

### S1 场景设计

- [x] 合法状态、结果型 minimax、唯一最优 catalog 和语言提示词；
- [x] 只读任务网页与精确分桶统计；
- [x] 可复现 `make_env`、v1 固定标定、格内棋子扰动与完整 footprint 双层成功判据。

### S2

- [x] 两类任务内侧向夹取候选、越墙搬运、垂直入格、释放、撤臂与回初态；
- [x] 一键生成九格抓放、18 个分层初态、四类负例、三相机视频、校验和和结构化报告；
- [x] 已在 87 运行完整自动检查并完成人工视频验收。

### S3–S6

- [x] seed 42 的 D4 轨道隔离 split 已冻结：262 个训练轨道、66 个 heldout
  轨道、300 个训练状态、25 个 train-seen 和 25 个 orbit-heldout；
- [x] 20 条 pilot 达到 Success@2 门禁，且无接触、穿透或文件完整性硬失败；
- [x] 固定 300 条 v1 数据完成并通过全量文件、视频与 manifest 校验；
- [x] `pi0_sim_so101_tic_tac_toe_full` 和 train-seen/orbit-heldout 闭环测试配置完成；
- [ ] 等待数值 checkpoint 后执行 5k/10k/15k/20k train-seen 与正式 heldout 门禁。
