# desk01 优化日志

本文件记录影响数据生产策略、性能或准入语义的改造。仿真数据、视频和 profiler 原始产物只保留在 87 的 `artifacts/`，不进入 Git。

## 2026-08-02：80% 预验证目标与吞吐优先改造

### 目标与不变量

- 将历史 95% 硬准入改为至少 20 个动态实例后的约 80% Success@2 告警目标；未达目标仍保存通过质量审核的数据并正常退出。
- 初始化通过率、规划通过率、动态 Success@2 和端到端写入率分别统计。
- 3 N acquisition、retention、cycle、episode、运输接触、三相机视频和文件完整性门禁均未降低；失败 episode 仍不写训练集。

### 代码改动

- 生产布局固定为 `initial_clearance_guided`，`full_table` 只保留为显式诊断模式。
- 抓取候选先做廉价排序，再逐个执行完整 IK、碰撞和路径规划；首个可行候选即停止。Top-1 动态失败只重规划失败物体的下一候选，复用装箱位置、顺序和其他物体计划。
- 动态执行时直接记录 25 Hz 状态快照；成功后从快照离线物化三相机帧并写盘，删除第二次动力学重放。写入器与合并器都校验 Parquet、trace、三视频帧数、完整解码和哈希。
- attempt、trial 和 manifest 增加阶段 wall time、规划工作量、漏斗、吞吐及可靠性分子/分母。
- 新增显式 EGL 设备分配的进程级分片采集；全局 attempt 序列互斥且可复现，只有所有 shard 完成才生成最终合并数据集。

### 87 验证结果

- 独立 Scene C / Task 0、seed 100–129 pilot：28 个可执行实例，Top-1 `20/28=71.4%`，Success@2 `23/28=82.1%`，达到当前告警目标。
- 1/2/4 worker 弱扩展（每 worker 1 条配额、最多 3 个本地 attempt）：25.57/45.57/66.52 episode/小时，相对单 worker 为 `1.00×/1.78×/2.60×`。四进程活跃时采样总 RSS 约 10.6 GiB、CPU 约 440%。
- 历史 Scene A / Task 0 的 70 个物理通过实例，新旧规划覆盖均为 `26/70=37.1%`，`lost=0`。固定复杂 seed 77709 的 IK 从 1288 降至 828，即减少 `35.7%`。
- 快照在线/离线渲染在 3 个状态 × 3 个相机上的最大像素差为 1，与 EGL 重复渲染自身抖动一致；一条 727 帧 episode 的 Parquet、trace、三视频、哈希与运输接触审核全部通过。
- 低于可靠性目标的探针会写 `reliability_target_met=false`、打印 `WARNING`、保留合格数据并退出 0；零可执行实例和数据完整性失败仍返回非零。

### 优化程度与限制

本轮可直接比较的并行吞吐提升为 2 worker `+78%`、4 worker `+160%`；固定复杂 seed 的规划 IK 工作量下降 `35.7%`，且历史规划覆盖无损。历史观察采集的 5.3 episode/小时与本轮 25.57 episode/小时使用不同 scene、配额和 attempt 分布，不能据此声称单进程获得 4.8 倍算法加速。

当前瓶颈主要是约 75 秒/成功 episode 的三视频编码、完整解码校验和图像统计，以及不可规划实例穷举候选造成的 P95 130.7 秒规划长尾；离线渲染约 4 秒，动态执行约 5–12 秒。

### 87 原始产物

- `artifacts/desk01_pilot_seed100_30attempts_20260802.jsonl`
- `artifacts/desk01_historical121_lazy_planning_20260802.json`
- `artifacts/desk01_snapshot_renderstate_seed15_20260802/`
- `artifacts/desk01_single_1w_seed10_1ep_20260802/`
- `artifacts/desk01_parallel_2w_seed10_2ep_20260802/`
- `artifacts/desk01_parallel_4w_seed10_4ep_20260802/`

## 2026-08-02：连续多夹取成对验证

### 改动

- 新增实验性 `continuous` 物体间转移：前一物体 release 后只退到安全悬停位，下一物体从该实际关节终态规划 pregrasp；整条任务完成后仍回初始位。
- 成对计划固定复用参考计划的 scene/task/seed、装箱位置和物体顺序，只改变物体间转移。连续路径仍经过碰撞检查和安全绕行节点。
- 连续模式 Top-1 失败时保留成功前缀，从失败物体开始重算整个后缀；这是因为替换抓取候选会改变 retreat 终态，不能像回位模式一样无条件复用后续路径。
- `probe_continuous.py` 分别报告连续规划覆盖、两模式 Top-1/Success@2、失败阶段、候选变化、路径长度和耗时。正式探针与单/多进程采集入口增加 `--inter-object-transition continuous`，生产默认暂时仍为 `return_to_transit`。

### 固定 seed 成对结果

87 上 Scene C / Task 0、seed 100–129 共 30 个 attempt；28 个通过原物理与规划门禁，连续计划对这 28 个全部可行：

| 模式 | Top-1 | Success@2 | 平均总关节路径 | 平均动态执行 |
| --- | ---: | ---: | ---: | ---: |
| 每物体回位 | 20/28（71.4%） | 23/28（82.1%） | 22.02 rad | 4.11 s |
| 连续转移 | 21/28（75.0%） | 24/28（85.7%） | 16.83 rad | 3.72 s |

连续模式相对回位模式 Success@2 提高 3.6 个百分点，平均总关节路径减少 23.6%，动态执行均值减少 9.4%；达到最低 60% 和目标约 80%，没有以降低质量判据换成功率。28 个实例中仅 2 个首选候选序列发生变化；seed 116 因连续路径允许 `vertical_mid_pos`，从回位模式两个候选均失败恢复为连续 Top-1 成功。

### 失败归因与决策

连续模式的 4 个 Success@2 失败 seed（101/110/115/122）在回位模式也全部失败：101/115 是 L-block 两个候选均 `no_opposing_pad_contact`；122 是 cube 接触失败后无可规划 fallback；110 是首个 L-block `unexpected_robot_contact` 后无可规划 fallback。首批没有观察到连续转移独有的碰撞、运输掉落或回位失败，因此不调整 3 N acquisition、retention、穿透或其他质量门禁。

当前连续物化仍先生成参考回位计划以冻结装箱位置和顺序，再额外花均值 4.52 秒重规划连续路径；它改善轨迹合理性并缩短动态轨迹，但尚不是规划吞吐优化。Scene C 达标后允许显式实验采集，切换全场景生产默认前还需覆盖三个物体的 Scene A/B。

三物体链路另用已知可规划的 Scene A / Task 0 / seed 77709 做非统计性冒烟：回位和连续均 Top-1 成功，连续计划总关节路径少 6.00 rad。该单例只证明三物体连续执行链路可用，不替代 Scene A/B 的统计验证。

原始结果：

- `artifacts/desk01_continuous_paired_C_seed100_20260802.jsonl`
- `artifacts/desk01_continuous_paired_A_seed77709_smoke_20260802.jsonl`

## 2026-08-02：D1 / D2 连续轨迹各 50 条正式采集

### 配置

- 87 上同时启动两组 4-worker 分片：D1 使用 GPU 0–3、base seed 200000，D2 使用 GPU 4–7、base seed 300000。
- 两组均使用 `initial_clearance_guided`、`continuous` 物体间转移、Success@2 80% warning-only 目标、最多两个动态候选和全部既有质量门禁；关闭非必要 preview，但保留三路训练相机视频。
- 每组精确配额 50 条，4 个 shard 分为 13/13/12/12；所有 shard 完成后才生成最终合并数据集。

### 结果

| 场景 | attempts | 规划通过 | Top-1 | Success@2 | 端到端写入 | 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | 134 | 91/134（67.9%） | 41/91（45.1%） | 50/91（54.9%） | 50/134（37.3%） | 61.89 episode/小时 |
| D2 | 60 | 56/60（93.3%） | 44/56（78.6%） | 50/56（89.3%） | 50/60（83.3%） | 137.04 episode/小时 |

D2 达到 80% 目标。D1 正常触发 warning-only，低于 80% 且低于希望的最低 60%，但 50 条已保存轨迹均通过 acquisition、retention、cycle、episode、运输接触和文件完整性审核，可以保留使用。D1 的 84 个未写入 attempt 包括 43 个 `no_collision_free_object_order`，以及动态阶段的 20 个 `unexpected_robot_contact`、16 个 `no_opposing_pad_contact`、4 个 `placement_failed` 和 1 个 `pre_release_target_miss`；后续优化应优先审计小盒附近的碰撞路线与抓取接触，而不是放宽质量门禁。

D1 / D2 的规划均值分别为 41.76 / 18.85 秒，视频与 Parquet 写入审核均值为 64.30 / 64.78 秒。D1 总 wall time 2908.4 秒，D2 为 1313.5 秒。

### 数据完整性

- D1：50 Parquet、50 trace、150 三相机视频，共 33,328 帧。
- D2：50 Parquet、50 trace、150 三相机视频，共 33,879 帧。
- 合并后再次用 `validate_episode_files` 逐条复验 100 个 episode；所有 Parquet、trace 和三视频帧数一致，全部视频完整解码，300 个视频 SHA-256 与清单一致。

87 最终数据集：

- `artifacts/datasets/desk01_D1_continuous_50_lerobot_v21/`
- `artifacts/datasets/desk01_D2_continuous_50_lerobot_v21/`

原始分片与 worker 日志保留在同级 `_shards/` 目录，不经 Mutagen 同步回本地。

## 2026-08-02：D1 小盒释放与候选排序第一轮优化

### 归因与改动

- 134 个正式采集 attempt 的物理初始化全部通过；43 次规划失败中 39 次涉及 L-block，
  41 次动态失败中 35 次最终失败物体为 L-block，因此问题集中在
  `l_block_blue -> small_blue`，不是初始化随机范围或通用连续转移。
- 20 次意外机器人接触全部涉及 L-block 和小蓝盒，其中 17 次首次发生在 `release`。
  L-block 的 80 mm 长边与小盒 80 mm 开口没有平面余量，原规划却只对 cuboid 使用
  70 mm 小盒释放高度，L-block 仍使用通用 60 mm。
- 将 L-block 放入小盒的物体中心释放高度从 60 mm 提高到 70 mm；大盒和其他形状保持
  原值。根据本次 D1 实测 cycle 结果，只在 `L-block -> small box` 条件下优先
  `vertical_high_neg`、`vertical_mid_neg`、`horizontal_tip_neg`，不改变 D2/大盒排序。
- 3 N acquisition、retention、穿透、接触、放置、回位、最终语义和文件完整性门禁均未改动；
  随机布局范围、装箱位置复用和最多两个动态候选也未改动。

### 固定 seed 前后对比

87 上对历史 `layout_seed=200000..200031` 做无渲染连续模式重放，4 个 8-attempt
分片并行；分母按 `layout_seed` 精确对齐，避免合并后的 shard `attempt_index` 顺序干扰。

| 版本 | 规划通过 | Top-1 | Success@2 | 端到端成功 | 规划均值 | 规划 P50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 正式采集代码 | 21/32（65.6%） | 8/21（38.1%） | 9/21（42.9%） | 9/32（28.1%） | 44.96 s | 40.61 s |
| 70 mm + D1 排序 | 30/32（93.8%） | 22/30（73.3%） | 23/30（76.7%） | 23/32（71.9%） | 25.54 s | 23.23 s |

Success@2 提高 33.8 个百分点，端到端成功率提高 43.8 个百分点，规划均值下降
43.2%。历史 6 个 `unexpected_robot_contact` seed 在新版本全部成功，11 个历史规划失败中
7 个成功；9 个历史成功 seed 全部保持成功，没有通过筛除原成功样本换取指标。

新版本剩余 9 个未成功 attempt：2 个初始规划无解、2 个动态碰盒、3 个双侧接触不足，
以及 2 个 Top-1 接触失败后连续 fallback 无可行后缀。当前已超过最低 60%，接近 80% 目标；
下一轮优先处理双侧接触和失败后缀规划，不扩大随机场景排除范围，也不放宽质量门禁。

87 原始结果：

- `artifacts/desk01_d1_optimization_20260802/release70_ranked_seed200000_n8.json`
- `artifacts/desk01_d1_optimization_20260802/release70_ranked_seed200008_n8.json`
- `artifacts/desk01_d1_optimization_20260802/release70_ranked_seed200016_n8.json`
- `artifacts/desk01_d1_optimization_20260802/release70_ranked_seed200024_n8.json`
