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
