# desk01 阶段状态

更新日期：2026-08-02

## 当前结论

`desk01` 现阶段转入**吞吐优先的数据生产**。正式采集前以动态执行 Success@2 约 80% 作为
预验证目标，至少 20 个动态实例后统计；低于目标只在 stderr、最终摘要和 manifest 中告警，
不会阻止保存已经通过 acquisition、retention、cycle、episode、运输接触与文件完整性审核
的数据。历史 95% 是上一阶段的硬准入标准，自 2026-08-02 起不再阻塞正式采集。

成功率分母严格拆分：初始化通过率、规划通过率、动态 Success@2 和端到端写入率分别报告。
当前 `20/26=76.9%` 可作为“约 80%”的起点，不降低 3 N acquisition 或其他质量阈值来抬高
数字。首版只要求同条件前后吞吐对比，不设置硬吞吐门槛。

当前实现固定以 `initial_clearance_guided` 进行生产采样，`full_table` 仅能显式用于诊断；
抓取候选廉价排序后逐个做完整规划并在首个可行候选处停止。Top-1 动态失败时只重规划失败
物体的下一个候选，保持装箱位置、物体顺序和其余物体计划不变。一次无渲染动态执行同步
记录 25 Hz 状态快照，成功后才离线恢复状态、渲染三相机并写入 LeRobot v2.1，不再执行
第二次动态重放。

attempt 和 manifest 已加入分阶段 wall time、规划工作量、漏斗及吞吐统计；多进程入口要求
显式分配 EGL GPU，并按全局 attempt 序列分片，只有全部 shard 完成才生成最终合并数据集。
87 已完成独立渲染环境的 3 状态 × 3 相机对比：最大像素差为 1，与 EGL 同状态重复渲染自身
的 ±1 抖动一致。完整 727 帧 episode 的 Parquet、trace、三视频帧数、完整解码、哈希和
运输接触审核全部通过。写入器和合并器现在会在接受 episode 前执行同一文件审核。

弱扩展基准保持每 worker 1 条配额、最多 3 个本地 attempt：1/2/4 worker 的端到端吞吐
分别为 25.57/45.57/66.52 episode/小时，相对加速 1.00×/1.78×/2.60×。单 worker 峰值
RSS 约 5.5 GiB，四进程活跃时采样总 RSS 约 10.6 GiB、CPU 约 440%。当前单条主要瓶颈已
从固定成功实例的规划转移到约 75 秒的视频编码、全量解码校验和图像统计；离线渲染约 4 秒、
动态执行约 5–12 秒。

独立 seed 100–129 的 pilot 已完成：30 个初始化中 28 个可执行，Top-1 为 `20/28=71.4%`，
Success@2 为 `23/28=82.1%`，`reliability_target_met=true`。规划 wall time 均值/P95 为
12.0/25.4 秒，动态执行均值/P95 为 4.66/8.14 秒。

历史 Scene A / Task 0 的 121 个固定 attempt 也已复验。70 个旧物理通过实例的新旧规划覆盖
均为 `26/70=37.1%`，26 条旧成功全部保留，`lost=0`、`recovered=0`。成功实例平均 671 次
IK、32 个完整候选规划；44 个失败实例仍平均需要 1425 次 IK、70 个完整候选规划和 3.91 个
placement option，失败 P95 为 130.7 秒。固定 seed 77709 的 IK 从旧 profile 的 1288 降为
828。首版计划中的本地/87 验证项至此全部完成；下一优化重点是视频写入以及失败规划长尾。

下一阶段的连续多夹取成对实验也已完成首批验证。新增实验模式从上一物体 release 后的安全
retreat 关节终态直接规划下一物体，整条任务结束后才回初始位；scene/task/seed、装箱位置和
物体顺序与参考回位计划一致。连续 fallback 会保留成功前缀并从失败物体重算后缀，避免候选
变化后错误复用不同起点的后续路径。

Scene C / Task 0、seed 100–129 的 30 个 attempt 中，28 个通过原门禁，连续规划覆盖 28/28。
回位/连续 Top-1 为 `20/28=71.4%` / `21/28=75.0%`，Success@2 为
`23/28=82.1%` / `24/28=85.7%`。连续平均总关节路径减少 23.6%，动态执行均值减少 9.4%。
4 个连续失败 seed 在回位模式也全部失败，原因是抓取双侧接触不足、首物体意外接触或剩余
候选不可规划；未观察到连续转移独有的碰撞、运输掉落或回位失败。当前已经超过最低 60% 并
达到约 80% 目标，不放宽 3 N 或其他质量门禁。连续模式允许显式实验采集，但在 Scene A/B
三个物体覆盖完成前，生产默认仍保留 `return_to_transit`。已知可规划的 Scene A / Task 0 /
seed 77709 三物体非统计冒烟中，两模式均 Top-1 成功，连续总关节路径少 6.00 rad；这只验证
三物体链路，不替代后续分布统计。

D1 / D2 连续轨迹正式采集各 50 条也已完成。D1 使用 base seed 200000、D2 使用 300000，
各由 4 worker 和显式分配的 4 张 A100 并发采集。D1 需要 134 attempts，规划通过 91 个，
Top-1 `41/91=45.1%`、Success@2 `50/91=54.9%`、端到端写入 `50/134=37.3%`，吞吐
61.89 episode/小时；它按设计写入可靠性 WARNING，但不影响 50 条合格数据。D2 需要 60
attempts，规划通过 56 个，Top-1 `44/56=78.6%`、Success@2 `50/56=89.3%`、端到端写入
`50/60=83.3%`，吞吐 137.04 episode/小时，达到 80% 目标。

D1 的主要损失是 43 次物体顺序/路径规划不可行，以及 20 次意外机器人接触、16 次双侧接触
不足、4 次放置失败和 1 次 release 前目标偏差。该场景仍低于希望的最低 60%，下一优化应聚焦
小盒附近路线与抓取接触，不降低现有门禁。最终 D1/D2 分别有 33,328 / 33,879 帧；100 个
Parquet、100 个 trace 和 300 个三相机视频已逐条复验帧数、完整解码与 SHA-256，全部通过。
产物保存在 87 的 `artifacts/datasets/desk01_D{1,2}_continuous_50_lerobot_v21/`。

D1 第一轮定向优化已完成：L-block 进入小盒改为 70 mm 高位释放，并仅在该目标盒条件下按
D1 实测结果调整候选顺序。固定 `layout_seed=200000..200031` 前后配对中，规划通过由
`21/32=65.6%` 提升到 `30/32=93.8%`，Success@2 由 `9/21=42.9%` 提升到
`23/30=76.7%`，端到端成功由 `9/32=28.1%` 提升到 `23/32=71.9%`；规划均值由
44.96 秒降至 25.54 秒。历史 6 个碰盒 seed 全部恢复成功，9 个历史成功 seed 无回退。
全部质量门禁和随机布局范围保持不变；下一轮只需继续处理 3 个双侧接触失败、2 个动态碰盒
和 2 个失败后缀无解实例。

## 历史背景与 2026-08-01 观察采集

`desk01` 仍处于 **S2 可行性验证**。2026-07-31 视频审计发现，SO101 include 中的
`timestep="0.005"` 覆盖了 desk 场景声明的 1 ms 时间步；`Arm.SUBSTEPS=20` 因而实际
形成 100 ms、10 Hz 控制帧，而不是约定的 20 ms、50 Hz。此前无干扰夹取 A/B/C 动态
结果只能保留为历史诊断，不能继续作为准入证据。

当前代码已在 desk 模型编译后强制恢复 1 ms 时间步，并加入 50 Hz 回归测试。L-block
候选同时改为先通过可行性门禁，再按长支从外端向连接处优先：
`vertical_high → vertical_mid → vertical_low → horizontal_tip → horizontal_mid`。
同一历史失败 pose 修正后 21/21 个可行候选均通过 retention，首选候选闭爪前位移从
34 mm 降至 0.52 mm。修正时间步后三形状同 seed 小规模 smoke 进一步确认：失败候选的
规划 IK 残差通常仅 0.01–0.04 mm，但执行到闭合前的实际固定指误差约 16.7–17.6 mm；
下降途中接触会使 `shoulder_lift` 达到 2.94 N·m 力矩上限，因此根因不是 IK 迭代不足。

最终抓取点现要求 approach 误差不超过 45°、pinch-axis score 不低于 0.90；pregrasp、
搬运和放置不使用该收紧门槛。保持生产可靠度排序后，同一 27 个初态合法 pose 的
top-1 retention/cycle 从 20/24 个可规划姿态提升为 22/24，无成功转失败；该 smoke
不是正式 Phase A，也没有消费 admission seed。

无干扰基准现已复用部署布局的初始机器人占位判定。cube/cuboid 仍覆盖 9 个区域；
L-block 的 `center_near` 在部署域内结构性为空，显式排除，Phase A/B 分母改为 32/16。
部署域 Phase A 的 top-1 retention 为 cube 26/36、cuboid 25/36、L-block 27/32；
Phase B 为 14/18、10/18、13/16。新的部署域标定已经生成，但尚未执行独立 Phase C。

随后的视频复核确认拾取侧静夹爪只预留 1 mm，而 Phase A/B 共 1307 次候选执行的静夹爪
轴向向内误差 P90 为 2.7 mm。拾取侧现单独预留 4 mm，搬运和放置仍保持原 1 mm 几何。
三个形状各复用一条历史 `no_opposing_pad_contact` 失败 pose 后均变为完整 cycle 成功；
闭合前位移分别从 3.873/2.333/4.173 mm 降至 0.981/0/0 mm。该改动改变了抓取动态，
因此上一轮部署域 Phase A/B 只作为 1 mm 基线。

4 mm 配对 Phase A/B 现已完成。Phase A 的 top-1 retention 为 cube 31/36、cuboid
33/36、L-block 30/32，success@2 为 31/36、33/36、31/32；Phase B 分别为
15/18、17/18、16/16 和 16/18、17/18、16/16。三个形状的 top-1 和 success@2 均不低于
1 mm 基线，成功最大穿透为 2.630 mm 以下。3 条成功→失败回归已逐条归因，其中 2 条有
视频、1 条因 4 mm 下不可规划而保存 planning diagnostics。可以进入全新 seed 的独立
Phase C。

进入 Phase C 前按视频复核结论做一次直接参数调整：失败不是未找到夹取位置，而是闭合后
夹持偏松。闭合附加量由 1.5% 提至 2.0%，双侧法向力门槛由 0.05 N 提至 0.10 N，并允许
夹爪—目标物块最大穿透 5 mm；不单独做参数消融，直接由 Phase C 独立留出集统一验收。

Phase C 已用全新 seed 55505 完成。cube 的可规划/top-1/success@2 为
`168/180、164/180、167/180`，cuboid 为 `170/180、160/180、165/180`，均未通过；
L-block 为 `157/160、151/160、156/160`，通过全部门禁。cube/cuboid 主要缺口集中于
`center_near` 的 promoted candidate 可达覆盖，成功最大穿透仍低于 2.981 mm。

Phase C 的 22 条 cube/cuboid 不可达 pose 已完成原位静态审计，不消费新 seed、不执行
闭爪或动态 rollout。旧的 3 次静夹爪参考点校正下，完整 expanded_v2 候选仅恢复 4/22；
IK 细分诊断表明 at-grasp 位置残差是主因，而不是 45° approach 门槛。保持 4 mm 间隙和
全部 IK/碰撞阈值不变，将参考点校正改为 4 次后，完整候选恢复 21/22，现有 promoted
候选恢复 17/22。回填 Phase C 可规划数预计为 cube 179/180、cuboid 180/180；只按现有
promoted 集合也分别为 177/180、178/180，所有相关近侧格均至少 18/20。该结果只证明
规划覆盖修复，不替代动态 retention 准入。

C2 前按夹持偏松的视频结论继续把三种形状的闭合附加量由 2.0% 小幅提高到 2.5%；双侧
初始接触触发由每侧 0.05 N 提高到 0.5 N，收缩后的 acquisition 门槛由每侧 0.10 N
提高到 2.0 N，不做单独参数消融。4 mm 拾取间隙、5 mm 穿透上限、4 次参考点校正和
现有 Phase B 标定排序保持不变，使用全新 seed 66606 直接运行独立 C2。

C2 已完成。cube 的可规划/top-1/success@2 为 `178/180、175/180、176/180`，通过；
cuboid 为 `176/180、166/180、170/180`，只因 success@2 比 171 门槛少 1 条而未通过；
L-block 为 `155/160、151/160、154/160`，通过。三种形状全部通过逐格、规划覆盖和
5 mm 穿透门槛，最大成功穿透分别为 3.319、2.828、2.174 mm。

新力门槛按设计生效：全部 500 次 retention 成功候选的较小侧法向力最低 2.239 N、
中位数 5.781 N。两条 L-block rank-1 分别以 1.764/1.980 N 被 2 N acquisition 门槛
拒绝，rank-2 均恢复；没有造成 @2 缺口。cuboid 的 10 条 @2 失败由 4 条不可规划和 6 条
双侧接触/法向不对齐组成，不是 2 N 门槛误拒。整体 C2 按预设合同仍判定未通过。

用户随后决定把 acquisition 门槛由每侧 2.0 N 提高到 3.0 N，并直接采集 Scene A / Task 0
的 20 条成功 episode 观察当前策略。该门槛只提高成功验收要求，不会在接触后继续驱动夹爪
收缩；实际附加收缩仍为 2.5 个百分点。C2 成功样本较小侧法向力 P5 约为 3.11 N，因此
3.0 N 属于保守但有数据依据的选择。此次采集是门禁前允许的正式小批次，不改变 C2 整体
未通过的结论，也不授权进入大规模采集。

本批已于 2026-08-01 15:23 在 87 以 seed 77707 启动，输出写入
`artifacts/datasets/desk01_A_task0_force3n_seed77707_20260801_lerobot_v21/`，运行契约和日志
位于 `artifacts/desk01_formal_collection_force3n_seed77707_20260801/`。启动前本地与 87
定向测试均为 81 passed，五个关键源码文件的 SHA-256 校验通过。早期前 5 个初始化 attempt
中有 2 条成功 episode，二者都是 Top-1 完成；其余拒绝发生在动态执行前。该早期数字仅用于
运行健康检查，最终策略结论以 20 条完成后的 manifest 和失败分母为准。

本批现已完成。共尝试 121 个初始化布局，70 个通过物理门禁，26 个成功规划并进入动态
执行；最终保存 20 条成功 episode。Top-1 为 `18/26=69.2%`，success@2/最终专家成功率为
`20/26=76.9%`，未通过 95% 专家门槛。保存的数据本身通过质量审核：20/20 录制重放和
运输审计成功，60/60 次物体操作完成 acquisition、retention 和 cycle；最低单侧力
3.232 N、最大穿透 3.102 mm、最大 release 前目标 XY 误差 7.813 mm，接触丢失帧为 0。
80/80 个视频完整解码且帧数与 parquet 一致，60/60 个训练相机视频哈希匹配。

因此 2026-08-01 当时的决策为（已由上面的吞吐优先决策取代）：

- Scene A / Task 0 的 20 条正式观察采集已完成并通过成功子集质量审核，冻结该数据集；
- 不进入有障碍物路径规划优化；
- 旧 C0 的 20 条成功数据保留且不覆盖；本批写入新的独立 LeRobot 数据集目录；
- 正确时间步、部署域和 4 mm 拾取间隙下的 Phase A/B 与独立 Phase C 已完成；
  admission seed 55505 已消费且整体未通过；
- 近侧 IK 参考点收敛修复已通过 22 条失败 pose 的静态原位回放；下一步使用新 seed 运行
  C2 后规划覆盖已经通过；
- C2 seed 66606 已消费，cube/L-block 通过，cuboid success@2 为 170/180，整体未通过；
- 当前专家成功率为 76.9%，95% 大规模采集准入标准保持不变，不把 20 条高质量成功子集
  误记为策略门禁通过；
- 下一步优先复用本批 44 条多物体规划失败和 6 条动态夹取失败做固定 seed 审计；其中仅
  1 条由 3 N 力门槛单独拒绝，其余 5 条为接触法向/闭合几何问题；
- `desk01_grasp_reliability_v2.json` 保留为本轮实验产物，不覆盖生产使用的
  `grasp_reliability.json`；
- 新的 `desk01_grasp_reliability_v2_pick_clearance4mm.json` 仅作为 Phase C 实验输入，
  未覆盖生产配置。

## 目录职责

```text
tasks/desk01/
  README.md                         稳定任务接口、场景语义和运行入口
  STATUS.md                         当前门禁结论与下一步（本文件）
  scenes/scenes.json                三个场景的资产集合与 targets
  scene.py                          场景加载、任务枚举、环境构建和最终语义判定
  layout.py                         全桌面连续随机 XY/yaw 与条件采样
  validation.py                     初态接触、穿透、静置和稳定性检查
  pipeline.py / difficulty.py       单 seed 准备流程与难度标签
  success.py                        盒内/留桌语义到通用放置度量的适配
  grasp_quality.py                  acquisition/retention 接触与提前掉落判定
  grasp_reliability.py/.json        当前生产 v1 可靠性加载与标定
  planning.py                       抓取、装箱、顺序、碰撞与回位规划
  expert/
    executor.py                     分层成功判定与自动执行
    recording.py                    50 Hz retention 审计与三相机记录
    retry.py / probe_randomized.py  同姿态候选回退与随机动态探针
    collect.py                      LeRobot 采集入口；当前冻结
    merge_shards.py                 成功分片的无损合并与审计
  feasibility/
    probe_single_grasp_sweep.py     当前 A/B/C 无干扰夹取基准主入口
    merge_grasp_sweep_results.py    分形状结果合并与 v2 标定生成
    replay_layered_success_regression.py
                                      历史成功/提前掉落样本回归
    probe_scene.py                  场景初态、静置和相机冒烟
    probe_easy_grasp.py             单立方体基础物理探针
    pick_place_probe.py             多物体抓放历史/诊断入口
    probe_single_place_sweep.py     隔离放置诊断
    inspect_initial_state.py        原生 Viewer 人工检查
    NOTES.md                        按时间累积的实验记录，含历史旧标准
  web/
    server.py / index.html          场景编辑、seed 位姿和规划诊断
```

文档使用顺序：

1. 先看本文件确认当前门禁与下一步；
2. 用 `README.md` 查稳定接口和运行命令；
3. 需要追溯实验过程时再看 `feasibility/NOTES.md`。其中标为历史的 60 mm 抬升、
   1 s 静置和全程双侧接触结论不再是当前成功标准。

生成数据、日志、轨迹与视频不进入 Git，也不经 Mutagen 同步，统一保存在 87 的
`/work/pengkun/so101-vla-migration/artifacts/`。

## 已验证工作

### 1. 场景与生命周期

- 盒子和物块共享完整桌面采样域，不使用固定前后排。
- 盒子连续随机 XY、yaw 在 ±20° 内；物块连续随机 XY、yaw 覆盖完整一周。
- 有向 footprint 留在桌面内，物体不叠放、不出生在盒内；物块中心受
  `0.115–0.390 m` 可达环约束。
- 初态不可接受的接触和稳定性问题在条件采样及物理门禁中处理；初态合法但不可规划的
  pose 仍计入基准失败分母。
- 所有任务从统一机器人初态开始，完成后在不重置物体的情况下回到相同初态；
  最大关节回位误差为 0.02 rad。

### 2. 分层成功标准

- `acquisition_success`：只承认 `fixed_jaw_box4–7` 和
  `moving_jaw_box2–3` 的双侧有效受力接触；初始接触每侧至少 0.5 N，额外收缩后每侧
  至少 3.0 N，法向对齐至少 0.8、最大穿透不超过 5 mm。
- `retention_success`：获取后完成标准短抬升和水平往返，显式 release 前没有真实脱离。
- `cycle_success`：放回误差不超过 10 mm、释放后稳定、无意外碰撞且机器人回位。
- `episode_success`：完整任务语义、释放、稳定、碰撞和回位均正确。
- 提前掉落只在 release 前连续 3 个 50 Hz 控制帧不接触任何机器人几何时触发；
  1–2 帧检测抖动只记录。
- `grasp_success` 已统一等同于 `retention_success`，不再受完整放置或回位结果污染。
- 旧的 60 mm 抬升、1 s 静置、2 mm 下滑和搬运每帧双侧 pad 接触均不是硬门槛。

### 3. 无干扰夹取基准

环境为单物块、无盒、无其它物体。每个候选从同一个精确物体 pose 的全新仿真实例执行：

```text
初态 → approach → descend → 接触闭合
→ 竖直抬升 30 mm → 朝桌面中心平移 20 mm → 原路返回 20 mm
→ 放回出生位置 → release → 机械臂回初态
```

运动使用 5 mm 笛卡尔节点与 1 ms 物理步长、50 Hz 控制，不使用障碍物高位绕行网络。

候选规模已经扩展为：

| 形状 | 当前生产候选 | 扩展 v2 候选 |
| --- | ---: | ---: |
| cube | 4 | 36 |
| cuboid | 8 | 36 |
| l_block | 10 | 30 |

### 4. 87 历史 A/B/C 结果（时间步错误，不可准入）

以下数值均由 5 ms 物理步长、10 Hz 实际控制产生，仅用于追溯失败样本和排序假设。
修正后的正式基准必须从 Phase A/B 重新生成，不能沿用这些通过率或 v2 动态标定。

Phase A 使用当前生产候选，每形状 36 个合法 pose：

| 形状 | 可规划 | top-1 retention | success@2 | top-1 cycle |
| --- | ---: | ---: | ---: | ---: |
| cube | 35/36 | 32/36 | 34/36 | 29/36 |
| cuboid | 34/36 | 25/36 | 30/36 | 23/36 |
| l_block | 34/36 | 27/36 | 32/36 | 22/36 |

Phase B 对扩展候选全量筛选，每形状 18 个合法 pose。按 Beta(1,1) retention 后验排序，
保留“全局前 6 + 每区域前 2”并集：

| 形状 | top-1 retention | success@2 | 晋级候选 |
| --- | ---: | ---: | ---: |
| cube | 13/18 | 16/18 | 17 |
| cuboid | 11/18 | 12/18 | 17 |
| l_block | 15/18 | 17/18 | 18 |

Phase C 使用独立 seed，每形状 9 区域 × 20 个合法 pose。每个 pose 只执行 top-1；
失败后才在干净同姿态环境执行第二候选：

| 形状 | top-1 acquisition | top-1 retention | success@2 | top-1 cycle | 覆盖率 | 成功最大穿透 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cube | 151/180 | 135/180（75.0%） | 155/180（86.1%） | 125/180 | 97.8% | 2.946 mm |
| cuboid | 152/180 | 133/180（73.9%） | 159/180（88.3%） | 122/180 | 98.3% | 2.800 mm |
| l_block | 149/180 | 133/180（73.9%） | 153/180（85.0%） | 117/180 | 96.7% | 2.653 mm |

准入要求为每形状 top-1 retention 至少 162/180、success@2 至少 171/180、每区域
top-1 至少 16/20、规划覆盖率至少 95%，且所有成功动作穿透不超过 3 mm。本轮只有覆盖率
和穿透要求通过。

最弱区域：

- cube：`center_near` 为 12/20；
- cuboid：`left_far` 为 9/20，`center_near` 为 11/20；
- l_block：`center_near` 为 6/20，规划覆盖为 16/20。

三个形状最常见的 top-1 失败均为 `no_opposing_pad_contact`，分别为 24、24、22 次。
夹持轴与机械臂径向高度对齐的分箱 top-1 retention 只有约 66–68%，近似切向分箱为
约 89–94%；这是明确相关性，是否作为排序特征仍需用新数据配对验证。放回失败分别为
12、12、14 次，只影响 cycle 诊断，不参与 retention 主排序。

### 5. 回归与完整性

- 本地与 87 上 desk01 定向测试：`79 passed`。
- 历史提前掉落 A 样本：acquisition 通过，但 release 前失联 19 帧，
  `pre_release_loss=true`，retention/episode 正确拒绝。
- 两个历史有效 C 样本：acquisition/retention/cycle/episode 全部通过，
  最大穿透分别为 1.943 mm 和 1.798 mm。
- Phase C 共 540 条合法计分记录，每形状 180、每区域 20；必需字段齐全。
- 每个 pose 最多执行两个候选，第二候选只在 top-1 retention 失败后执行。
- 所有成功动作穿透不超过 3 mm；合并 JSONL 中没有 NaN/Inf。
- 未运行正式采集，没有把失败 rollout 写成 LeRobot episode。

### 6. 2026-07-31 时间步与 L-block 复验

- 历史失败视频的物块并非单步传送：`retreat` 的 6 个连续 100 ms 控制帧累计移动约
  197 mm，最大单帧 43.8 mm；视频每帧跨 200 ms 仿真时间却按 25 fps 播放，因此视觉上
  又加速约 5 倍。
- 该 pose 的 L-block 质量为 60 g；历史轨迹最大采样接触力 23.7 N、最大穿透 2.87 mm。
  低质量会放大加速度，但根因是错误时间步下的粗控制、位置执行器持续推进，以及
  descend/close/retreat 多阶段接触，不是质量配置单独导致。
- 修正后首选为 `vertical_high_height_+4mm_fixed_pos`，retention 通过；双侧接触力
  5.02/3.77 N、最大穿透 1.132 mm、放回误差 2.651 mm。
- 发现时间步错误后立即停止完整 L-block 配对实验，保留 93 行部分 JSONL；没有消费新的
  admission seed。
- 三形状最终 smoke 使用 seed 44404、每格 1 个初态合法 pose：cube 8/9 可规划且
  top-1 8/9；cuboid 7/9 可规划、top-1 6/9；L-block 9/9 可规划、top-1 8/9、
  success@2 9/9。按可规划姿态合计为 top-1 retention/cycle 22/24。
- 门槛修复了 cuboid `center_far` 和 L-block `left_far` 的 top-1；cuboid `left_far`
  仍是 4 个候选全部失败，L-block `center_far` 仍是 top-1 失败、rank-2 成功。
- 曾配对验证 approach-first 排序可达到 23/24 retention，但 L-block `right_far`
  新候选的腕部相机与桌面穿透 0.105 mm；该排序已撤回，未进入生产策略。

### 7. 2026-07-31 正确时间步、占位对齐前 Phase A/B 重基准

Phase A 使用生产候选、seed 11101，每形状 9 区域 × 4 个初态合法 pose：

| 形状 | 可规划 | top-1 retention | success@2 | top-1 cycle | 成功最大穿透 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cube | 35/36 | 30/36 | 30/36 | 30/36 | 2.244 mm |
| cuboid | 34/36 | 28/36 | 29/36 | 28/36 | 2.621 mm |
| l_block | 34/36 | 26/36 | 29/36 | 25/36 | 1.818 mm |

Phase B 使用扩展候选、seed 22202，每形状 9 区域 × 2 个初态合法 pose：

| 形状 | 可规划 | top-1 retention | success@2 | top-1 cycle | 晋级候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cube | 18/18 | 15/18 | 15/18 | 15/18 | 16 |
| cuboid | 18/18 | 13/18 | 14/18 | 13/18 | 17 |
| l_block | 18/18 | 16/18 | 16/18 | 16/18 | 17 |

新 sweep summary 显式记录 1 ms 物理步长、20 substeps、20 ms 控制周期和 50 Hz
控制频率。固定时间步实验标定没有覆盖生产 v1 或历史 v2。Phase A 每个形状保留一条
top-1 成功和一条 `no_opposing_pad_contact` 失败三相机视频；6 条视频均完成结果 JSON、
contact sheet、日志、解码检查和 SHA-256。

该轮仍会采到部署布局拒绝的初始机器人占位 pose，因此只保留为时间步修正诊断；
后续标定和准入使用下一节的部署域结果。

### 8. 2026-07-31 部署域 Phase A/B 重基准

基准采样现直接复用 `layout.placement_overlaps_initial_robot`。cube/cuboid 保持 9 个区域；
L-block 排除结构性为空的 `center_near`，保留 8 个区域。

Phase A 使用生产候选、seed 11101，每个 included cell 4 个初态合法 pose：

| 形状 | 区域 | 可规划 | top-1 retention | success@2 | top-1 cycle | 成功最大穿透 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cube | 9 | 33/36 | 26/36 | 28/36 | 26/36 | 2.069 mm |
| cuboid | 9 | 35/36 | 25/36 | 27/36 | 25/36 | 2.605 mm |
| l_block | 8 | 32/32 | 27/32 | 29/32 | 26/32 | 1.375 mm |

Phase B 使用扩展候选、seed 22202，每个 included cell 2 个初态合法 pose：

| 形状 | 区域 | 可规划 | top-1 retention | success@2 | top-1 cycle | 晋级候选 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cube | 9 | 17/18 | 14/18 | 14/18 | 14/18 | 17 |
| cuboid | 9 | 16/18 | 10/18 | 11/18 | 10/18 | 15 |
| l_block | 8 | 16/16 | 13/16 | 15/16 | 13/16 | 14 |

部署域标定为 `desk01_grasp_reliability_v2_deployment_domain.json`，没有覆盖生产配置。
Phase A 保留每形状一条成功、一条 `no_opposing_pad_contact`，并额外保留 cuboid
`excessive_penetration`，共 7 条三相机视频；视频、JSON、contact sheet 和 SHA-256
均已验证。

### 9. 2026-07-31 拾取侧静夹爪 4 mm 安全间隙

`GRASP_FACE_CLEARANCE_M=1 mm` 继续描述已夹持物体的搬运/放置几何；新增的
`PICK_FACE_CLEARANCE_M=4 mm` 只用于打开夹爪的拾取目标。生产规划、基准探针和记录指标
统一调用 `pick_fixed_pad_target`，避免三个位置分别计算后漂移。

复用 Phase A 中三个形状各一条历史失败 pose，候选、初态和执行参数均不变：

| 形状 | 修改前轴向向内误差 | 修改前闭合前位移 | 修改后闭合前位移 | 修改后最大穿透 | 结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| cube | 5.460 mm | 3.873 mm | 0.981 mm | 1.387 mm | 失败 → cycle 成功 |
| cuboid | 6.600 mm | 2.333 mm | 0.000 mm | 1.023 mm | 失败 → cycle 成功 |
| l_block | 3.518 mm | 4.173 mm | 0.000 mm | 1.268 mm | 失败 → cycle 成功 |

三条新视频均为 976×240、25 fps，共 508/499/555 帧；OpenCV 解码、JSON 和 contact
sheet 人工检查通过。本地与 87 的 desk01 定向测试均为 `80 passed`。这是针对根因的最小
跨形状验证，不代替全域统计重基准。

### 10. 2026-07-31 4 mm Phase A/B 配对重基准

保持部署域、seed、pose 密度、候选库、1 ms/50 Hz 时间尺度和成功判据不变，仅将拾取侧
静夹爪间隙从 1 mm 改为 4 mm。

| 阶段 | 形状 | 1 mm top-1 / @2 | 4 mm top-1 / @2 | 4 mm 可规划 | 成功最大穿透 |
| --- | --- | ---: | ---: | ---: | ---: |
| A | cube | 26/36、28/36 | 31/36、31/36 | 32/36 | 2.201 mm |
| A | cuboid | 25/36、27/36 | 33/36、33/36 | 35/36 | 2.630 mm |
| A | l_block | 27/32、29/32 | 30/32、31/32 | 32/32 | 1.382 mm |
| B | cube | 14/18、14/18 | 15/18、16/18 | 17/18 | 2.544 mm |
| B | cuboid | 10/18、11/18 | 17/18、17/18 | 17/18 | 2.382 mm |
| B | l_block | 13/16、15/16 | 16/16、16/16 | 16/16 | 1.972 mm |

新标定晋级候选数为 cube 17、cuboid 15、L-block 13。Phase A/B 共出现 3 条
成功→失败回归：cube `center_near/6` 因 4 mm 目标超出唯一可行 IK；L-block
`left_far/21` top-1 无双侧接触但备用候选成功；Phase B cube `right_far/17` 是未标定
扩展候选顺序变化，新标定负责重新排序。3 条均已结构化记录，后两条保存视频。

本地和 87 定向测试均为 `80 passed`。5 条视频（3 成功、2 回归失败）均通过 OpenCV 解码，
contact sheet 人工检查与 JSON 一致。Phase B 视频审计同时修正了 `--all-candidates` 仍提前
截断候选的问题；该修正不影响 Phase A/B sweep 数据。

### 11. 2026-08-01 Phase C 独立准入

按 seed 55505 运行 520 个初态合法 pose。运行前直接将闭合附加量调整为 2.0%、单侧
法向力门槛调整为 0.10 N、最大允许穿透调整为 5 mm；不另做参数消融。三个分片均退出 0，
本地与 87 定向测试均为 80 passed。

| 形状 | 可规划 | top-1 | success@2 | 逐格门禁 | 最大成功穿透 | 结论 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| cube | 168/180 | 164/180 | 167/180 | 未通过 | 2.981 mm | 未通过 |
| cuboid | 170/180 | 160/180 | 165/180 | 未通过 | 2.908 mm | 未通过 |
| l_block | 157/160 | 151/160 | 156/160 | 通过 | 2.594 mm | 通过 |

cube `center_near` 只有 9/20 可规划，cuboid 为 13/20；22 条 cube/cuboid 不可达中
18 条集中在该格，主要失败为 `pick_ik` 和 `unreachable_approach`。cuboid 另有 9 条
top-1 双侧接触不足，其中 4 条由 rank 2 恢复。所有成功动作穿透均低于 3 mm，没有因新
5 mm 上限掩盖安全异常。

保存 5 条三相机视频：cube 成功、cuboid 同 pose 的 rank-1 失败/rank-2 恢复、L-block
同 pose 的抬升掉落/rank-2 恢复。视频全部完整解码，contact sheet 人工检查与 JSON 一致。
不可达样本无可执行轨迹，单独保存 planning diagnostics。

## 87 服务器产物

根目录：

```text
/work/pengkun/so101-vla-migration/artifacts/desk01_grasp_benchmark/
```

主要文件：

```text
phase_a_rollouts.jsonl
phase_a_summary.json
phase_b_rollouts.jsonl
phase_b_summary.json
desk01_grasp_reliability_v2.json
phase_c_cube_rollouts.jsonl
phase_c_cuboid_rollouts.jsonl
phase_c_l_block_rollouts.jsonl
phase_c_rollouts.jsonl
phase_c_summary.json
phase_c_integrity.json
phase_c_failure_examples.json
regression_A_drop.json
regression_C_line15.json
regression_C_line25.json
```

本次时间步审计与修正前后视频位于：

```text
/work/pengkun/so101-vla-migration/artifacts/desk01_grasp_v3_radial_ab_20260731/
  videos/l_block_center_near_pose21_rank1_failure.mp4
  videos/l_block_center_near_pose21_rank1_physics_audit_exact.log
  videos/l_block_center_near_pose21_fixed_timestep_long_edge_success.mp4
  l_block_center_near_pose21_fixed_timestep_all_candidates.jsonl
  fixed_timestep_ik_metrics_smoke_phase_a.jsonl
  fixed_timestep_final_grasp_gate_smoke_phase_a.jsonl
  fixed_timestep_final_grasp_gate_smoke_comparison.json
  videos/l_block_center_far_smoke_rank1_tracking_failure.mp4
  videos/l_block_center_far_smoke_rank2_success.mp4
  videos/cuboid_left_far_smoke_rank1_tracking_failure.mp4
  videos/l_block_left_far_final_grasp_gate_top1_success.mp4
  videos/cuboid_center_far_final_grasp_gate_top1_success.mp4
```

`phase_c_rollouts.jsonl` 是完整明细，`phase_c_summary.json` 是不含候选轨迹的大部分紧凑统计，
`phase_c_failure_examples.json` 保存每形状、每类已出现失败的代表轨迹。

正确时间步 Phase A/B 重基准位于：

```text
/work/pengkun/so101-vla-migration/artifacts/
  desk01_grasp_fixed_timestep_rebaseline_20260731/
    RESULTS.md
    run_manifest.json
    run_context.txt
    phase_a_rollouts.jsonl
    phase_b_rollouts.jsonl
    desk01_grasp_reliability_v2_fixed_timestep.json
    result_sha256.txt
    video_sha256.txt
    videos/phase_a_{cube,cuboid,l_block}_{success,failure}.mp4
```

部署域 Phase A/B 重基准位于：

```text
/work/pengkun/so101-vla-migration/artifacts/
  desk01_grasp_deployment_domain_rebaseline_20260731/
    RESULTS.md
    run_manifest.json
    run_context.txt
    phase_a_rollouts.jsonl
    phase_b_rollouts.jsonl
    desk01_grasp_reliability_v2_deployment_domain.json
    result_sha256.txt
    video_sha256.txt
    videos/phase_a_*.mp4
```

静夹爪 4 mm 安全间隙前后对照位于：

```text
/work/pengkun/so101-vla-migration/artifacts/
  desk01_pick_clearance_20260731/
    RESULTS.md
    run_manifest.json
    server_tests.xml
    sha256.txt
    videos/*_clearance4mm.{mp4,json,contact_sheet.png}
```

4 mm Phase A/B 配对重基准位于：

```text
/work/pengkun/so101-vla-migration/artifacts/
  desk01_grasp_pick_clearance4mm_rebaseline_20260731/
    RESULTS.md
    run_manifest.json
    regression_audit.json
    phase_{a,b}_rollouts.jsonl
    phase_{a,b}_vs_1mm.json
    desk01_grasp_reliability_v2_pick_clearance4mm.json
    server_tests.xml
    sha256.txt
    videos/*.{mp4,json,contact_sheet.png}
```

Phase C 独立准入位于：

```text
/work/pengkun/so101-vla-migration/artifacts/
  desk01_grasp_pick_clearance4mm_phase_c_20260801/
    RESULTS.md
    run_contract.json
    run_manifest.json
    failure_audit.json
    phase_c_{cube,cuboid,l_block}.jsonl
    phase_c_rollouts.jsonl
    server_tests.xml
    sha256.txt
    videos/*.{mp4,json,contact_sheet.png}
```

## 当前后续工作

1. 在 87 用 EGL 验证在线渲染与快照离线渲染的状态、动作、阶段、接触指标、图像和帧数一致。
2. 复用历史固定 seed 比较候选懒规划前后的规划耗时、IK 次数和规划覆盖，并核对物理拒绝、
   规划拒绝、动态成功三条路径都有完整 timings。
3. 运行至少 20 个动态实例的 80% warning-only pilot，随后审核 Parquet、三相机视频、帧数、
   哈希和成功轨迹质量。
4. 在显式分配 GPU 后分别运行 1/2/4 worker，报告相对加速与 CPU/GPU/内存使用，不设阻塞门槛。

## 历史后续计划（2026-08-02 起不再作为生产准入）

### P0：按正确时间尺度和部署域重建无干扰基准（已完成）

1. 已完成 1 ms/50 Hz 冒烟、IK/执行误差审计、部署域 Phase A/B、可靠度重建和代表视频。
2. 基准已复用部署布局占位判定，L-block `center_near` 已从 included cells 显式排除。
3. 旧 10 Hz 和占位对齐前数据只作历史诊断，不再参与标定或准入。

### P1：重建 4 mm 配对基准（已完成）

- 已使用相同 Phase A/B seed 和 pose 密度完成配对重跑、回归审计和 4 mm 标定。
- 三个形状的 top-1、success@2 和成功穿透通过配对门禁。

### P2：执行独立准入（已完成，整体未通过）

- 使用全新 seed 55505，不复用 Phase A/B pose。
- cube/cuboid 为 9 区域 × 20，L-block 为 8 个部署合法区域 × 20。
- 保持 5 mm 节点、30 mm 抬升、20 mm 往返和当前分层成功标准不变。
- 继续以所有初态合法 pose 为分母，不跳过不可规划姿态。
- cube/cuboid 分别要求 top-1 ≥162/180、success@2 ≥171/180；L-block 要求
  top-1 ≥144/160、success@2 ≥152/160。三者还须同时满足每区域 80%、覆盖率 95%
  和成功穿透 ≤5 mm，才允许进入下一阶段。

### P2.1：修复近区候选覆盖后执行 C2

1. 固定夹紧参数与 4 mm 安全间隙，不再继续放宽成功标准；L-block 暂时冻结。
2. 对 Phase C 的 22 条 cube/cuboid 不可达 pose 使用完整扩展库做覆盖审计；若完整库
   可规划，修改晋级策略以保证逐格几何覆盖，而不是扩充单次执行的回退次数。
3. 若完整库仍不可规划，再增加近区专用 fixed-side/approach 候选，并重放固定失败 pose；
   不用新随机 seed 调参。
4. 对 cuboid 的 9 条双侧接触不足重排候选，保留 rank-1 失败/rank-2 成功视频回归。
5. 定向回归通过后，用新的未消费 seed 执行同合同 C2；C2 通过前不进入 P3。

### P3：通过无干扰门禁后

1. 恢复有干扰多物体路径规划验证，区分夹取失败与路径失败；
2. 复验三个场景的全部任务、盒内联合排布、顺序搜索、释放稳定和最终回位；
3. 生成三相机代表视频并完成人工验收；
4. 运行小规模 pilot，端到端成功率达到 95% 后才恢复正式数据集采集。

其中“不把失败 rollout 写入 LeRobot 数据集”仍然有效；95% pilot 和冻结正式采集的要求已经
由当前约 80% warning-only、质量门禁不变的生产计划取代。
