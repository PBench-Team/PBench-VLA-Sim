# desk01 阶段状态

更新日期：2026-07-31

## 当前结论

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
Phase C，但本轮尚未运行。

因此当前决策为：

- 正式数据集采集继续冻结，不启动 `expert/collect.py`；
- 不进入有障碍物路径规划优化；
- 旧 C0 的 20 条成功数据保留，不追加新的 LeRobot episode；
- 正确时间步、部署域和 4 mm 拾取间隙下的配对 Phase A/B 已完成；尚未消费新的
  admission seed；
- `desk01_grasp_reliability_v2.json` 保留为本轮实验产物，不覆盖生产使用的
  `grasp_reliability.json`；
- 新的 `desk01_grasp_reliability_v2_pick_clearance4mm.json` 仅作为下一轮独立 Phase C
  的实验输入，不覆盖生产配置。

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
  `moving_jaw_box2–3` 的双侧有效受力接触；单侧力至少 0.05 N、法向对齐至少 0.8、
  最大穿透不超过 3 mm。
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

## 后续工作

### P0：按正确时间尺度和部署域重建无干扰基准（已完成）

1. 已完成 1 ms/50 Hz 冒烟、IK/执行误差审计、部署域 Phase A/B、可靠度重建和代表视频。
2. 基准已复用部署布局占位判定，L-block `center_near` 已从 included cells 显式排除。
3. 旧 10 Hz 和占位对齐前数据只作历史诊断，不再参与标定或准入。

### P1：重建 4 mm 配对基准（已完成）

- 已使用相同 Phase A/B seed 和 pose 密度完成配对重跑、回归审计和 4 mm 标定。
- 三个形状的 top-1、success@2 和成功穿透通过配对门禁。

### P2：执行独立准入

- 使用全新 seed 55505，不复用 Phase A/B pose。
- cube/cuboid 为 9 区域 × 20，L-block 为 8 个部署合法区域 × 20。
- 保持 5 mm 节点、30 mm 抬升、20 mm 往返和当前分层成功标准不变。
- 继续以所有初态合法 pose 为分母，不跳过不可规划姿态。
- cube/cuboid 分别要求 top-1 ≥162/180、success@2 ≥171/180；L-block 要求
  top-1 ≥144/160、success@2 ≥152/160。三者还须同时满足每区域 80%、覆盖率 95%
  和成功穿透 ≤3 mm，才允许进入下一阶段。

### P3：通过无干扰门禁后

1. 恢复有干扰多物体路径规划验证，区分夹取失败与路径失败；
2. 复验三个场景的全部任务、盒内联合排布、顺序搜索、释放稳定和最终回位；
3. 生成三相机代表视频并完成人工验收；
4. 运行小规模 pilot，端到端成功率达到 95% 后才恢复正式数据集采集。

当前明确不做：放宽成功标准、修改障碍物路径规划掩盖夹取失败、继续凑成功 episode、
或把本轮失败 rollout 写入 LeRobot 数据集。
