# desk01 阶段状态

更新日期：2026-07-26

## 当前结论

`desk01` 仍处于 **S2 可行性验证**。成功标准重构、无干扰夹取 A/B/C 基准和独立留出验证
已经完成；三个形状均通过规划覆盖率与 3 mm 穿透约束，但没有达到 top-1 retention、
success@2 和逐区域成功率门槛。

因此当前决策为：

- 正式数据集采集继续冻结，不启动 `expert/collect.py`；
- 不进入有障碍物路径规划优化；
- 旧 C0 的 20 条成功数据保留，不追加新的 LeRobot episode；
- `desk01_grasp_reliability_v2.json` 保留为本轮实验产物，不覆盖生产使用的
  `grasp_reliability.json`；
- 下一阶段只优化无干扰夹取候选、闭合控制与候选排序。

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

运动使用 5 mm 笛卡尔节点与正式执行速度，不使用障碍物高位绕行网络。

候选规模已经扩展为：

| 形状 | 当前生产候选 | 扩展 v2 候选 |
| --- | ---: | ---: |
| cube | 4 | 36 |
| cuboid | 8 | 36 |
| l_block | 10 | 30 |

### 4. 87 正式 A/B/C 结果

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

- 87 上 desk01 定向测试：`67 passed`。
- 历史提前掉落 A 样本：acquisition 通过，但 release 前失联 19 帧，
  `pre_release_loss=true`，retention/episode 正确拒绝。
- 两个历史有效 C 样本：acquisition/retention/cycle/episode 全部通过，
  最大穿透分别为 1.943 mm 和 1.798 mm。
- Phase C 共 540 条合法计分记录，每形状 180、每区域 20；必需字段齐全。
- 每个 pose 最多执行两个候选，第二候选只在 top-1 retention 失败后执行。
- 所有成功动作穿透不超过 3 mm；合并 JSONL 中没有 NaN/Inf。
- 未运行正式采集，没有把失败 rollout 写成 LeRobot episode。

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

`phase_c_rollouts.jsonl` 是完整明细，`phase_c_summary.json` 是不含候选轨迹的大部分紧凑统计，
`phase_c_failure_examples.json` 保存每形状、每类已出现失败的代表轨迹。

## 后续工作

### P0：继续无干扰夹取优化

1. 用失败代表轨迹逐项区分：
   - 候选几何本身不能形成对向接触；
   - IK/执行误差导致落点偏离；
   - 闭合行程、速度或额外夹紧量不合适；
   - 获取成功后在 lift / translation 中丢失。
2. 优先处理 `l_block/center_near`、`cuboid/left_far` 和三形状的
   `no_opposing_pad_contact`。
3. 对径向对齐度加入候选排序特征前，先做同 pose 的配对验证，避免把区域和可达性混杂
   误认为因果关系。
4. 增加标定样本量。Phase B 每区域只有 2 个 pose，现有区域后验不足以稳定泛化。
5. 调整候选点、闭合控制或排序后生成 `desk01_grasp_reliability_v3`；仍不覆盖 v1/v2。
6. 若使用本轮 Phase C 数据训练 v3，本轮 seed 必须视为已消耗，下一次准入验证必须使用
   全新的独立 seed。

### P1：重新执行独立准入

- 每形状仍为 9 区域 × 20 个初态合法 pose。
- 保持 5 mm 节点、30 mm 抬升、20 mm 往返和当前分层成功标准不变。
- 继续以所有初态合法 pose 为分母，不跳过不可规划姿态。
- 同时满足 top-1 90%、success@2 95%、每区域 80%、覆盖率 95% 和成功穿透 ≤3 mm，
  才允许进入下一阶段。

### P2：通过无干扰门禁后

1. 恢复有干扰多物体路径规划验证，区分夹取失败与路径失败；
2. 复验三个场景的全部任务、盒内联合排布、顺序搜索、释放稳定和最终回位；
3. 生成三相机代表视频并完成人工验收；
4. 运行小规模 pilot，端到端成功率达到 95% 后才恢复正式数据集采集。

当前明确不做：放宽成功标准、修改障碍物路径规划掩盖夹取失败、继续凑成功 episode、
或把本轮失败 rollout 写入 LeRobot 数据集。
