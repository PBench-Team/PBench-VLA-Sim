# 任务卡：desk01（桌面统一分拣）

> **冻结归档（2026-08-02）**：本目录是重构前的完整参考实现，内部路径和文档按归档时状态
> 保留，不再维护且不保证可直接运行。当前生产实现见 [`tasks/desk01/`](../../tasks/desk01/)。

> DESK01 把原来按子任务拆分的桌面任务（`desk_sort_same_color` / `desk_sort_diff_color` /
> `desk_place_all`）统一为一个任务：桌面只做一件事——把物块抓进指定盒子或留在桌面。

## 概要

| 项 | 内容 |
| --- | --- |
| 一句话目标 | SO101 按显式指令把桌面物块放进点名的『尺寸+颜色』盒子，或留在桌面 |
| 语言指令 | 由 `scene.py::build_instruction` 从 `targets` 生成，一律显式点名目标盒 |
| 成功判据 | `scene.py::evaluate`：每个放置块在其目标盒内、留桌块不在任何盒里（通用，无子任务专属逻辑） |
| 所用资产 | [`assets/desk/`](../assets/desk/)（大/中/小盒 × 红/黄/蓝；立方/长方/L 块 × 红/黄/蓝） |
| 当前阶段 | D1/D2 连续轨迹各 50 条已采集；D1 第一轮同 seed 优化达 76.7%，D2 为 89.3% |

> 术语区分：**任务标签用 `T1–T5`**（子任务），**阶段用 `S0–S6`**（生命周期），两者不要混淆。
> 当前门禁结果、87 产物和下一步以 [`STATUS.md`](STATUS.md) 为准。

## 设计原则（做减法）

1. **场景由桌面资产区分**：资产集合（哪些盒 + 哪些块）相同即同一场景。用尽量少的资产
   布局，每个布局承载尽量多的子任务。
2. **一个简单的形式化数据**：`scenes/scenes.json`（单个 JSON）。资产用**规范 id** 字符串数组
   （盒 = `size_color`、块 = `shape_color`，全局唯一）；任务只存 `targets`（块 id → 盒 id 或
   `null` 留桌）。**子任务与坐标都不入目录**：子任务由 `classify_targets` 现算，每个 episode
   的精确位姿由 `layout_seed` 物化并写入 attempt 元数据。
3. **子任务 = 同一资产上的不同 targets**，不改变物理布局。因此一条场景可承载多个子任务，
   从根上消除场景重复。指令全子任务共用同一显式模板。

## 随机布局（没有前后排角色分区）

- 盒子和物块使用同一个完整桌面域连续采样 XY；不会把盒子固定在远端、物块固定在近端。
- 盒子 yaw 连续采样于 `[-20°, +20°]`；物块 yaw 连续覆盖 `[-180°, +180°)`。
- 有向 footprint 必须完全在桌面内，任意资产之间至少保留 10 mm，物块不叠放、不出生在盒内。
- 物块在生成时排除初始机器人占用代理及张/合爪扫掠区，中心还必须位于无障碍 sweep
  标定得到的 `0.115–0.390 m` 可达环内。薄壁盒子不能用该粗代理直接判死，否则
  300×200 mm 大盒会退化为固定后排；盒壁是否真实干扰初态由 MuJoCo 接触门判断。
- 正式采集固定使用 `initial_clearance_guided`：仍在完整桌面域连续随机 XY/yaw，只排除
  真机布置时本就会避开的机器人初始占用。`full_table` 只保留为显式诊断模式，不再按 seed
  奇偶混入生产。sampling mode、pose proposal 数与拒绝原因均写入 attempt 和 manifest。
- 几何布局随后经过初态穿透、机械臂环境接触、静置漂移、IK、抓取、装箱、物体顺序和路径
  碰撞检查。一个 seed 只表示一个确切布局；失败布局与原因保留，不在内部偷偷换 seed。
- `simple / interleaved / crowded` 是采集配额，不是三套位置规则；所有类别仍共享同一采样域。

## 五个子任务（T 前缀，避免与阶段 S 撞）

| id | 名称 | 判别语义 |
| --- | --- | --- |
| T1 | 夹取所有物块 | 全部放入，无留桌 |
| T2 | 颜色对应放入 | 每个放置块与盒同色 |
| T3 | 颜色不对应放入 | 每个放置块与盒异色（无异色盒的块留桌） |
| T4 | 按形状放入 | 同形状进同盒，≥2 形状分到≥2 盒 |
| T5 | 按形状+颜色放入 | 形状与颜色两轴都需参与判别 |

## 覆盖（当前 3 个场景）

`scenes.json` 里手写的任务是每个场景的一个子集；用 `--enumerate` 可看到该资产布局能承载的
**全部**合法任务。例如场景 A 的资产实际能覆盖 T1–T5 全部。

| 场景 | 资产 | 手写任务命中 |
| --- | --- | --- |
| A | 大红盒 + 小蓝盒；红/蓝立方 + 红长方 | T1 / T2 / T3 / T5 |
| B | 大红盒 + 小黄盒；红/蓝立方 + 黄 L 块 | T1 / T4 |
| C | 大蓝盒；黄立方 + 蓝 L 块 | T3（含留桌） |

## 文件

- `scenes/scenes.json` — 场景目录（资产规范 id + 任务 targets），单个 JSON。
- `STATUS.md` — 当前阶段结论、已验证范围、87 产物和后续准入工作。
- `OPTIMIZATION_LOG.md` — 数据生产策略、性能改造、同条件基准与剩余瓶颈的时间线。
- `scene.py` — 加载/保存、指令生成、子任务分类（`classify_targets`）、一键枚举
  （`enumerate_tasks`）、结构校验；`make_env` 同时支持旧的确定性调试模板和随机
  `SceneInstance`；`evaluate` 是统一成功判据。
- `layout.py` — 同桌面域的可复现有向 footprint 条件采样、初始机器人占用区排除与采样
  拒绝统计；盒子 yaw 上限为 ±20°。
- `validation.py` — MuJoCo 初态穿透、机械臂接触、静置漂移和稳定性检查。
- `planning.py` — 三类形状抓取库、几何与实测可靠性廉价排序、首个可行即停止的候选懒规划、
  多套旋转盒内联合排布、关节边碰撞、高位分段笛卡尔运输、绕行节点和物体顺序搜索；
  长方体进入小盒时在盒沿上方
  70 mm 释放，以保留更可靠的短边抓点；生产默认使用共享初始位的张爪状态作为物体间
  安全中转，实验模式可从上一物体的安全 retreat 终态直接规划下一物体；两者都在任务完成后
  不重置物体地闭合夹爪回初始位。
- `grasp_quality.py` / `grasp_reliability.json` — acquisition / retention 分层判据、
  50 Hz 连续三帧真实脱离检测、最大 5 mm 夹爪压入，以及旧版 v1 可靠性表。
- `difficulty.py` / `pipeline.py` — 难度标签和“采样 → 物理 → 规划”的单 seed 准备结果。
- `expert/` — 接触感知自动执行、25 Hz 动力学/渲染派生状态快照与成功后离线三相机物化、
  写盘前 Parquet/trace/三视频帧数与哈希审核、随机成功率探针、
  单进程/多进程分片采集入口与完整 LeRobot v2.1 合并器。
- `success.py` — 把盒/块语义适配到 `tasks/common/placement.py` 的容器无关放置度量，
  并把通用 key 翻译回 desk 词汇（`in_box` / `supported_by_box` / `table_contact`）。
- `feasibility/` — S2 探针与记录：`probe_scene.py`（全场景初态零穿模 + 静置无漂移 + 三相机冒烟）、
  `probe_easy_grasp.py`（单块无干扰夹取基线）、`pick_place_probe.py`（多物体抓放，desk 抓放
  语义所在）、`probe_single_grasp_sweep.py`（A/B/C 三阶段、4/8/10 与 36/36/30 候选、
  全桌面分层 top-1 / success@2 隔离测试及 v2 可靠性表生成）、`inspect_initial_state.py`（原生 Viewer 人工检查）、
  `NOTES.md`（结论与待复验项）。
- `web/server.py` — 场景编辑与诊断服务器：除目录 API 外，提供随机几何采样和完整物理/规划
  API；完整规划接口需要 so101_nexus MuJoCo 环境。
- `web/index.html` — 单文件前端（原生 JS + Three.js CDN）：场景翻页、资产勾选、3D 预览、
  任务卡片编辑、一键枚举当前资产下全部合法任务、统计面板、树形勾选 + 子任务过滤导出
  （`tasks.jsonl` + 逐行对应的 `scenes.jsonl`）；还可输入 task/seed、点击资产查看精确位姿，
  并显示抓取点、目标点、规划顺序、难度与失败原因。

## 用法

```bash
# 纯 Python（本地即可）：列出每个 (场景 × 任务) 的指令并跑结构校验
python tasks/desk01/scene.py

# 一键枚举某场景资产下所有合法任务组合（默认只列命中子任务的；--all 含未归类）
python tasks/desk01/scene.py --enumerate A
python tasks/desk01/scene.py --enumerate A --all

# 建 env / 判成功需仿真环境
uv run --project "$SO101_NEXUS_ROOT" --package so101-nexus-mujoco python -c \
  "from tasks.desk01.scene import get_scene, make_env; make_env(get_scene('A'))"

# Web 场景编辑器 + 随机规划诊断（用 Nexus 环境启动才能调用完整规划接口）
"$SO101_NEXUS_ROOT/.venv/bin/python" tasks/desk01/web/server.py --port 8000

# 一个已验证随机 seed 的自动动态 smoke（只验证链路，不代表统计可靠性）
"$SO101_NEXUS_ROOT/.venv/bin/python" tasks/desk01/expert/probe_randomized.py \
  --scene C --task-index 0 --seed 10 --attempts 1 \
  --max-grasp-attempts 2 \
  --min-prepared-rollouts 1 --target-rollout-success-rate 0.80

# 至少 20 个动态实例后按 Success@2 检查约 80% 目标；低于目标只告警并正常退出
"$SO101_NEXUS_ROOT/.venv/bin/python" tasks/desk01/expert/probe_randomized.py \
  --scene C --task-index 0 --attempts 200 \
  --max-grasp-attempts 2 \
  --min-prepared-rollouts 20 --target-rollout-success-rate 0.80

# 正式单进程采集：默认 guided 初始化、最多两个动态候选、80% warning-only 目标
"$SO101_NEXUS_ROOT/.venv/bin/python" tasks/desk01/expert/collect.py \
  --scene A --task-index 0 \
  --episodes 20 --max-attempts 1000 --max-grasp-attempts 2 \
  --target-expert-success-rate 0.80 --minimum-reliability-samples 20 \
  --output-dir "$DATA_ROOT_DIR/desk01_A_task0_lerobot_v21"

# 实验性连续多夹取：上次放置 retreat 终态直接规划下一物体，任务结束后才回初始位
"$SO101_NEXUS_ROOT/.venv/bin/python" tasks/desk01/expert/probe_continuous.py \
  --scene C --task-index 0 --seed 100 --attempts 30 \
  --max-grasp-attempts 2 --minimum-paired-rollouts 20 \
  --output "$DATA_ROOT_DIR/desk01_continuous_paired_C.jsonl"

# 显式采集连续轨迹；全场景验证完成前，默认仍为 return_to_transit
"$SO101_NEXUS_ROOT/.venv/bin/python" tasks/desk01/expert/collect.py \
  --scene C --task-index 0 --episodes 20 --max-attempts 200 \
  --inter-object-transition continuous \
  --output-dir "$DATA_ROOT_DIR/desk01_C_continuous_lerobot_v21"

# 多进程采集；GPU 必须显式分配，默认仍为单进程
"$SO101_NEXUS_ROOT/.venv/bin/python" tasks/desk01/expert/collect_parallel.py \
  --scene A --task-index 0 --episodes 80 --workers 4 --egl-devices 0,1,2,3 \
  --max-attempts 4000 --output-dir "$DATA_ROOT_DIR/desk01_A_task0_lerobot_v21"

# 仅在需要做等额难度对照时显式开启
"$SO101_NEXUS_ROOT/.venv/bin/python" tasks/desk01/expert/collect.py \
  --scene A --task-index 0 --episodes 30 \
  --balanced-difficulty --max-attempts 3000

# 并行分片完成后无损合并；会重编号 parquet、校验三路视频并汇总全部失败分母
"$SO101_NEXUS_ROOT/.venv/bin/python" tasks/desk01/expert/merge_shards.py \
  --shard "$DATA_ROOT_DIR/A_task0/shard_0_lerobot_v21" \
  --shard "$DATA_ROOT_DIR/A_task0/shard_1_lerobot_v21" \
  --expected-episodes 20 \
  --output-dir "$DATA_ROOT_DIR/A_task0_lerobot_v21"

# S2 探针（需仿真环境）
"$SO101_NEXUS_ROOT/.venv/bin/python" tasks/desk01/feasibility/probe_scene.py
"$SO101_NEXUS_ROOT/.venv/bin/python" tasks/desk01/feasibility/probe_easy_grasp.py
"$SO101_NEXUS_ROOT/.venv/bin/python" \
  tasks/desk01/feasibility/probe_single_grasp_sweep.py \
  --phase a
"$SO101_NEXUS_ROOT/.venv/bin/python" \
  tasks/desk01/feasibility/probe_single_grasp_sweep.py \
  --phase b
"$SO101_NEXUS_ROOT/.venv/bin/python" \
  tasks/desk01/feasibility/probe_single_grasp_sweep.py \
  --phase c

# B/C 可按 --shape 分三个进程并行；完成后合并 rollout 与总标定
"$SO101_NEXUS_ROOT/.venv/bin/python" \
  tasks/desk01/feasibility/merge_grasp_sweep_results.py \
  --input cube.jsonl --input cuboid.jsonl --input l_block.jsonl \
  --output phase_b_rollouts.jsonl \
  --reliability-output desk01_grasp_reliability_v2.json

# 历史计划只读回归（输入 trials.jsonl 与行号由 artifacts 审计记录确定）
"$SO101_NEXUS_ROOT/.venv/bin/python" \
  tasks/desk01/feasibility/replay_layered_success_regression.py \
  --input "$TRIALS_JSONL" --line-index 0 --expect episode_success

# 原生 Viewer 人工检查初态（macOS 需 mjpython）
"$SO101_NEXUS_ROOT/.venv/bin/mjpython" tasks/desk01/feasibility/inspect_initial_state.py --scene A
```

## 当前吞吐基线（87，2026-08-02）

Scene C / Task 0、seed 10、每 worker 1 条配额、最多 3 个本地 attempt、50 settle steps、
不生成 preview 的弱扩展结果如下。GPU 0–3 均显式分配；结果不作为硬门禁。

| workers | 保存 episode | manifest episode/小时 | 相对加速 |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 25.57 | 1.00× |
| 2 | 2 | 45.57 | 1.78× |
| 4 | 4 | 66.52 | 2.60× |

单 worker 峰值 RSS 约 5.5 GiB、CPU 约 109–132%；四进程同时活跃时采样总 RSS 约
10.6 GiB、CPU 约 440%。EGL 离线渲染约 4 秒/episode，离散 `nvidia-smi` 采样未捕获到
短时峰值；当前主要瓶颈是 CPU 侧三路视频编码、全量解码校验和图像统计，单条约 75 秒。

独立 seed 100–129 的 warning-only pilot 得到 28 个可执行实例：Top-1 `20/28=71.4%`，
Success@2 `23/28=82.1%`，达到当前 80% 目标。30 个实例的规划 wall time 均值/P95 为
12.0/25.4 秒，动态执行均值/P95 为 4.66/8.14 秒。

历史 Scene A / Task 0 的 121 个固定 attempt 复验中，70 个旧物理通过实例的新旧规划覆盖
均为 `26/70=37.1%`，`lost=0`、`recovered=0`。新成功实例平均 671 次 IK、32 个完整候选
规划；失败实例仍需平均 1425 次 IK、70 个完整候选规划并尝试 3.91 个 placement option，
因此失败长尾仍是剩余规划瓶颈。固定 seed 77709 的 IK 从旧 profile 的 1288 降为 828。

同一批 Scene C / Task 0、seed 100–129 的连续多夹取成对实验中，28 个已规划实例的连续
规划覆盖为 28/28；回位/连续的 Top-1 分别为 71.4%/75.0%，Success@2 分别为
82.1%/85.7%。连续模式平均总关节路径由 22.02 降至 16.83 rad（-23.6%），动态执行均值
由 4.11 降至 3.72 秒（-9.4%）。4 个连续失败实例也全部在回位模式失败，未发现连续转移
独有的碰撞或掉落。详见 `OPTIMIZATION_LOG.md`。

## 阶段记录

### S1 场景设计
- [x] `scenes/scenes.json`：3 个场景覆盖 T1–T5
- [x] `scene.py`：加载/保存 + 指令模板 + 子任务分类 + 一键枚举 + 通用成功判据
- [x] 无头渲染冒烟、spawn 无穿模（`feasibility/probe_scene.py`）

### S2 可行性验证
- [x] 探针脚本就位（`probe_scene.py` / `probe_easy_grasp.py` / `pick_place_probe.py`）
- [x] 同桌面域随机 XY、有向 footprint、盒子 ±20°、物块全 yaw
- [x] 三类形状抓取候选、旋转盒内落点、物体顺序和碰撞路径规划
- [x] 成功任务在不重置物体的前提下碰撞检查回共享初始姿态
- [x] 成功判定拆为 acquisition / retention / cycle / episode；获取要求指定平面双侧
  受力接触且法向对齐，持有只在 release 前连续 3 个 50 Hz 帧无任何机器人接触时判掉落，
  不再使用 60 mm / 1 s / 2 mm 下滑硬门槛
- [x] 候选按实测成功率优先、路径长度次级排序；可靠性包含夹持轴相对机械臂径向的方向分箱
- [x] top-1 动态失败后重建同一精确初态、排除失败候选并重规划，分别报告 top-1 / success@K
- [x] 初始机器人占用区进入条件采样，不再把可预判的初态碰撞留给后置批量跳过
- [x] 初始张/合爪扫掠与物块中心标定可达环进入条件采样；物体间中转复用共享初始位
- [x] 随机三物体/两盒实例的自动规划与动态执行 smoke：严格成功且无非预期机械臂碰撞
- [x] Web seed 采样、点击位姿和规划/失败诊断入口
- [x] 三形状全候选无障碍标定完成（54 个 pose、231 个动态 candidate rollout）
- [x] 可靠性排序配对验证完成：独立 27 pose 留出集正式夹取 top-1 由 33.3% 提升到 66.7%，
  success@2 由 51.9% 提升到 77.8%
- [x] 首套盒内排布无完整路径时继续搜索后续联合排布，并共享入盒/物体计划缓存
- [x] 运输优先保持物块原 yaw，并在高位用 ≤60 mm / ≤30° 的笛卡尔节点分段；释放前记录
  物块与目标 XY 误差；持物 carry 单独限速到每控制帧 ≤0.010 rad。运输中不再要求每帧
  双侧 pad 接触，执行与录制重放统一使用 50 Hz 连续三帧真实脱离门禁
- [x] 长方体进入小盒时把释放高度从 60 mm 提到 70 mm，使短边抓点避开盒沿；独立
  10 个可规划实例 top-1 为 3/10，success@2 为 5/10
- [x] 多目标入盒任务最终静置观察从 80 帧延长到 200 帧；单目标任务保持 80 帧，不放宽
  速度/稳定性阈值
- [x] 单盒多物体联合排布优先覆盖大物块的不同姿态，不再让前几个名额全被同一姿态的微小
  位置变化占满
- [x] 采集器支持单独选择 task，报告 Top1 / Success@2 / Success@K、完整初始化分母和
  难度分布；自然难度分布为默认，等额难度为显式选项
- [x] 正式采集的一次无渲染动态执行同时记录 25 Hz 完整状态快照；仅成功轨迹离线恢复状态、
  渲染三相机并写入数据集，删除第二次动态重放；渲染、编码或完整性失败仍拒绝 episode
- [x] 抓取候选按廉价优先级逐个完整规划并首个可行即停止；Top-1 动态失败只重规划失败
  物体的下一候选，保持装箱位置、物体顺序和其他物体计划不变
- [x] attempt 记录各阶段 wall time 与规划工作量；manifest 汇总 P50/P95、漏斗和吞吐
- [x] 支持显式 EGL GPU 的多进程分片、互斥可复现 seed、精确配额和完整 shard 后合并
- [x] 无干扰 A/B/C 基准、36/36/30 扩展候选与 v2 Beta(1,1) 筛选代码就位
- [x] 在 87 完成 A/B/C 正式评测与 540 pose 完整性检查
- [x] 历史无干扰 90%/95% 准入实验已完成并归档；这些阈值不再阻塞当前数据生产
- [ ] 为 A 的近侧入盒与 B 的 L 块/小盒零间隙组合增加 task-aware 初始化或修正任务资产
- [x] 在独立 pilot 上运行至少 20 个动态实例并报告约 80% Success@2 告警目标
- [x] 历史 95% 硬准入已改为约 80% Success@2 预验证目标；低于目标告警但不丢弃合格数据
- [x] 在 87 完成同条件 1/2/4 worker 吞吐、资源占用和相对加速基准
- [x] 在 87 完成至少 20 个固定 seed 的回位/连续转移成对动态实验；连续 Success@2 ≥80%
- [ ] 在三个物体的 Scene A/B 验证连续模式后，再决定是否替换生产默认转移方式
- [ ] 人工验收（原生 Viewer 初态检查）
- [ ] 盒容量（中/大）真值确认（当前为假设值）

## 待确认

- 子任务是 T1–T5 五个（之前提到「6 个」是否笔误，或含一个基线「显式放置」）。
- 资产组合白名单是否收敛到「大 / 中中 / 中小小 / 大小」（只限制一幕有哪些盒，
  不限制盒子的空间位置）。
- 是否需要按规则枚举出更完整的少量场景集（当前 A/B/C 为最小覆盖示例）。
