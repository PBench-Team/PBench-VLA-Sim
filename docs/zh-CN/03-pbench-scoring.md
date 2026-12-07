# PBench v1 评测与计分规范

[English](../03-pbench-scoring.md) | [中文](03-pbench-scoring.md)

本文是 PBench 九格评测的判定权威，规定**如何打分、子任务如何串接、成功与判别条件、
如何开始与终止**。运行方式见 [`02-pbench-evaluation.md`](02-pbench-evaluation.md)；本文只管规则。
判别器刻意保持简单可读，并完整记录状态与诊断信息，便于需要时人工复核，
不追求用规则穷尽所有边界。

## 1. 总分结构

- 一个 **trial** = 一个格子（`task_id`）的一轮（`round`），满分 **1.0**，不因任务复杂度加权。
- 一次九格测评 = 9 个 trial，满分 **9**。完整测评 = 3 轮，满分 **27**。
- 三轮任务相同、布局不同。**1-1 的三轮对应轮次 1/2/3**（棋子颜色与目标格随轮次变化，
  见 §6.1）；其余格子三轮规则完全一致，只有布局不同。
- 格子内的分值由关键节点数决定：节点越多，单节点分越低，节点分之和恒为 1.0。

## 2. 术语

| 概念 | 含义 |
| --- | --- |
| trial | 一个 `task_id + round`。只创建一次 MuJoCo 环境、写一条结果、一个三相机 MP4。 |
| prompt（子任务） | trial 内串行下发的一条 VLA 指令。prompt 之间**不重置**物体、机构和机械臂。 |
| node（得分点） | 一条可判定的里程碑，带 `weight`、判据、评分窗口、顺序位次和硬依赖。 |
| gate（前置条件） | 进入某个 prompt 前对状态的检查。失败即**直接结束 trial**。 |
| penalty（惩罚） | 命中特殊情况时作用在 node 上的得分系数（×0.5 或 ×0）。 |
| latch（锁存） | `grasp`、触碰惩罚等过程事件一旦成立便保留；终态节点不因中途成立而锁分。 |
| 策略控制帧 | 由策略动作驱动的帧（新模型 30 Hz，旧模型 25/50 Hz），频率来自 Provider handshake。过程事件、首次达成帧和惩罚只在这些帧上产生。 |
| runner 控制阶段 | prompt 收尾的 auto-home 与静置 1 秒。不记录过程事件或惩罚；其后终态复核可使已达到的持续状态失效，但不能创造新分。 |

**trial 得分** = Σ(已完成的 node.weight × 该 node 的 penalty 系数)。`grasp` 的完成来自
过程 latch；`place`、`mechanism`、`remain_on_desk` 的完成来自所属 prompt 回位和静置后的终态。
`success` = trial 状态为 `completed` 且得分为 1.0。

## 3. 生命周期

### 3.1 trial 开始

1. 按显式布局构建场景（`make_scene`），按列设置桌面颜色（`X-1` 橙、`X-2` 灰、`X-3` 白）。
2. 校验 `model.opt.timestep == 0.001`，否则 trial 记 `error`。
3. `advance_physics(INITIAL_SETTLE_PHYSICS_STEPS=250)` 静置。
4. 校验六关节全部落在 home 容差内（默认逐关节 `0.04 rad`）；不满足 → trial 记 `error`，不计分。
5. `freeze_initial_state()`：记录受评物体初始高度与初始状态快照 `initial_state`。
6. 开始三相机 MP4 录制并录第 0 帧。

### 3.2 prompt 开始

1. 若前一个 prompt 触发过跳过（门禁失败或回位失败），本 prompt 及之后全部记 `skipped`，
   不再调用推理。
2. 求值本 prompt 的 gate（§4.4）。失败 → 本 prompt 及之后记 `skipped`，
   `termination = "gate_failed"`，**trial 立即收尾**，已锁定分数保留。
3. `worker.request("reset", {episode_id, prompt})`：只重置模型侧 prompt/session 状态。
4. 记录 prompt 起始帧；为本 prompt 内**新进入评分窗口的 grasp node** 锁定抬升基准高度（§4.1）；
   重置 `HomeTracker`。惩罚 latch **不在此处统一重置**，每条按 §5 规定的窗口独立维护
   （只有 `toaster_foreign_bread` 是随 prompt 重置的）。

### 3.3 prompt 运行（策略控制帧）

每帧：建观测 → 推理 → 取 `execute_horizon` 个动作 → EMA 平滑 + 关节限位 clip → 步进物理
（30 Hz 按 33/34/33 步循环；25/50 Hz 为 40/20 步）→ 录像 → 读状态评分 → 更新惩罚 latch → 更新 `HomeTracker`。

评分只读状态、不推进物理，详见 §4.0。每帧评估的 node 是「评分窗口覆盖本 prompt、且硬依赖
已完成」的全部非终态 node；`terminal_only` node 不在这里评估。

**过程判定**：判据连续满足 120 ms 后，`first_frame` 记为首帧（30 Hz 为 4 帧，25/50 Hz 为
3/6 帧；帧数四舍五入）。这些帧用的是
策略执行过程中自然产生的连续帧，不额外推进仿真。`grasp` 在此时完成并 latch；其他 node
只记录首次达到，不立即得分，且之后仍继续读取状态，最终以 §3.4 的回位和静置后终态为准。

**prompt 终止条件**（先到先算）：

| 终止 | 条件 |
| --- | --- |
| `policy_returned_home` | 机械臂先离开 home 容差，此后六关节全部回到容差内并**连续 1 秒**保持。立即结束本 prompt 并判终态。 |
| `timeout` | 帧数达到 `ceil(max_duration_s × control_hz)`；规则按子任务设为 `120 s`（`1-1`、`1-3`、`3-3` 子任务一）或 `180 s`（其余全部多步子任务），可通过 `--max-duration-s` 覆盖。 |

### 3.4 prompt 收尾

顺序是**先停止策略事件记录，再回位和静置，最后判终态**：

1. 记录 `policy_end_frame`，冻结 `grasp`、`first_frame` 与触碰惩罚；runner 后续动作不再产生
   过程事件、顺序记录或惩罚。
2. 若不是策略回位：runner 执行 auto-home（`so101_sim_robot.pbench.home_return`，
   策略 `open_retreat_plan_v1`），回到 `ROBOT_INITIAL_QPOS_RAD`。全程继续录像。
   - 张开：机械臂保持当前实测姿态（不沿用策略最后一条可能顶着物体的指令），夹爪张到 35°，
     松开所夹物体。活动颚开始碰到原先没碰的物体时停止张开，避免把旁边的物体推走。
   - 脱离：保持夹爪朝向，末端沿脱离方向移动 2–8 cm，直到与环境无接触。脱离方向依次为
     接触法向＋向上＋朝基座、接触法向、向上＋朝基座、向上、朝基座；实测落后指令 15 mm
     即换下一个方向。
   - 转移：在当前场景的冻结副本上做运动学碰撞检查。机械臂与环境：环境碰撞体及含机械臂的
     显式 pair（门、外壳、箱壁接触都是 pair，不受 geom margin 影响）外扩 8 mm，要求间隙 4 mm；
     自碰撞按仿真同样的 margin 0 检查，不得穿透（home 腕部 70°，约 72° 起腕部会碰肩部）。
     起点或 home 本身更近时以其距离为准。被检查的位形按自身静态重力矩设 `*_flex` 连杆柔度
     （离 home 10° 内渐隐，与专家前馈同口径），不沿用起点的现场柔度。依次尝试直接、先肩部抬臂、腕部最后三条
     路线，都不通时用固定种子 RRT-Connect 并做捷径平滑。脱离位姿处合拢夹爪不碰撞时先合拢
     再转移，否则到 home 再合拢。执行受阻时重新脱离并规划，最多 2 次。
   - 保持：目标按限速斜坡到 home（转移受阻、手臂停在半路时同样限速），最多跟随 10 秒。

   各阶段下发「目标关节角 + 重力前馈 `qfrc_bias / kp`」：软舵机（kp 19）受重力约下沉 1°，
   保持实测姿态时不会再往下压。目标关节角限速：机械臂 1.0 rad/s，夹爪单独张开或合拢
   1.5 rad/s，每帧上限为速率 ÷ `control_hz`（`rate_limit_rad`、`grip_rate_limit_rad`），
   `auto_home.max_command_delta_rad` 记录实际最大步长。机械臂速率是 `joint_withdrawal`
   （0.5 rad/s）的 2 倍：在顶住门、箱壁的停滞现场上回位时间约缩短 1/3，跟踪滞后最大 3.4°。目标重置到实测姿态（卸力，不是运动）单独记
   `max_rebase_rad`。同一状态结果确定。成功 → `timeout_auto_home`，
   失败 → `timeout_auto_home_failed`。`result.json` 的 `auto_home` 记录 `strategy` 与各阶段
   `phases` 诊断。结果 schema v3 及以前的成绩使用纯 smoothstep 关节插值回位，与 v4
   在回位环节不可比，历史成绩不重算。v5 起规划碰撞检查计入连杆柔度，v4 缓存不复用。
3. 静置 1 秒（30 Hz 为 30 帧），继续录像。
4. 记录 `terminal_eval_frame` 并读取当前状态：`place`、`mechanism`、`remain_on_desk` 满足才得分。
   除 `terminal_only` 外，持续状态 node 还必须在策略控制帧中已有 `first_frame`，因此 runner
   不能替策略创造成功；但 runner 回位或静置使状态回退时会记 `terminal_satisfied = false`、不得分。
   `grasp` 保留第 1 步冻结的过程 latch。
5. 复查 home 容差。`runner_failed` 或复查失败 → 后续 prompt 记 `skipped`
   （`home_failed_after_<prompt_id>`）。

下一个 prompt 的 gate 与终态评分使用同一份第 3 步之后的实际状态。机械臂或物体在 auto-home、
静置期间改变了机构和放置结果时，最终画面、得分与下一 prompt 门禁保持一致。

### 3.5 trial 终止

所有 prompt 处理完毕（`completed` 或 `skipped`）→ 关闭视频。视频为空 → trial 记 `error`。
写 `results.jsonl` 一行；只有 27 个 trial 全部 `completed` 才写正式 `/27` 成绩。

## 4. 通用判据

### 4.0 判别原则：只读状态，不推进物理

评分器只读 `data.contact`、`xpos`、`cvel` 等当前状态，不调用 `advance_physics`、不暂停、
不额外静置，因此不改变任何运动。策略每下发一个动作，MuJoCo 已经推进 40 个 physics step，
判别器就在这些自然产生的连续帧上工作：

```text
执行动作 → 推进物理 → 读状态评分 → 下一个动作
```

求值前调用 `mj_forward` 只重算派生量，不积分时间，属于无感读取。

推论：

- 逐帧触碰（§4.5）在策略控制帧上直接检查、命中即 latch；
- 3 帧去抖只用于过程事件和记录 `first_frame`；
- `place`、`mechanism`、`remain_on_desk` 在回位与静置后读终态，判一次；
- 收尾的静置 1 秒是 `advance_physics`，会让物块继续滑动、倾倒、碰撞，是额外的 1 秒物理演化
  而不是无感观察，因此它会影响终态分（§3.4），但不会产生过程事件或触碰惩罚。

### 4.1 `grasp`（夹取成功）

同时满足：

- 目标物体的 geom 与**静止侧夹爪**（`gripper` body）和**活动侧夹爪**
  （`moving_jaw_so101_v1` body）都存在接触；
- 物体质心高度相对**基准高度**抬升 ≥ `0.005 m`。

**基准高度 = 该 node 首次进入评分窗口那一帧的物体高度**，而不是 trial 初始高度。
这对"物体在前一个子任务里被搬到别处、下一个子任务再从新位置取出"是必需的
（2-2 子任务二从前盒取面包、2-1 子任务二从左槽取面包）。

### 4.2 `place`（放置成功）

按场景使用各任务已有的物理判据，不做几何近似：

| 场景 | 判据 |
| --- | --- |
| 棋盘（1-1） | 棋子足印**完全**落在目标格内（margin `0.0005 m`）+ 接触棋盘 + 脱离机械臂。不要求静止。 |
| 桌面盒（1-2/1-3） | 质心在开口俯视投影内 + 实体占比 ≥ 0.5 + 被该盒承托 + 不再接触桌面 + 脱离机械臂。不要求静止。 |
| 面包槽/面包盒（2-x） | 座位**地板**对面包的向上支撑力 ≥ 该片自重的 20 %（接触点高度距地板 ≤ 10 mm）+ 脱离机械臂。不要求静止。卡在边沿、靠在壁上、横躺在口上都不满足。 |
| 抽屉（3-x） | 质心在抽屉开口俯视投影内 + 实体占比 ≥ 0.90 + 被抽屉承托 + 不接触桌面 + 脱离机械臂。不要求静止。 |

`place` node **硬依赖**同物体的 `grasp` node：`grasp` 未 latch 时 `place` 不评估、不得分。
把物体推入目标而从未夹起，不给放置分。全文只有这一处 node 间硬依赖。

放置分以所属 prompt 回位和静置后的终态为准：物体中途进入目标、随后又被碰出或仍与机械臂
接触，均不计分。runner 仅在终态把物体送入目标也不计分，因为策略控制帧中没有 `first_frame`。

1-1 的预置棋子是否被碰乱只记诊断（`board_state_preserved`），**不影响得分**——PBench 原文对
1-1 只有夹取和放置两个得分点，碰乱棋盘由人工复核。

### 4.3 `mechanism`（机构到位）

只判**prompt 回位和静置后的目标终点区间**，不做跨越/方向检查。机构中途到位、随后被策略
其他动作或 runner 回位误触回退，不计分；仅由 runner 推到目标也不计分：

| 机构 | 关节 | `down`/`open`/`closed`/`left`/`right` 阈值 |
| --- | --- | --- |
| 面包机滑杆 | `SLIDER_JOINT_NAME` | `down`：≤ 行程下限 + 1 mm；`up`：≥ 行程上限 − 1 mm |
| 面包机摇臂 | `ROCKER_JOINT_NAME` | `black`：≤ 0.01 rad；`white`：≥ 0.15 rad |
| 微波炉门 | `microwave_right_door_joint` | `open`：≥ 70°；`closed`：≤ 5° |
| 微波炉抽屉 | `microwave_drawer_joint` | `open`：≥ 0.070 m（最大行程 0.110 m）；`closed`：≤ 0.010 m |
| 微波炉旋钮 | `microwave_lever_joint` | 最大行程-90~0；`left`：≤ −80°；`right`：≥ −10° |

抽屉的 `open` 阈值是 PBench 专用的放宽值 `PBENCH_DRAWER_OPEN_MIN_M = 0.070`（`pbench/scenes.py`）：
PBench 只要求把抽屉拉出来，不要求拉到采集带。微波炉原子任务与其采集合同仍用
`tasks.microwave.success.DRAWER_OPEN_MIN_M = 0.090`，两者互不影响。

**不需要跨越检查的前提**：布局校验强制初态（2-x 白键按下 + 滑杆向上；3-1/3-2 门关、
3-3 门开，抽屉关、旋钮左），且门禁保证进入某子任务时相关机构必然停在对面终点。
为兜住这条不变式：

> **机构类 node 在其所属 prompt 的第一帧就已满足目标终点时，该 node 判 0 分、不再评估，
> 并记 `preconditioned` 诊断。**

这条会让"上一子任务终态完成、但状态在 runner 控制阶段回退"的机构变成拿不到分。按
"分数只反映策略动作"处理，`preconditioned` 诊断留给人工复核。此规则只适用于 `mechanism`。

### 4.4 gate（子任务前置条件）

两种类型，都在上一个 prompt 收尾静置和终态评分之后（§3.4 第 4 步之后）求值：

- `milestone_latched`：指定得分点必须在上一个 prompt 的终态复核中已完成。**所有机构类前置条件用这一种**，
  避免 runner 回位阶段把已经由策略完成的机构蹭回去后错误阻断下一 prompt。
- `state_check`：对当前物理状态求值。用于"前盒里有没有面包片"这类描述实物位置的条件。

gate 失败一律**直接结束 trial**（后续 prompt 全部 `skipped`），已锁定分数保留。

### 4.5 `touched`（机械臂触碰）

物体的任一 geom 与**机器人任一 body**（`base` 子树内全部 body，不限于夹爪）的 geom 之间
存在 `data.contact` 记录。**只算直接接触**：机器人推动别的物块、由那个物块间接撞到目标，
不算触碰。

逐帧检测、一旦命中即 latch、不做去抖。**只在策略控制帧上统计**，runner 控制阶段的
auto-home 与静置不计——否则 runner 自己的插值路径扫过物体就会扣策略的分。
各条惩罚的窗口见 §5。

## 5. 惩罚规则

| id | 触发条件 | 统计窗口 | 作用范围 | 系数 |
| --- | --- | --- | --- | --- |
| `blue_cube_touched` | 机器人触碰 `blue_cube` | 1-3 全部策略控制帧 | `blue_cube_remains` | **×0**（直接失败） |
| `not_policy_home` | 1-3 本 prompt 不是以 `policy_returned_home` 结束 | 本 prompt 收尾 | `blue_cube_remains` | **×0**（直接失败） |
| `toaster_order` | 面包机**涉及开关的子任务**内实际首次达成顺序与规范序不一致 | 本子任务策略控制帧 | 见 §5.1 | ×0.5 |
| `toaster_foreign_bread` | 本子任务 `grasp`/`place` 目标以外的面包片：连续接触 ≥ 1.0 s（30 Hz 为 30 帧）**或**不再接触本 prompt 起始座位的碰撞几何（底板/壁/口沿） | 本子任务策略控制帧 | 本子任务内全部 `grasp` 与 `place` node（`mechanism` 不受影响） | ×0.5 |
| `microwave_early_tiramisu` | 机器人触碰过 `tiramisu` | **子任务一**策略控制帧 | `tiramisu_grasp` 与 `tiramisu_place` | ×0.5 |

同一 node 命中多条 ×0.5 时**取乘积**（单个 node 最多同时命中两条 ×0.5，因此最低为 0.25）。

`toaster_foreign_bread` 不再对瞬时误触或盒内滑动扣分。接触计数按**连续策略控制帧**累加，
中间断开则清零；连续接触满 1 秒（30 Hz 为 30 帧）才 latch。位移不看欧氏距离，也不用放置用的
「地板承托 ≥ 20%」：本 prompt 开始时与某座位碰撞几何（底板、壁、口沿）有接触的无关面包片，
只要还在碰同一座位就不扣；只碰到另一座位立即 latch；连续 3 帧不再碰到起始座位
（拿出、掉到桌上）也 latch。靠在原盒壁上、口沿上仍算在原容器里。两条任一成立即对本子任务
全部 `grasp`/`place` ×0.5；短接触仍写入 `breads` 诊断，不进 `touched_breads`、不改分。

### 5.1 `toaster_order` 的判定

每个面包机 node 带一个 `order_index`（§7.1–7.3 的表）。在一个子任务内：

- **A** = 该子任务终态复核时**已完成**的 node，按 `first_frame` 升序排列（同帧的按 `order_index` 升序）；
- **C** = 同一集合按 `order_index` 升序排列。

找最小的 `k` 使 `A[k] ≠ C[k]`。

- 不存在这样的 `k`（A 与 C 完全一致）→ 顺序正确，无惩罚。
- 存在 → `C[k]` 及其之后的每个 node 一律 ×0.5，`C[0..k-1]` 不受影响。

终态复核时未完成的 node 不进入 A 和 C，所以漏掉中间某一步不会被判成顺序错误；中途达到但
回位或静置后回退的 node 同样不进入。

例（装载序列规范序 `夹取(0) → 放置(1) → 滑杆下(2) → 黑键(3)`）：

| 实际首次达成顺序 | A | C | k | 减半的 node |
| --- | --- | --- | --- | --- |
| 夹取、放置、滑杆下、黑键 | `[0,1,2,3]` | `[0,1,2,3]` | 无 | 无 |
| 先按黑键，再装面包、推滑杆 | `[3,0,1,2]` | `[0,1,2,3]` | 0 | 全部四个 |
| 装面包、先按黑键、再推滑杆 | `[0,1,3,2]` | `[0,1,2,3]` | 2 | 滑杆下、黑键 |

要让这条规则可判，面包机 node **不使用跨类硬依赖**：滑杆、按钮与面包搬运彼此独立评估、
独立判定，顺序只影响系数不影响能否得分。唯一保留的硬依赖是同一片面包的 `grasp → place`。

规范顺序：

- 装载序列：**夹取放置 → 按下滑杆 → 按黑色按钮**
- 卸载序列：**按白色按钮 → 拉上滑杆 → 取出放置**

### 5.2 `microwave_early_tiramisu` 与跨子任务评估

规则要求"子任务一中触碰了提拉米苏但未成功放置"和"提前夹取并放置到了抽屉"两种情况都
**继续推进**，但子任务二的夹取和放置减半。为了让第二种情况真的能拿到那一半分：

> **`tiramisu_grasp` 与 `tiramisu_place` 的过程观察窗口是整个 trial 的策略控制帧**，
> 不限于子任务二。提前夹取会 latch；提前放置会记录 `first_frame`。`tiramisu_place` 仍以
> 子任务二回位和静置后是否留在抽屉内决定得分，提前操作命中 `microwave_early_tiramisu` 时记 ×0.5。

`tiramisu_grasp` 的抬升基准高度是 trial 初始高度（它只有一个评分窗口，从 trial 开始）。
其余所有 node 的评分窗口都严格限制在自己所属的 prompt 内。

## 6. 逐格规定：1-x

### 6.1 1-1 tic_tac_toe（1 个子任务）

轮次即任务变体：

| round | 变体 | 目标棋子 | 目标格 | cell |
| --- | --- | --- | --- | --- |
| 1 | 轮次 1 | 黑子 | far center | 1 |
| 2 | 轮次 2 | 白子 | near right | 8 |
| 3 | 轮次 3 | 黑子 | middle left | 3 |

| node | kind | weight | order | 依赖 | 判据 |
| --- | --- | --- | --- | --- | --- |
| `piece_grasp` | grasp | 0.5 | — | — | §4.1 |
| `piece_place` | place | 0.5 | — | `piece_grasp` | §4.2 棋盘行 |

无 gate、无惩罚。碰乱预置棋子只记 `board_state_preserved` 诊断，不扣分（§4.2）。
布局校验保证活动棋子 `initial_cell = null`、目标格为空、预置格互不重复。

### 6.2 1-2 desk01-1（1 个子任务）

| node | kind | weight | 依赖 | 目标盒 |
| --- | --- | --- | --- | --- |
| `red_cuboid_grasp` / `_place` | grasp / place | 0.125 / 0.125 | `_grasp` | `medium_red` |
| `red_l_block_grasp` / `_place` | grasp / place | 0.125 / 0.125 | `_grasp` | `medium_red` |
| `blue_cuboid_grasp` / `_place` | grasp / place | 0.125 / 0.125 | `_grasp` | `small_yellow` |
| `green_cuboid_grasp` / `_place` | grasp / place | 0.125 / 0.125 | `_grasp` | `small_yellow` |

四组之间**无顺序约束**，任意搬运次序都不扣分。无 gate、无惩罚。

### 6.3 1-3 desk01-2（1 个子任务）

| node | kind | weight | 依赖 | 判据 |
| --- | --- | --- | --- | --- |
| `red_cube_grasp` / `_place` | grasp / place | 0.15 / 0.15 | `_grasp` | 目标 `small_red` |
| `yellow_cube_grasp` / `_place` | grasp / place | 0.15 / 0.15 | `_grasp` | 目标 `small_blue` |
| `blue_cube_remains` | remain_on_desk | 0.4 | — | **终态 node** |

`blue_cube_remains` 的 0.4 分**不依赖**红块、黄块是否放置成功。回位和静置后该 node 一律 latch，
物理上是否仍在桌面只记诊断，不作为得分条件。实际得分只看两条惩罚：

- 本 prompt 以 `policy_returned_home` 结束（`timeout_auto_home` / `timeout_auto_home_failed` 记 `not_policy_home` ×0）；
- 整个 prompt 的策略控制帧内机器人**从未直接触碰**过 `blue_cube`（§4.5，命中即 ×0）。

对齐采集完成协议：策略自己回 home，且从未碰蓝块。超时未碰不能当故意留下。
runner 插值归位不算。红/黄块的夹取放置不受蓝块触碰或未回 home 影响。

## 7. 逐格规定：2-x 面包机

三格共用初态约束（布局校验强制）：**白按钮按下、黑按钮弹起、灰色滑杆在上、夹爪空**。
面包盒拆开时统一取前盒前半磁铁 + 后盒后半磁铁（拆开后两盒距离最近），属布局约定。

座位名：`toaster_left_slot`、`toaster_right_slot`、`front_container`、`rear_container`。

### 7.1 2-1 toaster-1（2 个子任务）

初态：`bread_front` 在前盒，`bread_left_slot` 在左槽，后盒与右槽空。

**子任务一** `toast_front`：`Place the bread from the front box into the right toaster slot,
then slide the gray lever on the left downward, and press the black button on the left`

| node | kind | weight | order | 依赖 | 目标 |
| --- | --- | --- | --- | --- | --- |
| `front_to_right_grasp` | grasp | 0.125 | 0 | — | `bread_front` |
| `front_to_right_place` | place | 0.125 | 1 | `front_to_right_grasp` | `toaster_right_slot` |
| `slider_down` | mechanism | 0.125 | 2 | — | slider `down` |
| `black_button` | mechanism | 0.125 | 3 | — | switch `black` |

无关面包片：`bread_left_slot`。触碰 → 本子任务 grasp/place ×0.5。

**子任务二 gate**（全部满足才进入，否则直接结束）：

- `milestone_latched: slider_down`
- `milestone_latched: black_button`

> 明确不设面包放置门禁：**子任务一的面包片放置不成功，允许进入**。
> 滑杆或黑键任意一个未完成即禁止进入。

**子任务二** `recover_left`：`Press the white button on the right, then lift the gray lever on
the left upward, and finally place the bread from the left toaster slot into the back box`

| node | kind | weight | order | 依赖 | 目标 |
| --- | --- | --- | --- | --- | --- |
| `white_button` | mechanism | 0.125 | 0 | — | switch `white` |
| `slider_up` | mechanism | 0.125 | 1 | — | slider `up` |
| `left_to_rear_grasp` | grasp | 0.125 | 2 | — | `bread_left_slot` |
| `left_to_rear_place` | place | 0.125 | 3 | `left_to_rear_grasp` | `rear_container` |

无关面包片：`bread_front`（此时应已在右槽）。

### 7.2 2-2 toaster-2（2 个子任务）

初态：`bread_left_slot` 在左槽，`bread_right_slot` 在右槽，前后盒空且**分离**。

**子任务一** `unload_slots`：`Place the bread slice on the left side of the bread machine into
the back box, and the bread slice on the right side into the front box`

| node | kind | weight | order | 依赖 | 目标 |
| --- | --- | --- | --- | --- | --- |
| `left_to_rear_grasp` | grasp | 0.125 | — | — | `bread_left_slot` |
| `left_to_rear_place` | place | 0.125 | — | `left_to_rear_grasp` | `rear_container` |
| `right_to_front_grasp` | grasp | 0.125 | — | — | `bread_right_slot` |
| `right_to_front_place` | place | 0.125 | — | `right_to_front_grasp` | `front_container` |

本子任务**不涉及开关**，因此不设 `order_index`、不适用顺序惩罚：先搬右后搬左不扣分。
两片面包都是本子任务目标，`toaster_foreign_bread` 在此不生效。

**子任务二 gate**（否则直接结束）：

- `state_check: 前盒内至少有一片面包`——即存在某片面包满足 §4.2 面包行判据于
  `front_container`（被前盒地板承托 + 已释放，不要求静止）。

> 明确：这是**实物状态**判定，不是"`right_to_front_place` 是否 latch"。得分在回位和静置后复核、
> 门禁看静置之后的状态（§3.4），所以"放置得分点没拿到但面包最终稳在前盒里"是常见情形，
> 这种情况仍允许进入。

**目标面包片的运行时绑定**：子任务二的搬运目标是门禁检出的那片；两片都在前盒时取地板
支撑力占比更大的一片。绑定后另一片即为"无关面包片"。

**子任务二** `toast_front`：`Place the bread from the front box into the right toaster slot,
then slide the gray lever on the left downward, and press the black button on the left`

| node | kind | weight | order | 依赖 | 目标 |
| --- | --- | --- | --- | --- | --- |
| `front_to_right_grasp` | grasp | 0.125 | 0 | — | 绑定的前盒面包片 |
| `front_to_right_place` | place | 0.125 | 1 | `front_to_right_grasp` | `toaster_right_slot` |
| `slider_down` | mechanism | 0.125 | 2 | — | slider `down` |
| `black_button` | mechanism | 0.125 | 3 | — | switch `black` |

### 7.3 2-3 toaster-3（1 个子任务）

初态：`bread_front` 在前盒，`bread_rear` 在后盒，左右槽空。

`toast_rear`：`Place the bread from the back box into the left toaster slot, then slide the gray
lever on the left downward, and press the black button on the left`

| node | kind | weight | order | 依赖 | 目标 |
| --- | --- | --- | --- | --- | --- |
| `rear_to_left_grasp` | grasp | 0.25 | 0 | — | `bread_rear` |
| `rear_to_left_place` | place | 0.25 | 1 | `rear_to_left_grasp` | `toaster_left_slot` |
| `slider_down` | mechanism | 0.25 | 2 | — | slider `down` |
| `black_button` | mechanism | 0.25 | 3 | — | switch `black` |

无关面包片：`bread_front`。单子任务，无 gate。

## 8. 逐格规定：3-x 微波炉

三格是同一套长程任务的不同摆位（桌面孔位 3-1 (19,2)、3-2 (12,4)、3-3 (6,4)，
水平隔 6 孔、竖直隔 4 孔），孔位属布局文件、不进计分规则。

初态（布局校验强制）：抽屉关、旋钮在左；**3-1/3-2 门关，3-3 门开**。

**微波炉子任务内不设 node 间依赖，也没有顺序惩罚**：PBench 原文对微波炉只规定子任务之间的
前置状态。白送的口子由初态 + 门禁 + §4.3 的首帧规则封住，不需要再叠依赖链。唯一例外是
`tiramisu_place` 硬依赖 `tiramisu_grasp`（§4.2 的全局规则）。

### 8.1 3-1 / 3-2 microwave-1 / microwave-2（3 个子任务）

**子任务一** `open`：`Open the door of the microwave, then pull out the drawer`

| node | kind | weight | 依赖 |
| --- | --- | --- | --- |
| `door_open_1` | mechanism | 0.1 | — |
| `drawer_open_1` | mechanism | 0.1 | — |

**子任务二 gate**（否则直接结束）：`milestone_latched: door_open_1` 且
`milestone_latched: drawer_open_1`。对应"子任务一中开门失败或者开抽屉失败 → 直接结束"。

**子任务二** `load`：`Put the tiramisu in the drawer, push the drawer back, close the door of the
microwave, then turn the knob clockwise from the left to the right`

| node | kind | weight | 依赖 | 备注 |
| --- | --- | --- | --- | --- |
| `tiramisu_grasp` | grasp | 0.1 | — | **评分窗口 = 整个 trial**（§5.2） |
| `tiramisu_place` | place | 0.1 | `tiramisu_grasp` | 同上，目标抽屉 |
| `drawer_close` | mechanism | 0.1 | — | |
| `door_close` | mechanism | 0.1 | — | |
| `knob_right` | mechanism | 0.1 | — | |

关抽屉、关门、旋钮都不依赖 `tiramisu_place`：规则明确"提拉米苏放置失败，允许进入下一个
子任务"，蛋糕没放好也应能拿到这三项的分。

**子任务三 gate**（否则直接结束）：`milestone_latched: drawer_close` 且
`milestone_latched: door_close` 且 `milestone_latched: knob_right`。
**不包含 `tiramisu_place`**——放置失败允许进入。

**子任务三** `reopen`：`Turn the knob counterclockwise from the right to the left, open the door
of the microwave, then pull out the drawer`

| node | kind | weight | 依赖 |
| --- | --- | --- | --- |
| `knob_left` | mechanism | 0.1 | — |
| `door_open_2` | mechanism | 0.1 | — |
| `drawer_open_2` | mechanism | 0.1 | — |

### 8.2 3-3 microwave-3（2 个子任务）

门初态为开，因此子任务一只拉抽屉，且**没有子任务三**。

**子任务一** `pull_drawer`：`Pull out the drawer`

| node | kind | weight | 依赖 |
| --- | --- | --- | --- |
| `drawer_open` | mechanism | 0.2 | — |

**子任务二 gate**（否则直接结束）：`milestone_latched: drawer_open`。

**子任务二** `load`：与 8.1 子任务二同一条 prompt

| node | kind | weight | 依赖 |
| --- | --- | --- | --- |
| `tiramisu_grasp` | grasp | 0.1 | — |
| `tiramisu_place` | place | 0.1 | `tiramisu_grasp` |
| `drawer_close` | mechanism | 0.2 | — |
| `door_close` | mechanism | 0.2 | — |
| `knob_right` | mechanism | 0.2 | — |

`microwave_early_tiramisu` 惩罚在 3-3 同样适用，统计窗口为子任务一。

## 9. 结果字段要求

`results.jsonl` 每行遵循 `so101-pbench-result-v5`，包含以下关键计分与诊断字段：

- `milestones[]`：`penalties`（命中的惩罚 id 列表）、`multiplier`、`awarded`
  （= `weight × multiplier`）、`order_index`、`grasp_baseline_z_m`、`preconditioned`（§4.3）、
  `terminal_satisfied`。终态 node 可出现 `first_frame` 非空但 `terminal_satisfied = false`，表示
  中途达到过、回位或静置后已经回退，因此 `awarded = 0`。
- `prompts[]`：`penalty_state`（本 prompt 的触碰 latch、A/C 序列与首个不一致位置 `k`）、
  `policy_end_frame`（策略回 home 或达到 timeout 的帧号）、`terminal_eval_frame`（回位与静置后
  判定终态 node 的帧号）。
- `prompts[].gate.conditions[]`：gate 类型（`milestone_latched` / `state_check`）、
  被引用的 node id 或状态诊断。
- 1-1：`board_state_preserved` 诊断（不参与计分，供人工复核）。
- 2-2 子任务二：`bound_target`（运行时绑定的面包片 id 与判定依据）。

## 10. 实现落点

| 规则 | 归属模块 |
| --- | --- |
| 得分点、权重、`order_index`、门禁声明 | `pbench/rules.py` |
| 过程事件、终态判定、去抖、惩罚系数、顺序判定 | `pbench/scoring.py` |
| 各判据求值与逐帧触碰追踪 | `pbench/scenes.py` |
| 生命周期、prompt 串接、收尾 | `pbench/runner.py` |
| auto-home（张开、脱离、规划转移、保持） | `pbench/home_return.py` |
| 结果字段与汇总 | `pbench/results.py` |

`rules` 的静态校验保留三条：每轮权重和为 1.0、node id 唯一、**有顺序约束的 prompt 内**
`order_index` 唯一且连续（无顺序约束的 prompt 不设 `order_index`）。
node 之间不再要求前向依赖闭合。

## 11. 已定的取舍

判据刻意从简，以下几处是明确选择而非遗漏，人工复核时按此对照：

1. **惩罚叠加取乘积**：同一 node 命中两条 ×0.5 → 0.25。
2. **`place` 硬依赖 `grasp`**：推入目标而从未夹起不给放置分。这是全文唯一的 node 间硬依赖。
   1-3 的 `blue_cube_remains` 不依赖红/黄块 `place`（§6.3）。
3. **2-2 子任务二目标运行时绑定**：按门禁检出的前盒面包片绑定，不写死 `bread_right_slot`。
4. **机构 node 首帧已满足即判 0**（§4.3）：会让状态在 runner 阶段回退的机构拿不到分，
   按"分数只反映策略动作"处理，`preconditioned` 诊断留给人工复核。
5. **1-1 不把预置棋子保持原状作为得分条件**，只记诊断（§4.2）。
6. **微波炉子任务内无依赖、无顺序惩罚**（§8）。
7. **`toaster_order` 只比较已完成 node 的相对顺序**：跳过前置步骤不判顺序错误；
   终态复核时未完成的 node 不参与顺序比较。
8. **runner 不创造过程成功或惩罚，但参与终态复核**（§3.4、§4.5）：runner 回位路径扫到物体
   不算触碰，单靠 runner 把机构或物体推到目标也不给分；反之，runner 使策略已达到的持续状态
   回退时，该 node 最终不得分。
