# PBench 仿真闭环评测

本项目只保留 PBench v1 评测入口。Runner 在项目的 uv 环境中运行 MuJoCo、连续 prompt、
分步计分、视频和结果持久化；Provider Worker 在模型专属 Python 环境中加载 checkpoint。
旧 `run`、train-seen/heldout 自动抽样、selection/test/layout seed 和旧 benchmark schema 不再
属于命令行合同，旧输出不能用 `--resume` 接续。

## 常用参数

| 参数 | 含义 | 默认值 |
| --- | --- | ---: |
| `--execute-horizon N` | 每次推理后实际执行的 action 数，即 action chunk | `8` |
| `--parallel-trials N` | 同时运行的 MuJoCo trial 数 | `1` |
| `--inference-batch-size N` | 共享模型 Worker 的推理 batch，只支持 `1/2/4` | `1` |
| `--inference-batch-wait-ms N` | Broker 等待其他请求组成 batch 的时间 | `2` |
| `--model-gpu ID` | 模型使用的 GPU | 第一个 EGL GPU |
| `--egl-device ID` | MuJoCo 渲染 GPU，可重复传入并轮转 | 必填 |
| `--max-duration-s N` | 覆盖所有 prompt 的最大执行时间 | 使用规则值 |
| `--inference-seed N` | 模型请求随机种子 | `42` |

`--execute-horizon` 不能超过 Provider 握手声明的模型 `chunk_size`。
`--inference-batch-size` 与 action chunk 无关。27 路环境并行可使用
`--parallel-trials 27`，但 GPU 推理 batch 上限仍为 4，并会增加 CPU、内存和视频编码压力。


## 运行

完整 9 个任务 × 3 轮：

```bash
CONFIG=configs/so101-sim-robot/deployment.example.yaml
LAYOUT=configs/so101-sim-robot/pbench_layouts.template.json
CKPT=/archive/public/pengkun/VLA/checkpoints/openpi/pi05_pbench_so101_joint_full/pbench_so101_joint_full_4gpu_50k_01/30000

.venv/bin/so101-sim-robot benchmark \
  --config "$CONFIG" \
  --suite pbench_v1 \
  --layout-file "$LAYOUT" \
  --provider openpi \
  --checkpoint "$CKPT" \
  --model-gpu 1 \
  --egl-device 1 \
  --parallel-trials 18 \
  --inference-batch-size 1 \
  --execute-horizon 50
```

`--parallel-trials` 是同时运行的独立 MuJoCo trial 数，允许用 `9` 路运行一轮或用 `27` 路
运行完整套件。模型只加载一份，各 trial 通过 Broker 使用独立 session；
`--inference-batch-size` 必须是 Provider 声明支持的 `1`、`2` 或 `4`。OpenPI 推荐先用
`--parallel-trials 9 --inference-batch-size 4`，27 路会继续增加仿真和视频编码的 CPU/内存压力，
但不会把单次模型 batch 提高到 4 以上。

并行度只影响墙钟，不影响分数：`--parallel-trials` 取任何值结果逐位相同，见「结果可复现性」。

`--egl-device` 可重复传入，多 trial 按给定设备轮转；只传一次时所有环境共享该渲染 GPU。
未给 `--model-gpu` 时模型默认使用第一个 `--egl-device`；需要隔离模型和 MuJoCo 渲染时可显式传
`--model-gpu <id>`。部署配置使用 schema v5，只保留输出根目录和 Provider 配置。

只运行任务 `2-1` 的三轮：

```bash
uv run so101-sim-robot benchmark ... --task-id 2-1
```

只运行第二轮的九个任务：

```bash
uv run so101-sim-robot benchmark ... --round 2
```

一轮正好包含 9 个 trial，可一次并行运行：

```bash
uv run so101-sim-robot benchmark ... \
  --round 1 \
  --parallel-trials 9 \
  --inference-batch-size 4
```

同时给出 `--task-id` 和 `--round` 时取交集。无选择参数时必须提供完整 27 套布局，否则在
启动 Worker 前拒绝。`--inference-seed` 只控制模型随机性，不参与场景布局。

逐关节回位容差默认为 `0.04 rad`，可重复覆盖：

```bash
--home-tolerance shoulder_pan=0.03 \
--home-tolerance gripper=0.05
```

每个 prompt 使用冻结规则中的最大时长；`--max-duration-s` 可对本次命令统一覆盖。

### 评测端与采集端还剩哪处不一致

**机械臂参数：已经没有差异。** 四个任务的机械臂参数逐条比对过（dof damping /
frictionloss / armature、actuator kp / kv / forcerange、ctrlrange、jnt_range 与
`opt.*`），两端完全一致。desk01_v2 的专家原本会在 `execute_episode_plan` 里就地把
前 5 个关节的 damping 抬到 2.0、actuator kv 抬到 4.0，2026-09-09 删掉了：D4 上的
2×2 消融显示，下发节拍统一到 20 ms 之后高阻尼只剩 1.5 倍减抖收益，却换来 23% 的
跟踪滞后、desk01_v2 独有的特例和 toaster 跟不动的标定耦合
（`artifacts/tasks/desk01_v2/202609092124_arm_damping_ablation/`）。

`--arm-dynamics collect` 因此退化成历史开关：它现在什么都不改，只是让老的输出目录
名和 `--resume` 继续可用。比对脚本
`artifacts/tasks/common/202609091657_control_cadence_ablation/arm_parameter_audit.py`。

**下发节拍：仍然不一致**，见下节。

### 动作在 40 ms 窗口里怎么下发

`--action-interpolation` 默认 `hold`：一个动作在整个 40 ms 窗口里保持不变。这是评测
一直以来的语义。

采集端四个任务统一按 `tasks/common/cadence.py` 的 `ACTION_HOLD_CONTROL_TICKS = 1`
每 20 ms 换一次 ctrl、每 2 个 tick 写一帧数据集，中间那个控制值不进数据集，所以四个
任务在这一项上都与评测不一致（desk01_v2 在 2026-09-09 之前是按 40 ms 保持的，那时
只有它对齐）。

`linear` 是一个实验开关：前 20 ms 发本动作，后 20 ms 发它与下一动作的中点，用来补
采集端那个每 20 ms 更新、但没进数据集的控制值。它假设专家在两个采样点之间走线性
斜坡 —— 段边界和夹爪跳变处不成立。离线重放显示它峰值误差反而更大，只在需要 A/B
时打开，不要当默认。
执行片段的最后一个动作没有后继，会退回保持；EEF 动作不支持（IK 依赖当前仿真状态，
提前一拍算不出来）。

打开后 `control.action_interpolation` 会写进 `config.json`，输出目录名也带 `_linear`
后缀；默认值不写入，老的输出目录照样 `--resume`。

## 输出与恢复

```text
outputs/pbench_v1/<provider>/<model_config>/<model_run>/<timestamp_checkpoint_horizon>/
├── config.json
├── pbench_plan.json
├── results.jsonl
├── summary.json
├── summary.md
├── worker.log
├── jobs/<trial_id>/{config.json,result.json,runner.log}
└── videos/<task_id>_round<round>.mp4
```

每条结果使用 `so101-pbench-result-v3`，记录 trial 分数、prompt 终止原因、里程碑首次达成帧、
回位方式、门禁诊断、跳过原因、显式初态和最终状态。`success` 仅表示该 trial 得到完整 1.0。

摘要以分数为主，包含所选总分、按任务、按轮次和 9×3 矩阵。只有完整 27 项全部完成时才写
正式 `/27` 成绩。恢复要求 `so101-pbench-run-v1`、选中规则、显式布局、控制参数、Provider
握手和每个 trial hash 全部一致；旧 schema 不可恢复。
并行数、EGL 设备与超时只写入 `scheduling_history`，可在恢复时调整；固定批推理配置会改变
Provider 握手和推理路径，属于不可变配置。

## 恢复评测

使用与原评测相同的 checkpoint、布局、评分规则和控制参数，并将输出目录传给 `--resume`：

```bash
<完整命令> \
  --resume /absolute/path/to/pbench/output
```

`--resume` 与 `--output-dir` 不能同时使用。并行数和 EGL 设备可以调整，固定批推理配置不能改变。


## 布局合同

模板位于 `configs/so101-sim-robot/pbench_layouts.template.json`。按任务填布局时用
`configs/so101-sim-robot/pbench_layout_prompt.md`，渲仿真图验收用
`tools/sim_robot/render_pbench_layouts.py`。schema 固定为 `so101-pbench-layouts-v1`，
布局按 `trials.<task_id>.<round>` 保存。所有姿态使用世界坐标米和 MuJoCo 顺序的
`quaternion_wxyz`，任何名字含 `seed` 的字段都会被拒绝。

通用姿态：

```json
{
  "position_m": [0.1, 0.3, 0.0],
  "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]
}
```

四类 trial 字段：

- `1-1`：`board` 和 `pieces[]`；棋子含 `id`、`color`、`initial_cell`、`pose`。
- `1-2`/`1-3`：`boxes[]` 和 `blocks[]`；身份、尺寸/形状和颜色由规则冻结。
- `2-*`：`toaster`、`front_box`、`rear_box`、两片 `breads[]` 和 `mechanisms`。前后盒是
  独立世界姿态，初态固定为白按钮、滑杆向上。
- `3-*`：`microwave`、`tiramisu` 和门/抽屉/旋钮 `mechanisms`。Microwave 根位置与 yaw
  由布局设置。

桌面颜色按列区分、三轮共用：`X-1` 保持公共橙色桌面，`X-2` 灰色，`X-3` 白色。训练任务场景
仍使用橙色桌面，不受此规则影响。

当前静态 CAD 装配只支持 yaw；若四元数带 roll/pitch，布局加载会明确拒绝。自由物体
（棋子、DESK 物块、面包和提拉米苏）支持完整四元数。

## 连续 Prompt

一个 `task_id + round` 只创建一次 MuJoCo 环境、写一条结果和一个三相机 MP4。每个 prompt
开始前只 reset Worker 的 prompt/session 状态，不重置物体或机构。

策略必须先离开 home 区域，之后六关节全部进入容差并连续保持 25 个 25 Hz 帧，才算策略回位。
策略回位立即结束当前 prompt，已锁定的部分分保留。超时后停止计分，Runner 使用 smoothstep
关节插值回到 `ROBOT_INITIAL_QPOS_RAD`，相邻 25 Hz 控制目标最大变化 `0.02 rad`；该阶段继续录像。

回位后静置 25 帧并检查机械臂和下一 prompt 的实时状态门禁。回位失败或门禁失败时，后续
prompt 标记为 `skipped`，不再调用推理，但 trial 保留已获得分数。

## 计分

冻结规则位于 `so101_sim_robot.pbench.rules`。每个任务每轮总分为 1：

- `1-1`：夹取 0.5，正确落子 0.5。
- `1-2`：四个物体各夹取 0.125、放置 0.125。
- `1-3`：红/黄各夹取和放置 0.15，蓝块终态留桌面 0.4。
- `2-1`/`2-2`：8 个节点各 0.125；`2-3`：4 个节点各 0.25。
- `3-1`/`3-2`：10 个节点各 0.1。
- `3-3`：拉抽屉 0.2；夹取/放置各 0.1；关抽屉、关门、旋钮向右各 0.2。

评分只读当前状态、不额外推进物理：夹取在策略控制帧上连续满足 3 帧后锁存；放置、机构和
保持状态在机械臂回位并静置 25 帧后复核。持续状态必须由策略先达到且终态仍成立；Runner
不能创造得分，但回位期间使状态回退会令该节点不得分。触碰惩罚仍只统计策略控制帧。

逐格得分点、判别条件、子任务门禁、特殊情况减半规则的权威定义见 `04-pbench-scoring.md`。

## 结果可复现性

闭环里只有两个非确定性源，都已在默认配置中关闭，不要打开：

- MuJoCo 的 4x MSAA。多重采样解析在不同进程、不同卡上给出 ±1 LSB 的像素差（一帧 307200
  像素里约 40 个，全在几何边缘）。`tasks/common/scene_base.py` 的 `RENDER_OFFSAMPLES = 0`
  统一关闭，本仓所有渲染器都从同文件的 `make_renderer` 构造，不要直接调 `mujoco.Renderer`。
- XLA 自动调优。XLA 默认为每个 GEMM 现场跑基准挑最快 kernel，挑中哪个受当时机器负载影响，
  同一份权重在不同进程里会选到不同 kernel，动作差约 1e-4 rad。OpenPI Provider 默认下发
  `XLA_FLAGS=--xla_gpu_autotune_level=0`；其余 Provider 走 PyTorch，不涉及。

其余环节本来就是确定的：MuJoCo 物理逐位一致（qpos 跨进程跨卡 15 位相同），Runner 按帧数而非
墙钟推进，推理噪声由 `(inference_seed, episode_id, chunk_index)` 派生、与请求到达顺序无关。

因此并行度不改变任何一帧。实测 `--parallel-trials 1` 与 `9` 跑同一轮：9 个 trial 分数全部
相同，`result.json` 的 2865 个字段（排除耗时与时间戳）无一不同，其中包含对 3000 帧轨迹取极值的
`max_error_rad` 这类 16 位有效数字的连续量；9 个 MP4 的 md5 也全部相同。

逐位复现另外要求三件事：

- `--inference-batch-size` 固定。`1` 与 `4` 之间有约 1.2e-4 rad 的确定性差异，来自 kernel
  形状不同，关掉 autotune 也消不掉。批内部则是干净的：同一行的输出与批里放了谁、是否
  padding 无关。
- 同卡型、同版本驱动与 JAX/MuJoCo。`stack.lock.yaml` 锁了 mujoco 与 openpi commit，驱动没锁。
- `--inference-seed`、冻结规则与布局一致，即 `config.json` 的 `immutable` 块相同。

关掉 autotune 的代价是单次推理 130.6 ms → 210.4 ms、trial 墙钟约 +26%，Worker warmup 反而省
7.8 s。推理占 trial 墙钟的 74–78%，`--parallel-trials` 的收益正是来自重叠这段等待。临时要回
速度可用 `XLA_FLAGS=--xla_gpu_autotune_level=4` 覆盖：Provider 下发的默认值排在前面，XLA 取
最后一个同名 flag。

两项关闭之前，同一 checkpoint 重复跑 27 trial 的总分 sd 为 0.959、range 5.8–8.7（n=9），噪声
集中在 4 个双峰格（`3-1` 二三轮、`1-2` 一轮、`2-2` 三轮，各自在 0 与 1.0 之间摆动），贡献 63%
的方差，另有 9 格完全确定、14 格小抖动。在没有关闭这两项的环境里比较 checkpoint，以 95%/80%
把握分辨 1.0 分需每边 15 次 run、2.0 分需 4 次、0.5 分需 58 次；单次 run 之间 2 分以内的分差
读不出任何东西。
