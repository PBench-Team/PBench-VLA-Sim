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
| `--inference-seeds LIST` | 推理随机种子，如 `42-46`、`42` 或 `1,7,13`；每个种子一份完整成绩 | `42-46` |
| `--record-physics` | 保存逐控制步物理状态、动作和接触诊断，支持无 GPU 回放，并生成卡死报告 | 关闭 |

`--execute-horizon` 不能超过 Provider 握手声明的模型 `chunk_size`。
`--inference-batch-size` 与 action chunk 无关。27 路环境并行可使用
`--parallel-trials 27`，但 GPU 推理 batch 上限仍为 4，并会增加 CPU、内存和视频编码压力。


## 运行

完整 9 个任务 × 3 轮：

```bash
CONFIG=configs/so101-sim-robot/deployment.example.yaml
LAYOUT=configs/so101-sim-robot/pbench_layouts.template.json
CKPT=/archive/public/pengkun/VLA/checkpoints/openpi/pi05_so101_train_joint_full/<run>/<step>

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

默认按 `--inference-seeds 42-46` 跑 5 个推理种子：模型只加载一次，5×27 个 trial 进入同一个并行池，
每个种子写一份完整成绩，顶层汇总 5 份分数与均值 ± 标准差。单次 27 trial 的总分标准差约 1 分，
正式成绩和 checkpoint 对比一律报告多种子结果，原因见「结果可复现性」。调试时可用
`--inference-seeds 42` 只跑一个种子，目录结构不变。

`--parallel-trials` 是同时运行的独立 MuJoCo trial 数，允许用 `9` 路运行一轮或用 `27` 路
运行完整套件。模型只加载一份，各 trial 通过 Broker 使用独立 session；
`--inference-batch-size` 必须是 Provider 声明支持的 `1`、`2` 或 `4`。OpenPI 推荐先用
`--parallel-trials 9 --inference-batch-size 4`，27 路会继续增加仿真和视频编码的 CPU/内存压力，
但不会把单次模型 batch 提高到 4 以上。

并行度本身不影响分数，但默认开启的 4x MSAA 使重复运行不逐位一致，见「结果可复现性」。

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
启动 Worker 前拒绝。推理种子只控制模型随机性，不参与场景布局。

逐关节回位容差默认为 `0.04 rad`，可重复覆盖：

```bash
--home-tolerance shoulder_pan=0.03 \
--home-tolerance gripper=0.05
```

每个 prompt 使用冻结规则中的最大时长；`--max-duration-s` 可对本次命令统一覆盖。

### 动作执行合同

采集与评测统一使用场景资产中的机械臂参数。评测频率由 Provider handshake 的
`control_hz` 决定，支持 30 Hz（与真机一致），25/50 Hz 只用于评测旧数据集训练的模型。
关节动作经过限幅和可选 EMA、EEF 动作经过 IK 转换后，每条下发命令保持一个控制拍：
25/50 Hz 为 40/20 个 1 ms 物理步；30 Hz 按 33/34/33 步循环，每 30 拍严格 1 秒。

仿真采集固定 30 Hz（`tasks/common/cadence.py`）：专家每拍下发一条指令、数据集每拍一帧，
动作与帧一一对应，与真机 30 fps 数据同节拍。训练 checkpoint 的
策略控制频率必须与数据集 `fps` 一致，并由 Provider 在 handshake 中如实声明。
若 checkpoint 或模型框架没有持久化该字段，可在 benchmark 命令中显式传
`--control-hz 25` 或 `--control-hz 50`。显式值优先于 Provider 自动探测；运行配置会同时记录
Provider 声明值、CLI 覆盖值和最终有效值。
中间控制值未记录，不能由相邻样本可靠还原；评测直接执行模型输出，不补造中间动作。

## 输出与恢复

```text
outputs/pbench_v1/<provider>/<model_config>/<model_run>/<timestamp_checkpoint_horizon>/
├── multiseed.json          # 种子列表
├── summary.json            # so101-pbench-multiseed-summary-v1：各种子分数、均值、sd、95% CI
├── summary.md              # 5 份成绩 + 均值 ± sd，逐任务与逐 trial 明细
├── worker.log              # 共享模型 Worker
└── seed<N>/                # 每个种子一份完整单次评测
    ├── config.json
    ├── pbench_plan.json
    ├── results.jsonl
    ├── summary.json        # so101-pbench-summary-v1
    ├── summary.md
    ├── lock_report.json    # 仅 --record-physics
    ├── jobs/<trial_id>/{config.json,result.json,runner.log}
    ├── physics/<trial_id>/{model.mjb,trace.npz}   # 仅 --record-physics
    └── videos/<task_id>_round<round>.mp4
```

只跑一个种子时同样写入 `seed<N>/` 和顶层汇总（sd 记为空）。顶层汇总要求各种子的 checkpoint、规则、布局、物理版本和控制参数完全一致，
只允许推理种子与只读的物理记录开关不同；可用
`so101-sim-robot aggregate <输出目录>` 从已有 `seed<N>/` 重建汇总。

`--record-physics` 时每个种子另写 `lock_report.json`：策略阶段某手臂关节偏离指令 >0.1 rad、
速度 <0.1 rad/s 且执行器出力 ≥90% 上限，持续 ≥1 s 记为一次卡死，并列出期间法向力最大的
机器人—环境接触对，用于区分推门、压杆一类正常顶住与夹住固定物、卡入几何体等异常锁死。

每条结果使用 `so101-pbench-result-v5`，记录 trial 分数、prompt 终止原因、里程碑首次达成帧、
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

多种子输出按 `multiseed.json` 的种子列表恢复：已完成的 trial 跳过，未创建的种子目录新建；
恢复时可省略 `--inference-seeds`；若传入必须与原列表相同。没有 `multiseed.json` 的旧式平铺输出不能恢复。

`--resume` 与 `--output-dir` 不能同时使用。并行数和 EGL 设备可以调整，固定批推理配置不能改变。
包含已移除动力学覆盖字段的旧配置需新建输出目录运行，不自动改写旧结果。

物理版本现为 `so101-contact-v8-series-compliance`，写入 immutable 配置与
trial hash。v8 在 lift、elbow、wrist 舵机关节后加入被动柔度关节（连杆下垂），并收紧两个夹爪碰撞盒，
参数与依据见 [机器人资产说明](../tasks/assets/robotstudio_so101/PROVENANCE.md)。
当前设置包含 v7 的肘关节舵机标定、v6 的腕部相机支架对齐及各任务的局部接触配置，采集与评测使用相同设置。
v8 同时把面包机（2-x）、微波炉（3-x）布局同步到重拟合后的训练布局。
旧物理版本的 run 不能接续到新版本；已有分数与新版分数应分别报告。
复现案例、验证结果和逐步物理回放方法见 [接触卡死诊断](05-contact-physics.md)。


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
EEF 控制器每条 prompt 从当前静置后的关节姿态初始化 IK 种子，prompt 内持续使用实际下发
命令维持解支连续性。旧版跨 prompt 沿用回位前 IK 种子的 EEF 评测应新建输出目录重跑，
不要复用其已完成 trial。

策略必须先离开 home 区域，之后六关节全部进入容差并连续保持 1 秒，才算策略回位
（30 Hz 为 30 帧；25/50 Hz 为 25/50 帧）。
策略回位立即结束当前 prompt，已锁定的部分分保留。超时后停止计分，Runner 执行 auto-home
回到 `ROBOT_INITIAL_QPOS_RAD`：张开夹爪、沿脱离方向退出接触、按碰撞检查规划的关节路径转移、
在 home 保持，细节见 `04-pbench-scoring.md` §3.4。机械臂关节相邻控制目标最大变化为
`0.5 rad/s ÷ control_hz`（30 Hz 约 `0.0167 rad`）。该阶段继续按策略频率录像。

回位后静置 1 秒并检查机械臂和下一 prompt 的实时状态门禁。回位失败或门禁失败时，后续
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
保持状态在机械臂回位并静置 1 秒后复核。持续状态必须由策略先达到且终态仍成立；Runner
不能创造得分，但回位期间使状态回退会令该节点不得分。触碰惩罚仍只统计策略控制帧。

逐格得分点、判别条件、子任务门禁、特殊情况减半规则的权威定义见 `04-pbench-scoring.md`。

## 结果可复现性

闭环里只有两个非确定性源：

- MuJoCo 的 4x MSAA，默认开启。采集与评测统一使用，改善画质，避免明显不自然的锯齿边缘。多重采样解析在不同进程、
  不同卡上给出 ±1 LSB 的像素差（一帧 307200 像素里约 40 个，全在几何边缘），闭环里会被逐帧放大，
  同配置两次 run 的轨迹可能分叉，增加评估结果的波动。`tasks/common/scene_base.py` 的 `RENDER_OFFSAMPLES` 统一设置为 `4`，
  本仓所有渲染器都从同文件的 `make_renderer` 构造，不要直接调 `mujoco.Renderer`。排查分叉等
  需要逐位复现时临时设为 `0`。
- XLA 自动调优。XLA 默认为每个 GEMM 现场跑基准挑最快 kernel，挑中哪个受当时机器负载影响，
  同一份权重在不同进程里会选到不同 kernel，动作差约 1e-4 rad。OpenPI Provider 默认下发
  `XLA_FLAGS=--xla_gpu_autotune_level=0`；其余 Provider 走 PyTorch，不涉及。

其余环节本来就是确定的：MuJoCo 物理逐位一致（qpos 跨进程跨卡 15 位相同），Runner 按帧数而非
墙钟推进，推理噪声由 `(inference_seed, episode_id, chunk_index)` 派生、与请求到达顺序无关。

`RENDER_OFFSAMPLES = 0` 时并行度不改变任何一帧。实测 `--parallel-trials 1` 与 `9` 跑同一轮：9 个 trial 分数全部
相同，`result.json` 的 2865 个字段（排除耗时与时间戳）无一不同，其中包含对 3000 帧轨迹取极值的
`max_error_rad` 这类 16 位有效数字的连续量；9 个 MP4 的 md5 也全部相同。

逐位复现另外要求三件事：

- `--inference-batch-size` 固定。`1` 与 `4` 之间有约 1.2e-4 rad 的确定性差异，来自 kernel
  形状不同，关掉 autotune 也消不掉。批内部则是干净的：同一行的输出与批里放了谁、是否
  padding 无关。
- 同卡型、同版本驱动与 JAX/MuJoCo。`stack.lock.yaml` 锁了 mujoco 与 openpi commit，驱动没锁。
- 推理种子、冻结规则与布局一致，即 `config.json` 的 `immutable` 块相同。

关掉 autotune 的代价是单次推理 130.6 ms → 210.4 ms、trial 墙钟约 +26%，Worker warmup 反而省
7.8 s。推理占 trial 墙钟的 74–78%，`--parallel-trials` 的收益正是来自重叠这段等待。临时要回
速度可用 `XLA_FLAGS=--xla_gpu_autotune_level=4` 覆盖：Provider 下发的默认值排在前面，XLA 取
最后一个同名 flag。

两项关闭之前，同一 checkpoint 重复跑 27 trial 的总分 sd 为 0.959、range 5.8–8.7（n=9），噪声
集中在 4 个双峰格（`3-1` 二三轮、`1-2` 一轮、`2-2` 三轮，各自在 0 与 1.0 之间摆动），贡献 63%
的方差，另有 9 格完全确定、14 格小抖动。两项都开时比较 checkpoint，以 95%/80%
把握分辨 1.0 分需每边 15 次 run、2.0 分需 4 次、0.5 分需 58 次；单次 run 之间 2 分以内的分差
读不出任何东西。当前默认（开 MSAA、关 autotune）下，π₀ `49999` 在种子 42–46 上为
8.53/8.69/6.70/7.89/9.43，8.25 ± 1.02（sd），95% CI ±1.27；波动集中在 `1-1`、`1-2`、`2-1`
的夹取成败，卡死报告中的锁死平均每次只损失约 0.1 分。因此默认跑 5 个种子，比较 checkpoint
时两边使用同一组种子和布局。

## LingBot 两代模型

Provider 为 `lingbot_vla` 和 `lingbot_vla_v2`，使用各自 checkout 和模型解释器。
在模型环境通过 `scripts.prepare_so101_train` 调用公开准备 API，
`PYTHONPATH` 需包含本仓 `src`；模型仓 `docs/so101_train.md` 维护具体操作。
准备入口校验当前四场景 30 Hz 弧度合同，生成独立统计量、训练 YAML 和
`so101_sim_contract.json`。v1 转换为独立 v3 缓存；v2 直接读取 v2.1，使用
训练同源 delta 变换。不要沿用旧 50 Hz 的 `pbench_sim_v2` 统计量。

评测 checkpoint 使用 run 下 `checkpoints/global_step_N/hf_ckpt`，准备合同保留在 run 根。
Worker 校验统计与映射指纹，使用模型自身反变换输出绝对弧度动作，
固定 30 Hz、chunk 50，推理 batch 仅支持 1；并行 trial 可共享同一 Worker。
旧真机 checkpoint 缺少仿真合同会被拒绝，不能借用真机 Provider 的归一化动作合同。

Worker/trial 异常时保存 `incomplete_summary.json`；新 run 同时保存不完整
`summary.json`，不写正式成绩。失败的恢复尝试保留原有摘要。
