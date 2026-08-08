# 多 Provider 仿真闭环评测

本项目在 Nexus Python 中运行 DESK01、MuJoCo、视频和结果编排，在模型专属 Python 中运行
Provider Worker。自动评测会从 checkpoint 握手发现全部训练数据集，确定性构造 train-seen 与
heldout 计划，并让多个控制参数仿真进程共享一次模型加载。

## 运行边界

```text
Nexus Python / 父 Runner
  自动 episode plan + 多个控制参数仿真子进程
                         │ private Unix broker, serial inference
                         ▼
Provider Worker / 模型专属 Python
  one load + one warmup + request-local inference seed
```

Runner 不导入模型框架。`so101-sim-policy-v1` 固定为三路相机、25 Hz、6 维 SO101 absolute
joint、MuJoCo radians；`so101-sim-worker-v2` 为并行控制作业提供 session id。真机
`[-100, 100]` checkpoint 不能直接用于本合同。

## 服务器安装

```bash
cd /work/pengkun/so101-vla-migration/so101-vla-project

mkdir -p ~/.config/so101-sim-robot
cp configs/so101-sim-robot/deployment.example.yaml \
  ~/.config/so101-sim-robot/deployment.yaml
```

deployment schema v3 必须配置服务器 `output_root`、DESK01 `dataset_root` 和 Provider。模型 GPU、
EGL GPU 与并行上限始终由命令显式指定。

## 自动 Train/Heldout Sweep

```bash
source /work/pengkun/so101-vla-migration/so101-nexus-mujoco/.venv/bin/activate
so101-sim-robot run \
  --config ~/.config/so101-sim-robot/deployment.yaml \
  --task desk01 \
  --provider starvla \
  --checkpoint /work/pengkun/so101-vla-migration/starVLA/playground/Checkpoints/desk01_sim_qwenpi_v3/qwen3vl_2b_d1_d2_fixed_boxes_grasp001_carry002_joint_zero2/checkpoints/steps_20000_pytorch_model.pt \
  --model-gpu 6 \
  --egl-device 6 \
  --control 32:1.0 \
  --control 32:0.5 \
  --control 16:1.0 \
  --control 16:0.5 \
  --parallel-runs 4 

source /work/pengkun/so101-vla-migration/so101-nexus-mujoco/.venv/bin/activate
so101-sim-robot run \
  --config ~/.config/so101-sim-robot/deployment.yaml \
  --task desk01 \
  --provider openpi \
  --checkpoint /work/pengkun/openpi/checkpoints/pi0_sim_so101_desk01_expert/desk01_v21_expert_01/19999 \
  --model-gpu 2 \
  --egl-device 3 \
  --control 32:1.0 \
  --control 32:0.5 \
  --control 16:1.0 \
  --control 16:0.5 \
  --parallel-runs 4
```

每个 `--control` 是一个显式 `execute_horizon:action_ema_alpha` 参数对，不生成笛卡尔积。每个
参数对运行在独立仿真子进程；`--parallel-runs` 是并行上限。`--egl-device` 可重复并按作业轮转，
只给一个设备时由所有仿真作业共享。模型 Worker 在整个命令中只加载和 warmup 一次，Broker 将
并发推理请求串行转发，因此只保留一份模型显存。

checkpoint 必须通过 Provider 握手声明标准化 `training_data`、request-local inference seed 和
multi-session 支持。每个训练数据集必须只包含一个 scene/task/sampling profile，并至少有 25 条
成功采集 episode。默认对每个数据集：

- 从 `selected_episodes` 确定性抽取 25 条 train-seen；
- 使用相同 scene/task/sampling mode、不同 seed 搜索 25 条通过 250-step 物理校验的 heldout；
- 所有控制参数复用同一份 `episode_plan.json` 和推理 root seed。

`--episodes-per-dataset` 可在 smoke 中降为 1。`--selection-seed`、`--test-seed-offset`、
`--inference-seed`、策略步数和最终静置参数都会写入不可变配置。视频策略为
`--video-policy {all,failures,none}`，默认 `all`。

恢复时传入相同科学参数，但可更换 model/EGL GPU、并行上限和 response timeout：

```bash
so101-sim-robot run <相同 checkpoint/control/seed 参数> \
  --resume /absolute/path/to/existing/sweep
```

Runner 会重新校验 checkpoint 握手和训练 manifest hashes。已完整参数作业整体跳过，其他作业只
跳过满足当前视频策略的完整 episode。任一基础设施错误会停止全部仿真和共享模型并保留部分证据。

## 自动评测输出

```text
outputs/desk01/auto/<provider>/<timestamp_checkpoint>/
├── config.json
├── episode_plan.json
├── worker.log
├── controls/
│   └── h8_ema1/
│       ├── config.json
│       ├── runner.log
│       ├── results.jsonl
│       ├── summary.json
│       └── videos/<dataset>/<train_seen|heldout>/<success|failure|error>/
└── summary.json
```

每个控制参数摘要包含 overall、by-dataset、by-split、dataset×split、Wilson 95% 区间、模型/
Broker/往返耗时和动作裁剪次数。顶层摘要标记所有控制参数的完整状态。

## 固定 Benchmark

原有四份 checkpoint-independent 计划继续用于基础设施 smoke 和固定横向比较：

| Suite | Sampling mode | Episodes |
| --- | --- | ---: |
| `desk01_guided_smoke_v1` | `initial_clearance_guided` | D1/D2 各 1 |
| `desk01_guided_v1` | `initial_clearance_guided` | D1/D2 各 25 |
| `desk01_fixed_boxes_smoke_v1` | `fixed_boxes` | D1/D2 各 1 |
| `desk01_fixed_boxes_v1` | `fixed_boxes` | D1/D2 各 25 |

入口改为：

```bash
so101-sim-robot benchmark \
  --config ~/.config/so101-sim-robot/deployment.yaml \
  --task desk01 \
  --suite desk01_fixed_boxes_smoke_v1 \
  --provider starvla \
  --checkpoint /absolute/path/to/checkpoint.pt \
  --model-gpu 7 \
  --egl-device 6
```

固定 benchmark 的计划、输出格式和 `--execute-horizon`/`--action-ema-alpha` 单次覆盖语义不变。

## 新增 Provider

Provider 的 `spec.py` 负责 checkpoint 与启动参数，`worker.py` 负责模型加载、标准输入输出映射、
训练数据 provenance 和 session-aware reset/infer。目录自动发现，不修改 DESK01 Runner。缺失可信
训练数据 metadata 的 Provider 可以运行固定 `benchmark`，但自动 `run` 会 fail closed。

## 测试

```bash
cd /work/pengkun/so101-vla-migration/so101-vla-project
../so101-nexus-mujoco/.venv/bin/python -m pytest -q tests
../so101-nexus-mujoco/.venv/bin/ruff check --select E4,E7,E9,F,I \
  src/so101_sim_robot tests/sim_robot tools/sim_robot
```

本地只运行协议、计划、Broker、Provider、结果和边界测试；EGL、视频、并行调度和真实模型 smoke
统一在 87 执行，outputs 不同步回 Mac。

## Attribution

私有 Worker IPC 与 Provider 分层参考了 MIT-licensed `so101-real-robot`，对应许可见
`licenses/so101-sim-robot-MIT.txt`；StarVLA 模型加载仍由 StarVLA 自身实现。历史 StarVLA DESK01
websocket 评测入口保持原样。
