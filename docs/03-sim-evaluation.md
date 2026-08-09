# 多 Provider 仿真闭环评测

本项目在 Nexus Python 中运行任务场景、MuJoCo、视频和结果编排，在模型专属 Python 中运行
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

deployment schema v4 使用 `dataset_roots.desk01` 和 `dataset_roots.tic_tac_toe` 分别配置数据。
旧 schema v3 的 `dataset_root` 继续作为 DESK01-only 配置兼容。模型 GPU、EGL GPU 与并行上限
始终由命令显式指定。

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

nohup bash -c '
source /work/pengkun/so101-vla-migration/so101-nexus-mujoco/.venv/bin/activate
so101-sim-robot run \
  --config ~/.config/so101-sim-robot/deployment.yaml \
  --task desk01 \
  --provider openpi \
  --checkpoint /datacache/VLA/checkpoints/openpi/pi0_sim_so101_desk01_full/desk01_v21_full_01/15000 \
  --model-gpu 3 \
  --egl-device 6 \
  --control 32:1.0 \
  --control 32:0.5 \
  --control 16:1.0 \
  --control 16:0.5 \
  --parallel-runs 4
' > so101_run.log 2>&1 &
```

每个 `--control` 是一个显式 `execute_horizon:action_ema_alpha` 参数对，不生成笛卡尔积。每个
参数对运行在独立仿真子进程；`--parallel-runs` 是并行上限。`--egl-device` 可重复并按作业轮转，
只给一个设备时由所有仿真作业共享。模型 Worker 在整个命令中只加载和 warmup 一次，Broker 将
并发推理请求转发给这一份模型，因此只保留一份模型显存。默认 `--inference-batch-size 1` 保持
原有串行语义。OpenPI 可显式选择固定形状 B2/B4，并用
`--inference-batch-wait-ms` 设置从首条请求开始的最大聚合窗口；不足固定 batch 时在模型输入侧
`repeat_last` 填充。batch size、窗口与填充策略都会写入不可变 run config。其他 Provider 未声明
并通过确定性 batch 认证前，只允许 B1，并在加载模型前拒绝 B2/B4。

checkpoint 必须通过 Provider 握手声明标准化 `training_data`、request-local inference seed 和
multi-session 支持。每个训练数据集必须只包含一个 scene/task/sampling profile，并至少有 25 条
成功采集 episode。默认对每个数据集：

- 从 `selected_episodes` 确定性抽取 25 条 train-seen；
- 使用相同 scene/task/sampling mode、不同 seed 搜索 25 条通过 250-step 物理校验的 heldout；
- 所有控制参数复用同一份 `episode_plan.json` 和推理 root seed。

`--episodes-per-dataset` 可在 smoke 中降为 1。`--selection-seed`、`--test-seed-offset`、
`--inference-seed`、策略步数和最终静置参数都会写入不可变配置。视频策略为
`--video-policy {all,failures,none}`，默认 `all`。

### Tic-Tac-Toe 分阶段评测

Tic-Tac-Toe 不生成新 seed 作为 heldout，而是从冻结的
`tasks/tic_tac_toe/data/v1_split_seed42.json` 读取 25 条 train-seen 和 25 条 D4
orbit-heldout。checkpoint、CLI task、训练数据 manifest 与 split hash 不一致时会在运行前拒绝。

任务动作窗口固定不超过 250 个 25 Hz 策略步（10 秒），超时后最多再运行 25 个无新动作的
稳定结算步（1 秒）。活动棋子首次直接接触棋盘后，只有在脱离机器人且线速度不超过
0.05 m/s、角速度不超过 0.5 rad/s，并保持同一落点 3 帧时才结算。完整 footprint 必须进入
唯一初始空格并保留 2 mm 内边界，且原棋局保持不变，才计为 `placement_success`；落点同时为
最优格才计为 `task_success`。

5k/10k/15k/20k checkpoint 分别只跑完整 train-seen；将 `STEP` 替换为对应步数：

```bash
STEP=15000
source /work/pengkun/so101-vla-migration/so101-nexus-mujoco/.venv/bin/activate
so101-sim-robot run \
  --config ~/.config/so101-sim-robot/deployment.yaml \
  --task tic_tac_toe \
  --provider openpi \
  --checkpoint /datacache/VLA/checkpoints/openpi/pi0_sim_so101_tic_tac_toe_full/tic_tac_toe_202608091036_v1_fixed_full_01/${STEP} \
  --model-gpu 7 \
  --egl-device 6 \
  --control 16:1.0 \
  --parallel-runs 1 \
  --episodes-per-dataset 25 \
  --inference-batch-size 1 \
  --video-policy all
```

```bash
so101-sim-robot run \
  --config ~/.config/so101-sim-robot/deployment.yaml \
  --task tic_tac_toe \
  --provider openpi \
  --checkpoint /absolute/path/to/frozen/checkpoint \
  --model-gpu 3 \
  --egl-device 6 \
  --control 16:1.0 \
  --control 16:0.5 \
  --control 32:1.0 \
  --control 32:0.5 \
  --parallel-runs 4 \
  --split train_seen \
  --episodes-per-dataset 25 \
  --inference-batch-size 1 \
  --video-policy all
```


Runner 会重新校验 checkpoint 握手和训练 manifest hashes。已完整参数作业整体跳过，其他作业只
跳过满足当前视频策略的完整 episode。任一基础设施错误会停止全部仿真和共享模型并保留部分证据。

## 自动评测输出

```text
outputs/<task>/auto/<provider>/<timestamp_checkpoint>/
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
Broker/往返耗时和动作裁剪次数。Tic-Tac-Toe 额外汇总 placement/task 两层成功率、side、bucket、
tactic、棋子数和 9×9 目标/实际格混淆矩阵；每条 episode 保存 wrist、left_rear、right_rear
三路视频。顶层摘要标记所有控制参数的完整状态。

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
训练数据 provenance 和 session-aware reset/infer。目录自动发现，不修改任务 Runner。缺失可信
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
