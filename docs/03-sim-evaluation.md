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
joint、MuJoCo radians；`so101-sim-policy-v2` 是 7 维绝对 EEF 合同，依次为
`[x,y,z,roll,pitch,yaw,gripper]`，使用机器人基座坐标系、米/弧度和 episode 内最近 `2π` 分支
连续化。`so101-sim-worker-v3` 为并行控制作业提供 session id。真机 `[-100, 100]` checkpoint
不能直接用于这些仿真合同。

## 代码分层

`so101_sim_robot` 0.5 使用单向依赖的薄公共内核：

```text
evaluation  ──> tasks/api + providers/api + runtime
tasks/<task> ──> simulation + 根 tasks.<task>
simulation/runtime/providers ──> protocol
```

- `evaluation/` 维护统一计划、固定 suite 编译、自动 sweep、结果统计和可恢复存储；
- `simulation/` 包含控制节拍、EMA、推理 seed、物理步进、三相机、关节/EEF 观测和 EEF IK 原语；
- `tasks/registry.py` 显式登记任务插件，每个任务以 `PLUGIN` 提供计划、控制限制、episode 和指标；
- `providers/<provider>/worker.py` 是模型框架依赖的唯一入口，`runtime/` 只负责进程与 IPC；
- 根目录 `tasks/<task>` 继续是环境、布局和成功判据的唯一权威实现。

公共层不提供通用 episode 状态机，也不抽象通用分层抽样框架。DESK01 的 heldout 合法性搜索和
Tic-Tac-Toe 的冻结分层/D4 orbit 防泄漏都保留在各自任务插件中。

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

## desk01 自动 Train/Heldout Sweep

starVLA 在 desk01 任务上微调 50 + 50 条数据后的测评命令：

前台运行 starVLA：
```bash
cd /work/pengkun/so101-vla-migration/so101-vla-project
source /work/pengkun/so101-vla-migration/so101-nexus-mujoco/.venv/bin/activate
so101-sim-robot run \
  --config ~/.config/so101-sim-robot/deployment.yaml \
  --task desk01 \
  --provider starvla \
  --checkpoint /work/pengkun/so101-vla-migration/starVLA/playground/Checkpoints/desk01_sim_qwenpi_v3/qwen3vl_2b_d1_d2_fixed_boxes_grasp001_carry002_joint_zero2/checkpoints/steps_20000_pytorch_model.pt \
  --model-gpu 1 \
  --egl-device 2 \
  --control 32:1.0 \
  --control 32:0.5 \
  --control 16:1.0 \
  --control 16:0.5 \
  --parallel-runs 4 
```

后台运行 openpi：
```bash
nohup bash -c '
cd /work/pengkun/so101-vla-migration/so101-vla-project
source /work/pengkun/so101-vla-migration/so101-nexus-mujoco/.venv/bin/activate
so101-sim-robot run \
  --config ~/.config/so101-sim-robot/deployment.yaml \
  --task desk01 \
  --provider openpi \
  --checkpoint /datacache/VLA/checkpoints/openpi/pi0_sim_so101_desk01_full/desk01_v21_full_01/19999 \
  --model-gpu 7 \
  --egl-device 6 \
  --control 32:1.0 \
  --control 32:0.5 \
  --control 16:1.0 \
  --control 16:0.5 \
  --parallel-runs 4
' > so101_run.log 2>&1 &
```

### SmolVLA joint / EEF

SmolVLA Provider 从 checkpoint 的 `dataset_control_contract` 自动选择 joint v1 或 EEF v2。可以把
`--checkpoint` 指向数值 step 目录、`last` 符号链接或其 `pretrained_model` 子目录。EEF 的 FK、
RPY 连续化、IK、关节限位和 EMA 都在 Nexus Runner；Worker 只加载 SmolVLA，并用 request-local
seed 生成显式 `[1,50,32]` noise。AMP 使用 BF16 autocast，不改变 checkpoint 权重精度。

正式 100 条评估按 D1/D2 各取 25 train-seen + 25 heldout。下面的后台启动方式同时保留外层
stdout/stderr；每个作业自己的 `worker.log`、`runner.log`、`results.jsonl`、`summary.json` 和视频
仍写入自动生成的 `outputs/desk01/auto/smolvla/...`：

```bash
LOG_DIR=/work/pengkun/so101-vla-migration/artifacts/tasks/desk01/20260812_smolvla_20k_eval
mkdir -p "$LOG_DIR"
nohup bash -c '
cd /work/pengkun/so101-vla-migration/so101-vla-project
source /work/pengkun/so101-vla-migration/so101-nexus-mujoco/.venv/bin/activate
so101-sim-robot run \
  --config ~/.config/so101-sim-robot/deployment.yaml \
  --task desk01 \
  --provider smolvla \
  --checkpoint /datacache/VLA/checkpoints/smolvla/20260812_desk01_sim_eef_smolvla_20k/output/checkpoints/060000 \
  --model-gpu 2 \
  --egl-device 6 \
  --control 32:1.0 \
  --control 32:0.5 \
  --control 16:1.0 \
  --control 16:0.5 \
  --parallel-runs 4 \
  --episodes-per-dataset 25 \
  --inference-batch-size 1 \
  --video-policy all
' > "$LOG_DIR/nohup.log" 2>&1 &
echo $! > "$LOG_DIR/pid"
```

执行前应实时确认 GPU 7 可用于模型，且所选 EGL GPU（必须不是 7）至少有 2 GB 空闲显存。正式
验收不设置模型成功率门槛，但要求 100 条结果完整、顶层 summary 为 `complete`，且没有 NaN、
Worker 或 IK 基础设施错误。

### Xiaomi Robotics XR0 joint / EEF

Xiaomi Provider 加载 XR0 DeepSpeed 目录 checkpoint。XR0 固定预测 `[30,32]` 相对动作，其中左臂
EEF、joint 和 gripper 槽位同时存在；Worker 使用 checkpoint `config.py` 内的逐时间步 mean/std
反归一化，再由 `providers.xiaomi.options.control_mode` 选择输出 6 维绝对 joint 或 7 维绝对 EEF。
两种模式都要求 Runner 同时提供 joint 与 EEF 观测。三路图像按 XR0 训练顺序映射为
`left_rear -> ego`、`wrist -> wrist_left`、`right_rear -> wrist_right`。

部署配置中的 `qwen_model_path` 必须指向完整的本地 Qwen3-VL-4B-Instruct snapshot。切换模式时修改：

```yaml
providers:
  xiaomi:
    options:
      control_mode: joint  # 或 eef
```

XR0 使用 request-local PyTorch CPU/CUDA RNG seed，Worker 不保存 episode 状态并支持 multi-session，
因此可以用自动 `run` 同时评测 train-seen 与 heldout。EEF 模式还会写入标准 IK 收敛、残差和 hold
诊断。

Joint：
```bash
cd /work/pengkun/so101-vla-migration/so101-vla-project

../so101-nexus-mujoco/.venv/bin/so101-sim-robot run \
  --config configs/so101-sim-robot/deployment.xiaomi-joint.yaml \
  --task desk01 \
  --provider xiaomi \
  --checkpoint '/datacache/VLA/checkpoints/xr0/sim_desk01_dit_v1/epoch=4-step=10000.ckpt' \
  --model-gpu 1 \
  --egl-device 2 \
  --control 16:0.5 \
  --parallel-runs 1 

EEF：
```bash
cd /work/pengkun/so101-vla-migration/so101-vla-project

../so101-nexus-mujoco/.venv/bin/so101-sim-robot run \
  --config configs/so101-sim-robot/deployment.xiaomi-eef.yaml \
  --task desk01 \
  --provider xiaomi \
  --checkpoint '/datacache/VLA/checkpoints/xr0/sim_desk01_dit_v1/epoch=4-step=10000.ckpt' \
  --model-gpu 0 \
  --egl-device 0 \
  --control 16:0.5 \
  --parallel-runs 1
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

同质数据抽样器先按唯一键稳定排序，再由 root seed、dataset namespace 和 manifest fingerprint
派生独立 RNG；候选顺序和 checkpoint 中数据集排列不会改变选中样例，重复键和样本不足会显式
失败。DESK01 调用该公共抽样器；Tic-Tac-Toe 使用任务专属冻结分层，不经过公共随机选择器。

`--episodes-per-dataset` 可在 smoke 中降为 1。`--selection-seed`、`--test-seed-offset`、
`--inference-seed`、策略步数和最终静置参数都会写入不可变配置。视频策略为
`--video-policy {all,failures,none}`，默认 `all`。

### Tic-Tac-Toe 分阶段评测

Tic-Tac-Toe 不生成新 seed 作为 heldout，而是从冻结的
`tasks/tic_tac_toe/data/v1_split_seed42.json` 读取 25 条 train-seen 和 25 条 D4
orbit-heldout。checkpoint、CLI task、训练数据 manifest 与 split hash 不一致时会在运行前拒绝。

任务动作窗口固定不超过 500 个 25 Hz 策略步（20 秒），超时后最多再运行 25 个无新动作的
稳定结算步（1 秒）。活动棋子首次直接接触棋盘后，只有在脱离机器人且线速度不超过
0.05 m/s、角速度不超过 0.5 rad/s，并保持同一落点 3 帧时才结算。完整 footprint 必须进入
唯一初始空格并保留 0.5 mm 内边界，且原棋局保持不变，才计为 `placement_success`；落点同时为
最优格才计为 `task_success`。

5k/10k/15k/20k checkpoint 分别只跑完整 train-seen；将 `STEP` 替换为对应步数：

```bash
cd /work/pengkun/so101-vla-migration/so101-vla-project
STEP=19999
source /work/pengkun/so101-vla-migration/so101-nexus-mujoco/.venv/bin/activate
so101-sim-robot run \
  --config ~/.config/so101-sim-robot/deployment.yaml \
  --task tic_tac_toe \
  --provider openpi \
  --checkpoint /datacache/VLA/checkpoints/openpi/pi0_sim_so101_tic_tac_toe_full/tic_tac_toe_202608091036_v1_fixed_full_01/${STEP} \
  --model-gpu 7 \
  --egl-device 6 \
  --control 16:1.0 \
  --control 16:0.5 \
  --parallel-runs 2 \
  --episodes-per-dataset 25 \
  --inference-batch-size 2
```


Runner 会重新校验 checkpoint 握手和训练 manifest hashes。已完整参数作业整体跳过，其他作业只
跳过满足当前视频策略的完整 episode。任一基础设施错误会停止全部仿真和共享模型并保留部分证据。

## 自动评测输出

```text
outputs/<task>/auto/<provider>/<model_config>/<model_run>/<timestamp_checkpoint>/
├── config.json
├── episode_plan.json
├── worker.log
├── controls/
│   └── h8_ema1/
│       ├── config.json
│       ├── runner.log
│       ├── results.jsonl
│       ├── summary.json
│       ├── summary.md
│       └── videos/<dataset>/<train_seen|heldout>/<success|failure|error>/*.mp4
├── summary.json
└── summary.md
```

`model_run` 取 checkpoint 的训练运行目录，`model_config` 再取其上一层配置目录：例如 OpenPI
`.../pi0_sim_so101_desk01_full/desk01_v21_full_01/19999` 会保留前两个目录。StarVLA checkpoint
若位于通用 `checkpoints/` 目录，则先跳过该容器目录，再提取训练运行与模型配置。固定 benchmark
同样使用 `outputs/<task>/<suite>/<provider>/<model_config>/<model_run>/<timestamp_checkpoint_horizon>/`。
LeRobot 的 `.../<run>/output/checkpoints/020000/pretrained_model` 会归一化为 run=`<run>`、
checkpoint=`020000`，不会产生 `output/020000/pretrained_model` 这样的错误目录层级。

每个控制参数摘要包含 overall、by-dataset、by-split、dataset×split、Wilson 95% 区间、模型/
Broker/往返耗时和动作裁剪次数，schema 为 `so101-sim-summary-v2`。任务专属统计统一放在
`task_metrics`：DESK01 提供 scene 分组；Tic-Tac-Toe 提供 placement/task 两层成功率、side、
bucket、tactic、棋子数和 9×9 目标/实际格混淆矩阵。所有任务统一将 wrist、left_rear、right_rear
按此顺序横向拼接成一个带视角标签的 MP4；布局写入结果的 `video_layout`，不再生成三份独立视频。
多控制参数索引使用 `so101-sim-sweep-summary-v2`。
Runner 同时为每份 `summary.json` 自动生成论文友好的 `summary.md`，包含成功率主表、成功次数、
Wilson 95% 置信区间、任务专属指标和推理耗时；自动 sweep 顶层 Markdown 直接比较各组控制参数。
主表不只统计 primary success：任务通过 `TaskDescriptor.success_metric_labels` 声明所有成功指标，
Runner 会分别计算总体、split、dataset 及 dataset×split。Tic-Tac-Toe 因此会同时展示放置成功率和
任务成功率；新任务增加子目标成功率时也必须在该字段登记。
EEF 作业还会在每条结果及 summary 中记录 IK 求解耗时、位置/旋转残差、未收敛步数与保持步数；
有限但不可达的策略目标作为诊断执行最佳有界解，不记为基础设施崩溃。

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

固定源文件继续使用锁定的 `so101-sim-benchmark-v1`，加载后由任务插件编译为统一的
`so101-sim-episode-plan-v2`。自动 sweep 也写入同一计划 schema，其中 `sampling_mode` 位于每条
episode。固定 benchmark 的 `--execute-horizon`/`--action-ema-alpha` 单次覆盖语义不变。

0.5.0 的 run config 继续使用 `so101-sim-evaluation-run-v1`。新版本可以恢复由 0.4.1 创建且不可变配置、
Provider 握手和计划 hash 完全一致的作业；旧 plan/run schema 仍可作为普通 JSON 查看，但不能用
0.5.0 `--resume`。0.4.0 的三文件视频作业也会因视频合同不同而拒绝混合恢复；请使用旧 checkout
完成旧作业，或为 0.5.0 创建新的输出目录。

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
