# 02 · PBench 闭环评测

[English](../02-pbench-evaluation.md) | [中文](02-pbench-evaluation.md)

`so101-sim-robot` 在 MuJoCo 环境中运行 **PBench v1**（9 个任务 × 3 轮 = 27 个显式布局 trial），并通过独立子进程启动模型 Provider Worker 完成推理。

## 运行评测

### 快速冒烟测试（内置 `dummy` 策略）

```bash
uv run --no-sync so101-sim-robot benchmark \
  --config configs/so101-sim-robot/deployment.example.yaml \
  --suite pbench_v1 \
  --layout-file configs/so101-sim-robot/pbench_layouts.template.json \
  --provider dummy \
  --checkpoint . \
  --egl-device 0 \
  --task-id 1-1 --round 1 \
  --inference-seeds 42 \
  --max-duration-s 5
```

### 完整 9×3 多种子评测

```bash
uv run --no-sync so101-sim-robot benchmark \
  --config /path/to/deployment.yaml \
  --suite pbench_v1 \
  --layout-file configs/so101-sim-robot/pbench_layouts.template.json \
  --provider openpi \
  --checkpoint /path/to/checkpoints/openpi/YOUR_CONFIG/YOUR_RUN/50000 \
  --model-gpu 0 \
  --egl-device 0 \
  --parallel-trials 9 \
  --inference-batch-size 4 \
  --execute-horizon 50
```

> OpenPI 要求 `--checkpoint` 为匹配 `options.config_names` 的 `<config>/<run>/<numeric-step>` 目录，且 `--execute-horizon` 不能超过模型声明的 `chunk_size`。默认按 `--inference-seeds 42-46` 跑 5 个推理种子（只加载一次模型，共享 Worker 池）。可用 `--task-id <id>`（如 `2-1`）或 `--round <1|2|3>` 运行子集。

### 常用参数

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `--config PATH` | 部署配置 YAML（`schema_version: 5`） | `~/.config/so101-sim-robot/deployment.yaml` |
| `--suite` | 评测套件名 | `pbench_v1`（必填） |
| `--layout-file PATH` | 27 组显式布局 JSON（`so101-pbench-layouts-v1`） | 必填 |
| `--provider ID` | 已注册的 Provider 插件 ID | 必填 |
| `--checkpoint PATH` | 由对应 Provider 校验的权重路径 | 必填 |
| `--egl-device ID` | MuJoCo 渲染 GPU 编号（可重复传入并轮转） | 必填 |
| `--model-gpu ID` | 模型推理 GPU 编号 | 默认同第一个 `--egl-device` |
| `--parallel-trials N` | 并行运行的 MuJoCo trial 数 | `1` |
| `--inference-batch-size N` | Worker 共享推理 batch（支持 `1`、`2`、`4`） | `1` |
| `--inference-batch-wait-ms X` | Broker 组批最大等待毫秒数 | `2.0` |
| `--execute-horizon N` | 每次推理后执行的动作步数（≤ `chunk_size`） | `8` |
| `--inference-seeds SPEC` | 推理种子列表，如 `42-46`、`42`、`1,7,13` | `42-46` |
| `--control-hz {25,30,50}` | 显式覆盖 Worker 声明的控制频率 | 使用握手值 |
| `--home-tolerance JOINT=RAD` | 覆盖单关节回位容差（可重复传入） | `0.04 rad` |
| `--max-duration-s S` | 覆盖每个子任务的最大时长（秒） | `120 s` 或 `180 s`（按规则） |
| `--response-timeout S` | 单次 Worker RPC 请求超时秒数 | `300 s` |
| `--action-ema-alpha A` | 可选动作 EMA 平滑系数，范围 `(0, 1]` | `1.0` |
| `--record-physics` | 保存逐拍 `model.mjb`、`trace.npz` 与卡死诊断 `lock_report.json` | 关闭 |
| `--output-dir PATH` | 指定输出目录 | 自动按层生成 |
| `--resume PATH` | 恢复未完成的多种子评测目录 | 关闭 |

## 输出结构与断点恢复

```text
outputs/pbench_v1/<provider>/<model_config>/<model_run>/<timestamp_checkpoint_horizon>/
├── multiseed.json
├── summary.json                  # 多种子均值、标准差、95% CI、逐任务与 9×3 矩阵
├── summary.md
├── worker.log
└── seed<N>/
    ├── config.json
    ├── pbench_plan.json
    ├── results.jsonl             # 每个 trial 一条 so101-pbench-result-v5 记录
    ├── summary.json              # 单个种子的汇总
    ├── summary.md
    ├── lock_report.json          # 仅开启 --record-physics 时生成
    ├── jobs/<trial_id>/{config.json,result.json,runner.log}
    ├── physics/<trial_id>/{model.mjb,trace.npz}
    └── videos/<task_id>_round<round>.mp4
```

中断后使用 `--resume` 接续（校验不可变配置、物理版本 `so101-contact-v8-series-compliance`、布局哈希与握手一致后自动跳过已完成 trial）：

```bash
uv run --no-sync so101-sim-robot benchmark ... --resume /path/to/run_dir
```

从已有 `seed<N>/` 重建多种子汇总（可选附加 `--inference-seeds SPEC` 仅汇总指定种子子集）：

```bash
uv run --no-sync so101-sim-robot aggregate /path/to/run_dir
```

## 布局与物理诊断工具

- 布局模板见 `configs/so101-sim-robot/pbench_layouts.template.json`（schema 为 `so101-pbench-layouts-v1`，禁止包含带 `seed` 的字段；桌面颜色按列冻结为 `X-1` 橙、`X-2` 灰、`X-3` 白）。
- 渲染布局三视图用于人工核对：
  ```bash
  MUJOCO_GL=egl PYTHONPATH=. uv run --no-sync python tools/sim_robot/render_pbench_layouts.py \
    --layout-file configs/so101-sim-robot/pbench_layouts.template.json \
    --output-dir ./tmp/layout_renders
  ```
- 对 `--record-physics` 保存的某一步物理状态做无 GPU 逐位回放：
  ```bash
  PYTHONPATH=. uv run --no-sync python tools/sim_robot/replay_physics_trace.py \
    /path/to/run_dir/seed42/physics/1-1_round1 --index 50
  ```

## 控制频率与可复现性

- **控制频率**：标准训练数据集与模型使用 **30 Hz**（每 3 拍按 33/34/33 个 1 ms 物理步循环）；兼容旧模型的 25 Hz（40 步）与 50 Hz（20 步）。
- **多种子汇报**：默认开启 4x MSAA（`tasks/common/scene_base.py::RENDER_OFFSAMPLES = 4`）会引入跨进程/跨卡的边缘 ±1 LSB 像素差异并在闭环中放大，因此正式对比必须使用相同布局与多种子（默认 `42-46`）。OpenPI Provider 默认下发 `XLA_FLAGS=--xla_gpu_autotune_level=0` 禁用 GEMM 自动调优漂移。
