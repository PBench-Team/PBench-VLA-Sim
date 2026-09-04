# PBench 命令说明

在 87 服务器运行：

```bash
cd /work/pengkun/so101-vla-migration/so101-vla-project
```

部署配置必须使用 schema v5。当前临时配置为：

```bash
CONFIG=/tmp/pbench-deployment-v5.yaml
LAYOUT=configs/so101-sim-robot/pbench_layouts.template.json
CKPT=/archive/public/pengkun/VLA/checkpoints/openpi/pi05_pbench_so101_joint_full/pbench_so101_joint_full_4gpu_50k_01/30000
```

## 完整评测

运行 9 个任务 × 3 轮，共 27 个 trial。推荐 9 路环境并行、模型 batch 4：

```bash
.venv/bin/so101-sim-robot benchmark \
  --config "$CONFIG" \
  --suite pbench_v1 \
  --layout-file "$LAYOUT" \
  --provider openpi \
  --checkpoint "$CKPT" \
  --model-gpu 4 \
  --egl-device 6 \
  --parallel-trials 9 \
  --inference-batch-size 4 \
  --execute-horizon 50
```

## 选择评测范围

只测第一轮的 9 个 trial：

```bash
<完整命令> --round 1
```

只测任务 `3-2` 的三轮：

```bash
<完整命令> --task-id 3-2
```

只测 `3-2` 第一轮：

```bash
<完整命令> --task-id 3-2 --round 1
```

`--task-id` 和 `--round` 都可重复传入，同时使用时取交集。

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

## 恢复评测

使用与原评测相同的 checkpoint、布局、评分规则和控制参数，并将输出目录传给 `--resume`：

```bash
<完整命令> \
  --resume /absolute/path/to/pbench/output
```

`--resume` 与 `--output-dir` 不能同时使用。并行数和 EGL 设备可以调整，固定批推理配置不能改变。

## 输出

默认输出到：

```text
outputs/pbench_v1/<provider>/<config>/<run>/<timestamp_checkpoint_horizon>/
```

主要文件为 `results.jsonl`、`summary.json`、`summary.md`、`worker.log`、
`jobs/<trial_id>/runner.log` 和 `videos/<trial_id>.mp4`。
