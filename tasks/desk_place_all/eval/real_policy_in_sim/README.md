# 真机权重到仿真的 100 条闭环评测

本目录只负责评测，不采集专家数据、不训练模型。目标是把真机 v2.1 joint checkpoint 接入
`desk_place_all` MuJoCo 场景，在 18 个真机训练任务上运行 100 条 held-out 闭环 episode。

## 评测契约

- 模型 state / action：前 5 轴为度，夹爪为 `0–100`。
- MuJoCo state / action：6 维弧度。
- 相机顺序：`wrist`、`left_rear`、`right_rear`。
- 控制频率：30 Hz；模型每次返回 8 步 action chunk。
- 任务分配：task 0–9 各 6 条，task 10–17 各 5 条，共 100 条。
- instruction 使用 `real_world/datasets/so101_dataset_v21/meta/tasks.jsonl` 原文。
- 场景、渲染和成功判据复用 `tasks/desk_place_all/scene.py`。

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `unit_adapter.py` | 真机度/百分比与 MuJoCo 弧度双向转换 |
| `build_manifest.py` | 从 18 个真机任务确定性生成 100 条仿真清单 |
| `run_policy_server.sh` | 启动 89 上的 step6000 policy server |
| `run_closed_loop.py` | 独立闭环 runner，保存逐集结果、汇总与视频 |
| `test_real2sim.py` | 单位往返、任务解析和 manifest 配额探针 |

## 1. 生成或复核 manifest

仓内已经保存默认 manifest。如需重新生成：

```bash
cd "$SO101_PROJECT_ROOT"

"$SO101_NEXUS_ROOT/.venv/bin/python" tasks/desk_place_all/eval/real_policy_in_sim/build_manifest.py
```

默认输出：

```text
tasks/desk_place_all/eval/real_policy_in_sim/manifests/real_v21_tasks_100_seed300000.json
```

同一个起始 seed 会得到逐字节一致的场景清单。

## 2. 运行轻量探针

```bash
cd "$SO101_PROJECT_ROOT"

"$SO101_NEXUS_ROOT/.venv/bin/python" -m pytest -q \
  tasks/desk_place_all/eval/real_policy_in_sim/test_real2sim.py
```

## 3. 在 89 启动 policy server

训练可能仍占用 GPU 4、5。每次启动前重新查看 GPU 和端口，不沿用历史空闲卡：

```bash
ssh 10.160.4.89
cd "$SO101_PROJECT_ROOT"

ps -ef | grep train_starvla | grep -v grep
nvidia-smi
ss -ltnp | grep :10093
```

确认 GPU 7 空闲后，在终端 A 前台启动：

```bash
GPU_ID=4 PORT=10093 \
bash tasks/desk_place_all/eval/real_policy_in_sim/run_policy_server.sh
```

若 GPU 7 不空闲，显式换成当时空闲的卡。

## 4. 先跑一条 smoke

在 89 的终端 B：

```bash
cd "$SO101_PROJECT_ROOT"

MUJOCO_GL=egl "$SO101_NEXUS_ROOT/.venv/bin/python" \
  tasks/desk_place_all/eval/real_policy_in_sim/run_closed_loop.py \
  --host 127.0.0.1 \
  --port 10093 \
  --episodes 1 \
  --max-steps 1000
```

检查视频中的关节方向、夹爪开合和视角。若第一条出现异常，不要直接放大到 100 条。

## 5. 跑完整 100 条

100 条属于长任务，建议放在 `tmux` 中运行：

```bash
cd "$SO101_PROJECT_ROOT"

MUJOCO_GL=egl "$SO101_NEXUS_ROOT/.venv/bin/python" \
  tasks/desk_place_all/eval/real_policy_in_sim/run_closed_loop.py \
  --host 127.0.0.1 \
  --port 10093 \
  --episodes 100 \
  --max-steps 1000 \
  --control-hz 30 \
  --video-fps 30 \
  --resume \
  2>&1 | tee tasks/desk_place_all/eval/real_policy_in_sim/real_policy_in_sim_step10000_eval.log
```

默认结果目录为：

```text
tasks/desk_place_all/eval/real_policy_in_sim/results/
  so101_real_v21_qwen35_0p8b_full_joint_step6000_real2sim/
    steps_6000_pytorch_model/
      real2sim-held-out/
        results.jsonl
        summary.json
        videos/success/
        videos/failure/
```

`results.jsonl` 每完成一条立即刷新；中途出错时，已经完成的结果不会只留在 stdout。
重新执行完整命令并传 `--resume` 会验证已有 episode 与 manifest/checkpoint 一致，然后从下一条继续；
需要确认丢弃旧结果并从头重跑时才使用 `--overwrite`。
`summary.json` 包含总体成功率、95% Wilson 区间、逐任务成功率、动作裁剪次数、非有限动作数、
平均步数和平均推理延迟。

## 6. 无视频快速诊断

只检查策略动作与成功率、不保存视频：

```bash
MUJOCO_GL=egl "$SO101_NEXUS_ROOT/.venv/bin/python" \
  tasks/desk_place_all/eval/real_policy_in_sim/run_closed_loop.py \
  --episodes 100 \
  --no-save-videos
```

正式结论仍应至少保留失败视频，便于区分单位错误、视觉域差异和任务规划失败。
