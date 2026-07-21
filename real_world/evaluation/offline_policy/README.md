# 真机训练数据集开环评测

本目录对 `so101_dataset_v21` 做 teacher-forced 开环评测：输入数据集第 `t` 帧的真实三相机
图像、真实关节 state 和 instruction，让模型预测 8 步 action chunk，并与
`pos_action[t:t+8]` 比较。预测动作不会发送给真机或仿真环境。

> 这是训练集重建评测，只能诊断模型拟合度、预处理和动作输出，不能作为未见场景泛化能力或
> 真机任务成功率。

## 默认评测口径

- 数据集：`real_world/datasets/so101_dataset_v21`
- checkpoint：`steps_6000_pytorch_model.pt`
- 相机顺序：`wrist`、`left_rear`、`right_rear`
- 图像：RGB，按训练/eval 逻辑缩放到 `224×224`
- state/action：前 5 轴为度，夹爪保持数据集原始 `0–100` 单位
- action horizon：从 policy server metadata 读取，当前 checkpoint 为 8
- stride：8；排除 episode 末尾不足 8 步的帧，共 2,881 个样本
- 输出：逐样本预测、真实标签、误差、推理延迟，以及整体和逐任务汇总

## 1. 运行探针

```bash
cd "$SO101_PROJECT_ROOT"

"$SO101_NEXUS_ROOT/.venv/bin/python" -m pytest -q \
  real_world/evaluation/offline_policy/test_open_loop.py
```

## 2. 启动 policy server

待补充真机数据集对应的 policy-server 启动入口与 checkpoint 配置。

## 3. 先跑一个样本

```bash
cd "$SO101_PROJECT_ROOT"

"$SO101_NEXUS_ROOT/.venv/bin/python" real_world/evaluation/offline_policy/run_open_loop.py \
  --host 127.0.0.1 \
  --port 10093 \
  --max-samples 1
```

确认输入输出正常后，以同一结果目录断点扩展到全量：

```bash
"$SO101_NEXUS_ROOT/.venv/bin/python" real_world/evaluation/offline_policy/run_open_loop.py \
  --host 127.0.0.1 \
  --port 10093 \
  --stride 8 \
  --resume
```

如果明确要清空同配置的已有结果并重跑，使用 `--overwrite`，不要与 `--resume` 同时传入。

## 4. 结果

默认输出目录：

```text
real_world/evaluation/offline_policy/results/
  steps_6000_pytorch_model/
    train_stride_8/
      run_config.json
      predictions.jsonl
      summary.json
```

`predictions.jsonl` 每完成一个样本立即刷新。`summary.json` 包含：

- 关节与夹爪 MAE、RMSE；
- 关节误差在 5° / 10° 内的比例；
- 夹爪误差在 5 / 10 单位内的比例；
- 5 个关节各自的 MAE；
- action horizon 0–7 各自的误差；
- 每个任务的独立指标；
- 平均和 P95 policy 推理延迟。
