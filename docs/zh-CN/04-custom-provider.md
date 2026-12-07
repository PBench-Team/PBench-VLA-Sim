# 04 · 自定义模型（Provider）接入指南

[English](../04-custom-provider.md) | [中文](04-custom-provider.md)

评测 Runner 通过私有 Unix domain socket（`so101-sim-worker-v3`）在**独立子进程**中拉起策略 Worker，使模型依赖（PyTorch、JAX、Transformers 等）与仿真环境（MuJoCo）完全隔离。

建议以内置 [`dummy`](../../src/so101_sim_robot/providers/dummy/) 作为最小起步模板，并以 [`openpi`](../../src/so101_sim_robot/providers/openpi/)、[`starvla`](../../src/so101_sim_robot/providers/starvla/)、[`xiaomi`](../../src/so101_sim_robot/providers/xiaomi/)、[`lingbot_vla`](../../src/so101_sim_robot/providers/lingbot_vla/) 和 [`lingbot_vla_v2`](../../src/so101_sim_robot/providers/lingbot_vla_v2/) 作为真实模型适配参考。

## 策略协议合同

Worker 握手元数据须二选一声明控制空间（由 [`contracts.py`](../../src/so101_sim_robot/protocol/contracts.py) 校验）：

| 控制空间 | `protocol_version` | `robot_type` | `observation_spec.states` | `action_spec` |
| --- | --- | --- | --- | --- |
| **关节空间** | `so101-sim-policy-v1` | `so101` | `["joint_position"]` | 6 维绝对关节弧度（`[pan, lift, elbow, wrist_flex, wrist_roll, gripper]`） |
| **末端空间** | `so101-sim-policy-v2` | `sim_so101` | `["eef_pose"]` | 7 维基座系末端位姿（`[x, y, z (m), roll, pitch, yaw (解卷绕 rad), gripper (rad)]`） |

- **相机观测**：固定三路（`wrist`、`left_rear`、`right_rear`）；仿真原生渲染为 `[480, 640]` RGB，Worker 在握手中声明所需的 `target_size`（`[H, W]` ∈ `[1, 2048]`）与编码格式（`png` 或 `jpeg`）。
- **频率与块长**：`control_hz` 须为 `30`（标准）、`25` 或 `50`；`chunk_size` 为正整数。

## 三步接入流程

### 第一步：创建 `src/so101_sim_robot/providers/<my_policy>/__init__.py` 与 `spec.py`

[`registry.py`](../../src/so101_sim_robot/providers/registry.py) 会自动扫描符合 `^[a-z][a-z0-9_]*$` 的 **Python 子包**（因此目录内必须包含 `__init__.py`，空文件即可）并加载 `spec.py` 中导出的 `PLUGIN`（实现 [`ProviderPlugin`](../../src/so101_sim_robot/providers/api.py)）：

- `descriptor`：`ProviderDescriptor(id="<my_policy>", label="...", gpu_counts=(1,), inference_batch_sizes=(1,))`
- `validate_config(raw)`：调用 `providers/common.py` 的 `validate_base_config(raw, self.descriptor.id, option_keys)`。
- `validate_checkpoint(config, checkpoint)`：校验权重路径位于 `config["checkpoint_roots"]` 下。
- `build_worker_launch(config, checkpoint, gpus)`：返回 `WorkerLaunch(argv=(config["python"], "-m", "so101_sim_robot.providers.<my_policy>.worker", ...), cwd=..., env=..., startup_timeout=...)`。

`WorkerSupervisor` 启动子进程时会自动把本仓 `src/` 注入 `PYTHONPATH`，模型环境无需安装 MuJoCo。

### 第二步：实现 `src/so101_sim_robot/providers/<my_policy>/worker.py`

调用 [`runtime/worker.py`](../../src/so101_sim_robot/runtime/worker.py) 的 `run_worker(adapter)`，适配器实现以下方法：

- `load()`：加载模型并填充 `self.metadata`（最小完整示例可直接参考 [`dummy/worker.py`](../../src/so101_sim_robot/providers/dummy/worker.py) 的 `load()`）。握手严格校验以下字段：
  - `protocol_version`、`provider_id`（与 `--provider` 一致）、`adapter_version`、`model_path`（解析后与 `--checkpoint` 一致）、`robot_type`、`chunk_size`、`control_hz`；
  - `observation_spec`：`{"images": [...三路相机规格，含 role、target_size、geometry、color_space="RGB"、encoding...], "states": [...], "prompt": True}`（`jpeg` 须带 `"quality"`，`png` 不可带 `"quality"`）；
  - `action_spec`：严格匹配所选 v1 关节或 v2 末端空间合同；
  - `capabilities`：`{"reset": True, "inference_seed": <bool>, "multiplex_sessions": <bool>}`（使用 `--parallel-trials > 1` 要求 `multiplex_sessions` 与 `inference_seed` 均为 `True`；使用 `--inference-batch-size > 1` 还须声明 `batching` 元数据并在适配器上实现 `infer_batch(requests)`）。
- `warmup()`：Worker 启动时无条件调用，若无需预热可返回 `{}`。
- `reset(session_id, episode_id, prompt)`：每个子任务 prompt 开始前重置策略会话状态。
- `infer(session_id, observation)`：读取 `observation["images"][role]`（图像字节）、`observation["states"][state_key]`、`observation["prompt"]` 以及（当 `capabilities.inference_seed` 为 `True` 时的）`observation["inference_seed"]`，返回 `{"actions": shape=(chunk_size, dim) 的数组}`。
- `close()`：在退出时释放资源。

### 第三步：在部署配置中注册并运行

在 `deployment.yaml` 的 `providers:` 下添加 `my_policy:` 配置段落（参考 `configs/so101-sim-robot/deployment.example.yaml`），即可直接运行评测：

```bash
uv run --no-sync so101-sim-robot benchmark \
  --config /path/to/deployment.yaml \
  --suite pbench_v1 \
  --layout-file configs/so101-sim-robot/pbench_layouts.template.json \
  --provider my_policy \
  --checkpoint /path/to/checkpoint \
  --egl-device 0 \
  --task-id 1-1 --round 1 \
  --inference-seeds 42
```
