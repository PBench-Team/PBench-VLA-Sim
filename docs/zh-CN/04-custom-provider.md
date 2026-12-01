# 04 · 自定义模型（Provider）接入指南

[English](../04-custom-provider.md) | [中文](04-custom-provider.md)

评测 Runner 通过私有 Unix domain socket（`so101-sim-worker-v3`）在**独立子进程**中拉起策略 Worker，使模型依赖（PyTorch、JAX、Transformers 等）与仿真环境（MuJoCo）完全隔离。

建议以内置 [`dummy`](../../src/so101_sim_robot/providers/dummy/) 作为最小起步模板，并以 [`openpi`](../../src/so101_sim_robot/providers/openpi/)、[`starvla`](../../src/so101_sim_robot/providers/starvla/)、[`smolvla`](../../src/so101_sim_robot/providers/smolvla/)、[`xiaomi`](../../src/so101_sim_robot/providers/xiaomi/)、[`lingbot_vla`](../../src/so101_sim_robot/providers/lingbot_vla/) 和 [`lingbot_vla_v2`](../../src/so101_sim_robot/providers/lingbot_vla_v2/) 作为真实模型适配参考。

## 策略协议合同

Worker 握手元数据须二选一声明控制空间（由 [`contracts.py`](../../src/so101_sim_robot/protocol/contracts.py) 校验）：

| 控制空间 | `protocol_version` | `robot_type` | `observation_spec.states` | `action_spec` |
| --- | --- | --- | --- | --- |
| **关节空间** | `so101-sim-policy-v1` | `so101` | `["joint_position"]` | 6 维绝对关节弧度（`[pan, lift, elbow, wrist_flex, wrist_roll, gripper]`） |
| **末端空间** | `so101-sim-policy-v2` | `sim_so101` | `["eef_pose"]` | 7 维基座系末端位姿（`[x, y, z (m), roll, pitch, yaw (解卷绕 rad), gripper (rad)]`） |

- **相机观测**：固定三路（`wrist`、`left_rear`、`right_rear`）；仿真原生渲染为 `[480, 640]` RGB，Worker 在握手中声明所需的 `target_size`（`[H, W]` ∈ `[1, 2048]`）与编码格式（`png` 或 `jpeg`）。
- **频率与块长**：`control_hz` 须为 `30`（标准）、`25` 或 `50`；`chunk_size` 为正整数。

## 三步接入流程

### 第一步：实现 `src/so101_sim_robot/providers/<my_policy>/spec.py`

[`registry.py`](../../src/so101_sim_robot/providers/registry.py) 会自动扫描符合 `^[a-z][a-z0-9_]*$` 的包并加载导出的 `PLUGIN`（实现 [`ProviderPlugin`](../../src/so101_sim_robot/providers/api.py)）：

- `descriptor`：`ProviderDescriptor(id="<my_policy>", label="...", gpu_counts=(1,), inference_batch_sizes=(1,))`
- `validate_config(raw)`：调用 `providers/common.py` 的 `validate_base_config(raw, self.descriptor.id, option_keys)`。
- `validate_checkpoint(config, checkpoint)`：校验权重路径位于 `config["checkpoint_roots"]` 下。
- `build_worker_launch(config, checkpoint, gpus)`：返回 `WorkerLaunch(argv=(config["python"], "-m", "so101_sim_robot.providers.<my_policy>.worker", ...), cwd=..., env=..., startup_timeout=...)`。

`WorkerSupervisor` 启动子进程时会自动把本仓 `src/` 注入 `PYTHONPATH`，模型环境无需安装 MuJoCo。

### 第二步：实现 `src/so101_sim_robot/providers/<my_policy>/worker.py`

调用 [`runtime/worker.py`](../../src/so101_sim_robot/runtime/worker.py) 的 `run_worker(adapter)`，适配器实现以下方法：

- `load()`：加载模型并填充 `self.metadata`（其中 `provider_id` 与解析后的 `model_path` 必须与传入 `--checkpoint` 一致）。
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
