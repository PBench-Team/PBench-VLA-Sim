# 04 · Custom Provider Integration

[English](04-custom-provider.md) | [中文](zh-CN/04-custom-provider.md)

The evaluation runner launches policies in a **separate Python process** over a private Unix domain socket (`so101-sim-worker-v3`), so your model environment (PyTorch, JAX, Transformers, etc.) stays completely isolated from MuJoCo (`so101-sim-robot`).

Use the built-in [`dummy`](../src/so101_sim_robot/providers/dummy/) provider as a minimal starter template, and [`openpi`](../src/so101_sim_robot/providers/openpi/), [`starvla`](../src/so101_sim_robot/providers/starvla/), [`xiaomi`](../src/so101_sim_robot/providers/xiaomi/), [`lingbot_vla`](../src/so101_sim_robot/providers/lingbot_vla/), and [`lingbot_vla_v2`](../src/so101_sim_robot/providers/lingbot_vla_v2/) as reference adapters.

## Policy Contracts

Choose one of two contracts in your worker's handshake metadata (validated by [`contracts.py`](../src/so101_sim_robot/protocol/contracts.py)):

| Contract | `protocol_version` | `robot_type` | `observation_spec.states` | `action_spec` |
| --- | --- | --- | --- | --- |
| **Joint space** | `so101-sim-policy-v1` | `so101` | `["joint_position"]` | 6-DOF absolute joint radians (`[pan, lift, elbow, wrist_flex, wrist_roll, gripper]`) |
| **EEF space** | `so101-sim-policy-v2` | `sim_so101` | `["eef_pose"]` | 7-DOF robot-base EEF (`[x, y, z (m), roll, pitch, yaw (unwrapped rad), gripper (rad)]`) |

- **Cameras**: All three roles (`wrist`, `left_rear`, `right_rear`); raw simulation images are `[480, 640]` RGB and the worker negotiates `target_size` (`[H, W]` in `[1, 2048]`) and encoding (`png` or `jpeg`).
- **Cadence**: `control_hz` must be `30` (standard), `25`, or `50`; `chunk_size` is a positive integer.

## 3-Step Integration Guide

### Step 1: Create `src/so101_sim_robot/providers/<my_policy>/__init__.py` and `spec.py`

Providers are auto-discovered by [`registry.py`](../src/so101_sim_robot/providers/registry.py) as **Python packages** matching `^[a-z][a-z0-9_]*$` (so an empty `__init__.py` file in `<my_policy>/` is required) that export `PLUGIN` in `spec.py` implementing [`ProviderPlugin`](../src/so101_sim_robot/providers/api.py):

- `descriptor`: `ProviderDescriptor(id="<my_policy>", label="...", gpu_counts=(1,), inference_batch_sizes=(1,))`
- `validate_config(raw)`: call `validate_base_config(raw, self.descriptor.id, option_keys)` from `providers/common.py`.
- `validate_checkpoint(config, checkpoint)`: verify checkpoint paths reside under `config["checkpoint_roots"]`.
- `build_worker_launch(config, checkpoint, gpus)`: return `WorkerLaunch(argv=(config["python"], "-m", "so101_sim_robot.providers.<my_policy>.worker", ...), cwd=..., env=..., startup_timeout=...)`.

`WorkerSupervisor` automatically prepends `src/` to `PYTHONPATH` so the target Python interpreter can import `so101_sim_robot.runtime.worker` without installing MuJoCo.

### Step 2: Implement `src/so101_sim_robot/providers/<my_policy>/worker.py`

Call `run_worker(adapter)` from [`runtime/worker.py`](../src/so101_sim_robot/runtime/worker.py) with an adapter implementing:

- `load()`: load weights and populate `self.metadata` (see [`dummy/worker.py`](../src/so101_sim_robot/providers/dummy/worker.py) `load()` for the exact minimal dictionary). Validated fields:
  - `protocol_version`, `provider_id` (matching `--provider`), `adapter_version`, `model_path` (resolved path equal to `--checkpoint`), `robot_type`, `chunk_size`, `control_hz`;
  - `observation_spec`: `{"images": [...3 camera specs with role, target_size, geometry, color_space="RGB", encoding...], "states": [...], "prompt": True}` (`jpeg` encoding requires `"quality"`, `png` forbids it);
  - `action_spec`: matching the selected v1 joint or v2 EEF contract;
  - `capabilities`: `{"reset": True, "inference_seed": <bool>, "multiplex_sessions": <bool>}` (`--parallel-trials > 1` requires both `multiplex_sessions` and `inference_seed` to be `True`; `--inference-batch-size > 1` additionally requires `batching` metadata and an `infer_batch(requests)` method on the adapter).
- `warmup()`: called unconditionally during startup; return a summary dict (e.g. `{}`).
- `reset(session_id, episode_id, prompt)`: reset per-session policy state before each prompt.
- `infer(session_id, observation)`: receive `observation["images"][role]` (PNG/JPEG bytes), `observation["states"][state_key]`, `observation["prompt"]`, and `observation["inference_seed"]` (when `capabilities.inference_seed` is `True`); return `{"actions": array_of_shape_(chunk_size, dim)}`.
- `close()`: release resources cleanly on shutdown.

### Step 3: Register in Deployment YAML and Run

Add an entry under `providers:` (i.e., `providers.my_policy:`) in `deployment.yaml` (see `configs/so101-sim-robot/deployment.example.yaml`) and run:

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
