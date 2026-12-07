# 02 · PBench Closed-Loop Evaluation

[English](02-pbench-evaluation.md) | [中文](zh-CN/02-pbench-evaluation.md)

The `so101-sim-robot` runner executes **PBench v1** (9 tasks × 3 rounds = 27 explicit-layout trials) in MuJoCo while launching policy inference inside an isolated Provider worker process.

## Running Evaluations

### Quick Smoke Test (Built-in `dummy` Policy)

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

### Full 9×3 Multi-Seed Evaluation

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

> OpenPI requires `--checkpoint` to point to a `<config>/<run>/<numeric-step>` directory matching `options.config_names`, and `--execute-horizon` must not exceed the model's declared `chunk_size`. Default `--inference-seeds` runs `42-46` (5 seeds sharing one loaded policy worker pool). Use `--task-id <id>` (e.g. `2-1`) and/or `--round <1|2|3>` to run a subset.

### Key CLI Flags

| Flag | Meaning | Default |
| --- | --- | --- |
| `--config PATH` | Deployment YAML (`schema_version: 5`) | `~/.config/so101-sim-robot/deployment.yaml` |
| `--suite` | Benchmark suite | `pbench_v1` (required) |
| `--layout-file PATH` | Explicit 27-trial layout JSON (`so101-pbench-layouts-v1`) | Required |
| `--provider ID` | Registered provider plugin ID | Required |
| `--checkpoint PATH` | Model checkpoint path validated by the provider | Required |
| `--egl-device ID` | MuJoCo EGL GPU ID (repeatable; round-robin across trials) | Required |
| `--model-gpu ID` | Model GPU ID(s); defaults to first `--egl-device` | `[egl_device[0]]` |
| `--parallel-trials N` | Concurrent MuJoCo trial processes | `1` |
| `--inference-batch-size N` | Shared worker batch size (`1`, `2`, or `4`) | `1` |
| `--inference-batch-wait-ms X` | Broker wait window before dispatching partial batch | `2.0` |
| `--execute-horizon N` | Actions executed per inference call (≤ `chunk_size`) | `8` |
| `--inference-seeds SPEC` | Seed list, e.g. `42-46`, `42`, or `1,7,13` | `42-46` |
| `--control-hz {25,30,50}` | Override worker-declared control cadence | From handshake |
| `--home-tolerance JOINT=RAD` | Override per-joint home tolerance (repeatable) | `0.04 rad` |
| `--max-duration-s S` | Override per-prompt timeout in seconds | `120 s` or `180 s` (per rule) |
| `--response-timeout S` | Per-request Worker RPC timeout in seconds | `300 s` |
| `--action-ema-alpha A` | Optional EMA smoothing factor in `(0, 1]` | `1.0` |
| `--record-physics` | Save per-step `model.mjb`, `trace.npz`, and `lock_report.json` | Off |
| `--output-dir PATH` | Explicit output directory | Auto under `output_root` |
| `--resume PATH` | Resume an existing multi-seed run directory | Off |

## Outputs & Resuming

```text
outputs/pbench_v1/<provider>/<model_config>/<model_run>/<timestamp_checkpoint_horizon>/
├── multiseed.json
├── summary.json                  # Multi-seed mean, sd, 95% CI, per-task & 9×3 matrix
├── summary.md
├── worker.log
└── seed<N>/
    ├── config.json
    ├── pbench_plan.json
    ├── results.jsonl             # One so101-pbench-result-v5 record per trial
    ├── summary.json              # Single-seed summary
    ├── summary.md
    ├── lock_report.json          # Present when --record-physics is enabled
    ├── jobs/<trial_id>/{config.json,result.json,runner.log}
    ├── physics/<trial_id>/{model.mjb,trace.npz}
    └── videos/<task_id>_round<round>.mp4
```

Resume an interrupted run (completed trials are skipped after verifying immutable configuration, physics version `so101-contact-v8-series-compliance`, layout hashes, and handshake match):

```bash
uv run --no-sync so101-sim-robot benchmark ... --resume /path/to/run_dir
```

Rebuild multi-seed summaries from existing `seed<N>/` folders (optionally pass `--inference-seeds SPEC` to aggregate a specific seed subset):

```bash
uv run --no-sync so101-sim-robot aggregate /path/to/run_dir
```

## Layout Contract & Diagnostics

- Explicit layouts follow `so101-pbench-layouts-v1` (see `configs/so101-sim-robot/pbench_layouts.template.json`). Any field containing `seed` is rejected. Table colors are frozen per column (`X-1` orange, `X-2` gray, `X-3` white).
- Render initial layouts for visual inspection:
  ```bash
  MUJOCO_GL=egl PYTHONPATH=. uv run --no-sync python tools/sim_robot/render_pbench_layouts.py \
    --layout-file configs/so101-sim-robot/pbench_layouts.template.json \
    --output-dir ./tmp/layout_renders
  ```
- Replay a recorded physics step (saved via `--record-physics`) bit-for-bit without GPU or policy:
  ```bash
  PYTHONPATH=. uv run --no-sync python tools/sim_robot/replay_physics_trace.py \
    /path/to/run_dir/seed42/physics/1-1_round1 --index 50
  ```

## Control Cadence & Reproducibility

- **Control cadence**: Standard datasets and models run at **30 Hz** (`33/34/33 ms` 1 ms physics steps per 3-tick cycle). Legacy 25 Hz (`40 ms`) and 50 Hz (`20 ms`) models are supported via provider handshake or `--control-hz`.
- **Multi-seed reporting**: Default 4x MSAA (`RENDER_OFFSAMPLES = 4` in `tasks/common/scene_base.py`) introduces ±1 LSB edge pixel differences across processes/GPUs, which can cause trajectory divergence across closed-loop runs. Always compare checkpoints across the same `--inference-seeds` (default `42-46`) and identical layouts. OpenPI automatically sets `XLA_FLAGS=--xla_gpu_autotune_level=0` to prevent XLA kernel autotuning drift.
