# PBench-VLA-Sim

[English](README.md) | [中文](README.zh-CN.md)

Official MuJoCo 3.5.0 simulation benchmark (digital twin) for **PBench** on the SO101 arm, providing reproducible **LeRobot v2.1** dataset generation across 4 task families (1,326 episodes at 30 Hz) and isolated **9×3 PBench v1** closed-loop VLA policy evaluation.

## Features

- **Simulation Assets & Scenes**: Vendored SO101 MJCF model (`so101-contact-v8-series-compliance`) and 4 task environments (`desk01`, `tic_tac_toe`, `microwave`, `toaster`) sharing a 3-camera rig (`wrist`, `left_rear`, `right_rear`, 480×640).
- **Reproducible 30 Hz Dataset Generation**:
  - `desk01` (422 episodes) and `tic_tac_toe` (150 episodes) via scripted motion experts.
  - `microwave` (324 episodes) and `toaster` (430 episodes) via deterministic MuJoCo replay of bundled frozen real-to-sim joint-target drives (`tasks/<task>/data/real2sim_drives/`).
- **Complete PBench v1 Protocol**: 9 tasks × 3 rounds (27 explicit-layout trials), multi-prompt chaining, per-milestone scoring, collision-checked auto-home, and multi-seed summary aggregation.
- **Process-Isolated Policy Integration**: Runner and policy workers communicate over Unix sockets (`so101-sim-policy-v1` joint radians / `so101-sim-policy-v2` base-frame EEF), keeping MuJoCo isolated from model dependencies. Includes a ready-to-run `dummy` reference provider plus 5 reference adapters (`openpi`, `starvla`, `xiaomi`, `lingbot_vla`, `lingbot_vla_v2`).

## Installation

Requires Python ≥ 3.12, [`uv`](https://docs.astral.sh/uv/), and an NVIDIA GPU with EGL support on Linux.

```bash
git clone https://github.com/PBench-Team/PBench-VLA-Sim.git
cd PBench-VLA-Sim
uv sync
# Optional test and lint tools:
uv sync --extra dev
```

> Run all commands from a repository checkout installed via `uv sync` (editable install); standalone wheel installs without the `tasks/` tree are not supported.

## Quickstart

### 1. Generate Simulation Datasets

Generate all 4 datasets in LeRobot v2.1 + GR00T `modality.json` format through one command:

```bash
MUJOCO_GL=egl uv run --no-sync python -m tasks.collection collect \
  --output-dir ./datasets/so101_sim \
  --workers 8 \
  --egl-device 0
```

Select specific tasks with `--task` (e.g., `--task desk01 --task microwave`). See [Data Generation](docs/01-data-generation.md) for output layout, schema, and single-task commands.

### 2. Run a PBench v1 Smoke Test

The repository ships a minimal `dummy` hold-pose policy and a default config that works out of the box:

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

For full 9×3 multi-seed evaluation and custom model integration, see [PBench Evaluation](docs/02-pbench-evaluation.md) and [Custom Provider Integration](docs/04-custom-provider.md).

## Repository Layout

```text
configs/so101-sim-robot/
├── deployment.example.yaml        # Deployment config template (dummy + 5 model providers)
└── pbench_layouts.template.json   # Frozen 27-trial explicit layouts for PBench v1
docs/                              # English docs (Chinese translations in docs/zh-CN/)
src/so101_sim_robot/
├── evaluation/                    # Benchmark orchestration and multi-seed summary
├── pbench/                        # Rules, explicit layouts, scoring, and auto-home
├── protocol/                      # Handshake and action contract validation
├── providers/                     # Provider registry, dummy template, and 5 adapters
├── runtime/                       # Unix-socket IPC, broker, supervisor, worker loop
└── simulation/                    # Control, observations, physics trace, and video writer
tasks/
├── assets/                        # Robot and scene MJCF/STL/collision assets
├── collection/                    # Unified 4-task dataset generation CLI
├── common/                        # Task-agnostic control, camera rig, recorder, real2sim export
├── desk01/                        # D1–D5 tabletop pick-and-sort task + scripted expert
├── tic_tac_toe/                   # Stateful board cube placement + scripted expert
├── microwave/                     # Door/drawer/knob/tiramisu task + frozen real2sim drives
└── toaster/                       # Bread/slider/button task + frozen real2sim drives
tools/                             # Layout rendering, action replay, and physics trace tools
tests/                             # Unit, protocol, physics, and boundary tests
```

## Documentation

| Topic | English | 中文 |
| --- | --- | --- |
| Data Generation & Schema | [01-data-generation.md](docs/01-data-generation.md) | [01-data-generation.md](docs/zh-CN/01-data-generation.md) |
| PBench Evaluation Runner | [02-pbench-evaluation.md](docs/02-pbench-evaluation.md) | [02-pbench-evaluation.md](docs/zh-CN/02-pbench-evaluation.md) |
| PBench v1 Scoring Rules | [03-pbench-scoring.md](docs/03-pbench-scoring.md) | [03-pbench-scoring.md](docs/zh-CN/03-pbench-scoring.md) |
| Custom Provider Integration | [04-custom-provider.md](docs/04-custom-provider.md) | [04-custom-provider.md](docs/zh-CN/04-custom-provider.md) |
| Task Workspace Overview | [tasks/README.md](tasks/README.md) | [tasks/README.zh-CN.md](tasks/README.zh-CN.md) |

## License

- Code and evaluation runner: [Apache-2.0 License](LICENSE).
- `tasks/assets/robotstudio_so101/`: Derived from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`robotstudio_so101`), licensed under [Apache-2.0](tasks/assets/robotstudio_so101/LICENSE); see [PROVENANCE.md](tasks/assets/robotstudio_so101/PROVENANCE.md).
- Custom CAD scene assets under `tasks/assets/{desk,microwave,tic_tac_toe,toaster}/`: Released under the [Apache-2.0 License](LICENSE); see each asset's `README.md` and `manifest.json` for provenance and geometry details.
