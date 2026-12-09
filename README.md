# PBench-VLA-Sim

[English](README.md) | [中文](README.zh-CN.md)

[![Project Page](https://img.shields.io/badge/Project%20Page-PrototypeBench-2563eb)](https://pbench-team.github.io/PrototypeBench/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.13404-b31b1b)](https://arxiv.org/abs/2612.13404)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b)](https://pbench-team.github.io/PrototypeBench/assets/PrototypeBench_Paper.pdf)
[![Dataset (Sim)](https://img.shields.io/badge/Dataset%20%28Sim%29-PBench--Sim-f59e0b)](https://huggingface.co/datasets/PBench/PBench-Sim)
[![Dataset (Real)](https://img.shields.io/badge/Dataset%20%28Real%29-PBench--Real-f59e0b)](https://huggingface.co/datasets/PBench/PBench-Real)

**PrototypeBench (PBench)** is a real-world-first robot evaluation benchmark built around reproducible 3D-printed scenes. **PBench-VLA-Sim** is its official MuJoCo 3.5.0 digital twin on the SO-101 arm, bringing the real-world assets, 3-camera rig, and PBench v1 protocol into simulation for reproducible **LeRobot v2.1** dataset generation (1,326 episodes across 4 task families at 30 Hz), isolated **9×3** closed-loop VLA policy evaluation, and sim-vs-real comparison.

<p align="center">
  <img src="docs/assets/sim_real.png" alt="Real SO-101 vs. MuJoCo 3.5.0 3-camera correspondence on the Toaster scene" width="96%">
  <br>
  <em>Real SO-101 vs. MuJoCo 3.5.0 digital twin across the 3-camera rig (<code>wrist</code>, <code>left_rear</code>, <code>right_rear</code>) on the Toaster scene.</em>
</p>

## Features

- **Simulation Assets & Scenes**: Vendored SO101 MJCF model (`so101-contact-v8-series-compliance`) and 4 task environments (`desk01`, `tic_tac_toe`, `microwave`, `toaster`) sharing a 3-camera rig (`wrist`, `left_rear`, `right_rear`, 480×640).
- **Reproducible 30 Hz Dataset Generation**:
  - `desk01` (422 episodes) and `tic_tac_toe` (150 episodes) via scripted motion experts.
  - `microwave` (324 episodes) and `toaster` (430 episodes) via deterministic MuJoCo replay of bundled frozen real-to-sim joint-target drives (`tasks/<task>/data/real2sim_drives/`).
- **Complete PBench v1 Protocol**: 9 tasks × 3 rounds (27 explicit-layout trials), multi-prompt chaining, per-milestone scoring, collision-checked auto-home, and multi-seed summary aggregation.
- **Process-Isolated Policy Integration**: Runner and policy workers communicate over Unix sockets (`so101-sim-policy-v1` joint radians / `so101-sim-policy-v2` base-frame EEF), keeping MuJoCo isolated from model dependencies. Includes a ready-to-run `dummy` reference provider plus 5 reference adapters (`openpi`, `starvla`, `xiaomi`, `lingbot_vla`, `lingbot_vla_v2`).

<p align="center">
  <img src="docs/assets/sim_tasks.png" alt="Four simulated MuJoCo 3.5.0 task environments: Tic-Tac-Toe, Desk, Toaster, and Microwave (left_rear view)" width="82%">
  <br>
  <em>The four simulated MuJoCo 3.5.0 task environments (<code>Tic-Tac-Toe</code>, <code>Desk</code>, <code>Toaster</code>, <code>Microwave</code>; <code>left_rear</code> camera view).</em>
</p>

## Architecture

PBench-VLA-Sim decouples the **MuJoCo Runner** from the **Policy Worker** across a Unix domain socket, keeping simulation completely isolated from model dependencies (PyTorch, JAX, etc.). Policies connect via either the `v1` (6-DoF joint radians) or `v2` (7-DoF base-frame EEF) contract; see [Custom Provider Integration](docs/04-custom-provider.md).

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Process-isolated architecture: MuJoCo Runner communicating with Policy Worker over Unix Socket (v1/v2)" width="100%">
</p>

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

## Citation

If you find PrototypeBench or PBench-VLA-Sim useful in your research, please cite:

```bibtex
@article{xia2026prototypebench,
  title   = {PrototypeBench: Real-World Robot Evaluation with Reproducible Scenes,
             Automated Scene Switching, and Process Understanding},
  author  = {Xia, Guoyang and Peng, Kun and Liao, Zeyu and L{\"u}, Chenbo and Yu, Haofu
             and Zhang, Shuwen and Li, Yueyan and Wang, Haibo and Li, Dapeng and Ke, Zundi
             and Cui, Mengke and Li, Guanlin and Ji, Hongjin and Sun, Luoyang and Li, Fengfa
             and Ren, Lei and Wang, Xiaojie and Yuan, Caixia and Feng, Fangxiang},
  journal = {arXiv preprint arXiv:2612.13404},
  year    = {2026}
}
```

## License

- Code and evaluation runner: [Apache-2.0 License](LICENSE).
- `tasks/assets/robotstudio_so101/`: Derived from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`robotstudio_so101`), licensed under [Apache-2.0](tasks/assets/robotstudio_so101/LICENSE); see [PROVENANCE.md](tasks/assets/robotstudio_so101/PROVENANCE.md).
- Custom CAD scene assets under `tasks/assets/{desk,microwave,tic_tac_toe,toaster}/`: Released under the [Apache-2.0 License](LICENSE); see each asset's `README.md` and `manifest.json` for provenance and geometry details.
