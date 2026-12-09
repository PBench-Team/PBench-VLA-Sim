# PBench-VLA-Sim

[English](README.md) | [中文](README.zh-CN.md)

[![Project Page](https://img.shields.io/badge/Project%20Page-PrototypeBench-2563eb)](https://pbench-team.github.io/PrototypeBench/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.13404-b31b1b)](https://arxiv.org/abs/2612.13404)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b)](https://pbench-team.github.io/PrototypeBench/assets/PrototypeBench_Paper.pdf)
[![Dataset (Sim)](https://img.shields.io/badge/Dataset%20%28Sim%29-PBench--Sim-f59e0b)](https://huggingface.co/datasets/PBench/PBench-Sim)
[![Dataset (Real)](https://img.shields.io/badge/Dataset%20%28Real%29-PBench--Real-f59e0b)](https://huggingface.co/datasets/PBench/PBench-Real)

**PrototypeBench（PBench）** 是一个面向真实世界、基于可复现 3D 打印场景的具身操作评测基准。**PBench-VLA-Sim** 是其基于 SO-101 机械臂的官方 MuJoCo 3.5.0 仿真数字孪生仓库，将真机场景资产、三视角相机配置与 PBench v1 评测协议完整引入仿真环境，支持 **4 类任务（共 1,326 条 30 Hz 轨迹）的可复现 LeRobot v2.1 数据生成**、隔离式 **9×3 闭环 VLA 策略评测** 与 **Sim-vs-Real 对比分析**。

<p align="center">
  <img src="docs/assets/sim_real.png" alt="Toaster 场景下 SO-101 真机与 MuJoCo 3.5.0 仿真三视角相机对比" width="96%">
  <br>
  <em>Toaster 场景下 SO-101 真机与 MuJoCo 3.5.0 仿真数字孪生的三视角相机对应关系（<code>wrist</code>、<code>left_rear</code>、<code>right_rear</code>）。</em>
</p>

## 核心功能

- **仿真资产与场景**：内置标定后的 SO101 MJCF 模型（`so101-contact-v8-series-compliance`）与 4 类任务环境（`desk01`、`tic_tac_toe`、`microwave`、`toaster`），统一三视角相机（`wrist`、`left_rear`、`right_rear`，480×640）。
- **可复现的 30 Hz 数据生成**：
  - `desk01`（422 条）与 `tic_tac_toe`（150 条）：通过脚本专家直接规划并采集；
  - `microwave`（324 条）与 `toaster`（430 条）：源自由真机数据迁移的 real-to-sim 轨迹，仓库内置定版后的 30 Hz 冻结关节目标驱动包（`tasks/<task>/data/real2sim_drives/`），可直接逐位物理回放并渲染导出。
- **完整的 PBench v1 评测协议**：9 个任务 × 3 轮（共 27 组显式布局 trial），支持连续子任务 prompt、里程碑分步计分、碰撞感知 auto-home 与多种子汇总。
- **隔离式策略接入架构**：仿真 Runner 与模型 Worker 通过 Unix socket 通信（`so101-sim-policy-v1` 关节弧度 / `so101-sim-policy-v2` 基座系末端位姿），无需混装 MuJoCo 与模型依赖。内置开箱即用的 `dummy` 参考实现及 5 个模型适配器（`openpi`、`starvla`、`xiaomi`、`lingbot_vla`、`lingbot_vla_v2`）。

<p align="center">
  <img src="docs/assets/sim_tasks.png" alt="四个 MuJoCo 3.5.0 仿真任务环境：Tic-Tac-Toe、Desk、Toaster 与 Microwave（left_rear 视角）" width="82%">
  <br>
  <em>四个 MuJoCo 3.5.0 仿真任务环境（<code>Tic-Tac-Toe</code>、<code>Desk</code>、<code>Toaster</code>、<code>Microwave</code>；<code>left_rear</code> 相机视角）。</em>
</p>

## 系统架构

PBench-VLA-Sim 通过 Unix domain socket 将 **MuJoCo Runner** 与 **Policy Worker** 进行进程级解耦，使仿真环境无需混装 PyTorch、JAX 等模型依赖。策略端仅需实现 `v1`（6 维关节弧度）或 `v2`（7 维基座系末端位姿）动作合同即可接入；详见 [自定义 Provider 接入指南](docs/zh-CN/04-custom-provider.md)。

<p align="center">
  <img src="docs/assets/architecture.svg" alt="进程隔离架构：MuJoCo Runner 与 Policy Worker 通过 Unix Socket (v1/v2) 通信" width="100%">
</p>

## 安装

环境要求：Python ≥ 3.12、[`uv`](https://docs.astral.sh/uv/)，以及支持 EGL 无头渲染的 Linux NVIDIA GPU 环境。

```bash
git clone https://github.com/PBench-Team/PBench-VLA-Sim.git
cd PBench-VLA-Sim
uv sync
# 按需安装测试与代码检查依赖：
uv sync --extra dev
```

> 请在克隆的仓库工作区目录内通过 `uv sync`（可编辑安装）运行；评测与采集依赖仓内 `tasks/` 目录，不支持脱离源码树的独立 wheel 安装。

## 快速开始

### 1. 生成仿真数据集

通过统一命令一键生成全部 4 个任务的数据集（LeRobot v2.1 + GR00T `modality.json`）：

```bash
MUJOCO_GL=egl uv run --no-sync python -m tasks.collection collect \
  --output-dir ./datasets/so101_sim \
  --workers 8 \
  --egl-device 0
```

可用 `--task` 选择单个或多个任务（如 `--task desk01 --task microwave`）。输出目录结构、数据合同与单任务命令见 [数据生成指南](docs/zh-CN/01-data-generation.md)。

### 2. 运行 PBench v1 冒烟评测

仓库自带零外部依赖的 `dummy` 保持姿态策略，可直接配合示例配置跑通闭环评测流程：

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

完整 9×3 多种子评测与自定义模型接入见 [PBench 闭环评测](docs/zh-CN/02-pbench-evaluation.md) 与 [自定义 Provider 接入](docs/zh-CN/04-custom-provider.md)。

## 仓库结构

```text
configs/so101-sim-robot/
├── deployment.example.yaml        # 部署配置模板（含 dummy 及 5 个模型 Provider）
└── pbench_layouts.template.json   # PBench v1 冻结的 27 套显式布局
docs/zh-CN/                        # 中文文档（英文主文档在 docs/）
src/so101_sim_robot/
├── evaluation/                    # 评测编排与多种子汇总
├── pbench/                        # 规则、显式布局、计分器与 auto-home
├── protocol/                      # 握手与动作合同校验
├── providers/                     # Provider 注册表、dummy 模板与 5 个模型适配
├── runtime/                       # Unix socket IPC、Broker、Supervisor 与 Worker 主循环
└── simulation/                    # 控制器、观测、物理录制与三相机视频写入
tasks/
├── assets/                        # 机器人与场景 MJCF/STL/凸碰撞资产
├── collection/                    # 四任务统一数据生成入口
├── common/                        # 任务无关控制、相机 rig、数据写盘与 real2sim 导出
├── desk01/                        # D1–D5 桌面夹取分拣任务与脚本专家
├── tic_tac_toe/                   # 井字棋指定格位放置任务与脚本专家
├── microwave/                     # 微波炉长程任务与冻结 real2sim 驱动包
└── toaster/                       # 面包机任务与冻结 real2sim 驱动包
tools/                             # 布局渲染、开环动作回放与物理轨迹单步复现工具
tests/                             # 单元、协议、物理与边界回归测试
```

## 文档导航

| 主题 | 中文 | English |
| --- | --- | --- |
| 数据生成与数据合同 | [01-data-generation.md](docs/zh-CN/01-data-generation.md) | [01-data-generation.md](docs/01-data-generation.md) |
| PBench 闭环评测运行 | [02-pbench-evaluation.md](docs/zh-CN/02-pbench-evaluation.md) | [02-pbench-evaluation.md](docs/02-pbench-evaluation.md) |
| PBench v1 计分规范 | [03-pbench-scoring.md](docs/zh-CN/03-pbench-scoring.md) | [03-pbench-scoring.md](docs/03-pbench-scoring.md) |
| 自定义模型接入指南 | [04-custom-provider.md](docs/zh-CN/04-custom-provider.md) | [04-custom-provider.md](docs/04-custom-provider.md) |
| 任务工作区总览 | [tasks/README.zh-CN.md](tasks/README.zh-CN.md) | [tasks/README.md](tasks/README.md) |

## 引用

如果 PrototypeBench 或 PBench-VLA-Sim 对你的研究有帮助，请引用：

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

## 许可证

- 本仓库源码与评测框架：[Apache-2.0 License](LICENSE)。
- `tasks/assets/robotstudio_so101/`：基于 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) 的 `robotstudio_so101` 标定修改，遵循 [Apache-2.0](tasks/assets/robotstudio_so101/LICENSE)，详见 [PROVENANCE.md](tasks/assets/robotstudio_so101/PROVENANCE.md)。
- 其余自定义场景资产（`tasks/assets/{desk,microwave,tic_tac_toe,toaster}/`）：同样遵循 [Apache-2.0 License](LICENSE)，几何参数与溯源说明见各自目录的 `README.zh-CN.md`（英文 `README.md`）与 `manifest.json`。
