# 环境配置

项目使用多个独立 Python 环境：本项目的 uv 环境负责 MuJoCo 仿真、采集和闭环 Runner；
`starVLA` 的模型专属环境负责训练和 StarVLA Worker。两者通过 Provider IPC 通信。

## 路径变量

```bash
export SO101_WORKSPACE_ROOT=/path/to/so101-vla-workspace
export SO101_PROJECT_ROOT="$SO101_WORKSPACE_ROOT/so101-vla-project"
export STARVLA_ROOT="$SO101_WORKSPACE_ROOT/starVLA"
export DATA_ROOT_DIR="$SO101_WORKSPACE_ROOT/artifacts/datasets"
export RUN_ROOT_DIR="$SO101_WORKSPACE_ROOT/artifacts/checkpoints"
```

服务器可按实际目录设置，例如：

```bash
export SO101_PROJECT_ROOT=/work/pengkun/so101-vla-migration/so101-vla-project
export STARVLA_ROOT=/work/pengkun/so101-vla-migration/starVLA
export DATA_ROOT_DIR=/work/pengkun/so101-vla-migration/artifacts/datasets
export RUN_ROOT_DIR=/work/pengkun/so101-vla-migration/artifacts/checkpoints
```

## 仿真环境

```bash
cd "$SO101_PROJECT_ROOT"
uv sync
```

常用环境合同：

```bash
uv sync                         # 仿真、评测、采集
uv sync --extra dev             # 测试与静态检查
```

所有入口都从项目目录使用 `uv run`：

```bash
cd "$SO101_PROJECT_ROOT"
MUJOCO_GL=egl uv run python -m tasks.desk01_v2 collect --help
```

## 训练环境

StarVLA 仿真副本使用 Python 3.10 的本地 `.venv`，依赖只读复用原模型 Conda 环境。
该副本仅保留本仿真四任务的三相机关节训练，入口与恢复来源见 StarVLA 根目录说明。
不要在共享 Conda 环境重新执行 editable 安装，以免切换其他任务的源码入口。

```bash
cd "$STARVLA_ROOT"
.venv/bin/python examples/so101_sim_qwenpi_v3/tools/preflight.py
.venv/bin/python examples/so101_sim_qwenpi_v3/tools/preflight.py --smoke
```

四个定版训练数据集位于工作区 `artifacts/datasets/train/`；训练 launcher 默认使用该根目录，
若已设置全局 `DATA_ROOT_DIR`，须将其改为该目录。具体训练命令与单任务选择见
`examples/so101_sim_qwenpi_v3/README.md`，资源与后台运行约束见 `examples/TRAINING_RULES.md`。
基座权重通过本机链接读取，checkpoint 写入 `artifacts/checkpoints/starvla/`，不进入 Git 或同步。

## 闭环评测

默认入口由本项目环境中的 `so101-sim-robot` Runner 启动模型 Worker。StarVLA Worker 使用
StarVLA 副本的 `.venv/bin/python`，通过私有 Unix socket 与 Runner 通信；无需单独启动端口或 Gateway。
部署配置与完整命令见 [`03-sim-evaluation.md`](03-sim-evaluation.md)。
