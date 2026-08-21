# 分仓后的环境配置

项目使用多个独立 Python 环境：`so101-nexus-mujoco` 的 uv 环境负责仿真、采集和闭环 Runner；
`starVLA` 的 conda 环境负责训练和 StarVLA Worker。代码仓合并不改变这条进程与依赖边界。

## 路径变量

```bash
export SO101_WORKSPACE_ROOT=/path/to/so101-vla-workspace
export SO101_PROJECT_ROOT="$SO101_WORKSPACE_ROOT/so101-vla-project"
export SO101_NEXUS_ROOT="$SO101_WORKSPACE_ROOT/so101-nexus-mujoco"
export STARVLA_ROOT="$SO101_WORKSPACE_ROOT/starVLA"
export DATA_ROOT_DIR="$SO101_WORKSPACE_ROOT/artifacts/datasets"
export RUN_ROOT_DIR="$SO101_WORKSPACE_ROOT/artifacts/checkpoints"
```

服务器可按实际目录设置，例如：

```bash
export SO101_PROJECT_ROOT=/work/pengkun/so101-vla-migration/so101-vla-project
export SO101_NEXUS_ROOT=/work/pengkun/so101-vla-migration/so101-nexus-mujoco
export STARVLA_ROOT=/work/pengkun/starVLA
export DATA_ROOT_DIR=/work/pengkun/so101-vla-migration/artifacts/datasets
export RUN_ROOT_DIR=/work/pengkun/so101-vla-migration/artifacts/checkpoints
```

## 仿真环境

```bash
cd "$SO101_NEXUS_ROOT"
uv sync --package so101-nexus-mujoco

uv pip install \
  --python "$SO101_NEXUS_ROOT/.venv/bin/python" \
  -r "$SO101_PROJECT_ROOT/requirements-eval.txt"

uv pip install \
  --python "$SO101_NEXUS_ROOT/.venv/bin/python" \
  --no-deps --editable "$SO101_PROJECT_ROOT"
```

从项目仓执行任务时，用 `--project` 指向 Nexus 环境：

```bash
cd "$SO101_PROJECT_ROOT"
MUJOCO_GL=egl uv run \
  --project "$SO101_NEXUS_ROOT" \
  --package so101-nexus-mujoco \
  python -m tasks.desk01_v2 probe \
  --scene D1 --task 0 --layout-id blue_left_red_right \
  --seed 200000 --attempts 1 --plan-only
```

## 训练环境

StarVLA 继续使用 Python 3.10 conda 环境。首次配置时在模型框架仓执行其安装步骤：

```bash
cd "$STARVLA_ROOT"
conda activate starVLA
pip install -e .
```

基座模型和 checkpoint 不进入任何 Git 仓库。默认可继续放在 StarVLA 的本机
`playground/` 下，也可以通过 `BASE_VLM` 与 `RUN_ROOT_DIR` 指向统一产物目录。

```bash
cd "$STARVLA_ROOT"
export BASE_VLM=/path/to/artifacts/pretrained/Qwen3.5-0.8B
export DESK01_V2_RECIPE=replace_with_recipe_directory
export DESK01_V2_LAUNCHER=replace_with_launcher_name
CUDA_VISIBLE_DEVICES=0,1 \
  "examples/$DESK01_V2_RECIPE/train_files/$DESK01_V2_LAUNCHER"
```

训练脚本会进入 `STARVLA_ROOT` 后调用框架入口；配置、DeepSpeed 文件和实验说明也保留在
StarVLA 的对应 `examples/` 目录。

## 闭环评测

默认入口由 Nexus 环境中的 `so101-sim-robot` Runner 启动模型 Worker。StarVLA Worker 使用
StarVLA conda Python，通过私有 Unix socket 与 Runner 通信；无需单独启动端口或 Gateway。
部署配置与完整命令见 [`03-sim-evaluation.md`](03-sim-evaluation.md)。

`requirements-eval.txt` 只维护当前多 Provider 仿真评测需要的公共依赖。
