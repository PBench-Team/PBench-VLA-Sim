# SO101 VLA 项目仓

本仓库管理 SO101 多任务 VLA 项目的任务定义、专家采集和闭环评测。通用仿真框架由
`so101-nexus-mujoco` 维护；模型框架与训练配方由 `starVLA` 维护。本仓库不再复制它们的源码。
三仓协作与版本升级规则见 `docs/00-repository-maintenance.md`。

## 目录

```text
tasks/                    # v2 任务工作区；每个任务维护唯一 catalog 与环境判据
real_world/               # 真机数据说明与评测代码；数据集不进 Git
tests/                    # 项目级任务与兼容性探针
archive/                  # 只读档案：旧数据管线、旧桌面任务与重构前 desk01_v1
docs/                     # 项目说明
```

## 外部依赖

首次运行前设置明确的 checkout 与产物路径：

```bash
export SO101_PROJECT_ROOT=/path/to/so101-vla-project
export SO101_NEXUS_ROOT=/path/to/so101-nexus-mujoco
export STARVLA_ROOT=/path/to/starVLA
export DATA_ROOT_DIR=/path/to/artifacts/datasets
export RUN_ROOT_DIR=/path/to/artifacts/checkpoints
```

仿真任务使用 `so101-nexus-mujoco` 的 Python 3.12 uv 环境：

```bash
cd "$SO101_NEXUS_ROOT"
uv sync --package so101-nexus-mujoco

cd "$SO101_PROJECT_ROOT"
"$SO101_NEXUS_ROOT/.venv/bin/python" -m tasks.desk01 probe \
  --scene D1 --task 0 --seed 200000 --attempts 1 --plan-only
```

训练使用 `starVLA` 的 Python 3.10 conda 环境；配方保存在 StarVLA 的 `examples/`：

```bash
cd "$STARVLA_ROOT"
CUDA_VISIBLE_DEVICES=0,1 \
  examples/desk01_sim_qwenoft/train_files/run_qwen35_0p8b_joint.sh
```

训练脚本要求显式提供 `STARVLA_ROOT`、`DATA_ROOT_DIR` 和 `RUN_ROOT_DIR`，不依赖三个仓库
必须放在同一父目录。

## 生命周期与数据约定

- 新任务遵循 `tasks/README.md` 的 S0–S6 门禁。
- 三个任务族（桌面、微波炉、灶台）的边界与实施顺序见
  [`tasks/ROADMAP.md`](tasks/ROADMAP.md)。
- S2 多视角视频人工验收完成后才能进入专家采集。
- 数据集使用 LeRobot v2.1；关节和 EEF 全链路使用弧度。
- attempt 全部记录到 `trials.jsonl`；闭环结果必须保存 `results.jsonl` 和 `summary.json`。
- 数据集、权重、MP4、日志和虚拟环境不进入 Git。

## 版本对应

`migration-manifest.yaml` 记录本次迁移来源；`stack.lock.yaml` 锁定经过联调的 Nexus 与
StarVLA commit。项目版本由当前项目仓 HEAD 表示；每次正式训练和评测都保存三仓 SHA。
