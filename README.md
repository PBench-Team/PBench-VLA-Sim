# SO101 VLA 项目仓

本仓库统一管理 SO101 多任务仿真项目的任务定义、随机布局、成功判据、专家采集、固定 benchmark
和多 Provider 闭环评测。通用仿真框架由 `so101-nexus-mujoco` 维护；模型框架与训练配方由
`starVLA`、OpenPI 等模型仓维护。评测 Runner 与模型 Worker 虽然同仓编排，仍使用独立 Python 环境运行。
工作区跨仓协作与版本升级规则见 `docs/00-repository-maintenance.md`。

## 目录

```text
tasks/                    # 权威任务工作区；每个任务维护唯一环境、布局与成功判据
src/so101_sim_robot/
├── evaluation/           # plan、选择、benchmark/sweep 编排、摘要与持久化
├── simulation/           # 控制、观测与三相机单文件拼接视频原语
├── tasks/                # 显式注册的 DESK01 v2 / Tic-Tac-Toe 评测插件
├── protocol/             # so101-sim-policy-v1 合同
├── providers/            # Provider API、registry 与模型专属 Worker
└── runtime/              # Broker、IPC、framing、supervisor 与 Worker 基建
real_world/               # 真机数据说明与评测代码；数据集不进 Git
tests/sim_robot/          # 与上述生产包镜像组织的评测框架测试
configs/                  # 服务器部署配置示例
docs/                     # 项目说明
```

`src/so101_sim_robot/tasks/<task>` 只实现评测插件与任务专属计划/指标，根目录
`tasks/<task>` 始终是任务环境、初始化和成功判据的唯一权威实现。评测编排不导入具体任务，模型库
依赖只允许出现在 `providers/<provider>/worker.py`。

默认评测输出按 `<provider>/<model_config>/<model_run>/<timestamp_checkpoint>/` 分层，同时保留模型
配置、训练运行和 checkpoint step。所有任务统一将 `wrist | left_rear | right_rear` 横向拼接为一个
MP4。

## 外部依赖

首次运行前设置明确的 checkout 与产物路径：

```bash
export SO101_PROJECT_ROOT=/path/to/so101-vla-project
export SO101_NEXUS_ROOT=/path/to/so101-nexus-mujoco
export STARVLA_ROOT=/path/to/starVLA
export DATA_ROOT_DIR=/path/to/artifacts/datasets
export RUN_ROOT_DIR=/path/to/artifacts/checkpoints
```

仿真任务使用 `so101-nexus-mujoco` 的 Python ≥3.12 uv 环境：

```bash
cd "$SO101_NEXUS_ROOT"
uv sync --package so101-nexus-mujoco

cd "$SO101_PROJECT_ROOT"
"$SO101_NEXUS_ROOT/.venv/bin/python" -m tasks.desk01_v2 probe \
  --scene D1 --task 0 --layout-id blue_left_red_right \
  --seed 200000 --attempts 1 --plan-only
```

同一 Nexus 环境安装闭环 Runner 后，可用 `so101-sim-robot run` 自动评测 checkpoint 的训练数据集，
或用 `so101-sim-robot benchmark` 运行固定计划：

```bash
/home/pengkun/.local/bin/uv pip install \
  --python "$SO101_NEXUS_ROOT/.venv/bin/python" --no-deps --editable .
```

协议、部署配置与运行示例见 [`docs/03-sim-evaluation.md`](docs/03-sim-evaluation.md)。
Mac 本机使用 SO101 leader 采集仿真 LeRobot v2.1 数据见
[`docs/04-mac-sim-teleop.md`](docs/04-mac-sim-teleop.md)。

训练使用 `starVLA` 的 Python 3.10 conda 环境；配方保存在 StarVLA 的 `examples/`：

```bash
cd "$STARVLA_ROOT"
export DESK01_V2_RECIPE=replace_with_recipe_directory
export DESK01_V2_LAUNCHER=replace_with_launcher_name
CUDA_VISIBLE_DEVICES=0,1 \
  "examples/$DESK01_V2_RECIPE/train_files/$DESK01_V2_LAUNCHER"
```

训练脚本要求显式提供 `STARVLA_ROOT`、`DATA_ROOT_DIR` 和 `RUN_ROOT_DIR`，不依赖三个仓库
必须放在同一父目录。

OpenPI 仿真 Worker 使用 `/work/pengkun/openpi/.venv` 的 Python 3.11，通过允许列表中的
TrainConfig 校验 MuJoCo 弧度制输入输出。OpenPI checkpoint 必须指定到精确数字 step 目录，不能
传入 config 或 run 目录让评测自动选择最新权重。

## 生命周期与数据约定

- 新任务遵循 `tasks/README.md` 的 S0–S6 门禁。
- 各任务族的边界与实施顺序见
  [`tasks/ROADMAP.md`](tasks/ROADMAP.md)。
- S2 多视角视频人工验收完成后才能进入专家采集。
- 数据集使用 LeRobot v2.1；关节与 EEF 旋转使用弧度，EEF 位置使用米。
- attempt 全部记录到 `trials.jsonl`；闭环结果必须保存 `results.jsonl` 和 `summary.json`。
- 数据集、权重、MP4、日志和虚拟环境不进入 Git。

## 版本对应

`migration-manifest.yaml` 记录本次迁移来源；`stack.lock.yaml` 锁定经过联调的 Nexus、StarVLA、
仿真协议和 benchmark 文件 SHA-256。项目版本由当前项目仓 HEAD 表示；每次正式训练和评测都保存
Provider 握手、锁定版本和实际运行配置。
