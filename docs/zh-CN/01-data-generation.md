# 01 · 数据生成与数据合同

[English](../01-data-generation.md) | [中文](01-data-generation.md)

四个仿真任务族统一输出 **30 Hz**、弧度制、**LeRobot v2.1 + GR00T `modality.json`** 格式数据集。

## 任务来源总览

| 任务（`--task`） | 生成方式 | Episode 数 | 指令数 | 任务说明 |
| --- | --- | ---: | ---: | --- |
| `desk01` | 脚本专家在线采集 | 422 | 9 | [`tasks/desk01_v2/README.zh-CN.md`](../../tasks/desk01_v2/README.zh-CN.md) |
| `tic_tac_toe` | 脚本专家在线采集 | 150 | 18 | [`tasks/tic_tac_toe/README.zh-CN.md`](../../tasks/tic_tac_toe/README.zh-CN.md) |
| `microwave` | 内置冻结 real2sim 驱动回放 | 324 | 11 | [`tasks/microwave/README.zh-CN.md`](../../tasks/microwave/README.zh-CN.md) |
| `toaster_v2` | 内置冻结 real2sim 驱动回放 | 430 | 10 | [`tasks/toaster_v2/README.zh-CN.md`](../../tasks/toaster_v2/README.zh-CN.md) |
| **合计** | | **1,326** | **48** | |

> **关于 real2sim 任务**：`microwave` 与 `toaster_v2` 的原始数据来自真机遥操轨迹迁移，真机到仿真的完整清洗/修复管线不随本开源仓分发；仓库内置了最终定版的 30 Hz 关节目标驱动包（`tasks/microwave/data/real2sim_drives/` 与 `tasks/toaster_v2/data/real2sim_drives/`），导出时会在 MuJoCo 中逐位核对仿真轨迹一致性（`lib_qpos`）、复核 `success.py` 成功判据并重新渲染三视角视频。

## 统一数据生成命令

在支持 EGL 的 NVIDIA GPU Linux 机器上执行：

```bash
MUJOCO_GL=egl uv run --no-sync python -m tasks.collection collect \
  --output-dir ./datasets/so101_sim \
  --workers 8 \
  --egl-device 0
```

常用参数：

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `--output-dir PATH` | 最终输出根目录（其下生成各 `<task>/` 数据集目录） | 必填 |
| `--task NAME` | 选择生成任务，可重复传入（`desk01` / `tic_tac_toe` / `microwave` / `toaster_v2`） | 全部四个 |
| `--workers N` | 单任务并发 worker 数（`desk01` 上限 9，`tic_tac_toe` 上限 4） | `8` |
| `--egl-device ID` | 指定 EGL 渲染 GPU 编号 | 不指定 |
| `--work-dir PATH` | 临时分片工作目录 | `<output-dir>/.work` |
| `--no-preview` | 跳过三画面拼接预览视频（适用于 `desk01`、`microwave`、`toaster_v2`） | 关闭 |
| `--keep-work` | 合并成功后保留临时分片目录 | 关闭 |
| `--dry-run` | 只打印解析后的采集计划，不写盘 | 关闭 |

### 输出目录与 `.work` 生命周期

- 临时分片统一写到 `<work-dir>/<task>/`（默认为 `<output-dir>/.work/<task>/`）。
- 仅在全部分片和完整性校验通过后才发布到 `<output-dir>/<task>/`，并在 `<output-dir>/collection_summary.json` 写入 `automatic_checks_passed: true`。
- 成功后默认自动删除临时分片目录（除非指定 `--keep-work`）；任意分片失败时不发布该任务数据集，并保留 `.work/<task>/` 供排查。

## 单任务调试与抽样命令

```bash
# 仅采 DESK01 单个子任务（输出到 <output-dir>/<scene>/task<index>_lerobot_v21）
MUJOCO_GL=egl uv run --no-sync python -m tasks.desk01_v2 collect \
  --output-dir ./tmp/desk01_debug --scene D4 --task 0

# 仅采 Tic-Tac-Toe 前 15 条
MUJOCO_GL=egl uv run --no-sync python -m tasks.tic_tac_toe collect \
  --limit 15 --output-dir ./tmp/tic_sample15

# 抽样导出单个 microwave / toaster_v2 冻结驱动
uv run --no-sync python -m tasks.microwave.real2sim \
  --output-dir ./tmp/microwave_smoke --clips ep000 --workers 1 --egl-device 0 --no-preview

uv run --no-sync python -m tasks.toaster_v2.real2sim \
  --output-dir ./tmp/toaster_smoke --clips ep000000 --workers 1 --egl-device 0 --no-preview
```

## 数据集格式合同（`sim_so101`，30 Hz）

每个数据集均为标准 LeRobot v2.1（`data/chunk-000/`、`videos/chunk-000/`、`meta/`）并附带 `meta/modality.json`：

- **三路相机**（`480×640`，H.264）：`observation.images.wrist`、`observation.images.left_rear`、`observation.images.right_rear`。
- **帧对齐方式**：`pre_step_observation_with_pending_control`（记录施加本拍动作前的状态观测与本拍待执行的动作）。
- **关节键**（6 维，弧度）：`observation.pos_state`、`pos_action`，顺序为 `shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll`、`gripper`。
- **末端位姿键**（7 维，机器人基座系）：`observation.eef_state`、`eef_action`，依次为 `x, y, z`（米）、episode 内解卷绕的 `roll, pitch, yaw`（弧度）、`gripper`（弧度）。
- **审计元数据**：`meta/trials.jsonl`、`meta/expert_traces/`、`meta/collection_manifest.json`、`meta/video_checksums.jsonl`。

## 开环动作回放验收

可用于复核数据集中的 `pos_action` 或 `observation.pos_state` 在仿真中的实际开环成功率：

```bash
PYTHONPATH=. uv run --no-sync python tools/replay_dataset_actions.py desk01 \
  --dataset-root ./datasets/so101_sim/desk01 \
  --output-dir ./tmp/desk01_replay \
  --workers 4
```

位置参数支持：`desk01`、`tic_tac_toe`、`microwave`、`toaster_v2`；验证子集数据集（如通过 `--clips`、`--scene`/`--task` 或采集时的 `--limit` 生成）时请附加 `--allow-partial`。
