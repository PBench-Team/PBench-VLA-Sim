# 任务命令手册

本文只说明当前任务如何验证、采集和发布数据。任务语义、随机范围和成功判据仍以各任务的
`README.md` 为准；闭环模型评测见 [`../docs/03-sim-evaluation.md`](../docs/03-sim-evaluation.md)。

## 统一环境

仿真验证和脚本专家采集都在 87 服务器执行。以下命令假定项目与产物目录保持当前部署位置：

```bash
PROJECT_ROOT=/work/pengkun/so101-vla-migration/so101-vla-project
ARTIFACTS_ROOT=/work/pengkun/so101-vla-migration/artifacts
ARCHIVE_ROOT=/archive/public/pengkun/VLA/datasets_so101/sim
RUN_ID="$(date +%Y%m%d%H%M)"

cd "$PROJECT_ROOT"
uv sync
```

服务器无显示器，所有 MuJoCo 命令都要设置 `MUJOCO_GL=egl`。正式运行前先用 `nvidia-smi`
确认资源；需要固定渲染 GPU 时增加 `MUJOCO_EGL_DEVICE_ID=<index>`。

所有临时证据写到：

```text
artifacts/tasks/<task>/<RUN_ID>_<description>/
```

四任务联合采集的最终数据集写到同一个运行目录：

```text
artifacts/datasets/sim/<RUN_ID>_<description>/
  desk01/
  microwave/
  tic_tac_toe/
  toaster/
```

自动门禁通过后再用 `rsync` 发布到 `$ARCHIVE_ROOT`。输出目录通常必须不存在；不要对正式数据
使用 `--overwrite`。

## 入口速查

正式采集只有一个入口：`python -m tasks.collection collect`。四个任务族顺序执行，每个任务内部
按自己的稳定并行策略运行；`--max-workers` 是统一上限，Microwave 仍固定需要 7 worker。

| 输出目录 | 内部采集方式 | 最终形态 |
| --- | --- | --- |
| `desk01/` | 最多 9 个 task worker | 9 个 task shard 合并成 1 个 422 episode 数据集 |
| `microwave/` | 固定 7 worker | 11 个 task shard 合并成 1 个 324 episode 数据集 |
| `tic_tac_toe/` | 4 shard，最多 4 worker | 合并成 1 个 150 episode 数据集 |
| `toaster/` | 最多 24 个 case worker | 合并成 1 个正式数据集 |

Microwave 仍需先运行 `validate-v2`，然后把已完成的验证目录传给统一入口：

```bash
COLLECTION_ROOT="$ARTIFACTS_ROOT/datasets/sim/${RUN_ID}_production"
COLLECTION_WORK="$ARTIFACTS_ROOT/tasks/collection/${RUN_ID}_production"
MW_EVIDENCE="$ARTIFACTS_ROOT/tasks/microwave/${RUN_ID}_diversity_s3_v2"

env MUJOCO_GL=egl uv run --locked python -m tasks.microwave validate-v2 \
  --output-dir "$MW_EVIDENCE" \
  --max-workers 7

env MUJOCO_GL=egl uv run --locked python -m tasks.collection collect \
  --output-root "$COLLECTION_ROOT" \
  --work-root "$COLLECTION_WORK" \
  --microwave-evidence-root "$MW_EVIDENCE" \
  --max-workers 10 \
  --expert-hz 50 \
  --dataset-fps 25
```

用 `--task desk01`、`--task microwave`、`--task tic_tac_toe` 或 `--task toaster` 可只采一个
任务；参数可重复。`--dry-run` 只打印四个最终路径、工作目录和节拍，不创建文件。频率对比时
保持输出根目录和工作目录独立，例如分别运行 25/25、25/50、50/25、50/50 四组。

## DESK01 v2

全量生产计划包含 D1-D5、9 个 task、422 条成功 episode（逐 task 对齐真机）。统一入口先把
9 个 task 写入工作目录，再生成全局 `tasks.jsonl`、重映射 parquet `task_index` 并合并成单个
LeRobot v2.1 数据集。普通失败 attempt 不推进配额。

```bash
DESK_ROOT="$ARTIFACTS_ROOT/datasets/sim/${RUN_ID}_desk_only"
DESK_WORK="$ARTIFACTS_ROOT/tasks/collection/${RUN_ID}_desk_only"

env MUJOCO_GL=egl uv run --locked python -m tasks.collection collect \
  --output-root "$DESK_ROOT" \
  --work-root "$DESK_WORK" \
  --task desk01 \
  --max-workers 3

jq '{complete, requested_tasks, requested_episodes, completed_tasks, successful_episodes, failures}' \
  "$DESK_ROOT/desk01/meta/collection_summary.json"
```

完成条件是 `complete=true`、`completed_tasks=9`、`successful_episodes=422`。独立采集一个 task
属于专家调试，不是正式生产入口；需要时可继续使用任务本地命令。

```bash
env MUJOCO_GL=egl uv run --locked python -m tasks.desk01_v2 collect \
  --output-root "$DESK_WORK/single_task" \
  --scene D4 --task 0
```

单 task 模式允许根目录已存在，但目标 `D4/task0_lerobot_v21` 必须不存在。不要同时给
`--workers`；该目录不能作为最终 DESK01 训练数据发布。完整规则见
[`desk01_v2/README.md`](desk01_v2/README.md)。

## Tic-Tac-Toe

正式计划为 150 条。统一入口内部创建四个独立 LeRobot shard，并行等待全部 shard 通过后再
合并；最终 merge 会重新编号 episode、合并 metadata，并解码校验全部视频。

策略或场景变更后先运行 S2：

```bash
TIC_S2="$ARTIFACTS_ROOT/tasks/tic_tac_toe/${RUN_ID}_scene_validation"

env MUJOCO_GL=egl uv run --locked python -m tasks.tic_tac_toe s2 \
  --split-manifest tasks/tic_tac_toe/data/v1_split_seed42.json \
  --workers 4 \
  --output-dir "$TIC_S2"

jq '{automatic_checks_passed, counts, failed_checks}' \
  "$TIC_S2/validation_report.json"
```

采集完成后检查统一输出和工作目录：

```bash
TIC_SHARDS="$COLLECTION_WORK/tic_tac_toe/shards"
TIC_DATA="$COLLECTION_ROOT/tic_tac_toe"

jq '{automatic_checks_passed, num_shards, workers, expected_episodes, failures, merge}' \
  "$TIC_SHARDS/parallel_collection_report.json"

jq '{automatic_checks_passed, scheduled_instances, saved_episodes, hard_failures, stop_reason}' \
  "$TIC_DATA/meta/collection_manifest.json"
```

任一 shard 失败时不会执行 merge，失败证据保留在 `TIC_SHARDS`；只有编排报告和合并数据集的
`automatic_checks_passed=true` 才能发布。任务本地的 `collect`、`collect-all` 和 `merge` 仅保留给
单 shard 调试与失败恢复，不是正式生产入口。单 shard 内会依次尝试规划出的抓取候选；数据
完整性错误或所有候选均失败才会使该 shard 失败。详细参数见
[`tic_tac_toe/README.md`](tic_tac_toe/README.md)。

## Microwave

Microwave 的 `validate-v2` 固定运行 1131 个策略案例；统一采集入口固定使用 7 worker，并自动
完成 11 项写盘 preflight、11 个 task shard、确定性合并和最终 324 条全量验证，不需要额外
转换命令。

先单独运行验证：

```bash
MW_EVIDENCE="$ARTIFACTS_ROOT/tasks/microwave/${RUN_ID}_diversity_s3_v2"
env MUJOCO_GL=egl uv run --locked python -m tasks.microwave validate-v2 \
  --output-dir "$MW_EVIDENCE" \
  --max-workers 7
```

验证会完整保留所有案例；只要存在失败，命令最后就返回退出码 1。此时不是采集失败，也不是
转换失败。不要写成 `validate-v2 && collect`，而应先检查报告：

```bash
jq '{automatic_checks_passed, label_checks_passed, safety_checks_passed,
     execution_checks_passed, counts, failure_categories}' \
  "$MW_EVIDENCE/validation_report.json"
```

报告全部通过后使用文首统一入口。若完整策略报告存在已审查、已接受的失败，只有在负责人
明确授权后才给统一命令增加：

```bash
--allow-failed-microwave-validation
```

这个参数只放行策略矩阵前置门禁，不放宽正式 episode 门禁。正式采集仍会丢弃语义、安全、
动作规范或旋钮端点失败的 attempt，并在同一计划槽位补采；渲染、parquet、trace、视频或 metadata
写盘失败才停止。完成后检查：

```bash
jq '{automatic_checks_passed, requested_episodes, successful_episodes,
     attempts, outcome_counts, hard_failures}' \
  "$COLLECTION_ROOT/microwave/meta/collection_manifest.json"
```

完成条件是 `automatic_checks_passed=true`、`successful_episodes=324`、`hard_failures=[]`。详细门禁
见 [`microwave/README.md`](microwave/README.md) 和
[`microwave/S3_STATUS.md`](microwave/S3_STATUS.md)。

## Toaster v2

活动入口。跳过 S2，直接做仿真对齐真机。任务 ID 等于 `toaster_v21` 的 `task_index`；
五个布局的面包机和容器固定。十格基线已于 2026-08-29 通过
（`artifacts/tasks/toaster_v2/202608292102_baseline_align_traj_fix8/`，
`automatic_checks_passed=true`）。覆盖格 × 3 条轨迹当前 **65/82**
（`artifacts/tasks/toaster_v2/202608292247_slot_z_splitcap/`）。
430 条配额按语义成功采集，3.7 只检测。当前结论见 [`toaster_v2/STATUS.md`](toaster_v2/STATUS.md)。

```bash
TOASTER_ALIGN="$ARTIFACTS_ROOT/tasks/toaster_v2/${RUN_ID}_covered_align"

env MUJOCO_GL=egl uv run --locked python -m tasks.toaster_v2 catalog
env MUJOCO_GL=egl uv run --locked python -m tasks.toaster_v2 baseline
env MUJOCO_GL=egl uv run --locked python -m tasks.toaster_v2 covered
env MUJOCO_GL=egl uv run --locked python -m tasks.toaster_v2 fit

env MUJOCO_GL=egl uv run --locked python -m tasks.toaster_v2 align \
  --scope covered --trajectories 3 \
  --max-workers 8 \
  --output-dir "$TOASTER_ALIGN"

env MUJOCO_GL=egl uv run --locked python -m tasks.toaster_v2 probe \
  --layout 1 --task task3 \
  --output "$TOASTER_ALIGN/layout1_task3.mp4"

env MUJOCO_GL=egl uv run --locked python -m tasks.toaster_v2 screen \
  --summary "$ARTIFACTS_ROOT/tasks/toaster_v2/202608311413_late_z_align/summary.json" \
  --output-dir "$ARTIFACTS_ROOT/tasks/toaster_v2/${RUN_ID}_clean_screen"
env MUJOCO_GL=egl uv run --locked python -m tasks.toaster_v2 segments \
  --summary "$ARTIFACTS_ROOT/tasks/toaster_v2/202608311413_late_z_align/summary.json" \
  --variant-dir "$ARTIFACTS_ROOT/tasks/toaster_v2/202608310020_full_export" \
  --output-dir "$ARTIFACTS_ROOT/tasks/toaster_v2/${RUN_ID}_segments"
env MUJOCO_GL=egl uv run --locked python -m tasks.toaster_v2 stitch \
  --segments "$ARTIFACTS_ROOT/tasks/toaster_v2/${RUN_ID}_segments/segments.jsonl" \
  --variant-dir "$ARTIFACTS_ROOT/tasks/toaster_v2/202608310020_full_export" \
  --per-cell 32 \
  --max-workers 8 \
  --output-dir "$ARTIFACTS_ROOT/tasks/toaster_v2/${RUN_ID}_stitch"
```

冻结候选库位于 `tasks/toaster_v2/data/candidates/`，母轨迹位于
`tasks/assets/toaster/real_clips/full_export/`；上面的 `screen` / `segments` / `stitch`
只在需要重建候选库时才跑，重建后用 `tools/toaster_freeze_candidates.py` 重新冻结。

`fit` 只给出毫米级布局建议，不改 `layout.py`。五组布局坐标保持冻结。
详见 [`toaster_v2/README.md`](toaster_v2/README.md) 与 [`toaster_v2/STATUS.md`](toaster_v2/STATUS.md)。

## 发布到归档目录

只有任务对应的最终检查通过后才发布。中间 shard、失败证据和日志继续留在 `artifacts/tasks/`，
不复制到数据集归档。

```bash
# 发布四个最终数据集；目标根目录最终也是四个同名文件夹
mkdir -p "$ARCHIVE_ROOT"
rsync -avh --progress --partial \
  "$COLLECTION_ROOT/desk01" \
  "$COLLECTION_ROOT/microwave" \
  "$COLLECTION_ROOT/tic_tac_toe" \
  "$COLLECTION_ROOT/toaster" \
  "$ARCHIVE_ROOT/"
```

发布后逐个核对四个目录中的 `meta/info.json`、`meta/modality.json`、
`meta/collection_manifest.json`，以及 parquet、三路视频和 episode 数量。DESK01 必须是一个
包含 9 条 task metadata、422 个 episode 的合并数据集。数据集不通过 Mutagen，也不进入 Git。

## 退出码与失败处理

- 命令返回非零时先查看其 JSON 报告和 `meta/trials.jsonl`；已有证据不会因为退出码非零而删除。
- S2/策略验证是固定验证集，失败会让命令最终返回非零，但不会动态补采验证案例。
- 正式采集中的普通策略失败应丢弃并重试；只有任务明确声明的硬错误才停止。
- Microwave 的策略验证与正式采集是两个独立命令；验证失败是否允许进入采集必须显式决定。
- Tic-Tac-Toe 的 shard 不是最终数据集；四个 shard 通过并完成 `merge` 后才能发布。
- Toaster 正式采集只走统一入口；不要把 S2 视频目录当成训练数据集。
