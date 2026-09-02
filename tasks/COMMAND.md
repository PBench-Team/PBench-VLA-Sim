# 任务命令手册

本文只说明当前任务如何验证、采集和发布数据。任务语义、随机范围和成功判据仍以各任务的
`README.md` 为准；闭环模型评测见 [`../docs/03-sim-evaluation.md`](../docs/03-sim-evaluation.md)，
Mac leader 遥操见 [`../docs/04-mac-sim-teleop.md`](../docs/04-mac-sim-teleop.md)。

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

所有最终数据集先写到：

```text
artifacts/datasets/sim/<task>/<RUN_ID>_<description>/
```

自动门禁通过后再用 `rsync` 发布到 `$ARCHIVE_ROOT`。输出目录通常必须不存在；不要对正式数据
使用 `--overwrite`。

## 入口速查

| 任务 | 当前生产入口 | 并行方式 | 最终数据集 |
| --- | --- | --- | --- |
| `desk01_v2` | `collect` | 单命令 `--workers` | 自动写成 9 个 task 数据集 |
| `tic_tac_toe` | `collect` 后 `merge` | 外部并行多个 shard | merge 后生成 1 个数据集 |
| `microwave` | `validate-v2` 后 `collect` | CLI 内部固定 7 worker | 自动 preflight、采集、合并和验证 |
| `toaster` | `s2`（历史） | CLI 内部最多 40 case | 旧实现，保留不改 |
| `toaster_v2` | `collect` | CLI 内部最多 24 个 job | 上一版 192/196（3.7 门禁）。语义成功可采，见 [`toaster_v2/STATUS.md`](toaster_v2/STATUS.md) |
| `toaster_v3` | `search --scope covered` | CLI 内部最多 48 个 job | 不改动作；共享桌面只降不升；联合 (x,y,z) 44/82 |

## DESK01 v2

全量生产计划包含 D1-D5、9 个 task、450 条成功 episode。一次命令会采集全部 task；普通失败
attempt 不推进配额，完整成功后直接写成 LeRobot v2.1。

```bash
DESK_DATA="$ARTIFACTS_ROOT/datasets/sim/desk01_v2/${RUN_ID}_production"

env MUJOCO_GL=egl uv run --locked python -m tasks.desk01_v2 collect \
  --output-root "$DESK_DATA" \
  --workers 3

jq '{complete, requested_tasks, requested_episodes, completed_tasks, successful_episodes, failures}' \
  "$DESK_DATA/collection_summary.json"
```

完成条件是 `complete=true`、`completed_tasks=9`、`successful_episodes=450`。独立采集一个 task
（使用新根目录，或确认目标 task 目录尚不存在）：

```bash
env MUJOCO_GL=egl uv run --locked python -m tasks.desk01_v2 collect \
  --output-root "$DESK_DATA" \
  --scene D4 --task 0
```

单 task 模式允许根目录已存在，但目标 `D4/task0_lerobot_v21` 必须不存在。不要同时给
`--workers`；完整规则见 [`desk01_v2/README.md`](desk01_v2/README.md)。

## Tic-Tac-Toe

正式计划为 150 条。每个 shard 自己写完整 LeRobot 数据集，四个 shard 全部通过后再合并；
最终 merge 会重新编号 episode、合并 metadata，并解码校验全部视频。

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

四 shard 并行采集：

```bash
TIC_SHARDS="$ARTIFACTS_ROOT/tasks/tic_tac_toe/${RUN_ID}_production_shards"
TIC_DATA="$ARTIFACTS_ROOT/datasets/sim/tic_tac_toe/${RUN_ID}_production"
mkdir -p "$TIC_SHARDS"

for SHARD_INDEX in 0 1 2 3; do
  SHARD_NAME="$(printf 'shard_%02d' "$SHARD_INDEX")"
  env MUJOCO_GL=egl uv run --locked python -m tasks.tic_tac_toe collect \
    --num-shards 4 \
    --shard-index "$SHARD_INDEX" \
    --split-manifest tasks/tic_tac_toe/data/v1_split_seed42.json \
    --output-dir "$TIC_SHARDS/$SHARD_NAME" \
    >"$TIC_SHARDS/$SHARD_NAME.log" 2>&1 &
done
wait
```

`wait` 后必须检查四个 manifest，不能只根据进程已经退出就开始 merge：

```bash
test "$(find "$TIC_SHARDS" -path '*/meta/collection_manifest.json' | wc -l)" -eq 4
find "$TIC_SHARDS" -path '*/meta/collection_manifest.json' \
  -exec jq -e '.automatic_checks_passed == true' {} \;

env MUJOCO_GL=egl uv run --locked python -m tasks.tic_tac_toe merge \
  --shard "$TIC_SHARDS/shard_00" \
  --shard "$TIC_SHARDS/shard_01" \
  --shard "$TIC_SHARDS/shard_02" \
  --shard "$TIC_SHARDS/shard_03" \
  --output-dir "$TIC_DATA" \
  --expected-episodes 150

jq '{automatic_checks_passed, scheduled_instances, saved_episodes, hard_failures, stop_reason}' \
  "$TIC_DATA/meta/collection_manifest.json"
```

只有合并数据集的 `automatic_checks_passed=true` 才能发布。单 shard 内会依次尝试规划出的抓取
候选；数据完整性错误或所有候选均失败才会使该 shard 失败。详细参数见
[`tic_tac_toe/README.md`](tic_tac_toe/README.md)。

## Microwave

Microwave 的验证证据和正式数据集必须使用同一个 `RUN_ID`。`validate-v2` 固定运行 1131 个
策略案例；`collect` 固定使用 7 worker，并自动完成 11 项写盘 preflight、11 个 task shard、
确定性合并和最终 324 条全量验证，不需要额外转换命令。

先单独运行验证：

```bash
MW_EVIDENCE="$ARTIFACTS_ROOT/tasks/microwave/${RUN_ID}_diversity_s3_v2"
MW_DATA="$ARTIFACTS_ROOT/datasets/sim/microwave/${RUN_ID}_real_quota_v2"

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

报告全部通过时启动正式采集：

```bash
env MUJOCO_GL=egl uv run --locked python -m tasks.microwave collect \
  --dataset-root "$MW_DATA" \
  --max-workers 7
```

如果完整策略报告存在已审查、已接受的失败，只有在负责人明确授权后才增加：

```bash
env MUJOCO_GL=egl uv run --locked python -m tasks.microwave collect \
  --dataset-root "$MW_DATA" \
  --max-workers 7 \
  --allow-failed-strategy-validation
```

这个参数只放行策略矩阵前置门禁，不放宽正式 episode 门禁。正式采集仍会丢弃语义、安全、
动作规范或旋钮端点失败的 attempt，并在同一计划槽位补采；渲染、parquet、trace、视频或 metadata
写盘失败才停止。完成后检查：

```bash
jq '{automatic_checks_passed, requested_episodes, successful_episodes,
     attempts, outcome_counts, hard_failures}' \
  "$MW_DATA/meta/collection_manifest.json"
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

TOASTER_DATA="$ARTIFACTS_ROOT/datasets/sim/toaster_v2/${RUN_ID}_inventory"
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
env MUJOCO_GL=egl uv run --locked python -m tasks.toaster_v2 collect \
  --screen "$ARTIFACTS_ROOT/tasks/toaster_v2/202609011245_clean_screen/screen.json" \
  --stitch "$ARTIFACTS_ROOT/tasks/toaster_v2/202609011245_task34_stitch/summary.json" \
  --stitch "$ARTIFACTS_ROOT/tasks/toaster_v2/202609011310_stitch/summary.json" \
  --variant-dir "$ARTIFACTS_ROOT/tasks/toaster_v2/202608310020_full_export" \
  --max-workers 8 \
  --output-dir "$TOASTER_DATA"
```

`fit` 只给出毫米级布局建议，不改 `layout.py`。五组布局坐标保持冻结。
详见 [`toaster_v2/README.md`](toaster_v2/README.md) 与 [`toaster_v2/STATUS.md`](toaster_v2/STATUS.md)。

## Toaster v3

独立检测入口，不改 `toaster_v2`，不改数据集动作。五个布局共用一个桌面高度（**只允许降低或保持，不能抬高**），场景 XY 用按钮/滑杆/放置确定，夹取失败只动面包初始位。
覆盖格 82 条：抬高已禁止。联合 (x, y, z) 扫描 **44/82**（共享高度 0 mm）。当前结论见 [`toaster_v3/STATUS.md`](toaster_v3/STATUS.md)。
统一加紧（不改 v2）：

```bash
env MUJOCO_GL=egl uv run --locked python -m tasks.toaster_v3 eval \
  --policy frozen --scope covered --trajectories 3 \
  --max-workers 8 --no-video --grip-squeeze-rad 0.06 \
  --output-dir "$TOASTER_V3"
```

```bash
TOASTER_V3="$ARTIFACTS_ROOT/tasks/toaster_v3/${RUN_ID}_search_lower_covered"

env MUJOCO_GL=egl uv run --locked python -m tasks.toaster_v3 catalog
env MUJOCO_GL=egl uv run --locked python -m tasks.toaster_v3 propose

env MUJOCO_GL=egl uv run --locked python -m tasks.toaster_v3 search \
  --scope covered --trajectories 3 \
  --max-workers 8 \
  --output-dir "$TOASTER_V3"
```

桌面高度已锁在 ≤0 之后，用 `--skip-table-z` 只继续搜 XY。

## Toaster（历史）

旧 `tasks.toaster` 保留不改。当时处于 S2，只能生成策略、静态门禁和三视角审核证据。
完整覆盖范围由旧 catalog 决定，范围外的 `(layout, task)` 会记入 `skipped_cases`。

```bash
TOASTER_S2="$ARTIFACTS_ROOT/tasks/toaster/${RUN_ID}_real_covered_s2"

env MUJOCO_GL=egl uv run --locked python -m tasks.toaster catalog

env MUJOCO_GL=egl uv run --locked python -m tasks.toaster s2 \
  --max-workers 32 \
  --output-dir "$TOASTER_S2"

jq '{automatic_checks_passed, selected_checks_passed, counts,
     failed_cases, skipped_cases, manual_review_status}' \
  "$TOASTER_S2/validation_report.json"
```

单案例调试并保存三视角视频：

```bash
env MUJOCO_GL=egl uv run --locked python -m tasks.toaster probe \
  --layout 0 --task task2 \
  --output "$TOASTER_S2/layout0_task2.mp4"
```

自动检查通过后仍需人工审片，才能进入 S3。当前状态见
[`toaster/S2_STATUS.md`](toaster/S2_STATUS.md)。

## 发布到归档目录

只有任务对应的最终检查通过后才发布。中间 shard、失败证据和日志继续留在 `artifacts/tasks/`，
不复制到数据集归档。

```bash
# 例：发布 Microwave；其他任务替换 TASK、DATASET_NAME 和 SOURCE_DATASET
TASK=microwave
DATASET_NAME="${RUN_ID}_real_quota_v2"
SOURCE_DATASET="$ARTIFACTS_ROOT/datasets/sim/$TASK/$DATASET_NAME"
DESTINATION="$ARCHIVE_ROOT/$TASK/$DATASET_NAME"

mkdir -p "$DESTINATION"
rsync -avh --progress --partial "$SOURCE_DATASET/" "$DESTINATION/"
```

发布后至少核对 `meta/info.json`、`meta/modality.json`、`meta/collection_manifest.json`，以及
parquet、三路视频和 episode 数量。DESK01 的根目录包含 9 个独立数据集，要逐个检查
`D*/task*_lerobot_v21/meta/`。数据集不通过 Mutagen，也不进入 Git。

## 退出码与失败处理

- 命令返回非零时先查看其 JSON 报告和 `meta/trials.jsonl`；已有证据不会因为退出码非零而删除。
- S2/策略验证是固定验证集，失败会让命令最终返回非零，但不会动态补采验证案例。
- 正式采集中的普通策略失败应丢弃并重试；只有任务明确声明的硬错误才停止。
- Microwave 的策略验证与正式采集是两个独立命令；验证失败是否允许进入采集必须显式决定。
- Tic-Tac-Toe 的 shard 不是最终数据集；四个 shard 通过并完成 `merge` 后才能发布。
- Toaster 目前没有正式采集命令；不要把 S2 视频目录当成训练数据集。
