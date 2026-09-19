# 冻结候选库

430 条采集计划的全部输入。此前这些文件只存在于 87 的 `artifacts/tasks/toaster_v2/` 下，
2026-09-10 被清理后计划无法重建，因此改为进仓库。

| 文件 | 内容 |
| --- | --- |
| `screen.json` | 430 条母轨迹整条回放的完整性与 3.7 清洁度报告，`collectable_cases` 是 whole 候选 |
| `stitch_*.json` | 分段拼接候选（`same_task` / `cross` / `l0_task6_linked` / `short_cells_*` / `native_same_task` / `trimmed_strict` / `trimmed_relaxed`） |
| `perturb_*.json` | 毫米级扰动候选（layout0/1/2/3/4） |
| `index.json` | 每个文件的来源 summary 路径与 sha256 |

母轨迹本身在 `tasks/assets/toaster/real_clips/full_export/`（430 条 clip + `_manifest.json`），
由 `tools/toaster_export_clips.py` 从真机数据集 `toaster_v21` 导出；`variants/` 是另一套带标定
偏置的干净子集，采集不使用。

`python -m tasks.toaster_v2 collect` 不带参数就用这套库和这套母轨迹，产出
222 whole + 159 stitched + 48 perturbed = 429（L2 task5 差 1 条）；加 `--clean-only` 是 349。

## 重新生成

`stitch_*` / `perturb_*` 只保留计划器读取的字段（`success` / `clean` / `layout_id` /
`task_id` / `episode` / `source` / `sources`），逐例物理诊断留在迭代目录里。重新冻结：

```bash
python tools/toaster_freeze_candidates.py \
  --screen <run>/screen/screen.json \
  --stitch <run>/stitch_same_task/summary.json \
  --stitch <run>/perturb_l0_three/summary.json
```

整套从零重建的顺序是 `toaster_export_clips.py` → `align --scope covered` → `screen` →
`stitch` / `perturb` → `toaster_freeze_candidates.py`。
