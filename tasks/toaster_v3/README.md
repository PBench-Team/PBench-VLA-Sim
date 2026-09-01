# Toaster v3

检测「挪家具 / 升降桌面」能不能替代 toaster_v2 的轨迹修正，提高真机到仿真的对齐。
本包**不改** [`../toaster_v2/`](../toaster_v2/) 的源码；catalog、clip、成功判据和回放器都是借用 v2 的。

v2 的做法是：五个布局的面包机和容器冻结在注册坐标，把共享残差和局部修正加在工具轨迹上。
v3 **不改数据集动作**，只调场景位置，看同一套覆盖格 × 3 条轨迹（**82** 条）能到什么通过率。
禁止按 episode / clip 改场景。

## 合同

- 任务 ID、格子、clip 与 `toaster_v2` 相同。
- 五个布局共用一个桌面高度。每个布局仍有一组面包机 XY 和容器 XY。机械臂基座不动。
- 场景参数用按按钮、拉滑杆、放置来定；夹取失败只动面包片初始位置（切片坐标系 along/across），夹爪不跟着面包走。
- 家具策略关闭 v2 的工具残差和局部轨迹修正（`refine=False`）。clip 自带的机构标定仍保留。
- 桌面高度只允许降低或保持，最多降 20 mm（1 mm 网格），**不能抬高**；家具 XY 限制 ±40 mm（步长含 1/16 mm）。面包 along 限制与 v2 座位窗口相同（槽 4 mm，盒 12 mm）。
- 对照策略 `v2_control` 直接调用 `tasks.toaster_v2.expert.probe`，结果应与 v2 一致。

## 策略

| 策略 | 场景 | 工具残差 | 局部修正 |
| --- | --- | --- | --- |
| `open_loop` | v2 注册坐标 | 零 | 关 |
| `frozen` | `layout.LAYOUT_SHIFTS` 五组共享位姿 | 零 | 关 |
| `furniture_from_residual` | 把 v2 工具残差写进家具/桌面 | 零 | 关 |
| `furniture` | 搜索时的候选位姿 | 零 | 关 |
| `v2_control` | 对照：v2 冻结坐标 + 改动作 | `LAYOUT_RESIDUAL_M` | 开 |

`open_loop` 是不改位置、不改动作的下界。`frozen` 只改五个场景位姿。v2 改动作的对照是 65/82。

## 入口

```bash
python -m tasks.toaster_v3 catalog
python -m tasks.toaster_v3 propose
python -m tasks.toaster_v3 probe --layout 0 --task task3 --policy furniture_from_residual
python -m tasks.toaster_v3 compare --scope covered --trajectories 3 --max-workers 8 \
  --output-dir artifacts/tasks/toaster_v3/<timestamp>_covered82_compare
python -m tasks.toaster_v3 eval --policy frozen --scope covered --trajectories 3 \
  --max-workers 8 --no-video
python -m tasks.toaster_v3 eval --policy frozen --scope covered --trajectories 3 \
  --max-workers 8 --no-video --grip-squeeze-rad 0.06
python -m tasks.toaster_v3 search --scope covered --trajectories 3 --max-workers 8
```

`search` 从注册坐标**同时扫 (x, y, z) 组合**：每个共享高度（0 到 −20 mm、粗网格 4 mm）都重搜面包机 XY 和容器 XY（±16 mm 组合格），按 **82 条总分**选组合；再在胜出高度 ±3 mm 做 1 mm 细化，最后联合步长搜 XY 和面包。桌面不能抬高。已冻结时用 `--skip-table-z --no-bread` 只继续搜 XY。

无显示的服务器上设 `MUJOCO_GL=egl`。产物写到 `artifacts/tasks/toaster_v3/`。

覆盖格 82 条：不改位置 31/82；抬高禁令下联合 (x, y, z) 扫描 **44/82**（共享高度 0 mm）；共享 +8 mm（已禁止）55/82；v2 改动作 65/82。冻结位姿见 [`STATUS.md`](STATUS.md)。
