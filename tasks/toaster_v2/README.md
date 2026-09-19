# Toaster v2

对齐 `toaster_v21` 真机数据集的仿真任务，是当前唯一的 toaster 任务实现。
本包跳过 S2。十格基线已在冻结布局上通过。完成度是采集与换段门禁；3.7 干净度规则只做检测和排序，不挡入库。
逐格采集份额和当前缺额见 [`INVENTORY.md`](INVENTORY.md)，验证结论与产物见 [`STATUS.md`](STATUS.md)。候选计划与已落盘数据集分别统计，不能互相替代。

## 合同

- **任务 ID = 数据集 `task_index`**。`task3` 就是真机的双面包夹取放置，不再经过旧 catalog 的换号。
- **五个布局，面包机和容器固定。** 允许为了对齐真机轨迹做一次微调，但定下来的只能是五组坐标，禁止按 episode / clip 改场景。本轮冻结的是注册值本身，没有改坐标。
- **优先级：先位置，后轨迹。** 位置已冻结；剩余残差走 `replay.correction`。
- **初始摆放按格，不按任务。** 两片面包的起始座位来自真机逐格实测，见
  `catalog.INITIAL_PROFILE_BY_CELL`；四个格子真机本身就在两种摆法之间对半分，逐条
  episode 的差异记在 `catalog.EPISODE_INITIAL_PROFILE`。同一条指令在不同桌上摆法不同，
  不要退回"一个任务一个 profile"。
- **配额 430 条**，格子与真机逐格对应，见 `ids.REAL_DATASET_QUOTA`。
- **候选库与母轨迹进仓库。** 430 条计划的输入冻结在 `data/candidates/`，母轨迹在
  `tasks/assets/toaster/real_clips/full_export/`；`collect` 不带参数即用这两套，
  见 [`data/candidates/README.md`](data/candidates/README.md)。

布局与真机 episode：

| ID | 真机 episode | 面包机 XY (m) | 容器 XY (m) |
| --- | --- | --- | --- |
| 0 | 000000–000121 | `(0.124, 0.331)` | `(-0.116, 0.270)` |
| 1 | 000122–000148、000288–000429 | `(0.070, 0.342)` | `(-0.128, 0.165)` |
| 2 | 000149–000171 | `(0.075, 0.330)` | `(0.166, 0.144)` |
| 3 | 000221–000287 | `(-0.045, 0.327)` | `(0.140, 0.243)` |
| 4 | 000172–000220 | `(0.028, 0.330)` | `(0.166, 0.144)` |

五组坐标已冻结为上述注册值，没有写回毫米级平移。轨迹侧另有一组共享残差 `LAYOUT_RESIDUAL_M`（面包机最大约 6 mm，容器最大约 14 mm），见 [`STATUS.md`](STATUS.md)。

## 初始摆放

四个座位：`front_container` / `rear_container` / `toaster_left_slot` /
`toaster_right_slot`。profile 给出 `(left 片, right 片)` 两个座位加按键与滑杆端点，
所以一片在盒、一片在槽是可表达的——真机多数格子就是这样。

| 摆法 | 格子 |
| --- | --- |
| 前盒 + 后盒 | L0 task0/1/2/3、L1 task2/3/7/9、L3 task3/9、L4 task3/7 |
| 左槽 + 右槽 | L0 task4、L1 task0/1/4/6、L2 task6、L3 task0/1/4/8、L4 task0/1/4 |
| 前盒 + 左槽 | task5（L0/L1/L2/L4 全部） |
| 左槽 + 前盒 | L0 task6 |
| 前盒 + 右槽 | L1 task8 整格；L3 task8 与 L1/L3 task9 的少数 episode |

对半分的四个格子：L1 task8 六条在前盒、四条在左槽；L3 task8 三条在盒、七条在左槽；
L1/L3 task9 各六条在后盒、四条在右槽。`initial_profile_for(layout, task, episode=…)`
用母 clip 的真机 episode 号选摆法，所以按 430 条母轨迹采集时比例自然复现。

## 第一批基线（每场景两格）

夹取放置对位置最敏感，上滑滑杆是唯一大转腕机构动作。每个布局先做这两类；真机没采过的格不编造。
这十格已于 2026-08-29 全部通过（`202608292102_baseline_align_traj_fix8`，`automatic_checks_passed=true`）。

| 布局 | 夹取放置 | 上滑滑杆 | 说明 |
| ---: | --- | --- | --- |
| 0 | `task3`（11） | `task6`（20） | 无单独 `task7`，用含上滑的复合任务 |
| 1 | `task3`（12） | `task7`（41） | |
| 2 | `task5`（9） | `task6`（14） | 无双面包搬运，`task5`/`task6` 是该桌全部格子 |
| 3 | `task3`（20） | `task4`（20） | 真机没有滑杆，第二格用另一个双搬运 |
| 4 | `task3`（7） | `task7`（9） | |

回放不再按 clip 平移家具：丢弃 `toaster_bias_mm` / `container_bias_mm`。单条 episode 的
`object_xy` 只用来把**轨迹**对准这五个冻结位姿，不生成新的场景。每个布局另有一组共享的
毫米级 tool residual（`layout.LAYOUT_RESIDUAL_M`）。面包片仍按座位摆放；剩下的残差交给
correction。

磁盘上的 clip 文件仍是旧 catalog 文件名，`ids.CLIP_TASK_NAME` 是唯一翻译。

## 覆盖格 × 3 条轨迹

31 个真机覆盖格，每格从 clip 池里按 episode 两端加中间抽最多 3 条。池子不够 3 条的格
用尽现有 clip，不拿摆放抖动充数。逐格库存见 [`INVENTORY.md`](INVENTORY.md)。
产物：完成度 `artifacts/tasks/toaster_v2/202608311413_late_z_align/`，干净度检测 `202608311624_clean_screen/`，换段 `202608312251_task34_stitch_warp/`（87）。

```bash
python -m tasks.toaster_v2 covered
python -m tasks.toaster_v2 align --scope covered --trajectories 3 \
  --output-dir artifacts/tasks/toaster_v2/<timestamp>_covered_align
```

## 入口

```bash
python -m tasks.toaster_v2 catalog
python -m tasks.toaster_v2 baseline
python -m tasks.toaster_v2 covered
python -m tasks.toaster_v2 fit
python -m tasks.toaster_v2 probe --layout 1 --task task3 --output /tmp/task3.mp4
python -m tasks.toaster_v2 align \
  --output-dir artifacts/tasks/toaster_v2/<timestamp>_baseline_align
python -m tasks.toaster_v2 align --scope covered --trajectories 3 \
  --max-workers 8 \
  --output-dir artifacts/tasks/toaster_v2/<timestamp>_covered_align
python -m tasks.toaster_v2 screen \
  --summary artifacts/tasks/toaster_v2/<timestamp>_align/summary.json \
  --output-dir artifacts/tasks/toaster_v2/<timestamp>_clean_screen
python -m tasks.toaster_v2 segments \
  --summary artifacts/tasks/toaster_v2/<timestamp>_align/summary.json \
  --variant-dir artifacts/tasks/toaster_v2/202608310020_full_export \
  --output-dir artifacts/tasks/toaster_v2/<timestamp>_segments
python -m tasks.toaster_v2 stitch \
  --segments artifacts/tasks/toaster_v2/<timestamp>_segments/segments.jsonl \
  --variant-dir artifacts/tasks/toaster_v2/202609012345_full_export_recovered \
  --layout 0 --task task6 \
  --bridge linked_direct --linked-only \
  --per-cell 256 \
  --max-workers 8 \
  --output-dir artifacts/tasks/toaster_v2/<timestamp>_stitch
python -m tasks.toaster_v2 perturb \
  --screen artifacts/tasks/toaster_v2/<timestamp>_clean_screen/screen.json \
  --variant-dir artifacts/tasks/toaster_v2/<timestamp>_full_export \
  --layout 0 --task task6 \
  --magnitude-mm 2 --sources-per-cell 3 \
  --max-workers 8 \
  --output-dir artifacts/tasks/toaster_v2/<timestamp>_perturb
# 正式采集使用 tasks.collection；下列命令只用于候选库重建后的定向调试
python -m tasks.toaster_v2 collect \
  --screen artifacts/tasks/toaster_v2/<timestamp>_clean_screen/screen.json \
  --stitch artifacts/tasks/toaster_v2/<timestamp>_task34_stitch/summary.json \
  --stitch artifacts/tasks/toaster_v2/<timestamp>_perturb/summary.json \
  --variant-dir artifacts/tasks/toaster_v2/202608310020_full_export \
  --max-workers 8 \
  --output-dir artifacts/datasets/sim/toaster_v2/<timestamp>_inventory
```

`fit` 只读 clip 锚点，给出每张桌子相对当前坐标的毫米级建议，不改 `layout.py`。`linked_direct` / `linked_home` 会连续保留同一母 clip 的相邻 step，只在母轨迹切换处插桥；`--linked-only` 排除没有连续子轨迹的组合。`home` / `linked_home` 仅保留旧模式名和 ID，当前不再插入中途回 home。

双搬运换段可用 `--bridge native`：保留母轨迹抓取 plateau 前最多 1 秒的原始接近运动，同源相邻步骤连续复制，只在换母轨迹处插值。接近段不得跨越上一释放/撤离、机构动作或 home；合成序列中任何进入 home 阈值的帧都会拒绝。它不是无碰撞规划器，必须重新跑完整物理与语义检查；干净度仍单独记录。模式随 `sources[].bridge` 保存，采集端使用相同策略重建，不复用旧模式的成功标记。

`perturb` 只改接触任务空间目标，不加关节噪声；其结果仍需作为 synthetic summary 传给 `collect --stitch`，collection 会把它排在 whole 和 stitched 之后。

`collect --tiered` 按四档取用，而不是过滤：**干净且可回放 > 可回放 > 干净 > 仅完成**。硬门禁只剩任务语义完成，3.7 干净度与 `pos_action` 可回放记成标签；无论干净与否都会跑一遍动作回放，所以低档候选的可回放性也有记录。逐格先把一档填满配额，再依次用下面几档补齐；同一档内先取母轨迹未用过的候选，再回填重复的——档次严格优先于多样性。补采只为换掉低档条目，按 `2 ×配额` 次尝试封顶。`--tiered` 与 `--clean-only` 互斥：后者是过滤，前者是排序。

候选排序使用 `quality_then_source_diversity_v1`：来源优先级仍为 whole → stitched → perturbed，来源内部保持 clean 优先与已有质量评分。仅在同等质量内，先减少相同母片段组合重复，再优先覆盖少用的步骤来源、平衡复用次数；最后以 episode ID 决定顺序。同一组合的不同 bridge、同一母轨迹的不同扰动不视为独立来源，但不会删除，库存不足时仍可入选。计数逐格独立，并考虑已选 whole 的母 episode；备选继续相同排序。这是来源多样性，不是几何轨迹距离优化。

采集回放失败时按候选顺序逐轮补采，直到填满本次计划、耗尽备用或遇到基础设施错误。
每轮完成后保存 `meta/trials.jsonl`；即使全部失败或打包失败也保留 attempt 明细。
只有打包成功后才回填 `episode_index`，未入库的 attempt 保持 `null`。

无显示的服务器上设 `MUJOCO_GL=egl`。产物写到 `artifacts/tasks/toaster_v2/`。
