# Toaster v2 状态

本文件只记当前可复现结论。稳定合同见 [`README.md`](README.md)，逐格数字见
[`INVENTORY.md`](INVENTORY.md)。

## 当前结论

- 日期：2026-09-19（Asia/Shanghai）。硬门禁只剩任务语义成功；3.7 干净与 `pos_action`
  可回放改为分档排序（`--tiered`），不再是拒收条件。
- **初始摆放已按真机逐格改正**，候选库已在新摆放上整套重建，采集口径已冻结，见下四节。
  `--clean-only` 从 345 到 **349**；实采改用 `--tiered`，**429 条满配额**。
- 冻结口径（4× 预算 + 50/50 节拍）已用 `--survey` 普查过一遍：**429 条里 346 条一档、
  83 条二档、三四档为 0**，即每一条都通过 `pos_action` 回放，0 个 hard failure。
- 现存 `202609191810_placement_fixed_tiered` 是 2× 预算 + 25 Hz 下的产物（329 一档），
  可用但已被冻结口径超过；正式数据集待按冻结口径统一重采一次。
- 多样性：429 条来自 374 条不同母轨迹（87%），55 条重复几乎全在五个真机样本稀少、
  靠扰动撑配额的格子里（逐格见 `INVENTORY.md`）。
- 真机 `toaster_v21` 的 430 个 episode 已逐条导出为母轨迹，clip 层面没有未挖的真机数据；
  可扩的只有段级候选池。
- `--clean-only` 的覆盖是 **349/430**，默认计划 429/430（只有 L2 task5 差 1 条）；
  `--tiered` 按默认计划跑，429 条全部落盘。

## 初始摆放改正（2026-09-19）

改正前两片面包只能同时在烤槽或同时在容器（`toaster_tilted` / `toaster_inserted` /
`containers_tilted`），且一个任务一个 profile。真机不是这样：同一条指令在不同桌上摆法不同，
task5 在四张桌上都是"前盒 + 左槽"的混合摆法，四个格子还在两种摆法之间逐条交替。

证据是 `toaster_v21` 全部 430 条 episode 的首帧。面包片是场景里唯一会动的黄色物体，所以逐
布局取一块容器掩膜就能数出盒里有几片，剩下的由任务自身的取放座位定死。逐格结论落在
`catalog.INITIAL_PROFILE_BY_CELL`，逐条差异落在 `catalog.EPISODE_INITIAL_PROFILE`。
`toaster_inserted_*` 两个 profile 真机从未出现，已删除。

**摆放本身**：31 个格子加 4 个分裂格的第二种摆法共 35 种初始状态，全部通过静置门禁
（最大位移 0.54 mm、最大倾角漂移 0.14°、座位底面支撑 ≥0.86×自重；门槛 2 mm / 2°）。
产物 `artifacts/tasks/toaster_v2/202609191500_placement_fix/placements.json`。

**动作可复用**：430 条母轨迹整 clip 回放，改正前后同一套 harness 对比

| | 语义成功 | 过程干净 |
| --- | ---: | ---: |
| 改正前 | 300 / 430 | 186 |
| 改正后 | 295 / 430 | 192 |

只有 9 条判定翻转（7 条丢、2 条得），全部落在摆放确实变了的**搬运**格子里。13 个摆放未变的
格子逐格计数完全一致；摆放变了但不搬面包的格子（L0 task0/1/2、L1 task2/7、L4 task7 等）也
完全一致——那里改的只有画面。丢的 7 条全是 `step_success_false`，集中在"往右槽插片时左槽已
经有片"（L0/L2 task5、L0 task6）和分裂格的第二种摆法（L1 task8 ep301、L3 task9 ep267）；那
是真机本来就更紧的几何，不是回放对不齐。改正侧独立跑了两次（`fixed.json` / `fixed2.json`），
430 条逐条判定完全一致，所以这 9 条翻转不是噪声。产物与 `baseline.json` / `compare.py` 同目录。

## 候选库重建（2026-09-19）

`artifacts/tasks/toaster_v2/202609191700_candidate_rebuild/`。`align --scope covered
--trajectories 41` → `screen` → `segments` → 7 个 stitch + 5 个 perturb →
`tools/toaster_freeze_candidates.py`。旋钮沿用 `index.json` 指向的那几次运行，只有场景
摆放变了；另外补了 layout2 / layout4 两个 perturb（旧库只有 L0/L1/L3）。

| 运行 | 旧 planned/accepted/clean | 新 |
| --- | --- | --- |
| `stitch_same_task` | 496 / 183 / 64 | 496 / 183 / 64 |
| `stitch_cross` | 456 / 152 / 77 | 418 / 188 / 88 |
| `stitch_l0_task6_linked` | 58 / 25 / 0 | 12 / 7 / 0 |
| `stitch_short_cells_deep` | 689 / 136 / 50 | 630 / 192 / 97 |
| `stitch_short_cells_linked` | 198 / 65 / 24 | 65 / 35 / 24 |
| `stitch_native_same_task` | 372 / 283 / 87 | 496 / 373 / 139 |
| `stitch_trimmed_strict` | 1893 / 1304 / 531 | 1624 / 1185 / 511 |
| `stitch_trimmed_relaxed` | 1893 / 1167 / 558 | 1752 / 1069 / 446 |
| `perturb_l0/l1/l3` | 58 / 101 / 67 accepted | 63 / 109 / 67 |
| `perturb_l2/l4` | — | 15 / 64 |

`stitch_same_task` 逐个数字复现：它只跑 task3/task4，而这两个任务的摆放在五张桌上都没变。
`stitch_native_same_task` 的旧运行只覆盖 L0/L3/L4，新的没加布局限制，是超集。

代价集中在摆放变了的格子：L0 task6 的空闲片挪到前盒后，同布局其它任务的段前置状态对不上，
`l0_task6_linked` 的组合从 58 塌到 12；L2 task5 的干净段级组合从 27 掉到 1，只能靠扰动补，
所以它是唯一补不满配额的格子（8/9）。反过来 `cross` 和 `short_cells_deep` 的 planned 略降但
accepted 与 clean 都上升——新场景里被接受的组合质量更高。

## 数据集重采（2026-09-19）

`artifacts/datasets/sim/toaster_v2/202609191810_placement_fixed_tiered/`。
`collect --tiered --verify-actions --no-preview --max-workers 24`，读重建后的冻结候选库。

`--clean-only` 把"不干净"和"不可回放"都当拒收，349 的计划只落了 337 条。`--tiered` 改成
按四档排序取用：**干净且可回放 > 可回放 > 干净 > 仅完成**，档内优先不同母轨迹。两个门禁从
过滤器变成标签，只要任务语义完成就进 staging，且无论干净与否都跑一遍 `pos_action` 回放。

- **429 / 429 计划**，602 次尝试、零硬失败、165,214 帧、1,287 个视频、25 Hz、1.7 GB。
- 档次分布：**干净且可回放 329、可回放 75、干净 14、仅完成 11**。
- 来源构成：222 whole + 159 stitched + 48 perturbed（即默认计划本身）。
- 母轨迹合计 366 条（逐格去重后求和），`--clean-only` 那版是 324。
- 逐任务：task0 40、task1 40、task2 60、task3 50、task4 50、task5 49、task6 50、
  task7 50、task8 20、task9 20。
- 唯一没填满的格子仍是 L2 task5（8/9），原因是候选库本身只有 8 个组合，与门禁无关。

逐格档次分布见 [`INVENTORY.md`](INVENTORY.md)。一档数量 329 略低于 `--clean-only` 的 337，
差额**全部**在 L3 task4（12 vs 20）：这一版的补采预算还是 `2 ×配额`，40 次用完还差 8 条，
而 `--clean-only` 那次用了 73 次才凑齐 20 条。其余 30 个格子的一档数量与 `--clean-only`
持平或更高。预算已改为 `4 ×配额`（见上一节），这一版没有按新预算重采，统一采集时会带上。

## 采集口径冻结（2026-09-19）

后续统一采集直接按这套跑，不需要再探索。计划产物
`artifacts/tasks/toaster_v2/202609192000_collection_plan_tiered4x_50hz/`
（`collect --tiered --dry-run`，只出 `collection_plan.json` + `collection_manifest.json`，
不落视频）。

| 项 | 取值 | 冻结在哪 |
| --- | --- | --- |
| 初始摆放 | 31 格 + 4 个分裂格逐条覆盖 | `catalog.INITIAL_PROFILE_BY_CELL` / `EPISODE_INITIAL_PROFILE` |
| 候选库 | 13 个 summary + `index.json` | `tasks/toaster_v2/data/candidates/` |
| 计划 | 429 条 + 2177 条备选 | 上述计划产物 |
| 来源构成 | 222 whole + 159 stitched + 48 perturbed | 同上 |
| 取用策略 | 四档排序 `--tiered --verify-actions` | `collection/runner.py::tiered_selection` |
| 补采预算 | `TIER_ATTEMPT_BUDGET = 4.0` | `collection/runner.py:95` |
| 节拍 | **expert 50 Hz / dataset 50 Hz** | `tasks/common/cadence.py::CadenceConfig` 默认值 |

预算从 2.0 提到 4.0 的依据：L3 task4 在 2× 下只到 12/20 条一档，单格 4× 探针跑出
**20/20 全一档、20 条不同母轨迹、73 次尝试**，与 `--clean-only` 在这一格用掉的 73 次吻合。
放宽是单向的——补采只往 staging 里加结果，一档填满的格子 `still_needed` 返回 0 不多跑。

结果可复现：`filled[key]` 按计划顺序消费（`runner.py:759` 与 `:803` 都遍历
`cell.primaries` / `backup_jobs` 而不是 `as_completed` 顺序），逐 episode 物理相互独立，
所以并发度不影响选中的是哪 429 条。这是读代码得到的结论，尚未用两次实跑逐条比对。

节拍从 50/25 改为 **50/50**（2026-09-19）：`CadenceConfig.dataset_fps` 默认值以及四个任务
CLI、`tasks.collection`、desk01/ttt 的 `dataset_fps` 默认值全部改为 50，
`control_ticks_per_sample` 从 2 变 1，`action_covers_full_sample_interval` 变 True——每个
控制拍都落一帧，专家指令与数据集采样一一对应，不再有跨帧插值。`cadence_from_metadata` 的
`fallback_dataset_fps` 仍是 25，那是读旧数据集的兜底，不能动。代价是帧数与视频体积翻倍：
toaster 429 条预计从 165k 帧 / 1.7 GB 涨到约 330k 帧 / 3.4 GB。

正式入口已接线：`tasks/collection/runner.py` 的 toaster 分支现在传 `tiered=True,
verify_actions=True`，`python -m tasks.collection --task toaster` 跑的就是这套口径。
`tests/test_unified_collection.py::test_formal_entry_collects_toaster_with_the_frozen_tiered_policy`
钉住这四个参数（`tiered` / `verify_actions` / 50 / 50），防止悄悄退回无门禁默认值。

4× 的全量跑过一次但**没成功**：429 次尝试后 13 个 hard failure 中止，全是 ffmpeg
`Broken pipe` / parquet 缺失，这 13 个候选在 2× 那版里全部成功，属于 87 并发争用（当时
71 个用户、load 19）而非代码或数据问题；失败发生在第一轮，补采预算还没用上。产物已删除。

## 50/50 档次普查（2026-09-19）

`collect --tiered --survey`，`artifacts/tasks/toaster_v2/202609192030_tier_survey_50hz/`。
`--survey` 只判定与分档、不渲染不编码不打包：语义成功来自 `replay.diagnostics`，干净度来自
`clip_metrics`，可回放性来自 `_validate_pos_action_replay`，三者都只跑物理，相机是之后
`materialize_step_records` 才碰的。429 条 / 578 次尝试 / 8 并发 / 22 分钟 / 0 hard failure，
顺带避开了把 4× 全量跑搞垮的 ffmpeg 路径。

| | 25 Hz（602 次尝试） | 50 Hz（578 次尝试） |
| --- | --- | --- |
| 一档 clean_replayable | 329 | **346** |
| 二档 replayable | 75 | 83 |
| 三档 clean | 14 | **0** |
| 四档 complete | 11 | **0** |
| 母轨迹 | 366 | **376** |

三、四档归零就是结论：**所有落盘 episode 都可回放**，节拍不再是质量上限。

按候选逐条配对（两次跑共同尝试的 519 个候选）：物理拒收原因**逐条完全一致**，说明专家
rollout 与节拍无关，变的只有存下来的动作序列；`pos_action` 回放失败 **129 → 39**
（102 条修好、12 条反向变坏）。原因是 25 Hz 下 `physics_steps = SUBSTEPS * (50 // 25) = 40`，
专家 50 Hz 的指令有一半被丢掉、每个存下的动作被保持 40 ms；50/50 时存下的动作序列就是专家
的 ctrl 序列本身。

拒收原因排序也随之换了主角：

| 原因 | 25 Hz | 50 Hz |
| --- | --- | --- |
| `arm_collision` | 87 | 119 |
| `seat_rim` | 90 | 119 |
| `mechanism_drive` | 51 | 77 |
| `seat_stray` | 48 | 55 |
| `pos_action_replay_failed` | **155** | **43** |

（两列的尝试集合不同：50 Hz 下回放很少失败，格子会继续往备选里翻找干净的，所以物理类原因的
绝对次数反而变多。语义失败两边都是 0。）

补采预算 4.0 现在几乎不再是瓶颈：31 格里只有 2 格触到上限（L0 task6 用满 80/80、L4 task3
用满 28/28），而这两格的一档都是 0——它们没有干净候选，再提预算也只是空烧。其余 7 个欠一档
的格子是把备选池翻完了（尝试数 < 预算），同样不是预算问题。**4.0 可以冻住，不必再提。**

## 两处改动

1. **native 前导 home 裁剪**（`replay/compose.py::native_first_frame`）。机构段此前原样
   返回 `segment.first_frame`。单步母 clip（task0/1/2/7）整条就是一个 step，起点即静止位；
   **task6 的第 0 步 `press:white` 在自己的母 clip 里同样从 frame 0 起步**。于是
   `stitch_clip` 末尾的「中途经过静止位」检查把 task6 全部拒掉——实测 0/600。现在机构段跳到
   离开静止球的第一帧再复制；尾部 home 本来就由 `_trim_return_home` 裁掉，回放侧
   `replay/runner.py` 自己会补 `joint_ramp(home, targets[0])`，不丢动作。
2. **前置状态放宽**（`replay/segments.py::pre_match_key` + `stitch --relax-pre`）。原先要求
   `WorldState` 四维全等，把 task5/task6 的机构步骤锁死在自己的母任务里。模型中唯一的机构
   耦合是左右按键↔`toaster_interlock_rocker_joint`，滑杆是独立 slide 关节，面包是自由体；
   因此按键只看 switch、滑杆只看 slider、搬运看 slider 与两个座位。放宽只放开候选生成，
   每个候选仍要跑完整物理、顺序、保持性与回 home 检查。

配套：`stitch` 的 per-cell 截断从「按 episode id 取前 N」改为在同等质量层内按来源铺开
（`alignment/stitch.py::_capped`），否则放大后的候选池会把配额全花在同一条母轨迹上。

## 多样性

`--clean-only` 计划里每一步的不同母轨迹数（重建后）：

| 格子 | 每步母轨迹数 |
| --- | --- |
| L0 task5 | `[8, 17, 12]` |
| L1 task5 | `[9, 6, 6]` |
| L1 task6 | `[11, 12, 11]` |
| L2 task6 | `[3, 6, 5]` |
| L4 task5 | `[5, 6, 6]` |
| L2 task5 | `[1]` |

## 剩余 81 条缺口

九个格子，四类成因，都不是候选数量问题：

1. **腕部相机支架碰撞（35 条）**：L0 task6 20、L0 task0 15。`so101.xml` 的 `camera_box2`
   （腕部 42×42×6 mm 碰撞盒）在按白键时撞进烤面包机本体，拒收原因是 `arm_collision`。
   L0 task6 另有 `mechanism_drive`：真机 layout0 没录过独立的滑杆向上。
2. **面包入槽磕碰（40 条）**：L0 task3 11、L1 task4 10、L0 task4 7、L4 task3 7、L4 task4 5。
   拒收原因几乎全是 `seat_rim` / `seat_stray`。
3. **段级捐赠不足（4 条）**：L2 task5。改正后这一格是"前盒 + 左槽"，layout2 唯一的另一个
   任务 task6 是"左右槽"，前置状态对不上，干净组合只剩 1 个，扰动也只补到 5/9。
4. **单步任务零头（2 条）**：L3 task9。

相比改正前的 85 条：L4 task0、L1 task8、L4 task7 补满了，新增 L2 task5 的 4 条。

50/50 冻结口径下的二档分布是**同样这九个格子、共 83 条**（L0 task6 20、L0 task0 15、
L0 task3 11、L0 task4 10、L1 task4 10、L4 task3 7、L4 task4 5、L2 task5 3、L3 task9 2）。
与上面的 81 条差在两格：L0 task4 从 7 涨到 10，L2 task5 从 4 降到 3——分母不同
（这里是 429 条计划，上面是 430 条真机），成因分类不变。

L0 task6 另有一层：它的 `slider:up` 只有自身 4 段，`mechanism_drive` 为 0.004–0.51
（门槛 0.70），是侧向楔着把滑杆蹭上去，不是推。真机 layout0 没录过独立的滑杆向上
（task7 只有 L1/L4），这一格从 `toaster_v21` 里挖不出来。**不要为此放宽
`mechanism_drive`**：该指标是手部力沿机构行程方向的占比，低值对应视频上明显错误的动作。

## 关键产物（87）

- 摆放改正验证：`artifacts/tasks/toaster_v2/202609191500_placement_fix/`
  （`placements.json` 静置门禁、`baseline.json` / `fixed.json` / `fixed2.json` A/B、
  `compare.py`、`baseline_src/` 改动前源码）。
- 档次普查：`artifacts/tasks/toaster_v2/202609192030_tier_survey_50hz/`
  （`collect --tiered --survey`，429 条的四档标签 + `trials.jsonl`，无视频）。
- 冻结采集计划：`artifacts/tasks/toaster_v2/202609192000_collection_plan_tiered4x_50hz/`
  （`collect --tiered --dry-run`，429 计划 + 2177 备选，50/50 节拍，无视频）。
- 候选库重建：`artifacts/tasks/toaster_v2/202609191700_candidate_rebuild/`
  （`align` / `screen` / `segments` / 7 个 stitch / 5 个 perturb / `plan_full2` / `plan_clean2`）。
- 冻结候选库：`tasks/toaster_v2/data/candidates/`（13 个 summary + `index.json`）。
- 数据集：`artifacts/datasets/sim/toaster_v2/202609191810_placement_fixed_tiered/`
  （429 episodes、165,214 帧、25 Hz、1,287 视频、1.7 GB）。上一版 `--clean-only` 的
  `202609191630_placement_fixed_clean/`（337 episodes）保留作对照。
- 母轨迹：`tasks/assets/toaster/real_clips/full_export/`（430 条 + `_manifest.json`）。

## 下一步

- 按冻结口径跑一次正式采集：`python -m tasks.collection --task toaster`，预计 429 条 /
  约 330k 帧 / 约 3.4 GB。普查已确认档次构成与零 hard failure，这一跑只是把视频落下来。
- 质量上限现在是干净度而不是回放：83 条二档全部是物理拒收（`arm_collision` / `seat_rim`
  为主），集中在同样那九个格子。
- 旧的 337 条 `202609191630_placement_fixed_clean` 与 79 条
  `202609190220_relaxed_prestate_task21` 都已被 `202609191810_placement_fixed_tiered`
  取代；后者还是旧摆放下的产物，不能与新集混训。
- 修 `camera_box2` 与烤面包机的几何干涉，可一次性解开 35 条缺口。
- L0 task6 若要有多样性，需要真机补录 layout0 的独立滑杆向上。
- L2 task5 只能补到 5/9：layout2 只录过 task5/task6 两个任务，摆放改正后这两格的前置状态
  不再互通。要么真机补录 layout2，要么接受这一格靠扰动撑。

## 五组冻结位姿

家具坐标未改。轨迹对准仍使用 `sim_center - clip_object_xy + LAYOUT_RESIDUAL_M`。

| 布局 | 面包机 XY (m) | 容器 XY (m) |
| ---: | --- | --- |
| 0 | `(0.124, 0.331)` | `(-0.116, 0.270)` |
| 1 | `(0.070, 0.342)` | `(-0.128, 0.165)` |
| 2 | `(0.075, 0.330)` | `(0.166, 0.144)` |
| 3 | `(-0.045, 0.327)` | `(0.140, 0.243)` |
| 4 | `(0.028, 0.330)` | `(0.166, 0.144)` |
