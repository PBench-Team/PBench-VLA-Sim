# microwave（S3 正式数据集已冻结）

场景使用 2026-08-23 最新微波炉 STEP/STL 总装和提拉米苏夹取物，复用 SO101、橙色桌面、
三相机及 LeRobot v2.1 公共契约。微波炉布局固定在桌面右后方，旋钮中心固定在世界 `x=0`；
episode 只随机任务允许的状态、动作参数和提拉米苏位姿，不随机微波炉、机器人或相机布局。

## 完整任务目录

任务列表固定为 11 项：七个单原子任务和四个长程组合任务。`task0` 至 `task10` 是 Benchmark
编号别名；代码和产物使用稳定的语义 `task_id`。CLI 两种名称都接受。

| index | task_id | 初态 | 有序步骤与成功条件 |
| ---: | --- | --- | --- |
| 0 | `open_door` | 门关、旋钮精确左端 | 开门；专家终态按配置连续覆盖 100–120° |
| 1 | `close_door` | 门开 110°、旋钮精确左端 | 关门；采集初态 100–120°，策略验证覆盖 10–150°，终态 ≤5° |
| 2 | `pull_drawer` | 门开 110°、抽屉收回、旋钮精确左端 | 拉抽屉；反馈终态连续覆盖 95–108 mm，门保持开启 |
| 3 | `push_drawer` | 门开 110°、抽屉伸出 100 mm、旋钮精确左端 | 关抽屉；采集初态 95–108 mm，策略验证覆盖 15–110 mm，终态 ≤10 mm |
| 4 | `place_tiramisu_in_drawer` | 门开 110°、抽屉伸出 100 mm、旋钮精确左端、提拉米苏在桌面 | 从左右可行区抓取并放入；双侧接触、抬升保持、完整落入抽屉 |
| 5 | `open_door_then_pull_drawer` | 门关、抽屉收回 | 严格按开门 -> 拉抽屉；终态门 ≥70°、抽屉 ≥90 mm |
| 6 | `push_drawer_then_close_door` | 门开 110°、抽屉伸出 100 mm、旋钮精确左端 | 严格按关抽屉 -> 关门；终态抽屉 ≤10 mm、门 ≤5° |
| 7 | `turn_knob_left_to_right` | 基准 `-90°`，采集 `[-90,-80]°` | 单调腕滚到右端 `[-10,0]°`；成功阈值 ≥`-10°` |
| 8 | `turn_knob_right_to_left` | 基准 `0°`，采集 `[-10,0]°` | 单调腕滚到左端 `[-90,-80]°`；成功阈值 ≤`-80°` |
| 9 | `turn_knob_right_to_left_then_open_door_then_pull_drawer` | 旋钮右端、门关、抽屉收回 | 严格按旋钮右到左 -> 开门 -> 拉抽屉；三个终态同时保持 |
| 10 | `place_tiramisu_in_drawer_then_push_drawer_then_close_door_then_turn_knob_left_to_right` | 提拉米苏在桌面、抽屉伸出 100 mm、门开 110°、旋钮左端带内 | 严格按放置 -> 关抽屉 -> 关门 -> 旋钮左到右；物体仍稳定包含，三个机构同时到目标端点 |

旋钮 STEP 网格本身对应右端点；关节范围固定为 `[-90°, 0°]`，中点 `-45°` 时长端
竖直，所以整个行程内长端与 `+Z` 的夹角始终为 `0–45°`，左右对称。

## 策略

`strategy.py` 集中管理七个原子的接触与路径选择，四项长程任务只声明原子顺序，不复制策略。门/抽屉合同取自
`microwave_door_drawer_v21`，旋钮合同补充取自 `microwave_real_v21`；姿态、腕滚、夹爪开度、
接触顺序和关键帧依据统一见 [`ACTION_SPEC.md`](ACTION_SPEC.md)。`catalog.py` 保存 11 项任务的
`task_index`、初态、指令和有序 `steps`。

| 原子 | 路线 |
| --- | --- |
| `turn_knob_left_to_right` / `turn_knob_right_to_left` | 以不超过 30% 开度垂直旋杆居中双侧夹持；冻结其余关节，以实时旋钮角反馈执行单调腕滚；张爪时补偿活动爪位移，使两侧同时脱离 |
| `open_door` | `moving_jaw_box2` 从以 `-Z` 为主、略带 `+Y` 的方向落钩；接触点只沿门局部 X 变化，随后按实时切向拉出、换段并拨到 100–120° |
| `close_door` | 闭爪保持上下、腕滚近初态，以向下端部从外侧沿反向圆弧推合 |
| `pull_drawer` | 张爪保持上下、腕滚近初态，活动爪从上方落入前缘内侧；钩点只沿把手局部 X 变化，并以位移反馈拉到目标 |
| `push_drawer` | 闭爪保持上下、腕滚近初态，只用向下端部沿导轨推前板收回 |
| `place_tiramisu_in_drawer` | Microwave 内部独立生成 24 个 Desk01 风格候选，按实时物体位姿变换；在复制状态中检查完整抓取、抬升、运输和释放路径后执行一次抓取 |

`pull_drawer` 不调用开门专家。自动成功只表示完成任务目标，不代表动作规范；当前三相机
人工验收结论见 [`S2_STATUS.md`](S2_STATUS.md)，正式采集结果见
[`S3_STATUS.md`](S3_STATUS.md)。

长任务整条 episode 只初始化一次、最终回位一次。阶段之间保留前一原子的局部主动脱离，直接进入
下一原子，不允许阶段间回 home。`push_drawer -> close_door` 在抽屉前方完成短距离脱离后，直接经
真机 Task6 示教对应的斜向过渡进入关门：保持抽屉推姿态到门上沿内侧的中等高度点，再转换为
关门姿态进入 20 mm 近端点；不再先折叠到固定 120 mm 远端点。高位点相对门接触点沿门外法向
反向 47 mm、向铰链 50 mm、抬高 30 mm，并随实时门角旋转。task10 中旋杆处于左端，关抽屉推点
向远离旋杆的 `+X` 方向偏移 15 mm；上抬 20 mm 并后撤脱离旋杆后，再向 `-X` 平移 15 mm
回到中性通道。task9 的开门额外强制检查接近把手期间零接触且门不提前移动，随后必须先由活动爪
拉把手，再由闭合夹爪拨动门上沿。

门和抽屉使用较短的控制插值与回位预算以提高整体动作速度；旋钮夹持和单腕转动保持不变，仅加速
完成后的释放退避与回到初态。
抽屉任务完成后只保留脱钩/离开前板所需的局部退避，随后直接回初态，不再执行高位横移绕行。

关门圆弧和门前过渡点均根据实时门角旋转，关抽屉按实时位移闭环停止。门角 `10–99°` 和抽屉
伸出量在采集带外的 `15–110 mm` 只用于鲁棒性验证，不进入正式采集；Benchmark 基准初态分别
固定为 110° 和 100 mm。
关抽屉到位后先短暂保持，再向上脱离前板，避免法向后撤把抽屉重新带出。

## Episode 多样性配置

`config.py::sample_episode_config(task_id, seed, profile)` 是策略多样性的唯一采样入口。
`baseline`、`collection`、`robustness` 的每个字段使用稳定独立随机子流；新增或调整一个字段不会
扰动其他字段。`MicrowaveEpisodeConfig` 可 JSON 往返，记录 seed、状态预设、路径模板、P10/P50/P90
节奏、门/抽屉/旋钮目标与钩点参数，以及提拉米苏初末位姿。S2 将配置写入
`episode_configs.jsonl`、每个 `results.jsonl` trial 行及 expert 结果；正式采集写盘时同一配置
必须进入 `meta/trials.jsonl` 和 expert trace。LeRobot parquet 列与模态合同不变。

- 开门单钩接触点按门局部坐标计算：
  `p_hook = p_site + R_door * ([11,25,-15] mm + [delta_x,0,0])`。完整筛选点为
  `{-10,-5,0,+5,+10,+15,+20} mm`，采集冻结为 `[-10,+5] mm` 连续分层采样；Y、Z、夹爪姿态和
  30% 开度不随机。拉动方向相对实时门切向覆盖 `[-5,+5]°`，换段角 20–35°。
- 拉抽屉钩点沿把手局部 X 的完整筛选为 `{-10,-5,0,+5,+10} mm`，采集冻结为 `[-5,0] mm`；
  终态不再依赖 180 mm 指令打满机械限位。
- `reference` 保持基准自由空间路径；`high_clearance` 只在自由空间提高 10 mm；
  `wide_standoff` 只在接触前后增加 10 mm 退距。三者共享相同接触和负载段。
- 节奏只按人类数据 P10/P50/P90 改变控制帧与停留时间，不注入轨迹噪声，不离线扭曲时间轴。
- 提拉米苏初态按世界 `x<0` / `x>0` 等量分层，yaw 均匀覆盖 `[-pi,pi)`；释放中心在抽屉完整
  容纳区域内连续采样并保留 5 mm 四周裕量。右侧初态 Y 可行上界按实时抽屉伸出量和 yaw 计算，
  物体包围盒距抽屉前沿至少 10 mm；episode 内禁止重新抓取。

## S3 正式采集

权威生产计划为 [`data/collection_plan.json`](data/collection_plan.json)：11 个任务共 324 条成功
episode，最多 648 次 attempt。task0 至 task10 的成功配额依次为
`20/25/22/23/30/24/20/40/40/40/40`，每项 attempt 上限均为配额的两倍。

每个任务按冻结的九个路径/节奏单元分配；全数据集每个单元 36 条，因此三种路径和 P10/P50/P90
三种节奏分别都是 108 条。任务允许变化的连续参数使用四个等宽分层并在层内稳定连续采样；重试
只改变层内值，不改变槽位的路径、节奏或分层。task4 左右各 15 条，task10 左右各 20 条；两项
提拉米苏任务均覆盖 8 个 yaw 分层及初始/释放位置分层。

正式采集只允许 7/7 worker。权威命令先并行执行 11 项各一条的全写盘预检；通过后动态调度
11 个独立 task shard，全部通过后按 task index 和计划槽位合并，并以 7 worker 验证完整 324 条数据：

```bash
MUJOCO_GL=egl uv run --project ../so101-nexus-mujoco \
  --package so101-nexus-mujoco python -m tasks.microwave collect \
  --dataset-root ../artifacts/datasets/sim/microwave/<timestamp>_real_quota_v1 \
  --max-workers 7
```

预检、task shard、失败证据和编排报告自动保留在
`artifacts/tasks/microwave/<timestamp>_s3_collection/`。安全或写盘硬失败会停止派发新任务；普通
规划/语义失败保留 trial 并在相同计划槽位内补采。

正式数据集已在 87 冻结为
`artifacts/datasets/sim/microwave/202608252356_real_quota_v1/`。325 次 attempt 产出 324 条
accepted episode；324 个 parquet、324 个 expert trace、972 个训练视频、全部 checksum 和分层配额
均通过验证，硬安全失败为零。33 条任务乘路径三视角代表视频也已通过人工复核；完整统计、SHA-256
和证据路径见 [`S3_STATUS.md`](S3_STATUS.md)。本阶段不划分 heldout 数据，也不开始训练。

## S2 并行审核

运行冻结的多样性 S2 矩阵；CLI 默认并限制为最大 7 个 worker，本次冻结证据使用 7/7：

```bash
MUJOCO_GL=egl uv run --project ../so101-nexus-mujoco \
  --package so101-nexus-mujoco python -m tasks.microwave \
  --s2 --output-dir ../artifacts/tasks/microwave/<iteration> --max-workers 7
```

重复 `--task` 可并行运行指定子集：

```bash
MUJOCO_GL=egl uv run --project ../so101-nexus-mujoco \
  --package so101-nexus-mujoco python -m tasks.microwave \
  --task open_door --task pull_drawer \
  --output-dir ../artifacts/tasks/microwave/<iteration> --max-workers 7
```

代表视频按“每个任务 × 路径模板”及提拉米苏左右区域选择，画面从左到右固定为 `wrist`、
`left_rear`、`right_rear`。运行目录保存配置、逐次结果、失败分类、视频和冻结报告。冻结结果见
`S2_STATUS.md`：自动矩阵与 33 个任务/路径三视角代表视频均已通过。
