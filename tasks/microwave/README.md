# microwave（固定布局与成功条件）

场景使用 2026-08-23 最新微波炉 STEP/STL 总装和提拉米苏夹取物，复用 SO101、橙色桌面、
三相机及 LeRobot v2.1 公共契约。微波炉固定在桌面右后方，旋钮中心固定在世界 `x=0`；
提拉米苏固定从微波炉前左侧桌面开始。布局没有随机量。

## 完整任务目录

任务列表固定为 11 项：七个单原子任务和四个长程组合任务。`task0` 至 `task10` 是 Benchmark
编号别名；代码和产物使用稳定的语义 `task_id`。CLI 两种名称都接受。

| index | task_id | 初态 | 有序步骤与成功条件 |
| ---: | --- | --- | --- |
| 0 | `open_door` | 门关 | 开门；门从 ≤5° 增加到 ≥70°，专家继续拨到约 110° |
| 1 | `close_door` | 门开 90° | 关门；门从 ≥70° 减小到 ≤5° |
| 2 | `pull_drawer` | 门开 90°、抽屉收回 | 拉抽屉；抽屉从 ≤10 mm 增加到 ≥90 mm，门保持开启 |
| 3 | `push_drawer` | 门开 90°、抽屉伸出 100 mm | 关抽屉；抽屉从 ≥90 mm 减小到 ≤10 mm，门保持开启 |
| 4 | `place_tiramisu_in_drawer` | 门开 90°、抽屉伸出 100 mm、提拉米苏在桌面 | 放入提拉米苏；物体稳定、释放并由抽屉承托，≥90% 实体俯视投影位于内腔 |
| 5 | `open_door_then_pull_drawer` | 门关、抽屉收回 | 严格按开门 -> 拉抽屉；终态门 ≥70°、抽屉 ≥90 mm |
| 6 | `push_drawer_then_close_door` | 门开 90°、抽屉伸出 100 mm | 严格按关抽屉 -> 关门；终态抽屉 ≤10 mm、门 ≤5° |
| 7 | `turn_knob_left_to_right` | 旋钮左端 `-90°` | 顺时针转到右端；初态 ≤`-85°`、终态 ≥`-5°` |
| 8 | `turn_knob_right_to_left` | 旋钮右端 `0°` | 逆时针转到左端；初态 ≥`-5°`、终态 ≤`-85°` |
| 9 | `turn_knob_right_to_left_then_open_door_then_pull_drawer` | 旋钮右端、门关、抽屉收回 | 严格按旋钮右到左 -> 开门 -> 拉抽屉；三个终态同时保持 |
| 10 | `place_tiramisu_in_drawer_then_push_drawer_then_close_door_then_turn_knob_left_to_right` | 提拉米苏在桌面、抽屉伸出 100 mm、门开 90°、旋钮左端 | 严格按放置 -> 关抽屉 -> 关门 -> 旋钮左到右；物体仍稳定包含，三个机构同时到目标端点 |

旋钮 STEP 网格本身对应右端点；关节范围固定为 `[-90°, 0°]`，中点 `-45°` 时长端
竖直，所以整个行程内长端与 `+Z` 的夹角始终为 `0–45°`，左右对称。

## 策略

`strategy.py` 集中管理七个原子的接触与路径选择，四项长程任务只声明原子顺序，不复制策略。门/抽屉合同取自
`microwave_door_drawer_v21`，旋钮合同补充取自 `microwave_real_v21`；姿态、腕滚、夹爪开度、
接触顺序和关键帧依据统一见 [`ACTION_SPEC.md`](ACTION_SPEC.md)。`catalog.py` 保存 11 项任务的
`task_index`、初态、指令和有序 `steps`。

| 原子 | 路线 |
| --- | --- |
| `turn_knob_left_to_right` / `turn_knob_right_to_left` | 以不超过 30% 开度垂直旋杆居中双侧夹持；冻结其余关节，只转腕滚；右到左先在安全距离把相机支架换到右侧 |
| `open_door` | 夹爪上下、腕滚近初态；活动爪从上方落钩拉出小角度，脱钩后闭爪，再以向下端部沿门板自由上缘圆弧扫开至约 110° |
| `close_door` | 闭爪保持上下、腕滚近初态，以向下端部从外侧沿反向圆弧推合 |
| `pull_drawer` | 张爪保持上下、腕滚近初态，活动爪从上方落入前缘内侧并沿导轨拉出 |
| `push_drawer` | 闭爪保持上下、腕滚近初态，只用向下端部沿导轨推前板收回 |
| `place_tiramisu_in_drawer` | 夹爪预开 35%，从正上方沿 `-Z` 下降并水平夹取；在抽屉前方下降后低位向内插入，释放 TCP 不高于抽屉把手顶 50 mm |

`pull_drawer` 不调用开门专家。自动成功只表示完成任务目标，不代表动作规范；当前三相机
人工验收结论见 [`S2_STATUS.md`](S2_STATUS.md)。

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

关门圆弧和门前过渡点均根据实时门角旋转，关抽屉按实时位移闭环停止。固定场景已验证门角
`10–150°` 均到达关闭端点且方向/动作门禁通过，抽屉伸出量 `15–110 mm` 均到达关闭端点；
10° 和 30° 不满足任务目录规定的“初态至少 70°”前置条件，因此只作为策略域探针，不计正式
task-level success。Benchmark 标准初态仍分别固定为 90° 和 100 mm。
关抽屉到位后先短暂保持，再向上脱离前板，避免法向后撤把抽屉重新带出。

## 并行审核

一次并行运行全部 11 项；最多同时运行 7 个 worker，其余任务排队：

```bash
MUJOCO_GL=egl uv run --project ../so101-nexus-mujoco \
  --package so101-nexus-mujoco python -m tasks.microwave \
  --all --output-dir ../artifacts/tasks/microwave/<iteration> --max-workers 7
```

重复 `--task` 可并行运行指定子集：

```bash
MUJOCO_GL=egl uv run --project ../so101-nexus-mujoco \
  --package so101-nexus-mujoco python -m tasks.microwave \
  --task open_door --task pull_drawer \
  --output-dir ../artifacts/tasks/microwave/<iteration> --max-workers 2
```

每个任务只写一份 `videos/<task_id>_three_view.mp4`，画面从左到右固定为 `wrist`、
`left_rear`、`right_rear`。运行目录同时保存 `config_snapshot.json`、`results.jsonl` 和
`validation_report.json`；自动判据通过后仍须按 `S2_STATUS.md` 完成人工动作验收。
