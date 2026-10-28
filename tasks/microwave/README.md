# Microwave 仿真任务与采集

场景使用 2026-08-23 最新微波炉 STEP/STL 总装和提拉米苏夹取物，复用 SO101、橙色桌面、
三相机及 LeRobot v2.1 公共契约。微波炉布局固定在桌面右后方，旋钮中心固定在世界 `x=-0.010`（按真机轨迹标定，见资产 README）；
episode 只随机任务允许的状态、动作参数和提拉米苏位姿，不随机微波炉、机器人或相机布局。

## 完整任务目录

任务列表固定为 11 项：七个单原子任务和四个长程组合任务。`task0` 至 `task10` 是 Benchmark
编号别名；代码和产物使用稳定的语义 `task_id`。CLI 两种名称都接受。

| index | task_id | 初态 | 有序步骤与成功条件 |
| ---: | --- | --- | --- |
| 0 | `open_door` | 门关、旋钮精确左端 | 开门；专家终态按配置连续覆盖 95–125°，直线退出并回缩 |
| 1 | `close_door` | 门开 110°、旋钮精确左端 | 关门；采集初态 95–125°，策略验证覆盖 10–150°，终态 ≤5° |
| 2 | `pull_drawer` | 门开 110°、抽屉收回、旋钮精确左端 | 拉抽屉；反馈终态连续覆盖 95–108 mm，门保持开启 |
| 3 | `push_drawer` | 门开 110°、抽屉伸出 100 mm、旋钮精确左端 | 关抽屉；采集初态 95–108 mm，策略验证覆盖 15–110 mm，终态 ≤10 mm |
| 4 | `place_tiramisu_in_drawer` | 门开 110°、抽屉伸出 100 mm、旋钮精确左端、提拉米苏在桌面 | 从左右可行区抓取并放入；双侧接触、抬升保持、完整落入抽屉 |
| 5 | `open_door_then_pull_drawer` | 门关、抽屉收回 | 严格按开门 -> 拉抽屉；终态门 ≥70°、抽屉 ≥90 mm |
| 6 | `push_drawer_then_close_door` | 门开 110°、抽屉伸出 100 mm、旋钮精确左端 | 严格按关抽屉 -> 关门；终态抽屉 ≤10 mm、门 ≤5° |
| 7 | `turn_knob_left_to_right` | 60% 精确 `-90°`，40% 在 `[-90,-80]°` | 单调腕滚到 `0°` 目标；稳定终态落入右端 `[-10,0]°` 区间 |
| 8 | `turn_knob_right_to_left` | 60% 精确 `0°`，40% 在 `[-10,0]°` | 单调腕滚到精确 `-90°` 目标；稳定终态误差 ≤2° |
| 9 | `turn_knob_right_to_left_then_open_door_then_pull_drawer` | 旋钮右端、门关、抽屉收回 | 严格按旋钮右到左 -> 开门 -> 拉抽屉；三个终态同时保持 |
| 10 | `place_tiramisu_in_drawer_then_push_drawer_then_close_door_then_turn_knob_left_to_right` | 提拉米苏在桌面、抽屉伸出 100 mm、门开 110°、旋钮左端带内 | 严格按放置 -> 关抽屉 -> 关门 -> 旋钮左到右；物体仍稳定包含，三个机构同时到目标端点；关门和旋钮阶段无机器人直接接触抽屉时只记录其被动漂移 |

旋钮 STEP 网格本身对应右端点；关节范围固定为 `[-90°, 0°]`，中点 `-45°` 时长端
竖直，所以整个行程内长端与 `+Z` 的夹角始终为 `0–45°`，左右对称。
旋钮铰链阻尼冻结为 `0.064`，用于抑制夹爪对称释放后的惯性漂移；摩擦损失仍为 `0.02`，避免
通过过大静摩擦改变旋钮任务语义。

## 策略

`strategy.py` 集中管理七个原子的接触与路径选择，四项长程任务只声明原子顺序，不复制策略。门/抽屉合同取自
`microwave_door_drawer_v21`，旋钮合同补充取自 `microwave_real_v21`；姿态、腕滚、夹爪开度、
接触顺序和关键帧依据统一见 [`ACTION_SPEC.md`](ACTION_SPEC.md)。`catalog.py` 保存 11 项任务的
`task_index`、初态、指令和有序 `steps`。

开门撤离保留全部副本试算中的合格距离；旋钮释放先在副本上比较补偿量与稳定端点，随后
只执行一次实际释放。需要后续关门的任务采用更深的抽屉关闭目标，并为放置物保留门板
活动空间。标准提拉米苏抓取路线全部不可行时，才尝试较高抓点，仍执行完整碰撞检查。

生产槽位回归与 `validate-v2` 的 1131 项边界、随机矩阵是不同验收范围；进入正式采集应以
当前代码的完整验证报告为准，不能用旧数据集验收或局部回归替代。

2026-09-21 修复验收：`validate-v2` 为 1131/1131、视频 40/40，报告位于 87 的
`artifacts/tasks/microwave/202609212210_diversity_s3_v2/validation_report.json`。
50 Hz 生产首试全矩阵加受最后修改影响的 40 槽位复验，共 324/324；逐条证据见
`artifacts/tasks/microwave/202609212055_validation_fix/production50_verified.json`。
自动门禁已通过，正式采集前仍需完成视频人工验收。

2026-10-27 布局平移 `(-10, +5) mm` 并重调旋钮右转左闭合偏移（`-6 -> -10 mm`）后复验：`validate-v2` 1130/1131，
自动门禁全部通过，报告在 `artifacts/tasks/microwave/202610271415_layout_expert_validation/`。唯一失败 case 1088（task10，
提拉米苏在终态仍在滑动）在原布局等价位置同样失败，属混沌边界 case，与平移无关。

| 原子 | 路线 |
| --- | --- |
| `turn_knob_left_to_right` / `turn_knob_right_to_left` | 以不超过 30% 开度垂直旋杆居中双侧夹持；冻结其余关节，以实时旋钮角反馈执行单调腕滚；右转左命中左端后在同一腕滚段增加 2° 预载；张爪时补偿活动爪位移，使两侧同时脱离 |
| `open_door` | `moving_jaw_box2` 从以 `-Z` 为主、略带 `+Y` 的方向落钩；接触点只沿门局部 X 变化，随后按实时切向拉出、换段并拨到 95–125°，沿实时门外法向退出 50 mm |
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

开门第二段完成后不再抬高或经 joint-home 横向摆动：先沿实时门外法向直线退出 50 mm，再原位
张爪至 50%；task0 随后沿当前 TCP 到初始 TCP 的单一直线回缩并短程关节 settle，task5/task9
则直接进入抽屉阶段。扫门控制会预补偿退出过程的可重复门角变化，退出后的稳定角仍必须命中配置
目标。
门和抽屉使用较短的控制插值与回位预算；旋钮夹持和单腕转动保持不变。
抽屉任务完成后只保留脱钩/离开前板所需的局部退避，随后直接回初态，不再执行高位横移绕行。

关门圆弧和门前过渡点均根据实时门角旋转，关抽屉按实时位移闭环停止。门角 `10–94°`、
`126–150°` 和抽屉
伸出量在采集带外的 `15–110 mm` 只用于鲁棒性验证，不进入正式采集；Benchmark 基准初态分别
固定为 110° 和 100 mm。
关抽屉到位后先短暂保持，再向上脱离前板，避免法向后撤把抽屉重新带出。

## Episode 多样性配置

`config.py::sample_episode_config(task_id, seed, profile)` 提供通用 profile 与 S2 配置采样；正式
S3 v2 必须通过 `collection_plan.py::config_for_attempt(task_id, slot_index, retry_index)` 物化冻结
槽位，不能绕过路径/节奏、连续分层和旋钮初态模式。`baseline`、`collection`、`robustness` 的每个
字段使用稳定独立随机子流；新增或调整一个字段不会扰动其他字段。`MicrowaveEpisodeConfig` 可 JSON
往返，记录 seed、状态预设、路径模板、P10/P50/P90 节奏、门/抽屉/旋钮目标与钩点参数，以及
提拉米苏初末位姿。S2 将配置写入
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
- 只有 task4、task10 编译提拉米苏；其他任务的 MuJoCo 模型中不包含该 body、joint 或 geom。
- task7–10 各有 24 条精确旋钮初态和 16 条带内变化初态；变化四层各 4 条，最终目标始终固定为
  方向对应的 `0°` 或 `-90°`。

## S3 v2 正式采集

权威生产计划为 `microwave_collection_plan_v2`，保存在
[`data/collection_plan.json`](data/collection_plan.json)：11 个任务共 324 条成功
episode，最多 648 次 attempt。task0 至 task10 的成功配额依次为
`20/25/22/23/30/24/20/40/40/40/40`，每项 attempt 上限均为配额的两倍。

每个任务按冻结的九个路径/节奏单元分配；全数据集每个单元 36 条，因此三种路径和 P10/P50/P90
三种节奏分别都是 108 条。任务允许变化的连续参数使用四个等宽分层并在层内稳定连续采样；重试
只改变层内值，不改变槽位的路径、节奏或分层。task4 左右各 15 条，task10 左右各 20 条；两项
提拉米苏任务均覆盖 8 个 yaw 分层及初始/释放位置分层。v1 数据和证据保持只读历史版本，不与
v2 episode 混合。

策略变更后可在 87 执行 1131 项 v2 策略矩阵，支持 1–7 worker：

```bash
MUJOCO_GL=egl uv run --locked python -m tasks.microwave validate-v2 \
  --output-dir ../artifacts/tasks/microwave/<timestamp>_diversity_s3_v2 \
  --max-workers 7
```

定版策略可直接采集，支持 1–7 worker。统一入口先执行 11 项各一条的全写盘预检；通过后动态调度
11 个独立 task shard，全部通过后按 task index 和计划槽位合并。各阶段均使用指定并行上限：

```bash
MUJOCO_GL=egl uv run --locked python -m tasks.collection collect \
  --output-root ../artifacts/datasets/sim/<timestamp>_microwave_only \
  --work-root ../artifacts/tasks/collection/<timestamp>_microwave_only \
  --task microwave --max-workers 7
```

仅显式传入 `--microwave-evidence-root` 时才检查对应策略验证文件。默认不依赖历史报告。

预检、task shard、失败证据和编排报告自动保留在
指定工作目录下的 `microwave/`。规划、语义、安全或端点失败保留 trial
并在相同计划槽位内补采；只有渲染、parquet、trace、视频或 metadata 等数据完整性错误会停止
派发新任务。

v2 正式数据已在 87 合并为
`artifacts/datasets/sim/microwave/202608261740_real_quota_v2/`。328 次 attempt 产出 324 条
accepted episode；324 个 parquet、324 个 expert trace、972 个训练视频、全部 checksum、索引、
配额和分层通过 7-worker 完整验证。4 个 rejected attempts 仅保留在 trials 中。人工三视角抽检
完成前，S3 v2 状态仍为 `manual_review_pending`。

历史 v1 数据集已在 87 冻结为
`artifacts/datasets/sim/microwave/202608252356_real_quota_v1/`。325 次 attempt 产出 324 条
accepted episode；324 个 parquet、324 个 expert trace、972 个训练视频、全部 checksum 和分层配额
均通过验证，硬安全失败为零。v2 与 v1 保持独立；当前结果和待完成人工复核见
[`S3_STATUS.md`](S3_STATUS.md)。本阶段不划分 heldout 数据，也不开始训练。

## S2 并行审核

运行冻结的多样性 S2 矩阵；CLI 默认并限制为最大 7 个 worker，本次冻结证据使用 7/7：

```bash
MUJOCO_GL=egl uv run --locked python -m tasks.microwave \
  --s2 --output-dir ../artifacts/tasks/microwave/<iteration> --max-workers 7
```

重复 `--task` 可并行运行指定子集：

```bash
MUJOCO_GL=egl uv run --locked python -m tasks.microwave \
  --task open_door --task pull_drawer \
  --output-dir ../artifacts/tasks/microwave/<iteration> --max-workers 7
```

代表视频按“每个任务 × 路径模板”及提拉米苏左右区域选择，画面从左到右固定为 `wrist`、
`left_rear`、`right_rear`。运行目录保存配置、逐次结果、失败分类、视频和冻结报告。冻结结果见
`S2_STATUS.md`：自动矩阵与 33 个任务/路径三视角代表视频均已通过。
