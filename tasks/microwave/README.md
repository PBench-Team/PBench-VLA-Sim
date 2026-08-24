# microwave（固定布局与成功条件）

场景使用 2026-08-23 最新微波炉 STEP/STL 总装和提拉米苏夹取物，复用 SO101、橙色桌面、
三相机及 LeRobot v2.1 公共契约。微波炉固定在桌面右后方，旋钮中心固定在世界 `x=0`；
提拉米苏固定从微波炉前左侧桌面开始。布局没有随机量。

## 子任务

| task_id | 初态 | 成功条件 |
| --- | --- | --- |
| `open_door` | 门关 | 初态 ≤5°，终态 ≥70°，且角度增加 |
| `close_door` | 门开 90°、抽屉收回 | 初态 ≥70°，终态 ≤5°，且角度减小 |
| `pull_drawer` | 门开 90°、抽屉收回 | 初态 ≤10 mm，终态 ≥90 mm，位移增加，且门保持 ≥70° 开启 |
| `push_drawer` | 门开 90°、抽屉拉出 100 mm | 初态 ≥90 mm，终态 ≤10 mm，位移减小，且门保持 ≥70° 开启 |
| `turn_knob_left_to_right` | 旋钮左端 `-90°` | 初态 ≤`-85°`，终态 ≥`-5°`，且角度增加；从正面看为顺时针 |
| `turn_knob_right_to_left` | 旋钮右端 `0°` | 初态 ≥`-5°`，终态 ≤`-85°`，且角度减小；从正面看为逆时针 |
| `place_tiramisu_in_drawer` | 门开 90°、抽屉拉出 100 mm，提拉米苏在桌面 | 门保持 ≥70°、抽屉保持 ≥90 mm；质心位于随抽屉移动的开口内、≥90% 实体俯视投影在内腔中、由抽屉承托、不再接触桌面或机械臂，且线/角速度低于稳定阈值 |

旋钮 STEP 网格本身对应右端点；关节范围固定为 `[-90°, 0°]`，中点 `-45°` 时长端
竖直，所以整个行程内长端与 `+Z` 的夹角始终为 `0–45°`，左右对称。

## 策略

`strategy.py` 集中管理七个原子的接触与路径选择。门/抽屉合同取自
`microwave_door_drawer_v21`，旋钮合同补充取自 `microwave_real_v21`；姿态、腕滚、夹爪开度、
接触顺序和关键帧依据统一见 [`ACTION_SPEC.md`](ACTION_SPEC.md)。`catalog.py` 只保存初态和指令；
长程真机任务是原子拼接，不另写任务级策略。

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

门和抽屉使用较短的控制插值与回位预算以提高整体动作速度；旋钮夹持和单腕转动保持不变，仅加速
完成后的释放退避与回到初态。
抽屉任务完成后只保留脱钩/离开前板所需的局部退避，随后直接回初态，不再执行高位横移绕行。

关门圆弧根据实时门角动态分段，关抽屉按实时位移闭环停止。固定场景的策略工作域已验证门角
`10–150°`、抽屉伸出量 `15–110 mm`；正式 Benchmark 的标准初态仍分别固定为 90° 和 100 mm。
关抽屉到位后先短暂保持，再向上脱离前板，避免法向后撤把抽屉重新带出。

## 并行审核

一次并行运行全部七项：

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
