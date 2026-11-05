# Microwave 真机数据与关节换算

仿真数据由真机 `microwave_v21` 逐条回放得到（real2sim，不再使用脚本专家），流程与进度见
`artifacts/tasks/microwave/real2sim/`。本文件只保存任务目录、真机数据依据和真机→仿真换算。

## 0. 完整任务目录

`task_index` 是 Benchmark 的稳定编号；括号内是代码中的语义 `task_id`。长程任务必须按表中顺序
连续执行，不得只完成联合终态，也不得把顺序相反但终态相同的轨迹判为成功。

| task | 英文指令 | 有序原子步骤 |
| ---: | --- | --- |
| 0 (`open_door`) | Open the door of the microwave | `open_door` |
| 1 (`close_door`) | Close the door of the microwave | `close_door` |
| 2 (`pull_drawer`) | Pull out the drawer | `pull_drawer` |
| 3 (`push_drawer`) | Push the drawer back | `push_drawer` |
| 4 (`place_tiramisu_in_drawer`) | Put the tiramisu in the drawer | `place_tiramisu_in_drawer` |
| 5 (`open_door_then_pull_drawer`) | Open the door of the microwave, then pull out the drawer | `open_door` -> `pull_drawer` |
| 6 (`push_drawer_then_close_door`) | Push the drawer back, then close the door of the microwave | `push_drawer` -> `close_door` |
| 7 (`turn_knob_left_to_right`) | Turn the knob clockwise from the left to the right | `turn_knob_left_to_right` |
| 8 (`turn_knob_right_to_left`) | Turn the knob counterclockwise from the right to the left | `turn_knob_right_to_left` |
| 9 (`turn_knob_right_to_left_then_open_door_then_pull_drawer`) | Turn the knob counterclockwise from the right to the left, open the door of the microwave, then pull out the drawer | `turn_knob_right_to_left` -> `open_door` -> `pull_drawer` |
| 10 (`place_tiramisu_in_drawer_then_push_drawer_then_close_door_then_turn_knob_left_to_right`) | Put the tiramisu in the drawer, push the drawer back, close the door of the microwave, then turn the knob clockwise from the left to the right | `place_tiramisu_in_drawer` -> `push_drawer` -> `close_door` -> `turn_knob_left_to_right` |

## 1. 数据依据

门和抽屉动作以用户指定的 LeRobot v2.1 数据集为准：

`/Users/pengkun/so101_data/exports/microwave_door_drawer_v21`

- 164 个 episode、47,246 帧、30 FPS，包含 `wrist`、`left_rear`、`right_rear` 三视角。
- 直接单任务示范：开门 20 条、关门 25 条、拉抽屉 22 条、推抽屉 23 条。
- 该数据集没有旋钮 episode，不能用它推断旋钮动作。

旋钮动作补充使用同机型、同数据格式的本机真机数据集：

`/Users/pengkun/so101_data/exports/microwave_real_v21`

- 160 个 episode、116,326 帧、30 FPS。
- 直接单任务示范中，左到右 40 条、右到左 40 条；其余为组合任务。

代表 episode 不是手工挑选的“最好看”样本，而是对同任务轨迹重采样后，选择到同类轨迹总距离
最小的 medoid。关键帧再根据自由空间对准、首次接触、稳定施力和释放四个阶段定位。视频判断还
交叉检查了其他同类 episode；例如开门的两段姿态在 `000040`、`000031`、`000015`、`000003`、
`000027` 中一致。

两份导出在 87 上合并为 `/archive/public/pengkun/VLA/datasets_so101/real/microwave_v21`
（324 条，`task_index` 即下表编号），real2sim 回放读取这一份。

回放驱动用 `pos_action`（晚 2 拍，近似舵机固件的响应延迟）；实际测量列 `observation.pos_state`
用于裁剪停放段、推断提拉米苏位姿和评估仿真跟随误差。

## 2. 从归一化值还原关节角

数据集前五个关节通道使用 `RANGE_M100_100`，第六个夹爪通道单独使用 `0–100` 百分比。前五个
关节不能把 `100` 直接当成角度。导出器
`/Users/pengkun/code/SO101/collect-studio/collect_studio/fk.py` 使用 follower 标定：

```text
ticks(v) = (v + 100) / 200 * (range_max - range_min) + range_min
q_rad(v) = (ticks(v) - 2048) * 2*pi / 4096
```

本数据对应的 follower 标定文件是：

`/Users/pengkun/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json`

| 通道 | tick 范围 | `q_rad = a*v + b` | `q_deg = a*v + b` |
| --- | ---: | --- | --- |
| `shoulder_pan` | 768–3485 | `0.020839129*v + 0.120417492` | `1.193994*v + 6.899414` |
| `shoulder_lift` | 817–3207 | `0.018331070*v - 0.055223308` | `1.050293*v - 3.164062` |
| `elbow_flex` | 879–3121 | `0.017195925*v - 0.073631078` | `0.985254*v - 4.218750` |
| `wrist_flex` | 838–3229 | `0.018338740*v - 0.022242721` | `1.050732*v - 1.274414` |
| `wrist_roll` | 0–4095 | `0.031408257*v - 0.000766990` | `1.799561*v - 0.043945` |

夹爪值保持百分比语义：`0` 为近闭合，`100` 为最大张开。它不是第六个关节角，也不得套用上式。
换算必须与导出器一致，不再额外叠加标定 JSON 中的 `homing_offset`。
文中的角度数组顺序固定为
`[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll]`。

本文的 `q_deg` 都是上表的导出器角度。送进仿真时还要减去真机零点相对仿真模型零点的偏差
（lift −1.9°、elbow +2.3°，其余 0），夹爪按 0–100 % 对应 −10°..100°。真机 `pos_action` 回放
要晚 2 拍。实现与依据见 `tasks/common/real_joints.py`。
