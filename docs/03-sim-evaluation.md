# PBench 仿真闭环评测

本项目只保留 PBench v1 评测入口。Runner 在项目的 uv 环境中运行 MuJoCo、连续 prompt、
分步计分、视频和结果持久化；Provider Worker 在模型专属 Python 环境中加载 checkpoint。
旧 `run`、train-seen/heldout 自动抽样、selection/test/layout seed 和旧 benchmark schema 不再
属于命令行合同，旧输出不能用 `--resume` 接续。

## 运行

完整 9 个任务 × 3 轮：

```bash
uv run so101-sim-robot benchmark \
  --config ~/.config/so101-sim-robot/deployment.yaml \
  --suite pbench_v1 \
  --layout-file /absolute/path/pbench_layouts.json \
  --provider openpi \
  --checkpoint /absolute/path/checkpoint \
  --model-gpu 7 \
  --egl-device 6 \
  --parallel-trials 9 \
  --inference-batch-size 4
```

`--parallel-trials` 是同时运行的独立 MuJoCo trial 数，允许用 `9` 路运行一轮或用 `27` 路
运行完整套件。模型只加载一份，各 trial 通过 Broker 使用独立 session；
`--inference-batch-size` 必须是 Provider 声明支持的 `1`、`2` 或 `4`。OpenPI 推荐先用
`--parallel-trials 9 --inference-batch-size 4`，27 路会继续增加仿真和视频编码的 CPU/内存压力，
但不会把单次模型 batch 提高到 4 以上。

`--egl-device` 可重复传入，多 trial 按给定设备轮转；只传一次时所有环境共享该渲染 GPU。
未给 `--model-gpu` 时模型默认使用第一个 `--egl-device`；需要隔离模型和 MuJoCo 渲染时可显式传
`--model-gpu <id>`。部署配置使用 schema v5，只保留输出根目录和 Provider 配置。

只运行任务 `2-1` 的三轮：

```bash
uv run so101-sim-robot benchmark ... --task-id 2-1
```

只运行第二轮的九个任务：

```bash
uv run so101-sim-robot benchmark ... --round 2
```

一轮正好包含 9 个 trial，可一次并行运行：

```bash
uv run so101-sim-robot benchmark ... \
  --round 1 \
  --parallel-trials 9 \
  --inference-batch-size 4
```

同时给出 `--task-id` 和 `--round` 时取交集。无选择参数时必须提供完整 27 套布局，否则在
启动 Worker 前拒绝。`--inference-seed` 只控制模型随机性，不参与场景布局。

逐关节回位容差默认为 `0.04 rad`，可重复覆盖：

```bash
--home-tolerance shoulder_pan=0.03 \
--home-tolerance gripper=0.05
```

每个 prompt 使用冻结规则中的最大时长；`--max-duration-s` 可对本次命令统一覆盖。

## 布局合同

模板位于 `configs/so101-sim-robot/pbench_layouts.template.json`。按任务填布局时用
`configs/so101-sim-robot/pbench_layout_prompt.md`，渲仿真图验收用
`tools/sim_robot/render_pbench_layouts.py`。schema 固定为 `so101-pbench-layouts-v1`，
布局按 `trials.<task_id>.<round>` 保存。所有姿态使用世界坐标米和 MuJoCo 顺序的
`quaternion_wxyz`，任何名字含 `seed` 的字段都会被拒绝。

通用姿态：

```json
{
  "position_m": [0.1, 0.3, 0.0],
  "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]
}
```

四类 trial 字段：

- `1-1`：`board` 和 `pieces[]`；棋子含 `id`、`color`、`initial_cell`、`pose`。
- `1-2`/`1-3`：`boxes[]` 和 `blocks[]`；身份、尺寸/形状和颜色由规则冻结。
- `2-*`：`toaster`、`front_box`、`rear_box`、两片 `breads[]` 和 `mechanisms`。前后盒是
  独立世界姿态，初态固定为白按钮、滑杆向上。
- `3-*`：`microwave`、`tiramisu` 和门/抽屉/旋钮 `mechanisms`。Microwave 根位置与 yaw
  由布局设置。

桌面颜色按列区分、三轮共用：`X-1` 保持公共橙色桌面，`X-2` 灰色，`X-3` 白色。训练任务场景
仍使用橙色桌面，不受此规则影响。

当前静态 CAD 装配只支持 yaw；若四元数带 roll/pitch，布局加载会明确拒绝。自由物体
（棋子、DESK 物块、面包和提拉米苏）支持完整四元数。

## 连续 Prompt

一个 `task_id + round` 只创建一次 MuJoCo 环境、写一条结果和一个三相机 MP4。每个 prompt
开始前只 reset Worker 的 prompt/session 状态，不重置物体或机构。

策略必须先离开 home 区域，之后六关节全部进入容差并连续保持 25 个 25 Hz 帧，才算策略回位。
策略回位立即结束当前 prompt，已锁定的部分分保留。超时后停止计分，Runner 使用 smoothstep
关节插值回到 `ROBOT_INITIAL_QPOS_RAD`，相邻 25 Hz 控制目标最大变化 `0.02 rad`；该阶段继续录像。

回位后静置 25 帧并检查机械臂和下一 prompt 的实时状态门禁。回位失败或门禁失败时，后续
prompt 标记为 `skipped`，不再调用推理，但 trial 保留已获得分数。

## 计分

冻结规则位于 `so101_sim_robot.pbench.rules`。每个任务每轮总分为 1：

- `1-1`：夹取 0.5，正确落子 0.5。
- `1-2`：四个物体各夹取 0.125、放置 0.125。
- `1-3`：红/黄各夹取和放置 0.15，蓝块终态留桌面 0.4。
- `2-1`/`2-2`：8 个节点各 0.125；`2-3`：4 个节点各 0.25。
- `3-1`/`3-2`：10 个节点各 0.1。
- `3-3`：拉抽屉 0.2；夹取/放置各 0.1；关抽屉、关门、旋钮向右各 0.2。

评分只读当前状态、不额外推进物理：夹取在策略控制帧上连续满足 3 帧后锁存；放置、机构和
保持状态在机械臂回位并静置 25 帧后复核。持续状态必须由策略先达到且终态仍成立；Runner
不能创造得分，但回位期间使状态回退会令该节点不得分。触碰惩罚仍只统计策略控制帧。

逐格得分点、判别条件、子任务门禁、特殊情况减半规则的权威定义见 `04-pbench-scoring.md`。

## 输出与恢复

```text
outputs/pbench_v1/<provider>/<model_config>/<model_run>/<timestamp_checkpoint_horizon>/
├── config.json
├── pbench_plan.json
├── results.jsonl
├── summary.json
├── summary.md
├── worker.log
├── jobs/<trial_id>/{config.json,result.json,runner.log}
└── videos/<task_id>_round<round>.mp4
```

每条结果使用 `so101-pbench-result-v3`，记录 trial 分数、prompt 终止原因、里程碑首次达成帧、
回位方式、门禁诊断、跳过原因、显式初态和最终状态。`success` 仅表示该 trial 得到完整 1.0。

摘要以分数为主，包含所选总分、按任务、按轮次和 9×3 矩阵。只有完整 27 项全部完成时才写
正式 `/27` 成绩。恢复要求 `so101-pbench-run-v1`、选中规则、显式布局、控制参数、Provider
握手和每个 trial hash 全部一致；旧 schema 不可恢复。
并行数、EGL 设备与超时只写入 `scheduling_history`，可在恢复时调整；固定批推理配置会改变
Provider 握手和推理路径，属于不可变配置。
